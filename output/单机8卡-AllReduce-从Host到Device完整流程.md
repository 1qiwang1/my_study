---
title: 单机 8 卡 AllReduce：从 nccl-tests、NCCL Host 调度到 Device 数据搬运
tags: [AI-Infra, 通信, NCCL, AllReduce, Ring, CUDA, 源码]
status: active
last_reviewed: 2026-09-03
source_version: NCCL 2.30.7，219 `/workspace/nccl`，commit `73cf112295c33aee2b895f329f592f2a9b4b0f97`
sources:
  - "[[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]]"
  - "[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]"
  - "[[wiki/concepts/通信/NCCL 内部机制与拓扑发现]]"
  - "[[wiki/concepts/通信/NCCL 算法与协议]]"
  - "[[wiki/concepts/通信/Ring AllReduce]]"
  - "[[wiki/concepts/通信/AGxLL_R 内核数据流]]"
  - "[[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]"
  - "raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md"
  - "raw/PDFs/NCCL.pdf"
---

# 单机 8 卡 AllReduce：从 Host 到 Device 的完整流程

> 本文以最常见的 `8 个进程 × 每进程 1 张 GPU` 为主线，串通 nccl-tests 调用、NCCL communicator 初始化、Host 任务规划、CUDA kernel 发射、Device Ring AllReduce 数据搬运、跨卡同步和完成语义。文中的 Ring 顺序用于解释算法；真实运行选择的 algorithm、protocol、channel 数和 Ring 顺序必须以当次日志或 profiler 为准。
>
> 源码核对基线是 219 容器当前 `/workspace/nccl`。该 working tree 的 symmetric kernel 相关文件带有本地实验性打点修改，因此 Host 通用链路和 Ring 路径可按上述 commit 定位；本文的 `AGxLL_R` 结构按当前 working tree 描述，不应把它误认为该 commit 的纯净上游状态。

## 1. 先建立正确的整体认识

单机 8 卡 AllReduce 中有 8 个 NCCL rank。典型映射是：

| MPI 进程 | NCCL rank | CUDA device | CUDA stream | 用户输入/输出 |
| --- | ---: | ---: | --- | --- |
| process 0 | 0 | GPU0 | stream0 | `sendbuff0 / recvbuff0` |
| process 1 | 1 | GPU1 | stream1 | `sendbuff1 / recvbuff1` |
| process 2 | 2 | GPU2 | stream2 | `sendbuff2 / recvbuff2` |
| process 3 | 3 | GPU3 | stream3 | `sendbuff3 / recvbuff3` |
| process 4 | 4 | GPU4 | stream4 | `sendbuff4 / recvbuff4` |
| process 5 | 5 | GPU5 | stream5 | `sendbuff5 / recvbuff5` |
| process 6 | 6 | GPU6 | stream6 | `sendbuff6 / recvbuff6` |
| process 7 | 7 | GPU7 | stream7 | `sendbuff7 / recvbuff7` |

必须抓住三个边界：

1. 不是一个 kernel 横跨 8 张 GPU，而是每个 rank 在自己的 GPU stream 上发射一个 NCCL kernel，共 8 个并发 kernel。
2. 8 个 kernel 通过 P2P 映射、NCCL connector、NVLink/NVSwitch 和同步标志合作，而不是由 CPU 逐步指挥每一轮。
3. `ncclAllReduce()` 返回表示工作已经成功提交，不表示 GPU collective 已完成；结果可用边界是同一 stream 上的后续依赖或 CUDA Event 完成。

AllReduce 的数学语义是：每个 rank 有一个长度相同的输入数组 (X_r)，最终每个 rank 都得到：

\[
Y[i]=X_0[i]\oplus X_1[i]\oplus\cdots\oplus X_7[i]
\]

其中 \(\oplus\) 可以是 Sum、Max、Min 等归约操作。

## 2. 全链路总览

```mermaid
flowchart TD
    A["all_reduce_perf / 用户程序"] --> B["8 个 rank 各自绑定 GPU、stream、buffer"]
    B --> C["ncclCommInitRank：建立 communicator"]
    C --> D["拓扑发现、Ring/Tree/NVLS 建图、transport 连接"]
    D --> E["devCommSetup：通信元数据上传 GPU"]

    E --> F["每个 rank 调用 ncclAllReduce"]
    F --> G["ncclInfo"]
    G --> H["ncclEnqueueCheck"]
    H --> I["taskAppend / collTaskAppend"]
    I --> J["ncclTaskColl"]
    J --> K["ncclGroupEndInternal / groupLaunch"]
    K --> L["ncclPrepareTasks：能力检查与算法选择"]

    L --> M{"选择哪条 Device 路径"}
    M -->|"传统路径"| N["Ring / Tree / NVLS + Simple / LL / LL128"]
    M -->|"对称路径"| O["AGxLL_R / RSxLD_AGxST 等"]

    N --> P["ncclDevWorkColl + ncclKernelPlan"]
    O --> Q["ncclSymkDevWorkArgs + ncclKernelPlan"]
    P --> R["ncclLaunchKernel"]
    Q --> R

    R --> S["8 张 GPU 各发射一个 kernel"]
    S --> T["CTA/channel 并行处理不同数据片"]
    T --> U["跨卡 load/store、归约、轮询和发布 step"]
    U --> V["本 rank recvbuff 写入最终结果"]
    V --> W["同 stream Event / 后续 kernel 观察完成"]
```

## 3. nccl-tests 外层流程

nccl-tests 不实现 D0 的 AllReduce 算法，它负责构造测试环境、调用 NCCL、等待完成、校验和报告。

```text
all_reduce_perf
  -> common.cu 解析 -b/-e/-f/-w/-n/-g/-d/-o/-R/-D
  -> MPI rank 与本地 GPU 映射
  -> 创建每个 GPU 对应的 CUDA stream
  -> 分配 sendbuff / recvbuff
  -> ncclCommInitRank
  -> TimeTest
       -> warmup（不计入正式结果）
       -> BenchTime OOP
       -> BenchTime IP
       -> CheckData
       -> 输出 time / algbw / busbw / wrong
```

在 D0 路径中，collective 调用主链为：

```text
startColl
  -> AllReduceRunColl
       -> ncclAllReduce(..., stream)
  -> completeColl
```

nccl-tests 的表格时间是它定义的 collective 端到端测量边界，不是某一段 Device primitive 的时间。communicator 初始化、buffer 分配、外层 warmup 和正确性检查通常不属于单次 `time (us)`。

## 4. Communicator 初始化：正式通信前完成的基础设施

### 4.1 API 入口

每个 rank 调用：

```cpp
cudaSetDevice(localGpu);
ncclCommInitRank(&comm, /*nranks=*/8, uniqueId, rank);
```

NCCL 2.30.7 的主要调用链：

```text
ncclCommInitRank                         src/init.cc
  -> ncclCommInitRankDev
       -> ncclInit
       -> 初始化 CUDA runtime
       -> 分配 ncclComm
       -> ncclAsyncLaunch
            -> ncclCommInitRankFunc
                 -> ncclInitKernelsForDevice
                 -> commAlloc
                 -> bootstrapInit
                 -> initTransportsRank
```

### 4.2 Bootstrap 交换 rank 信息

`initTransportsRank()` 通过 bootstrap collective 交换：

- rank、hostHash、pidHash；
- GPU UUID、NVML device、PCIe busId；
- CUDA Compute Capability；
- cuMem、P2P、NVLS、GIN 等能力；
- 本节点 rank 数和全局节点数。

在单机 8 rank 的常规布局中：

```text
nRanks = 8
nNodes = 1
localRanks = 8
```

### 4.3 拓扑发现和算法图构建

```text
ncclTopoGetSystem
  -> ncclTopoComputePaths
  -> ncclTopoTrimSystem
  -> ncclTopoComputePaths
  -> ncclTopoSearchInit
  -> ncclTopoCompute(... ringGraph)
  -> ncclTopoCompute(... treeGraph)
  -> ncclTopoCompute(... nvlsGraph)
  -> ncclTopoPostset
```

这里形成每个 channel 的逻辑通信拓扑，例如：

```cpp
comm->channels[c].ring.prev;
comm->channels[c].ring.next;
comm->channels[c].ring.userRanks;
comm->channels[c].tree.up;
comm->channels[c].tree.down[];
```

不同 channel 可以有不同的 Ring rank 顺序或 Tree 父子关系，但多个 channel 仍可能共享部分 NVLink、NVSwitch 或 PCIe 物理资源。channel 是软件通信通道，不等于独占物理链路。

### 4.4 Transport 和 connector 建连

常见调用包括：

```text
setupChannel
ncclTransportRingConnect
ncclTransportTreeConnect
ncclNvlsSetup
ncclTransportP2pSetup
```

`ncclTransportP2pSetup()` 为 channel/peer 选择 transport，交换连接信息并准备：

- send/recv connector；
- protocol FIFO 或 direct buffer；
- `head`、`tail`、`step` 等流控状态；
- 对端可访问的映射地址。

单机 CUDA P2P 路径的数据通常由 GPU kernel 直接读写，不需要 CPU 搬运 payload。若开启 runtime connect，部分连接会推迟到第一次 collective 再建立，因此首轮可能包含额外开销。

### 4.5 构造 GPU 侧 communicator

```text
devCommSetup                         src/init.cc
  -> 分配 ncclKernelCommAndChannels
  -> 填充 rank、nRanks、channel、connector、abortFlag
  -> 复制 ring/tree/nvls 拓扑
  -> ncclCudaMemcpyAsync 上传 GPU
```

正式 kernel 运行时直接读取 `comm->devComm`，不再临时解析 Host 拓扑。

## 5. 一次 `ncclAllReduce()` 的 Host 热路径

### 5.1 `ncclAllReduce` 生成 `ncclInfo`

源码入口：`src/collectives.cc:166-177`。

```cpp
struct ncclInfo info = {
  ncclFuncAllReduce,
  "AllReduce",
  sendbuff,
  recvbuff,
  count,
  datatype,
  op,
  0,
  comm,
  stream,
  ALLREDUCE_CHUNKSTEPS,
  ALLREDUCE_SLICESTEPS
};
return ncclEnqueueCheck(&info);
```

此时只是描述用户请求，GPU 尚未执行归约。

### 5.2 `ncclEnqueueCheck` 校验并入队

源码：`src/enqueue.cc:3124-3171`。

```text
ncclEnqueueCheck
  -> CommCheck
  -> ncclGroupStartInternal
  -> ncclCommEnsureReady
  -> ArgsCheck
  -> taskAppend
  -> ncclGroupEndInternal
```

即便用户没有显式调用 `ncclGroupStart()`，单个 collective 也会经过隐式 group。

### 5.3 `ncclInfo` 转换为 `ncclTaskColl`

```text
taskAppend                         src/enqueue.cc:3011-3121
  -> hostToDevRedOp
  -> 查询 send/recv window 和注册状态
  -> collTaskAppend
       -> ncclTaskColl
```

`ncclTaskColl` 保存：

- collective 类型；
- `sendbuff / recvbuff / count / datatype`；
- Host/Device reduction op；
- traffic bytes；
- chunk/slice 参数；
- stream、注册和 profiler 信息。

### 5.4 `groupLaunch` 启动规划

当 group depth 回到 0：

```text
ncclGroupEndInternal
  -> groupLaunch                         src/group.cc
       -> ncclPrepareTasksAndCollPreconnect
       -> 必要时建立延迟连接
       -> ncclTasksRegAndEnqueue
       -> doLaunches
```

到这里，8 个 rank 都独立运行同一套 Host 逻辑；每个 rank 最终为自己的 GPU 准备 kernel plan。

## 6. 算法、协议和对称 kernel 分叉

### 6.1 传统路径

`ncclPrepareTasks()` 对普通任务调用：

```text
ncclGetAlgoInfo
  -> 选择 algorithm
  -> 选择 protocol
  -> 选择 nMaxChannels / nWarps
  -> 生成 devFuncId
```

AllReduce 的候选可能包括 Ring、Tree、NVLS、NVLS Tree 和 CollNet；协议包括 Simple、LL、LL128。选择受拓扑、消息量、注册状态、datatype、reduction op、channel 上限、代价模型及环境变量共同影响，不能用“固定大小阈值”替代真实选择结果。

随后：

```text
ncclTasksRegAndEnqueue
  -> ncclRegisterCollBuffers
  -> 构造 ncclDevWorkColl

scheduleCollTasksToPlan
  -> 按 channel 切分数据
  -> 计算 chunk 大小和 direct flags
  -> 生成候选 ncclProxyOp
  -> 构造 ncclKernelPlan
```

### 6.2 Symmetric kernel 路径

如果 communicator 和任务满足条件：

```text
ncclPrepareTasks
  -> ncclMakeSymmetricTaskList
       -> ncclSymkAvailable
       -> ncclDevrFindWindow
       -> ncclGetSymRegType
       -> ncclSymkPickKernel
  -> ncclSymmetricTaskScheduler
       -> ncclSymkDevWorkArgs
       -> ncclKernelPlan
```

候选包括 `AllReduce_AGxLL_R`、`AllReduce_RSxLD_AGxST` 等。设置 `NCCL_SYM_KERNEL=AllReduce_AGxLL_R` 只限制候选，不能绕过 direct NVLink、symmetric support、datatype/op、buffer/window 等前置条件。

本文后续重点展开传统 `Ring + Simple`；第 13 节再对比 `AGxLL_R`。

## 7. 从 plan 到 CUDA kernel

### 7.1 `ncclLaunchPrepare`

源码：`src/enqueue.cc:1568-1636`。

```text
ncclLaunchPrepare
  -> symmetric: ncclSymmetricTaskScheduler
  -> legacy:    scheduleCollTasksToPlan
  -> finishPlan
  -> planQueue
```

`ncclKernelPlan` 最终决定：

- kernel 函数；
- active channel mask；
- CTA 数与每 CTA 线程数；
- work descriptor 位置；
- dynamic shared memory；
- launch stream；
- 是否存在 proxy work。

### 7.2 Work descriptor 如何送到 Device

传统路径在 launch 前调用：

```text
ncclLaunchKernelBefore_NoUncapturedCuda
  -> uploadWork
```

work 有三种存储形式：

| 类型 | 方式 |
| --- | --- |
| Args | work 直接嵌入 kernel 参数 |
| FIFO | CPU 写 pinned host memory 或 GDR-mapped work FIFO，GPU kernel 直接读取 |
| Persistent | CUDA Graph 场景分配 GPU buffer，并异步复制 work |

因此不能笼统认为每次 NCCL 调用都有一份普通的 `cudaMemcpyAsync(H2D)` work 上传。

### 7.3 发射 kernel

源码：`src/enqueue.cc:1753-1845`。

```cpp
grid.x  = countOneBits(plan->channelMask);
block.x = plan->threadPerBlock;
stream  = planner->streams->stream;
```

随后调用：

```text
cuLaunchKernelEx
或
cuLaunchKernel
```

传统 collective 中通常一个 active channel 对应一个 CTA：

```text
CTA 0 -> channel 0
CTA 1 -> channel 1
...
```

所有 CTA 执行相同 kernel 代码，但读取不同 channel 拓扑、connector 和数据区间。

## 8. Device 通用 kernel 如何落到 `runRing`

```text
ncclKernelMain                         src/device/common.h
  -> kernel 参数复制到 shared memory
  -> blockIdx.x 映射到 channelId
  -> warp 0 加载 ncclKernelComm
  -> warp 1 加载 ncclDevChannel
  -> 其余 warp 加载 work batch
  -> CTA 同步
  -> RunWorkBatch<...>::run
       -> RunWorkColl<AllReduce, T, RedOp, Algo, Proto>::run
            -> runRing / runTree / NVLS 实现
```

例如 Float32 Sum、Ring、Simple 最终实例化为：

```text
RunWorkColl<
  ncclFuncAllReduce,
  float,
  Sum,
  NCCL_ALGO_RING,
  NCCL_PROTO_SIMPLE
>
  -> runRing()
```

## 9. Channel、chunk 和 loop 的关系

Host 先把全量数据分给若干 channel。Device 的 `runRing()` 再调用：

```cpp
ncclCollCbdPart(
  work,
  ncclShmem.channelId,
  Proto::Id,
  sizeof(T),
  nullptr,
  &gridOffset,
  &channelCount,
  &chunkCount);

const ssize_t loopCount = nranks * chunkCount;
```

字段含义：

| 字段 | 含义 |
| --- | --- |
| `gridOffset` | 当前 channel 在整个用户数组中的起始位置 |
| `channelCount` | 当前 channel 一共负责多少元素 |
| `chunkCount` | Ring 中一个 chunk 最多多少元素 |
| `loopCount` | 一个完整 Ring loop 最多覆盖多少元素 |

公式：

\[
loopCount=nranks\times chunkCount
\]

8 ranks 时，一个完整 loop 有 8 个逻辑 chunk。若 `channelCount > loopCount`，同一个 CTA 会执行多个 loop。最后一个 loop 会按剩余元素重新计算 chunk 大小，部分 chunk 可能缩短或为空。

所以：

- rank 数决定一个完整 loop 的逻辑 chunk 数；
- channel 总共有多少批 chunk 取决于 `channelCount / loopCount`；
- chunk 大小还受 protocol、线程数、对齐、消息大小和调度结果影响。

## 10. `sendbuff`、`recvbuff` 与 NCCL 内部 buffer

每个 rank 的 `sendbuff` 是本地输入，`recvbuff` 是本地最终输出。

```text
GPU0: X0 -> AllReduce -> Y0
GPU1: X1 -> AllReduce -> Y1
...
GPU7: X7 -> AllReduce -> Y7
```

完成后：

```text
Y0 = Y1 = ... = Y7 = reduce(X0, X1, ..., X7)
```

它们数值相同，但分别是 8 张 GPU 上的独立物理副本。

需要区分三类地址：

1. 用户 `sendbuff`：本 rank 的原始输入；
2. 用户 `recvbuff`：本 rank 的最终输出；
3. NCCL connector buffer：rank 之间传递中间部分和或最终 chunk 的协议槽/FIFO。

普通路径可能是：

```text
用户 sendbuff
  -> NCCL connector FIFO
  -> 对端读取并归约
  -> 下一个 connector FIFO
  -> 用户 recvbuff
```

满足 P2P direct 和注册条件时，可以使用对端暴露的 direct buffer，减少中间 copy。但源码函数名中的 `direct` 不保证运行时一定直读/直写用户 buffer，最终还要看 connector flags、`regUsed`、`DirectRead/DirectWrite` 和 `directBuff`。

## 11. 一个 Ring channel 的逐步数据搬运

### 11.1 示例约定

假设当前 channel 的 Ring 顺序为：

```text
GPU0 -> GPU1 -> GPU2 -> GPU3 -> GPU4 -> GPU5 -> GPU6 -> GPU7 -> GPU0
```

对 GPU0：

```text
prev = GPU7
next = GPU1
```

记号：

```text
Sr[k] = rank r 的 sendbuff 中 chunk k
Rr[k] = rank r 的 recvbuff 中 chunk k
Q[k]  = chunk k 的八卡最终归约结果
```

\[
Q[k]=S_0[k]+S_1[k]+\cdots+S_7[k]
\]

### 11.2 所有 rank 的第一步

源码先执行：

```cpp
prims.directSend(...);
```

对于 Ring 位置 `r`，第一步发送 chunk `(r-1) mod 8`：

| 发送者 | 数据来源 | 发送到 |
| --- | --- | --- |
| GPU0 | `S0[7]` | GPU1 connector |
| GPU1 | `S1[0]` | GPU2 connector |
| GPU2 | `S2[1]` | GPU3 connector |
| GPU3 | `S3[2]` | GPU4 connector |
| GPU4 | `S4[3]` | GPU5 connector |
| GPU5 | `S5[4]` | GPU6 connector |
| GPU6 | `S6[5]` | GPU7 connector |
| GPU7 | `S7[6]` | GPU0 connector |

GPU7 的第一步 store 和 GPU0 下一步 recv 是同一笔传输的生产者、消费者两侧：

```text
GPU7                                      GPU0
load S7[6]
store 到 GPU0 connector 接收位置
fence
发布 tail/step -------------------------> 轮询 tail/step
                                           load S7[6]
                                           load S0[6]
                                           reduce
```

“GPU0 接收”通常表示等待上游完成标志后读取并消费数据，不代表必然再启动一次独立 DMA。Direct Read 模式的数据请求方向可能不同，但上游生产、当前 rank 消费的逻辑不变。

### 11.3 GPU0 的 ReduceScatter

源码使用三种 primitive：

```text
directSend
directRecvReduceDirectSend
directRecvReduceCopyDirectSend(postOp=true)
```

GPU0 的完整 ReduceScatter 序列：

| 顺序 | chunk | 上游来源 | 本地来源 | GPU0 做什么 | 本地输出 | 发给 GPU1 |
| ---: | ---: | --- | --- | --- | --- | --- |
| 0 | 7 | 无 | `S0[7]` | 只发送 | 不写 | `S0[7]` |
| 1 | 6 | `S7[6]` | `S0[6]` | 接收＋归约 | 不写 | `S7[6]+S0[6]` |
| 2 | 5 | `S6[5]+S7[5]` | `S0[5]` | 接收＋归约 | 不写 | 部分和 |
| 3 | 4 | `S5[4]+S6[4]+S7[4]` | `S0[4]` | 接收＋归约 | 不写 | 部分和 |
| 4 | 3 | `S4[3]+...+S7[3]` | `S0[3]` | 接收＋归约 | 不写 | 部分和 |
| 5 | 2 | `S3[2]+...+S7[2]` | `S0[2]` | 接收＋归约 | 不写 | 部分和 |
| 6 | 1 | `S2[1]+...+S7[1]` | `S0[1]` | 接收＋归约 | 不写 | 部分和 |
| 7 | 0 | `S1[0]+...+S7[0]` | `S0[0]` | 最后归约＋定稿 | `R0[0]=Q0` | `Q0` |

最后一行的 `directRecvReduceCopyDirectSend` 同时完成：

```text
接收上游部分和
+ 本地 sendbuff 数据
-> 寄存器归约
-> 写本地 recvbuff
-> 把完整 Q0 发给 next
```

它融合了 ReduceScatter 的收尾和 AllGather 的第一次发送。

ReduceScatter 结束时：

```text
GPU0 持有 Q0
GPU1 持有 Q1
...
GPU7 持有 Q7
```

每张 GPU 只有完整输出的八分之一。

### 11.4 GPU0 的 AllGather

源码使用：

```text
directRecvCopyDirectSend
directRecv
```

GPU0 依次接收其他 owner 已经算好的完整 chunk：

| 顺序 | 上游来源 | 是否读取本地 sendbuff | 是否归约 | 写本地 | 发给 GPU1 |
| ---: | --- | --- | --- | --- | --- |
| 1 | GPU7 发来的 `Q7` | 否 | 否 | `R0[7]=Q7` | `Q7` |
| 2 | GPU7 发来的 `Q6` | 否 | 否 | `R0[6]=Q6` | `Q6` |
| 3 | GPU7 发来的 `Q5` | 否 | 否 | `R0[5]=Q5` | `Q5` |
| 4 | GPU7 发来的 `Q4` | 否 | 否 | `R0[4]=Q4` | `Q4` |
| 5 | GPU7 发来的 `Q3` | 否 | 否 | `R0[3]=Q3` | `Q3` |
| 6 | GPU7 发来的 `Q2` | 否 | 否 | `R0[2]=Q2` | `Q2` |
| 7 | GPU7 发来的 `Q1` | 否 | 否 | `R0[1]=Q1` | 不再转发 |

最终：

```text
GPU0 recvbuff = [Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7]
```

其他 GPU 以相同逻辑得到完整结果。

### 11.5 代码调用次数与理论通信步数

一个完整 loop 的源码 primitive 形态是：

```text
1 × directSend
(P-2) × directRecvReduceDirectSend
1 × directRecvReduceCopyDirectSend
(P-2) × directRecvCopyDirectSend
1 × directRecv
```

共 `2P-1` 次 primitive 调用，但首调用只有 send、尾调用只有 recv，相邻 rank 的 send/recv 构成同一条传输，因此每 rank 的发送和接收次数均为：

\[
2(P-1)
\]

8 ranks 时为 14 次链路发送和 14 次链路接收。不同 rank 和不同 chunk 是流水推进的，不存在全局逐轮 barrier。

## 12. `genericOp` 内部：一笔数据什么时候才可消费

Simple protocol 的核心位于 `src/device/prims_simple.h`：

```text
genericOp
  -> waitPeer
  -> 设置 srcs / dsts
  -> subBarrier
  -> reduceCopy
  -> barrier
  -> postPeer
```

### 12.1 `waitPeer`

它处理两类条件：

- Recv：轮询上游 `tail/step`，确认对应 slice 已生产；
- Send：轮询下游 `head`，确认 FIFO 有可复用空间。

### 12.2 `reduceCopy`

参与工作的线程执行向量化 load/reduce/store：

```text
本地 sendbuff 或上游接收位置
  -> GPU 内存层次 / NVLink fabric
  -> 线程寄存器
  -> reduction
  -> 本地 recvbuff 或下游接收位置
```

连续线程的访问会尽量合并成内存事务，不是每线程的 4B/8B 都形成完全独立的链路事务。

### 12.3 `barrier` 与 `postPeer`

CTA 内 barrier 确保当前 worker group/CTA 对 slice 的处理到达协议要求的阶段。发送数据后，`postPeer()` 的关键顺序是：

```text
store payload
  -> system-scope fence
  -> store 新的 step/tail
```

下游则：

```text
看到新的 step/tail
  -> 读取对应 payload
```

这个 fence 建立“先数据、后完成标志”的可见性顺序。它不是 8 个 rank 的全局同步，也不是整个 kernel 的完成标志。

### 12.4 硬件路径

单机 P2P/NVLink 路径可概括为：

```text
源 GPU SM 寄存器
  -> 源 GPU 内存层次
  -> NVLink / NVSwitch
  -> 目标 GPU L2/HBM 或映射的 connector/direct buffer
  -> 目标 GPU SM load
```

缓存和 HBM 是同一 global-memory 地址空间下的不同层次：访问可能命中 L2，也可能访问 HBM；不能从 C++ 指针本身判断某次 load 的实时命中位置。

## 13. `AGxLL_R` 为什么不是上述 Ring 流程

若 planner 选择对称 `AllReduce_AGxLL_R`，Device 入口变为：

```text
ncclSymkRun_AllReduce_AGxLL_R
  -> handler.singleWork
       -> loadPack
       -> lla2a.bcast
       -> lla2a.recvReduce
       -> storePack
       -> lla2a.endEpoch
```

每个线程处理一个 8B `Pack`；完整 512-thread CTA 的一个 epoch 最多覆盖：

\[
512\times 8B=4096B
\]

其数据流为：

```text
本 rank sendbuff
  -> loadPack 到寄存器
  -> bcast 到所有 peer 的 LLA2A slot
  -> 本 rank recvReduce 轮询所有 rank 对应 slot
  -> load 各 rank Pack 并在寄存器归约
  -> storePack 写本 rank recvbuff
  -> endEpoch 做 CTA 内 epoch 推进
```

它没有 Ring 的 `prev -> current -> next` 逐跳传播。其 channel/CTA 更接近数据分片和独立 LLA2A slot 空间；symmetric plan 明确 `hasProxyOps=false`。

## 14. CPU Proxy 的边界

传统调度可能构造 `ncclProxyOp`：

```text
scheduleCollTasksToPlan
  -> calcCollChunking
  -> ncclAddProxyOpIfNeeded

kernel launch 后
  -> hostStreamPlanTask
       -> uploadProxyOps
       -> ncclProxyStart
```

Proxy 负责必要 transport 的请求推进、connector 生命周期和网络进度，不负责在 CPU 上执行 GPU 数值归约。

在单机直接 CUDA P2P 场景中，数据面通常由 GPU kernel 直接完成；`ncclProxySaveOp()` 会根据 connector 判断是否真正需要 proxy。跨节点 NET transport 中，proxy 的作用通常更明显。

## 15. 完成语义和计时边界

```cpp
ncclAllReduce(..., stream);
```

API 返回时通常已经完成：

- 参数和 communicator 检查；
- task/plan 构造；
- kernel 和必要 proxy work 提交。

但还没有保证 GPU collective 已完成。

同一 stream 上：

```cpp
cudaEventRecord(stop, stream);
cudaEventSynchronize(stop);
```

当 `stop` 完成，表示该 stream 中此前的 NCCL kernel 已完成，本 rank 的 `recvbuff` 可以被同一 stream 后续工作安全使用。

需要区分：

| 边界 | 表示什么 |
| --- | --- |
| `ncclAllReduce` 返回 | Host 提交成功，不是 GPU 完成 |
| kernel 内某线程时间戳 | 某 CTA/warp/线程到达该位置 |
| NCCL kernel 退出 | 本 rank 的 Device collective 工作完成 |
| 同 stream Event 完成 | kernel 及其前序 stream 依赖完成 |
| nccl-tests `time (us)` | harness 定义的正式循环端到端摊销时间 |

## 16. 一条最终调用链

```text
all_reduce_perf / 用户程序
  -> 每个 rank 绑定 GPU，创建 stream 和 buffer
  -> ncclCommInitRank
       -> bootstrapInit
       -> initTransportsRank
            -> peerInfo AllGather
            -> topo/path/graph
            -> channel + connector
            -> proxy thread
            -> tuner model
            -> devCommSetup

  -> warmup

  -> ncclAllReduce
       -> ncclInfo
       -> ncclEnqueueCheck
            -> ncclGroupStartInternal
            -> ArgsCheck
            -> taskAppend
                 -> collTaskAppend
                      -> ncclTaskColl
            -> ncclGroupEndInternal
                 -> groupLaunch
                      -> ncclPrepareTasks
                           -> symmetric path
                              或
                           -> ncclGetAlgoInfo
                      -> registration
                      -> ncclDevWorkColl / ncclSymkDevWorkArgs
                      -> doLaunches
                           -> ncclLaunchPrepare
                           -> uploadWork（传统路径）
                           -> ncclLaunchKernel
                                -> 通用：ncclKernelMain
                                   -> RunWorkBatch
                                   -> RunWorkColl
                                   -> runRing/runTree/runNvls
                                -> 对称：ncclSymkRun_AllReduce_*
                           -> 必要时 ncclProxyStart

  -> GPU CTA/channel 执行 load、通信、归约、store 和跨 rank 流控
  -> recvbuff 完成
  -> completeColl / CUDA Event
  -> CheckData
  -> 输出 time、algbw、busbw、wrong
```

## 17. 阅读源码时的推荐顺序

| 目标 | 源码位置 |
| --- | --- |
| AllReduce API | `src/collectives.cc` |
| 参数检查和 task 入队 | `src/enqueue.cc` 的 `ncclEnqueueCheck/taskAppend/collTaskAppend` |
| group 启动 | `src/group.cc` 的 `ncclGroupEndInternal/groupLaunch/doLaunches` |
| 算法和协议选择 | `src/enqueue.cc`、`src/graph/tuning.cc` |
| channel/chunk/plan | `src/enqueue.cc` 的 `scheduleCollTasksToPlan/ncclLaunchPrepare` |
| kernel 发射 | `src/enqueue.cc` 的 `ncclLaunchKernel` |
| 通用 Device 入口 | `src/device/common.h` 的 `ncclKernelMain/RunWorkBatch` |
| Ring AllReduce | `src/device/all_reduce.h` 的 `runRing` |
| Simple primitive | `src/device/prims_simple.h` 的 `genericOp/waitPeer/postPeer` |
| 对称任务选择 | `src/scheduler/symmetric_sched.cc`、`src/sym_kernels.cc` |
| `AGxLL_R` | `src/device/symmetric/all_reduce.cuh` |
| LLA2A 实现 | `src/include/nccl_device/ll_a2a.h` 及 `impl/ll_a2a__funcs.h` |

## 18. 结论

单机 8 卡 AllReduce 的完整本质可以压缩为四层：

1. Host 控制层：8 个 rank 各自提交 `ncclAllReduce`，NCCL 把请求从 `ncclInfo` 转换为 task、work 和 kernel plan。
2. 拓扑调度层：结合拓扑、消息量和能力选择算法、协议、channel 数、CTA 数和 chunk 大小。
3. Device 数据面：每张 GPU 发射一个 kernel；多个 CTA/channel 并行处理不同数据片。Ring 路径先 ReduceScatter，再 AllGather；对称 kernel 则可能采用全 peer bcast＋本地 reduce。
4. 完成层：跨 rank 依靠 connector/epoch 状态同步，CTA 内依靠 barrier；用户侧以同 stream 后续依赖或 Event 完成为结果可用边界。

最需要避免的三个误区是：

- channel 不等于独占物理 NVLink；
- `directSend/Recv` 的名字不等于运行时一定绕过 FIFO；
- API 返回、某线程到达末尾和完整 collective 完成是三个不同时间边界。

## 关联知识

- [[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]]
- [[wiki/concepts/通信/NCCL AllReduce 源码执行链]]
- [[wiki/concepts/通信/NCCL 内部机制与拓扑发现]]
- [[wiki/concepts/通信/NCCL 算法与协议]]
- [[wiki/concepts/通信/Ring AllReduce]]
- [[wiki/concepts/通信/AGxLL_R 内核数据流]]
- [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]
- [[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
