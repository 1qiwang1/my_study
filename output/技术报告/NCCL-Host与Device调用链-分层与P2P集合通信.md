---
title: "NCCL Host 与 Device 调用链：分层、P2P 与集合通信"
doc_type: technical-report
subtype: source-analysis
directions: [CUDA算子开发]
tags: [AI-Infra, NCCL, 通信, 源码, P2P]
status: active
provenance: original
source_version: "NCCL v2.30.7-1 / 73cf112295c33aee2b895f329f592f2a9b4b0f97"
last_verified: 2026-11-04
sources:
  - https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97
  - https://api.github.com/repos/NVIDIA/nccl/git/ref/tags/v2.30.7-1
---

# NCCL Host 与 Device 调用链：分层、P2P 与集合通信

## 1. 分析问题与核心结论

NCCL 的主线是 **Host 把请求编译为执行描述，Device 消费描述、执行算法与协议，Transport 提供连接与缓冲，必要时 CPU proxy 并发推进传输**。分层是本库为阅读源码建立的组织方式，不是上游正式模块命名。

本篇回答：Host 哪一层决定算法，Device 哪一层决定收发与归约，P2P 与 collective 在哪里分叉、共享什么，以及何时才能复用数据。以单机多 GPU 的普通 kernel 为主线；网络只交代接口边界，不启动跨节点研究或实验。

先记住三点：

- **collective 算法不是在 GPU 上调用公开 `ncclSend/ncclRecv` 拼出来的**。Ring AllReduce 直接调用 device `Primitives`，省掉逐步 API/launch 并融合收发与归约。
- **P2P API、P2P transport、Device API 是三个维度**。`ncclSend/Recv` 是请求语义；`p2pTransport` 是 GPU peer 连接后端；`nccl_device` 是让用户 kernel 发起通信的接口。集合通信同样可以使用 P2P transport，P2P API 也可以走非 P2P 后端。
- 一轮 group 可产生多个 Plan；一个普通 Plan 可承载多个请求、多个 channel batch。API 返回、CPU Plan 回收、描述 FIFO 回收和用户 payload 完成不能互相替代。

入口：[离线交互回顾页](../../Assets/NCCL-Host-Device-v2.30.7-review.html)。建议先看全景，再切换“集合通信 / P2P”，逐层点击；最后做自测。该 HTML 是本报告的辅助图解，说明直接放本报告，避免另建重复正文。

## 2. 源码基线、环境与阅读范围

本次实际下载 NVIDIA 官方 commit 归档到临时目录 `/private/tmp/nccl-73cf112295c33aee2b895f329f592f2a9b4b0f97`，并通过 GitHub tag ref API 核对 `v2.30.7-1 → 73cf112295c33aee2b895f329f592f2a9b4b0f97`。沿用已有 [[output/技术报告/NCCL-Group-Planner源码分析-从API到Kernel执行计划]] 的版本，便于对照；不声称是当前最新版本。

源码未修改。实际阅读 API、enqueue/group、device common、AllReduce、SendRecv、primitive、结构定义与生成器；init/topology、transport、proxy、symmetric 阅读到本篇相关的入口/分支/同步边界，未穷尽后端实现。文件 SHA256 与函数行号见 [核验清单](../../Assets/NCCL-Host-Device-v2.30.7-source-baseline.json)。临时源码不入库；永久链接固定 commit。

**证据身份：静态源码核对 + 手工构造追踪。没有编译 NCCL、执行 CUDA/GPU、采集 Nsight trace 或测量性能。** 因此“走 Ring/Simple”“使用两个 channel”等只在明确给定的构造条件下成立，不能当作真实机器的自动选择结果。`last_verified` 仅覆盖本篇所列源码行为与页面检查，不推进人工复习日期。

## 3. 总体结构与分层

![[Assets/NCCL-Host-Device-v2.30.7-layers-original.svg]]

图 1｜本库原创分层示意，依据固定 commit 的 `enqueue.cc`、`common.h` 与 primitive 实现。先读左列 Host，再从 H4 到右列 D0 向下读。Host 组织描述，Device 将描述落实为数据移动；上下箭头表示逻辑依赖而非所有线程的严格时间轴。Transport 和 proxy 横贯两侧，图没有把它们误画成 GPU 必须串行返回 CPU 的一层。

### 3.1 Host：冷路径、请求路径与进展路径

| 层 | 责任与输入→输出 | 主要定位 | 阅读时要排除的误解 |
| --- | --- | --- | --- |
| H0 能力/拓扑/连接 | rank、硬件与配置→comm/channel、ring/tree、connector/buffer | [initTransportsRank](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/init.cc#L965)；[selectTransport / ncclTransportP2pSetup](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/transport.cc#L21) | 拓扑发现不是每次 API 都重做；部分连接可惰性建立 |
| H1 API/Group/Task | buffer/count/type/op/peer/stream→`ncclInfo`、Task、流集合 | [ncclAllReduce](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/collectives.cc#L168)；[ncclEnqueueCheck](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3124)；[taskAppend](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3014) | Group 是收集与提交边界，不是跨 rank 完成屏障 |
| H2 准备/选择/注册 | collective task→算法/协议/warp/channel 限制及 work 准备；P2P→预连接需求 | [ncclPrepareTasks](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L363)；[ncclGetAlgoInfo](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L2123)；[ncclTasksRegAndEnqueue](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L302) | P2P 不经过相同的 collective 代价选择过程 |
| H3 Plan 编排 | Task/Work→各 Channel 的 Batch→受预算限制的 Plan | [ncclLaunchPrepare](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1568)；[finishPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L203) | Channel 是逻辑工作队列，不是物理 NVLink；一 Work 可被多个 Channel 引用 |
| H4 上传/发射/生命周期 | Plan→kernel args、描述 FIFO、CUDA launch、可选 proxy ops 与回收 | [uploadWork](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1248)；[ncclLaunchKernel](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1753)；[hostStreamPlanTask](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1436) | 上传的是描述，不是把全部用户 payload 塞进参数区 |
| 并行进展支路 | proxy ops、连接进度→transport progress | [ncclProxyProgress](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/proxy.cc#L954) | proxy 不在 CPU 上做 GPU reduction；并非所有单机连接都需逐消息 proxy |

H0 与 H1–H4 不是每次完整重走的单一栈。`initTransportsRank` 先准备通信结构；`p2pTaskAppend` 会标记尚未见过的 peer/channel，group 中再处理连接。CPU 还分调用线程、非阻塞 group job、proxy service/progress 等角色，不能把它们统称成一个串行 host 线程。

### 3.2 Device：入口、解释器、算法、协议、数据操作

| 层 | 实际责任 | 目录/符号 | 为什么单独分层 |
| --- | --- | --- | --- |
| D0 生成的 kernel 入口 | 模板实例与表项连接 host 函数 ID 和 device specialization | `src/device/generate.py`、`common.cu`、`DEFINE_ncclDevKernel` | `ncclDevKernel_*` 很多来自生成代码，源码树里找不到每个展开后的 `.cu` 是正常的 |
| D1 工作描述消费 | block→channel，load batch/work 到 shmem，按 funcId 分派、沿后继推进 | `src/device/common.h`：`ncclKernelMain`、`loadWorkBatchToShmem` | 一个 kernel 不只能做一个 work；也不为每个 batch 再发射一个 kernel |
| D2 算法 / P2P 批执行 | collective 拆阶段与 chunk；P2P 拆 channel、work 与收发 warp | `all_reduce.h` 等 `RunWorkColl`；`sendrecv.h` 特化 `RunWorkBatch` | collective 与 P2P 在这里有不同执行组织 |
| D3 协议 primitive | 收/发/归约组合、连接步进、slot/credit、flag/可见性 | `primitives.h`，`prims_simple.h`、`prims_ll.h`、`prims_ll128.h` | Ring/Tree 是通信算法；Simple/LL/LL128 是传输协议，二者不是同一维度 |
| D4 搬运 / reduction / 指令 | 合并源、向量 pack、对齐、尾部、load/store、算术 | `common_kernel.h` 的 `reduceCopy*`，`reduce_kernel.h`、`op128.h`；LL 家族内部紧耦合循环 | D3/D4 是责任分解，不保证所有协议都调用一个公共叶函数 |

D2 的 collective 文件还包括 `all_gather.h`、`reduce_scatter.h`、`broadcast.h`、`reduce.h`、`all_gather_v.h`。这些文件实现语义与算法组合；不要只凭文件名推断所有配置都使用它。`src/device/network/unpack` 属网络设备卸载支持边界。`src/device/symmetric/` 是另一 kernel 家族；`src/include/nccl_device/` 则是公共 Device API，两者不能和普通 `device/common.h` 批解释器混为一谈。

## 4. 控制流：公共链与两条分支

![[Assets/NCCL-Host-Device-v2.30.7-paths-original.svg]]

图 2｜本库原创普通路径对照。先看两列在 Task、Plan、D2 的分叉，再看它们共享的 Group/launch/primitive 框架。右列的 send 和 recv 可以指向不同 peer，合到同一个本地 work 不意味着它们是同一对端的请求。图省略初始化和回收，未表达跨 rank 总体时间顺序。

### 4.1 公共 Host 链：内部 group 与用户 group

```text
ncclAllReduce / ncclSend / ncclRecv
  → ncclInfo
  → ncclEnqueueCheck
      → ncclGroupStartInternal
      → comm ready / ArgsCheck
      → taskAppend → 各类 Task 入队
      → ncclGroupEndInternal
          [最外层 depth 归零]
          → groupLaunch（blocking）或非阻塞 group job
              → 预连接 / task 准备 / 注册
              → doLaunches
                  → ncclLaunchPrepare
                  → 每个 Plan：Before → launch → After
                  → ncclLaunchFinish
```

依据：[ncclEnqueueCheck](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3124)、[ncclGroupEndInternal](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/group.cc#L766)、[groupLaunch](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/group.cc#L598)。没有显式 `ncclGroupStart/End` 时，API 自带的内部 group 可以在该调用中触发提交；有外层 group 时，内部 end 只降嵌套深度，实际提交延后。因此一组多个 API 通常仍保留各自 Task，但共同进入准备和计划阶段。非阻塞 communicator 可能返回 `ncclInProgress`，必须按异步状态处理，不能把示意调用栈理解成调用线程已完成所有规划。

### 4.2 Collective：AllReduce 的普通路径

```text
ncclAllReduce → taskAppend → collTaskAppend → ncclTaskColl / collSorter
  → groupLaunch
  → ncclPrepareTasksAndCollPreconnect（必要时作为 job）
      → ncclPrepareTasks
          → symmetric 候选先筛出（若适用）
          → 普通 task 按 func/op/datatype 和相近规模组织
          → ncclGetAlgoInfo → algorithm / protocol / nWarps / nMaxChannels / devFuncId
      → 按能力完成必要连接
  → ncclTasksRegAndEnqueue → 注册与普通 work 准备
  → doLaunches → ncclLaunchPrepare
      → scheduleCollTasksToPlan → ncclDevWorkColl / CollReg
      → ncclAddWorkBatchToPlan → finishPlan
  → uploadWork → ncclLaunchKernel
  → ncclKernelMain → RunWorkBatch → RunWorkColl<AllReduce,…>
  → runRing / tree / NVLS 等相应分支 → Primitives → 数据操作
```

选择要回答三个不同问题：**算法**决定和谁以什么依赖图交换（Ring/Tree/NVLS 等）；**协议**决定通过什么缓冲和同步格式传输（Simple/LL/LL128）；**channel/warp/chunk** 决定并发与数据粒度。`ncclPrepareTasks` 聚合同 func/op/type 的相近规模请求做选择，再把结果回填原 Task；没有因此拼接用户张量。原始定位：[ncclPrepareTasks](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L363)、[ncclGetAlgoInfo](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L2123)、[scheduleCollTasksToPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L576)。

普通 Plan 优先排 collective，之后才排 P2P。这不仅是性能选择：源码解释了不同 rank 的 P2P 工作量可不同，若先消耗预算，Plan 切点和 shortest-channel 选择可能在 rank 间分歧。预算不足时保留剩余任务进入下个 Plan，不能假定一个 Group 一次 launch。

### 4.3 P2P：ncclSend / ncclRecv

```text
ncclSend / ncclRecv → taskAppend → p2pTaskAppend
  → ncclTaskP2p → planner.peers[peer].sendQueue / recvQueue
  → 未见过的 peer/channel 标记 connIndex=1 预连接
  → groupLaunch / 连接准备
  → ncclLaunchPrepare → scheduleP2pTasksToPlan
      → 按 comm->p2pSchedule[round] 取 sendRank / recvRank
      → 从各 peer FIFO 取队头；预算不足切 Plan
      → addP2pToPlan：方向各自 channel 数 / chunk / LL 或 Simple / 注册标志
      → ncclDevWorkP2p → Channel Batch → finishPlan
  → 公共 upload / launch / ncclKernelMain
  → RunWorkBatch<SendRecv, byte, …, RING, SIMPLE>
      → channel 对应 part → work 分配 warp → send/recv 分组
      → runSend<ProtoLL 或 ProtoSimple> / runRecv<…>
      → Primitives.directSend / directRecv
```

依据：[p2pTaskAppend](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L2615)、[scheduleP2pTasksToPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1130)、[addP2pToPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L866)、[RunWorkBatch<SendRecv>](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/sendrecv.h#L13)。Host 将 datatype/count 转为字节量，因此该 device specialization 要求 `sizeof(T)==1`。`sendRank` 和 `recvRank` 是同一轮当前 rank 的两个方向，未必相等；队列保持每个 peer 的本地请求顺序，**不是 CPU 在 group 中全局收集所有 rank 的 Send/Recv 来做消息匹配**。

表入口的 `RING/SIMPLE` 是 SendRecv 分发表约定，不能据此说它在跑 Ring AllReduce 或永远用 Simple。实际 work 有 `sendProtoLL/recvProtoLL`，device 在运行时分方向进入 LL 或 Simple；本版本此路径不选择 LL128。能否 LL 受连接是否有 LL buffer 和每方向 `bytes <= nChannels × P2P_LL_THRESHOLD` 等约束，阈值不是所有路径的通用常数。

`p2pRound` 是配对轮次，`p2pEpoch` 在完整轮次遍历后推进；源码保证不同 epoch 不进入同一 batch，避免将存在进度依赖的 work 绑在一起导致挂起。self send 需要匹配 recv；同址 self pair 可在 host 省略，异址 self work 在 device 走本地 `reduceCopy`，不必跨卡。

### 4.4 “集合通信”不总等于普通 Coll Work

`taskAppend` 的实际分支值得保留：本版本 `AlltoAll`、`Gather`、`Scatter` 在相应 kernel fallback 中展开为 `p2pTaskAppend`，虽然用户看到的是 collective API；CE 条件满足且用户请求 ZERO CTA 时则可先进入 CE task。Broadcast 还可能先走 AllGatherV/bcast 队列。因而两条路径的分类应依据 **实际 Task/Work 类型**，不能只根据 API 名字。依据：[taskAppend](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3014)、[collTaskAppend](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L2690)。

AllReduce 的 symmetric 候选则在 `ncclPrepareTasks` 中经 `ncclMakeSymmetricTaskList` 分流，后续 `ncclSymmetricTaskScheduler` 使用另一组参数和内核，不保证再经过普通 Coll Batch 解释器。`nranks=1` 可由 `ncclLaunchOneRank` 提前处理；零 count 的 collective 可丢弃，而 P2P 的零字节不能无条件同样丢弃，其方向/顺序信息仍有意义。

## 5. 关键对象、布局与生命周期

| 对象 / 定义 | 保存什么、谁持有 | 生命周期与正确性约束 |
| --- | --- | --- |
| `ncclInfo` / `src/include/info.h`，API 中构造 | 用户指针、元素数、datatype/op、root/peer、stream | host API 请求封装；taskAppend 复制必要状态，不能让后续调度依赖 API 栈对象 |
| `ncclTaskColl / ncclTaskP2p` / `src/include/comm.h` | CPU 请求；P2P 有 peer 队列和字节量 | 池分配，排队后进入 Plan 相关队列，最终按路径回收 |
| `ncclKernelPlanner / ncclKernelPlan` / `comm.h` | streams、task queues、WIP channels；Plan 的 kernel、batch/work、proxy/cleanup 队列 | group 收集后消费；普通与 Graph persistent 的持有/回收不同 |
| `ncclDevWorkColl / CollReg` / `device.h` | send/recv 地址、count、redOpArg、channel 分区、chunk、nWarps，注册扩展 | CPU 构造、GPU 读取；一个 work 可以被多个 channel batch 引用 |
| `ncclDevWorkP2p` / `device.h:240` | 两方向地址/bytes/rank、channelBase、方向 channel 数、chunk 编码、协议与注册位 | 无方向以 channel 数 0 表示；每个 block 在共享内存副本中改成自己的 part，不能写坏全局共享描述 |
| `ncclDevWorkBatch` / `device.h:392` | `workType/funcId/offsetBase/offsetBitset/nextJump/nextExtends` | 是索引描述，不是 payload；nextJump=0 表示 channel 链结束；nextExtends 可扩展本批 |
| `ncclDevKernelArgs` / `device.h:473` | comm、channelMask、work 存储位置与寻址信息 | Header 后放 Batch；预算内 Work 可内嵌 Args，否则在 FIFO 或 persistent 存储 |
| `ncclConnInfo` / `device.h:133` | 协议 buffer、head/tail/step、direct/连接信息 | 初始化/连接建立后供 primitives 使用；buffer slot 重用受 credit/step 约束 |
| `ncclProxyOp` / `src/include/proxy.h` | channel、pattern、step、方向等 transport 进展描述 | 仅需要 proxy 的连接保存；与 device work 协作，不承载 reduction 计算 |
| 用户 payload | 应用分配的 GPU buffer；Work 只保留地址 | 输入/输出需活到相应通信完成；注册和地址可达性不自动代表操作完成 |

结构依据：[ncclDevWorkP2p / Coll / Batch / Args](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/device.h#L240)、[ncclKernelPlanner](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/comm.h#L429)；打包依据：[finishPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L203)、[uploadWork](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1248)。Host Plan 回收可与设备执行并行：`hostStreamPlanTask` 上传并启动 proxy 后把非 persistent Plan 放入回收队列；这不能证明 GPU 已消费完 payload。`ncclLaunchFinish` 等路径还用 CUDA event 管理 FIFO 消费/复用边界。Graph persistent 存储必须满足 replay 生命周期，本篇不穷尽 Graph 清理与错误恢复。

## 6. 核心代码：为什么这些层不能合并理解

### 6.1 KernelMain 是 descriptor executor，不是 collective 算法本体

[ncclKernelMain](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L356) 先把 Args、comm/channel 和 work 放到 shmem。`channelMask` 可能不连续，例如置位 channel 1、4，则 `blockIdx.x=0/1` 分别映射 channel 1/4。`finishPlan` 将每个活跃 channel 的首 batch 放在对应 block 下标处，两端约定一致才能找到工作。

下面是该主循环内的实际分派片段（省略循环外的装载与后继处理），不是伪代码：

```cpp
if (0 <= SpecializedFnId && ncclShmem.funcId == (unsigned)SpecializedFnId) {
  SpecializedRunWorkBatch().run();
} else {
  ncclDevFuncTable[ncclShmem.funcId]();
}
```

前提是 work 与 funcId 已装入共享内存；执行选择固定 specialization 或函数表项，后置条件是这一批 work 已按对应执行器处理，随后才能推进下一批。它避免在算法文件里重复实现描述消费逻辑。

主循环中先判断 `SpecializedFnId == funcId`，匹配则直接调用 specialization，否则调用 `ncclDevFuncTable[funcId]()`。完成后沿 `nextBatchIx` 加载下一批；Batch 存在全局平铺数组，但其链属于各自 channel。因此“多个 API 同一 kernel”依赖描述组织，不需要 GPU 动态发射子 kernel。`loadWorkBatchToShmem` 通过 `offsetBase + offsetBitset` 找到 Work，Args/FIFO 分支只改变描述来源，不改变用户 buffer 含义。

### 6.2 Ring 的五类 primitive，融合了中间边界

[runRing](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/all_reduce.h#L14) 对一个 channel 的数据窗口循环，每轮最多处理 `nranks × chunkCount` 个元素：

| 代码顺序 | 操作 | 数据语义 |
| --- | --- | --- |
| 初始 | `directSend` | 向 next 发送一个本地输入 chunk |
| `nranks-2` 次 | `directRecvReduceDirectSend` | 从 prev 收部分和，与本地输入归约，发 next |
| 交界 | `directRecvReduceCopyDirectSend(postOp=true)` | 得到完整结果，写本地 output，同时启动结果传播 |
| `nranks-2` 次 | `directRecvCopyDirectSend` | 保存并继续转发其他完整结果 |
| 收尾 | `directRecv` | 收到最后一个完整 chunk，写 output |

从算法看是 ReduceScatter + AllGather 两段，各 `nranks-1` 轮网络交换；从本地源码调用看是 **`1+(n-2)+1+(n-2)+1=2n-1` 次 primitive 调用**。中间调用同时执行 recv 和 send，不能把本地调用次数当网络轮数或 kernel 数。

### 6.3 Primitive 的 direct 是能力请求，实际搬运还看连接

[waitPeer / postPeer / genericOp](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/prims_simple.h#L101) 的 Simple 路径可概括为 `waitPeer → 指针/slot 选择 → barrier / reduceCopy → postPeer`，但有 direct、注册与空工作分支。`waitPeer` 区分 receive-ready 与 send-credit：没有数据不能读，接收端未释放旧 slot 就不能覆写。`genericOp` 用模板参数组合 Recv/Send、输入/输出、DirectRecv/DirectSend，减少重复内存遍历。发送发布进度前，`postPeer` 按数据写入/ConnFifo 条件执行系统级 fence，再更新 step；不能只留 flag 而删掉必要同步。

`PrimitivesWithoutDirect` 将 LL/LL128 的 `direct*` 名称映射为对应普通操作。因此仅从 `directSend` 这个名字，不能断言一定绕过 staging buffer，也不能推断使用 NVLink 或 direct user buffer；须继续读连接 flags、协议 specialization 和注册条件。Simple 用 head/tail/step 配合缓冲，LL 将有效性 flag 紧贴数据，LL128 用不同的数据/flag 粒度；更小延迟不代表所有消息都更快。

### 6.4 Transport / proxy 是另一条轴

[selectTransport / ncclTransportP2pSetup](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/transport.cc#L21) 的 `selectTransport` 根据 `canConnect` 选择可用后端并 setup connector；`ncclTransportP2pSetup` 中的 P2P 指 peer connection setup，不是“只允许 ncclSend/Recv 使用”。典型单机 GPU peer 直连可以由 GPU load/store 与互联完成 payload；SHM、特殊 memcpy 配置或网络连接可能需要 host progress。`p2p.cc` 中仍有 proxy setup/free/register，不能因出现 proxy setup 符号就断言每条消息由 CPU 搬运。

`ncclAddProxyOpIfNeeded → ncclProxySaveOp` 先询问是否需要该进展工作；`hostStreamPlanTask → uploadProxyOps → ncclProxyStart` 提交操作；proxy progress 循环按连接回调推进。GPU 和 CPU 是共享进展协议的并行参与者，不是 `GPU primitive → 同步调用 CPU proxy → 返回 GPU` 的普通函数栈。网络这里只保留边界，未核验具体 RNIC/QP 流程或跨节点性能。

## 7. 两次最小静态追踪

### 7.1 四 rank Ring AllReduce：一个 channel、每 rank 16 个 float

构造条件：普通 Ring+Simple、单 channel、一个数据窗口，`chunkCount=4`，ring 顺序 0→1→2→3。每 rank 的 16 元素分成 C0–C3，各 16 B；rank r 的每个元素取值 r+1，最终每元素应为 10。**这是按源码手算，不是运行选择结果。**

对 `ringIx=0` 的 rank 0，[runRing](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/all_reduce.h#L14) 中 chunk 索引依次为：

| 本地 primitive | chunk | 观察到的数据状态 |
| --- | --- | --- |
| directSend | C3 | 发本地输入，尚非全局结果 |
| recvReduceSend，j=2 | C2 | 从 prev 收部分和，加本地输入后发 next |
| recvReduceSend，j=3 | C1 | 同上，继续归约另一块 |
| recvReduceCopySend | C0 | 收到其余三个 rank 的部分和，再加本地值，写结果 10 并发送 |
| recvCopySend，j=1 | C3 | 保存其他 rank 已完成的结果并转发 |
| recvCopySend，j=2 | C2 | 同上 |
| directRecv | C1 | 收尾，rank 0 的 output 四块全部完成 |

表 1｜本库构造追踪。按行看 rank 0 的本地操作与 chunk 编号，不把表行当全网严格同时阶段。它解释了为什么会看到 7 次 primitive 调用但理论网络轮数是 6。每 rank 理想发送量为 `2×(4-1)/4×64 B = 96 B`，接收亦为 96 B；未计协议 flag、控制元数据和重传等，不是 busbw 实测。

### 7.2 双 rank P2P：rank 0 发 24 KiB，rank 1 接收

构造条件：datatype=float，count=6144，总量 24576 B；planner 恰好给 2 个 channel、Simple，无 self path，不启用直接用户缓冲优化。选择 2 个 channel 是手工前提，不是阈值自动选择结论。

1. rank 0 `p2pTaskAppend` 得到 `bytes=24576` 的 send task；rank 1 保存对应 recv task；它们处于各自进程/comm 的队列。
2. 各自按一致的 `p2pSchedule` 到相应轮次，`addP2pToPlan` 构造本地 work。当前 rank 仅有一个方向时，另一方向 channel 数为 0，不要求本地同时存在收和发。
3. `ncclP2pPartBounds` 使用 `partBytes=alignUp(ceil(bytes/nParts),4096)`。此例 `partBytes=12288`；两个 part 分别为 `[0,12288)`、`[12288,24576)`，每块 3072 个 float。实际 channel ID 还由 channelBase 映射，不必是 0/1。
4. SendRecv Batch 的第一个 warp 在 shmem 描述副本中计算 part，之后为各 work 分配 warp 与 barrier group；双向 work 进一步拆 send/recv warp，单向可使用该 work 的更多 warp。
5. `runSend / runRecv` 按 chunk 游标调用 primitive；slot/step 协议保证消费者读到已发布数据、生产者不覆盖未消费 slot。P2P 不做跨 rank 数值归约。
6. 应用在各自正确 stream 的通信完成边界后复用相应 buffer。若该 stream 前面是空的也不能省掉同步；API return 本身不构成 GPU 完成证据。

边界手算：若 `bytes=20000,nParts=2`，则每 part 对齐到 12288 B，实际范围 `[0,12288)` 与 `[12288,20000)`，并非各 10000 B。零字节 P2P 在 host 仍可有一个方向 channel，device 的 do/while 可执行零元素 primitive 以维持协议，不可照搬 collective count=0 丢弃规则。

## 8. 正确性、性能与排障定位

| 现象 / 问题 | 首先看哪层 | 可检查的因果链 |
| --- | --- | --- |
| group 内 API 很快但 GroupEnd 慢 | H1/H2/H3 | 延迟准备、连接、注册和调优可能集中到最外层 end；不代表 GPU 已执行完 |
| 同一请求出现多个 kernel | H3/H4 | 预算切 Plan、特殊路径；需实际 trace 区分，不能仅凭 API 数猜 |
| 一个 kernel 含不同通信请求 | D1 | funcId/Batch 链可切换；profile kernel 名未必完整描述内部全部 work |
| P2P 卡死 | H2/H3/D2/D3 | 先核对 peer/count/order 与成组提交，再看 round/epoch、warp/barrier、连接进展；先排除应用级依赖环 |
| kernel 在 polling | D3 / transport progress | 等 data-ready、credit、proxy 或对端；polling 只是等待位置，不直接证明根因 |
| 大消息吞吐不足 | H2/H3/D3/D4 | channel/chunk/warp、协议开销、路径/注册、访存和 SM 争用；必须结合实际 topology/trace |
| 小消息延迟高 | H1–H4 / D3 | host 准备、launch、协议同步与 flag 开销；不据此给出跨硬件通用阈值 |

同步约束来自具体协议，不能笼统用“一次 `__syncthreads` 保证跨 GPU 可见”替代。block barrier 只协调参加该 block 的线程，跨设备发布/消费依赖对应系统域操作和连接协议。异常处理中 KernelMain 检查 `ncclShmem.aborted`，primitive 自旋定期读 abort flag；这不等于本文已证明所有错误恢复/资源清理。float 归约顺序可改变舍入，性能对比前还要统一数据类型、in-place/out-of-place、路径、注册、计时与同步口径。

## 9. 特殊路径与版本边界

| 路径 | 与普通链的关系 | 本文覆盖深度 |
| --- | --- | --- |
| Symmetric kernels | task 筛选后进入 symmetric scheduler / `src/device/symmetric/`，独立 work args 与 kernel 家族 | 核对分流和文件边界；不重复展开全部算法，见 [[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]] |
| Public Device API | 用户包含 `nccl_device.h`，自行组织 kernel；`nccl_device` 头按 public declarations → impl types → inline funcs 分层 | 核对目录 README 与边界；不把它画成普通 ncclAllReduce 必经阶段，见 [[wiki/concepts/通信/NCCL Device API]] |
| CE / ZERO CTA | `taskAppend` 条件满足时入 CE task，`doLaunches` 区分 `ncclLaunchCeColl` | 核对分支存在，不假定所有 collective 都占 SM |
| Graph / nonblocking | 持久化、stream 依赖及 host job 生命周期不同 | 仅标注主线差异，未跑 capture/replay 或异步故障测试 |
| AllGatherV / RMA / GIN | 新功能有独立调度或设备接口 | 标明存在，非本次普通 AllReduce/SendRecv 逐段追踪范围 |

本报告不把其他版本的 `ncclWorkElem`、旧 kernel 命名或 symmetric 单机内核的行为拼进 2.30.7 普通批执行链。跨版本复查时先固定 commit，再对照 Task/Work/Batch 格式、dispatch 表和 launch 分支，而不是只核对同名 API。

## 10. HTML 图解：交互、读图与验收范围

[打开回顾页](../../Assets/NCCL-Host-Device-v2.30.7-review.html) · [分层 SVG](../../Assets/NCCL-Host-Device-v2.30.7-layers-original.svg) · [路径 SVG](../../Assets/NCCL-Host-Device-v2.30.7-paths-original.svg) · [配套数据](../../Assets/NCCL-Host-Device-v2.30.7-review-data.json)

![[Assets/NCCL-Host-Device-v2.30.7-review-preview.png]]

图 3｜HTML 默认态静态预览，截图来源为本库原创页面。先选顶部路径，再点主链节点，右侧同步显示该层职责、路径差异和固定 commit 源码；底部可检索源码索引。蓝色标记 Host，绿色标记 Device，末端为完成边界，文字标签同时编码身份，不仅依赖颜色。节点纵向顺序表示学习路线，不模拟 GPU/CPU 时间、网络拓扑、带宽或并发比例。

交互参数只有离散路径（全景/集合通信/P2P）与步骤（0–10），无性能数值滑块。路径切换保留当前层；上/下一步在端点禁用；重置回到全景首步并清空搜索与自测答案。点击已选节点保持选中；可用 Tab/Enter 激活按钮，主链支持方向键和 Home/End。搜索无结果显示空状态，不改路径。

推荐三次探索：①全景逐步走到 END，解释为何 Plan 回收不等于 payload 完成；②在 H2 和 D2 来回切换集合通信/P2P，观察算法选择与 warp 分组的区别；③检索 `direct` 对应 primitive，再读第6.3节，判断名字能否证明 zero-copy。自测只在本地展开答案，不记录人工复习/掌握。

页面 HTML/CSS/JS 与数据内嵌，无 CDN、网络字体或远程脚本，双击可阅读；外链源码需联网，报告链接用相对路径。静态 Markdown 阅读器使用图1/2与预览；不假设 Obsidian 能内嵌执行 HTML。实际使用 Tabbit 浏览器检查默认态、两路径反复切换、全部11个节点、首尾按钮边界、Home/End/方向键、搜索命中/空状态、自测展开与重置；1297px 与390px视口均未见页面横向溢出。另以 Markdown 转 HTML 检查正文、表格、代码和3张图片加载，并实际查看两张SVG的栅格渲染，未见文字裁切。本次未在 Obsidian 内逐页验收，也未覆盖其他浏览器；本篇没有 GPU 或实测结果图。

## 11. 证据索引与关联

| 核心判断 | 一手定位 | 证据范围 |
| --- | --- | --- |
| API 到 Task、CE/单 rank/分解分支 | [taskAppend](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3014) | 静态源码 |
| 普通 collective 调优与 symmetric 分流 | [ncclPrepareTasks](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L363)、[ncclMakeSymmetricTaskList](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/scheduler/symmetric_sched.cc#L66) | 静态源码，非实际选择日志 |
| P2P per-peer FIFO 与 round/epoch | [p2pTaskAppend](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L2615)、[scheduleP2pTasksToPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1130) | 静态源码 |
| P2P 方向协议 LL/Simple | [addP2pToPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L866)、[RunWorkBatch<SendRecv>](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/sendrecv.h#L13) | host/device 两端核对 |
| Channel Batch 打包与 device 消费 | [finishPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L203)、[loadWorkBatchToShmem](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L140)、[ncclKernelMain](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L356) | 两端布局/索引核对 |
| Ring 的融合 primitive | [runRing](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/all_reduce.h#L14)、[Primitives / PrimitivesWithoutDirect](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/primitives.h#L117) | 源码与四 rank 手算 |
| proxy 为可选并行支路 | [hostStreamPlanTask](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1436)、[ncclProxyProgress](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/proxy.cc#L954)、`ncclProxySaveOp` | 进展边界核对，未逐后端运行 |
| 完成与回收边界不同 | [hostStreamPlanTask](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1436)、[ncclLaunchFinish](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1876) | 静态生命周期核对，未采集 trace |

回流主卡：[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]、[[wiki/concepts/通信/NCCL Group 与 Kernel Planner]]；先修 [[wiki/concepts/通信/集合通信原语]]、[[wiki/concepts/通信/NCCL 算法与协议]]、[[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]]。更细的参数/stream/批偏移读已有 Group Planner 报告。

后续实机 trace、算法选择与性能问题仍由 [[任务管理]] K09/K10 等项承接；本篇只完成源码与回顾材料，不关闭原有实验任务，也不恢复暂停的 D1–D4 实验。
