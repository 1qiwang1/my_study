---
title: "NCCL Symmetric Kernel 全链路源码分析：从窗口注册到设备执行与 nccl-tests D0/R2"
doc_type: technical-report
subtype: source-analysis
directions: [CUDA算子开发]
tags: [AI-Infra, NCCL, Symmetric-Kernel, nccl-tests, 源码]
status: active
provenance: original
source_version: "NCCL v2.30.7-1 / 73cf1122；nccl-tests 2.21.1 / afd59aba"
last_verified: 2026-11-09
sources:
  - https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97
  - https://github.com/NVIDIA/nccl-tests/tree/afd59abab774a6a4b492eb344bd0c845a0b7bb4d
---

# NCCL Symmetric Kernel 全链路源码分析：从窗口注册到设备执行与 nccl-tests D0/R2

## 1. 先给整体逻辑：它到底是什么

**Symmetric Kernel 是 NCCL 内部基于 Device API 的另一套集合通信实现。** 对用户，入口仍可以是 `ncclAllReduce`；对内部，它有自己的可用性检查、kernel 选择器、work 参数布局、任务分片与设备入口，随后直接操作可寻址的对称窗口或内部通信资源。它并不是给普通 Ring kernel 换个名字，也不是 nccl-tests 的 D1–D4 示例 kernel。

理解顺序应是：**建立能力与窗口 → 从用户指针识别窗口 → 过滤候选与回退 → 选择具体 kernel/CTA → 构造专用参数 → 发射生成的 kernel → 执行数据与同步协议 → 完成与释放资源**。只有把地址、数据所有权和同步三条线接起来，才能解释为什么小消息用 LL、大消息用直接 load/store、MC/TMA 改了什么，以及为什么 `-D 0 -R 2` 仍可能落回普通 kernel。

本篇按仓库「源码分析」模板组织。先看第3–5节解决“nccl-tests 从哪里进入”；第6–9节讲 Host 选择、对象和分片；第10–12节讲设备算法与同步；第13–15节给构造追踪、运行命令和证据边界。全篇的“全部”限定为**本次冻结版本的18个注册算法 ID、完整主干及其分支接口**，不是所有 NCCL 历史版本、所有网络插件或全部 PTX 指令的逐行注释。

## 2. 源码基线、实际环境与阅读覆盖

| 对象 | 固定版本 / 实际范围 |
| --- | --- |
| NCCL | 官方 `v2.30.7-1`，commit `73cf112295c33aee2b895f329f592f2a9b4b0f97`；GitHub tag ref 直接指向该 commit |
| nccl-tests | 官方 commit `afd59abab774a6a4b492eb344bd0c845a0b7bb4d`，版本 2.21.1；本次解析 master 后冻结此 commit，后文不依赖移动分支 |
| 本地源码 | `/private/tmp/nccl-73cf112295c33aee2b895f329f592f2a9b4b0f97` 与 `/private/tmp/nccl-tests-afd59abab774a6a4b492eb344bd0c845a0b7bb4d`；官方归档，无源码修改 |
| 本机 | Darwin/arm64；未找到 `nvcc`、`nvidia-smi`，没有可用 NCCL CUDA 执行环境；未访问远程机器 |
| 实际执行 | 静态源码阅读、官方 Python symmetric 源码生成器；生成92个 wrapper/表项；分片与slot算术检查、文档渲染 |
| 没有执行 | NCCL/nccl-tests CUDA 编译、`all_reduce_perf`、GPU 正确性、Nsight、性能测试、Graph replay、跨节点实验 |

主要阅读 `src/scheduler/symmetric_sched.cc`、`src/sym_kernels.cc`、`src/include/sym_kernels.h`，以及 `src/device/symmetric/` 的算法、参数处理、生成器；下钻 `dev_runtime.cc` 的窗口注册/查找，`nccl_device/impl` 的指针、LL、LSA barrier。nccl-tests 追踪 `common.cu/common.h/all_reduce.cu` 的参数、分配、注册、调用、计时与清理。GIN 部分阅读到算法的 stage/角色、scratch/request/credit 和接口边界，未审计每个网络后端。所有文件哈希、符号与永久链接见 [源码核验清单](../../Assets/NCCL-Symmetric-v2.30.7-D0R2-source-baseline.json)。

因此，后文“会进入某函数”是静态分支结论；“选中某 kernel”必须满足给定条件，或有真实日志佐证。构造例子不伪装成运行日志，源码模型不伪装成硬件实测。

## 3. nccl-tests：D0/R2 的两个入口

![[Assets/NCCL-Symmetric-v2.30.7-D0R2-entry-original.svg]]

图1｜本库原创入口图。先看左列的初始化，再看右列的每次通信。**R2 改变缓冲的注册属性，D0 保留公开 Host API 调用**，两者在 NCCL 的 `FindWindow` 和候选筛选处汇合。箭头是逻辑依赖，不是两个并发线程的时间轴；没有表达一次注册等于一次 kernel 选择。

### 3.1 参数精确含义

| 选项 | 本版本的实现 | 对 symmetric 的实际影响 |
| --- | --- | --- |
| `-D 0` / `-D0` | `deviceImpl=0`，默认值也是0 | 在 `AllReduceRunColl case 0` 调 `ncclAllReduce`，让 NCCL 内部调度 |
| `-R 2` / `-R2` | `local_register=SYMMETRIC_REGISTER` | send/recv 都调用带 `NCCL_WIN_COLL_SYMMETRIC` 的 `ncclCommWindowRegister` |
| `-R 0` | 不显式注册用户缓冲 | 不等于硬性禁止所有 symmetric LL：某些未注册LL路径仍有条件可用 |
| `-R 1` | `ncclCommRegister` 本地注册 | 不是带 collective-symmetric 标志的 Window 注册 |
| `-D 1/2/3/4` | tests 自己发射 LSA / vectorized LSA / Multimem 示例 kernel | 改变 kernel 实现入口；不经过 NCCL 内部 Symk picker 与 scheduler |
| `-V n` | tests 的 `deviceCtaCount` | 只控制 tests 自定义 Device API kernel；不能拿它调 D0 内部 Symk 的 CTA |
| `NCCL_SYM_CTAS=n` | NCCL 自己的 Symk 配置 | 影响内部 CTA 模型/搜索，仍有分片后实际 grid 的区别 |

依据：[-R / -D 参数解析](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L1336)、[nccl-tests 参数说明](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/README.md#L97)、[AllReduceRunColl](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/all_reduce.cu#L500)、[testLaunchDeviceKernel](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.h#L332)。解析还检查编译/运行时版本：`-D` 要求运行 NCCL≥2.28；旧于2.27的运行库会把 R2 降为本地注册。本文冻结组合不需要借助这些旧版本回退。

### 3.2 初始化链：R2 在这里接入 NCCL

```text
main / run：解析参数 → initComms
  → AllocateBuffs → ncclMemAlloc(send / recv / expected)
  → ncclGroupStart
  → 对每个本地 GPU：
      ncclCommWindowRegister(comm, sendbuff, allocBytes, &sendWindow,
                             NCCL_WIN_COLL_SYMMETRIC)
      ncclCommWindowRegister(comm, recvbuff, allocBytes, &recvWindow,
                             NCCL_WIN_COLL_SYMMETRIC)
  → ncclGroupEnd
      → groupLaunch 的 SymRegister job
      → ncclCommGroupRegisterSymmetric
      → ncclDevrWindowRegisterInGroup
          → ncclCommRegister
          → ncclSymkInitOnce（窗口带此标志时）
          → cuMem 物理段查询、句柄保留、交换/映射
          → symMemoryObtain → symWindowCreate → window tables
          → stream synchronize / bootstrap barrier
```

默认 `parallel_init=0` 时走 `common.cu:run` 的主线程初始化分支；并行初始化时，同样的分配/注册逻辑在 `threadInit`。原始定位：[默认初始化与窗口注册](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L1704)、[threadInit / 并行初始化](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L1003)、[AllocateBuffs](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L1134)、[ncclCommWindowRegister](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L1333)、[ncclCommGroupRegisterSymmetric](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/group.cc#L255)、[ncclDevrWindowRegisterInGroup](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L846)。**注册发生在 warmup 和正式计时前**，它的成本不会自然计入每次 AllReduce 的稳态平均时间。

一个容易漏掉的边界是：`ncclCommWindowRegister` 在 `!comm->symmetricSupport` 时会返回 success，但 `*win` 仍为 null。所以仅见 R2 参数或注册 API 返回成功，不能证明窗口真正建好，更不能证明执行过 Symk。D0 仍能携普通指针进入传统路径；D>0 的 kernel 则依赖真实 window/devComm，不具备同样的自动调度回退。

### 3.3 每次通信链：D0 在这里进入公开 API

```text
threadRunTests
  → ncclTestEngine.runTest = AllReduceRunTest
  → TimeTest → 每个 size 的 BenchTime(out-of-place / in-place)
  → warmup 或正式迭代中的 startColl
      → count / shift / in-place 指针 / stream
      → nGpus>1 时 GroupStart
      → collTest->runColl = AllReduceRunColl(deviceImpl=0)
          → ncclAllReduce(sptr, rptr, count, type, op, comm, stream)
      → nGpus>1 时 GroupEnd
  → completeColl → stream synchronize
  → 校验迭代 / CheckData → #wrong
```

依据：[threadRunTests](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L979)、[AllReduceRunTest](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/all_reduce.cu#L545)、[TimeTest](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L942)、[BenchTime](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L720)、[startColl](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L554)、[AllReduceRunColl](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/all_reduce.cu#L500)、[completeColl](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L655)。`startColl` 会令 `shift=totalnbytes*(iter%steps)`，把裸指针移到已注册大缓冲的不同位置；NCCL 后面要用区间表识别“这个内部地址属于哪个 window”，不能只匹配最初 buffer 首地址。AllReduce 的 inplace offset 为0；in-place 时输入/输出都改用 recv buffer，但它仍处于 R2 注册范围中。

`AllReduceRunColl` 的决定性分支是：

```cpp
case 0:
  NCCLCHECK(ncclAllReduce(sptr, rptr, count, type, op, comm, stream));
  return testSuccess;
```

它没有显式调用 `ncclSymkRun_*`，也没有给 `ncclAllReduce` 传 `ncclWindow_t`。R2 的作用通过此前保存在 communicator 中的窗口元数据体现。

### 3.4 D>0 在哪里换道，与 D0/R2 共享到哪里

D>0 的 `startColl` 传的是 window handle+字节 offset，把 `args->devComms+i` 经接口参数强转交给 `testLaunchDeviceKernel`。后者解释回 `ncclDevComm*`，直接发射 `kernel<<<deviceCtaCount,512,0,stream>>>`。tests 初始化分支另外调用 `AllReduceGetDevCommRequirements → ncclDevCommCreate`，申请对应 barrier/Multimem 资源。D0 不进入 tests 的这个显式 devComm 创建分支，但 NCCL 在注册时仍可能内部创建 Symk 使用的 devComm。

| 维度 | D0/R2 | D1–D4/R2 |
| --- | --- | --- |
| 注册 | 都预先注册 send/recv Window | 相同基础接口 |
| tests→NCCL 的每次调用 | `ncclAllReduce` | tests 自定义 kernel launch；kernel 内调用 Device API |
| 选择具体算法 | NCCL availability / mask / model / fallback | D 值直接决定示例实现 |
| 专用参数 | NCCL `ncclSymkDevWorkArgs` | tests 自己的 kernel 参数：window/offset/count/devComm |
| CTA | NCCL Symk 选择器/配置与调度分片 | tests 的 `-V` |
| 能力不满足 | 可能留在普通 NCCL collective 路径 | 可能报不支持/初始化失败，不能假称自动等价回退 |

D1/D2 要所有 rank 在同一 LSA team；D3/D4 另要求 `multimemSupport`。本篇只为解释调用链作对照，没有恢复库里暂停的 D1–D4 实验。

## 4. “对称”究竟对称在哪里：地址与窗口

### 4.1 三种对象：payload、window、resource

`ncclMemAlloc` 分配用户数据的物理存储；Window 注册保留/映射底层分配，建立可从各 peer 访问的地址窗口；Symk resource 则是 devComm 生命周期内的 LL scratch、barrier、GIN 状态等内部缓冲。**用户 payload 与内部 LL scratch 不是同一块缓冲**。Symmetric 不要求用户各进程的原始 CUDA 指针数值相等，也不是保证以后所有请求都不再发生初始化成本。

[symWindowCreate](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L712) 给 device window 写入 `lsaFlatBase`、`stride4G`、`lsaRank/worldRank`、`mcOffset4K` 和 GIN 段映射信息；Host `winSorted` 及 device WindowTable 保存 user pointer 区间到窗口的映射。每个 rank 的虚拟地址基址可不同，但窗口内偏移及映射规则可一致解释。

### 4.2 user pointer 如何变为 peer pointer

[ncclDevrFindWindow](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L1401) 在 Host 的有序区间表查到指针所属的注册区间；[ncclSymkMakeDevWork](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L660) 将它转换为：

```text
inputWin = sendWin.vidmem
inputOff = sendbuff - sendWin.userPtr
outputWin = recvWin.vidmem
outputOff = recvbuff - recvWin.userPtr
```

没有窗口时则 `win=nullptr`，offset 保存裸地址；这主要供允许普通缓冲的 LL localPtr 路径使用，不代表能无窗口构造任意 peerPtr。

设备 `ncclSymPtr<T>` 保存 window+**字节 offset**，`+k` 再按 `sizeof(T)` 推进。LSA 访问的核心关系为 `peerAddress = window.lsaFlatBase + peer*stride4G*2^32 + offset`；world/team 版本还会做 rank/stride 换算，见 [ncclGetLsaPointer](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/core__funcs.h#L114)。这个式子描述本进程对各 rank 物理段的映射，不能推导“各进程 userPtr 相同”或“任意跨节点地址都能普通 load”。Multimem 则是另一组多播映射，GIN 用网络窗口/连接寻址。

### 4.3 注册与能力门槛

[symmetricSupport 初始化](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/init.cc#L1674) 建立 `symmetricSupport = isAllCudaP2p && WinEnable && cuMemEnable && (GIN连接可用 || 单一LSA team)`；调用候选筛选处另要求非 `p2pCrossClique`。[ncclSymkAvailable](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L591) 还要求 `isAllDirectNvlink` 和实现支持。这些是不同层的能力判断，不能压成“支持 CUDA P2P 就一定运行 symmetric”。

`ncclDevrWindowRegisterInGroup` 先本地注册，再获取 cuMem 段/handle、检查对齐和物理段属性，通过 `symMemoryObtain` 建立对称映射，最后建 window 与查找表。注册地址按本版`NCCL_WIN_REQUIRED_ALIGNMENT`要求4KiB对齐；每次通信可使用window内偏移，具体pack路径另看其对齐。映射有实际资源和 collective 协调成本；应复用长生命周期 Window。跨进程 handle 交换是初始化的一部分，“对称内存完全不需要 IPC/句柄交换”不成立。

## 5. NCCL 总调用链：在哪分叉，在哪重新汇合

```text
ncclAllReduce
  → ncclEnqueueCheck → taskAppend → collTaskAppend → collSorter
  → 最外层 GroupEnd → groupLaunch
      → ncclPrepareTasksAndCollPreconnect → ncclPrepareTasks
          → [comm支持且非cross-clique] ncclMakeSymmetricTaskList
              → Available → FindWindow → RegType → 分桶/聚合
              → PickKernel → fallback checks
              ├─ 成功：collSymTaskQueue
              └─ 失败/不适用：remainTasks → 普通调优/注册/work准备
      → ncclTasksRegAndEnqueue（普通队列）
      → doLaunches → ncclLaunchPrepare
          ├─ CE/RMA等独立分支（如果此前已分流）
          ├─ collSymTaskQueue → ncclSymmetricTaskScheduler
          └─ 普通队列 → scheduleCollTasksToPlan / WorkBatch
      → ncclLaunchKernelBefore → uploadWork
          [Symk直接返回，不走普通Work FIFO打包]
      → ncclLaunchKernel
          Symk function pointer + Symk Args + grid/block/smem
          → ncclSymkDevKernel_*（生成）
          → ncclSymkRun_* → 专用数据操作 / Device API
      → Host回收 / CUDA stream完成 / Graph生命周期
```

依据：[ncclAllReduce](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/collectives.cc#L168)、[ncclEnqueueCheck](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3124)、[taskAppend](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3014)、[ncclPrepareTasks](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L363)、[ncclMakeSymmetricTaskList](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/scheduler/symmetric_sched.cc#L66)、[ncclLaunchPrepare](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1568)、[ncclSymmetricTaskScheduler](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/scheduler/symmetric_sched.cc#L227)、[ncclLaunchKernel](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1753)。**在 prepare 阶段，任务从普通 Coll 链上被摘下；在 launch 阶段，两类 Plan 共用发射基础设施，但不共用设备执行器。**

普通路径的 `ncclKernelMain → loadWorkBatchToShmem → RunWorkBatch → RunWorkColl` 不在 Symk 设备链上。Symk 没有借普通 `ncclDevWorkBatch.nextJump/funcId` 解释这批任务，而是由专用 ArgsHandler 解码自己的 work 范围。`finishPlan` 对 `isSymColl` 提前返回，`uploadWork` 也提前返回；这两处最能证明它不只是普通执行器的某个算法标签。

还需排除更早的分支：`nranks=1` 可能 `ncclLaunchOneRank` 提前处理；count=0 的普通 collective 可跳过；ZERO CTA 且 CE 可用时，`taskAppend` 可先生成 CE task。它们没有走到本节的 symmetric 筛选，自然不能把“未见 Symk”一律归因于 cost model。

## 6. 候选识别、过滤、回退：三个阶段不能跳步

![[Assets/NCCL-Symmetric-v2.30.7-D0R2-selection-original.svg]]

图2｜本库原创选择链。先看进入条件，再看注册类型和候选 mask，最后看模型结果之后的二次回退。关键关系是：**模型只在合法候选间比较；R2、环境变量与模型都不能代替其他硬条件**。图中未画实际耗时，箭头也不表示网络时序。

### 6.1 可用性与候选 mask

[ncclSymkImplemented](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L511)、[ncclSymkMask](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L540)、[ncclSymkAvailable](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L591) 分别负责实现范围、候选过滤与总入口。对 AllReduce/ReduceScatter，外围实现检查允许浮点 sum / SumPostDiv（但排除 float64）；AllGather 不做数值归约，Host 通常字节化为 int8，device 以 char 搬运。

| 门槛 | 本版源码行为 | 对 D0/R2 的意义 |
| --- | --- | --- |
| collective | AllReduce / AllGather / ReduceScatter 有对应 mask | Broadcast/SendRecv 等不能按同一 Symk ID 表理解 |
| MC | `hasLsaMultimem`；LDMC 还看类型/op，部分FP8要求≥SM100 | 普通直连不代表具备 Multimem reduction |
| TMA | `minCompCap>=100 && NCCL_SYM_TMA_ENABLE`，默认开关为0 | 源码包含TMA不代表Hopper默认参与候选 |
| GIN | GIN开关及 `lsa.nRanks < world.nRanks` | 单LSA team排除GIN；跨team只留GIN家族，AllReduce本版没有GIN ID |
| 规模 | `nBusBytes>=2^31`排除LL；`>=32*2^31`令mask=0 | 这是32位索引安全限制，不是性能拐点 |
| grouping | `nWorks>1`排除LL | 调大 `-m` 可改变kernel家族，不只是摊薄Host成本 |
| 用户选项 | `NCCL_SYM_KERNEL` 精确匹配一个完整名字，或默认全部 | 无通配符/逗号列表解释；无匹配得到空mask |

`nBusBytes` 在过滤里为 AllReduce 的 `nElts*elementSize`，AG/RS 还乘 nranks；它不是后面模型的同一个“估计总线工作量”变量，必须区分口径。

**类型/操作的一个需核验边界：**本次实际执行生成器得到92项。AllReduce 只生成 sum 的5种类型×5算法=25项；ReduceScatter 生成sum/avg共60项，AllGather7项。与此同时外围 `ncclSymkImplemented` 接受 SumPostDiv，scheduler 会将 public avg 映射为该op，但生成的 AllReduce `GetKernelIndex` 没有相应分派项。这是本固定版本静态组合中发现的不一致，尚未用CUDA构建/运行验证；因此本篇全部可执行命令显式固定 `-d float -o sum`，不据外围检查宣称 AllReduce avg 全链可运行。此处也说明，声明、candidate mask 和最终生成实例要一起检查。

### 6.2 注册类型决定可以保留哪些算法

[ncclGetSymRegType](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L675) 只把带 `NCCL_WIN_COLL_SYMMETRIC` 的窗口计为 SymReg，并区分两端：

| RegType | AllReduce | AllGather | ReduceScatter |
| --- | --- | --- | --- |
| send=reg, recv=reg（11） | 可保留直接/LL候选，继续检查其他能力 | 同左 | 同左 |
| send=nonreg, recv=reg（01） | 仅保留LL | 可保留直接ST等；跨节点GIN另要求两端注册 | 仅保留LL |
| send=reg, recv=nonreg（10） | 仅保留LL | 仅保留LL | 可保留直接LD等 |
| 两端nonreg（00） | 仅保留LL，另有scheduler回退 | 仅保留LL，另有scheduler回退 | 仅保留LL，另有scheduler回退 |

原因来自数据方向：AllReduce owner 要读所有 input 并写所有 output，因此直接路径要两端可寻址；AllGather owner 只需本地 input，但要写所有 output；ReduceScatter owner 要读所有 input，却只需写本地 output。LL 先把用户数据复制到内部通信scratch，对用户窗口的要求可放宽，代价是中转与标签开销。

### 6.3 分桶、聚合与二次回退

[ncclMakeSymmetricTaskList](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/scheduler/symmetric_sched.cc#L66) 按 `(func, symkOp, datatype, winRegType)` 分桶。每task count按1024B cell向上对齐，累加 `countTotal`、保留 `countMax`，根据专用参数预算限制一组能容纳的 work 数；`isSymLast` 标记组尾。选择使用 total估计负载、max控制安全门槛。

Pick 后还检查：两端注册，或任务 `algorithm==NCCL_ALGO_UNDEF` 的特殊状态时先不进入普通LL回退判断；否则LL路径要检查单进程多GPU且两端未注册的限制，以及 `NCCL_SYM_NOWIN_ENABLE`/用户强制状态。未强制时，相关分支还查询 legacy tuning，若 legacy 协议并非LL可回退。无论是否此前保留，存在sysmem物理段时仍要回退。**不能把强制变量解释为绕过安全、注册和平台限制的保证。**

失败时将task接回remain链并恢复 `nTasksColl`；成功时回填 kernel ID、`nMaxChannels/nWarps`、转换归约参数，再入 `collSymTaskQueue`。两端00的LL在必要时额外初始化内部Symk资源；R2注册窗口则通常早已触发该初始化。

## 7. 内核选择与代价模型：两个不同的2.5%

[ncclSymkPickKernel](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L599) 在每个合法候选上先 `queryModel` 得到预测时间与CTA数，再比较资源惩罚后的分数。LSA模型（[queryModel_lsa](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L338)）为：

```text
bw = softmin(B × smBw × busMultiplier, peakBw, smBw)
T  = baseLat + softplus(busBytes / bw - 1, 1)
Score = T × (1 + 0.025 × B)
```

这里 `B` 是模型CTA数，不是实测同时占用的SM数；T以µs、带宽以B/µs表达。源码常量 `GBps=(1<<30)/1e6` 按GiB/s换算；不要把它机械标成十进制GB/s峰值。**候选内部**先以最大CTA预测作基准，从最少CTA开始找 `T(B)<=1.025*T(max)` 的首个B；**候选之间**再用每CTA增加2.5%的Score选kernel。这是两个不同的资源折中，不是“所有CTA里找真最小延迟”后直接发射。

### 7.1 模型的等效流量

令P为rank数，N为本次单task的 `count*sizeof(T)`（AR是每rank输入字节，AG是每rank贡献，RS是每rank输出份额）；实际代码对聚合使用aligned total。

| kernel | 模型 busBytes | 附加参数 / 含义 |
| --- | --- | --- |
| AR AGxLL_R / AGxLLMC_R | `P*N*9` | MC LL的multiplier=1.1，含偏好项；不等于真实wire bytes |
| AR RSxLD_AGxST / TMA | `2*N*(P-1)/P` | 普通owner直接路径 |
| AR RSxLDMC_AGxSTMC | `N/P+N` | multiplier=P，NVLS模型CTA上限 |
| AG LL / LLMC；RS LL | `P*N*9` | LL的经验工作量 |
| AG ST / TMA；RS LD / TMA | `(P-1)*N` | 不同collective的N口径见上文 |
| AG STMC/TmaSTMC；RS LDMC | `(P-1)*N` | 源码注释明说此处有意偏置，multiplier=0.55P；不能当物理字节推导 |

`LL_BusFactor=9` 是源码固定的经验惩罚，注释仅概括“两倍字节、处理成本、未展开循环”。“2×2×1.5×1.5×2≈9”的旧解释既无逐因子源码依据，算术结果也是18，不应保留为已证明推导。

### 7.2 架构常量、CTA与用户控制

该commit实际分支是 `cudaArch<1000` 与 `>=1000`：前者LL/非LL baseLat为4.5/7.8µs；后者LL为AG8.5、其他11，非LL为AR19.5、其他13。前者smBw为AR65、其他44，后者统一55；AR-LDMC的peakBw为480/1000，其他320/600，均乘上述GiB/s换算量。**SM90在前一分支，不能把这个表写成SM80–89与SM90+。**

LSA默认上限64 CTA，受comm的min/maxCTAs约束；NVLS模型的上限由 `ceil((arch<1000?16:32)/P)` 限制。`NCCL_SYM_CTAS>0` 在模型中覆盖搜索范围（并封顶64），但scheduler可因为cell不足而生成更少活跃channel。默认返回16 warps，即512线程/CTA。GIN模型有独立带宽、rail延迟和scratch/饱和CTA限制，不能套用上述LSA常量。

`NCCL_SYM_KERNEL` 未设置或精确为 `^` 表示全部候选；精确完整名称表示只留一类，未匹配为空。它在进程内缓存，应在启动进程前设置；`NCCL_ALGO`/`NCCL_PROTO` 的legacy设置不等价于禁用这套独立picker。

## 8. 核心对象、参数布局与资源生命周期

| 对象 | 定义 / 保存内容 | 谁创建、谁使用、何时释放 |
| --- | --- | --- |
| `ncclSymkState` | initialized、hasLsaMultimem、GIN能力、kcomm | comm持有；SymkInitOnce申请；SymkFinalize销毁内部devComm |
| `ncclSymkDevComm` | devComm、LLA2A handle、GIN outbox/inbox/signal、RS累加资源 | 从comm拷入kernel header；资源跨launch复用，不逐请求重建 |
| `ncclSymkDevWork` | redOpArg、nElts、input/output window+offset、root、sChannelId/nChannels | MakeDevWork构造；设备ArgsHandler读取 |
| `ncclSymkChannelWorkRange` | workHi、16-bit fracHi | scheduler按cell划分；每CTA读自己与前CTA的边界 |
| `ncclSymkDevWorkArgs` | kcomm、nMaxChannels、maxDynamicSmem；后接ranges与works | scheduler分配Host参数包，launch传值；Plan回收释放Host包 |
| `ncclWindow_vidmem` | 映射基址、stride、rank、multimem/GIN元数据 | WindowRegister建立；device寻址；Deregister释放映射/引用 |
| LL/barrier/GIN scratch | 内部资源buffer与持久epoch/request状态 | devComm创建时分配/清零；kernel会话间持续；comm销毁释放 |
| 用户send/recv | 原始payload，可in-place | tests AllocateBuffs分配；同步完成后Deregister再MemFree |

定义见 [内核枚举与参数结构](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/sym_kernels.h#L33)；生命周期见 [ncclSymkInitOnce](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L434)、[ncclSymkFinalize](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L503)、[ncclDevrWindowRegisterInGroup](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L846)、[ncclCommWindowDeregister](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L1376)、[reclaimPlan](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1462)。`redOpArg` 必须是collectively uniform；LL session和barrier的epoch状态按CTA索引保存，跨launch参与者必须遵守一致的调用次序。

[ncclSymkInitOnce](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc#L434) 为LSA申请最多64个barrier与64组LL slot资源；LL slot容量按LSA ranks、512线程和最大8B元素计算。可用MC时启用相应映射；跨LSA team时追加GIN outbox/inbox、rail signals、每block RS accumulation buffer以及GIN连接要求。多种资源放入requirements链，统一由 `ncclDevrCommCreateInternal` 创建。

`Plan.hasProxyOps=false` 表示这条Symk计划不生成普通transport proxy-op队列。它不证明底层GIN插件、初始化service或网络后端绝无CPU参与。单机LSA payload由设备load/store/LL协议推进；跨team行为需继续看GIN后端。

## 9. Scheduler 如何把多个 work 分给 CTA

![[Assets/NCCL-Symmetric-v2.30.7-D0R2-partition-original.svg]]

图3｜本库原创布局与构造追踪。先看左列专用参数的排列，再看右列fraction如何编码边界；框宽不表示字节比例。这个例子说明 `nMaxChannels` 仍参与参数寻址，但实际grid可以更小。它不是一份真实TUNING日志。

[ncclSymmetricTaskScheduler](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/scheduler/symmetric_sched.cc#L227) 的专用参数占用为：`align16(sizeof(header)) + align16(nMaxChannels*sizeof(range)) + nWorks*sizeof(work)`。cell固定1024B；scheduler计算每channel目标cell数，依序把一个或多个task放进channel，并记录 `workHi/fracHi`。一个大work可以跨多个channel；一个channel也可能包含多个小work。LL因picker排除了nWorks>1而用singleWork，直接路径可forEachWork。

fracHi存的是“16bit分数上界减1”。65535代表完整边界；设备由前CTA的 `fracHi+1` 恢复下界，若等于65536则推进到下一work，避免空段。实际元素边界按 `EltPerCell=1024/sizeof(T)` 解码，并裁到真实nElts。`sChannelId/nChannels` 标识同一work可融合调度的连续channel，`getWorkRangeFused`据此生成局部block编号。

例子：float count=1024，4cell，模型给 `nMaxChannels=3`。scheduler得到每channel2cell，只需两个CTA。第0项workHi=0、fracHi=32767，第1项workHi=0、fracHi=65535，对应逻辑cell元素边界 `[0,512)` 与 `[512,1024)`；work.sChannelId=0、nChannels=2，Plan channelMask=0b11、grid=2。直接路径若通过`getWorkRangeFused`，两个CTA会各收到同一个完整work区间`[0,1024)`，配以局部block=0/1和nBlocks=2，再由全局warp索引交错分工；因此cell边界不是最终每CTA独占连续半张量的保证。LL的singleWork才直接使用各自cell范围。**Args内Works的起点仍按3个range计算**，设备不能改用grid=2来猜偏移，否则会读错参数。

[ncclSymkArgsHandler](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/primitives.cuh#L103) 提供 `singleWork`、`forEachWork`、`forEachWorkNoFusion`，后者供GIN等不融合路径。注意本版本Symk `plan->workBytes` 被赋为aligned payload工作量，用于非空和统计语义；不要把它等同普通Plan中描述Work字节数。

## 10. Device全家族：18个算法ID的实际分层

[enumerate_kernels / 生成分派表](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/generate.py#L99) 根据算法/操作/类型生成 `ncclSymkDevKernel_*` wrapper及Host函数表；scheduler用 `ncclSymkGetKernelIndex(kernelId,op,type)` 找函数指针。`ncclInitKernelsForDevice`初始化函数表，按driver要求将部分条目置null，并查询/设置动态共享内存上限。生成器还给编译期CUDA/架构条件，运行时mask再筛一次；“源码中有函数”不等于当前构建可执行。生成入口在适用CUDA/架构下调用 `cudaGridDependencySynchronize`，再调用对应 `ncclSymkRun_*`；launch端为适用的Symk设置programmatic stream serialization。这些优化不替代算法的数据发布/消费协议。

| collective | 本版全部ID（去掉 `ncclSymkKernelId_` 前缀） | 设备落点 / 机制 |
| --- | --- | --- |
| AllReduce，5种 | `AllReduce_AGxLL_R`、`AllReduce_AGxLLMC_R` | `all_reduce.cuh`，输入广播到LL scratch，再本地reduce；MC替换广播 |
| | `AllReduce_RSxLD_AGxST`、`AllReduce_RSxTmaLD_AGxTmaST` | 同文件，owner读所有input、归约、写所有output；TMA改变部分搬运 |
| | `AllReduce_RSxLDMC_AGxSTMC` | 同文件，Multimem load-reduce + multicast store |
| AllGather，7种 | `AllGather_LL`、`AllGather_LLMC` | `all_gather.cuh`，LL slot接收后写各来源对应output切片 |
| | `AllGather_ST`、`AllGather_TmaST` | 本地贡献写所有peer的 `output+rank*nAllElts` |
| | `AllGather_STMC`、`AllGather_TmaSTMC` | 多播store，替代逐peer写；仍有LSA barrier |
| | `AllGather_RailRing_LsaSTMC` | `all_gather_gin.cuh`，rail ring网络流水+本地LSA多播 |
| ReduceScatter，6种 | `ReduceScatter_LL` | `reduce_scatter.cuh`，每rank向owner发送对应输入切片，owner从scratch归约到本地output |
| | `ReduceScatter_LD`、`ReduceScatter_TmaLD` | 读取所有peer的 `input+rank*nAllElts`，写本地output |
| | `ReduceScatter_LDMC` | Multimem load-reduce，保留本地输出份额 |
| | `ReduceScatter_RailA2A_LsaLD`、`ReduceScatter_RailA2A_LsaLDMC` | `reduce_scatter_gin.cuh`，LSA局部归约+rail交换+最终累加 |

全表来自 [内核枚举与参数结构](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/sym_kernels.h#L33) 与 [enumerate_kernels / 生成分派表](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/generate.py#L99)；AG/RS设备入口见 [AllGather ST/TMA/MC/LL](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_gather.cuh#L252)、[ReduceScatter LD/TMA/MC/LL](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/reduce_scatter.cuh#L360)。AG/RS的 `nAllElts` 是每rank贡献/每rank输出份额，跨rank索引不能沿用AR每rank完整张量的解释。

### 10.1 核心对照：one-shot与two-shot的所有权

![[Assets/NCCL-Symmetric-v2.30.7-D0R2-device-original.svg]]

图4｜本库原创设备机制对照。逐行读两列的不同数据来源与输出落点：LL在每rank重复完成同一输出区间的归约，直接路径把不同tile交给不同owner；后者每个tile形成结果就分发，不等待全张量RS结束。图中的“阶段”是数据依赖阶段，不等于严格两轮网络消息、两个kernel或两次全局barrier。

## 11. AllReduce三副骨架：逐段把数据与同步接起来

### 11.1 AGxLL_R / AGxLLMC_R：输入广播，输出本地归约

设备链为 `generated wrapper → AGxLL_R_impl → ArgsHandler.singleWork → local input/output → LLA2ASession.bcast → recvReduce → local store → endEpoch`（[AGxLL_R / AGxLLMC_R](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_reduce.cuh#L507)、[LL bcast / recvUnrolled / endEpoch](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/ll_a2a__funcs.h#L68)）。每个CTA在对应所有rank上处理相同输出片段。取包宽为8B，512线程；float时每包两个元素，每epoch最多每rank处理4096B（某CTA分到更少则只启用前若干线程）。

一轮内令K=`nIterPacks`，rank r 的线程t将本地输入包放到所有接收rank的 `slot=r*K+t`，接收者线程t轮询 `t, K+t, 2K+t,…`，恰好得到各sender同一位置的数据。`AGxLLMC_R` 只把逐peer广播改为对多播地址写，不把本地reduce变成硬件load-reduce；归约仍在接收rank的线程中完成。向量对齐时直接pack load/store，非对齐分支用相同通信协议但按实际元素数拼包和处理尾部。

它不用远端访问用户input/output，只需要localPtr，因此能在部分场景接普通缓冲；可远端访问的是预先创建的内部LL resource。代价是所有rank广播自己的输入，每个rank再读取所有输入并重复归约，而不是把输出tile分工一次算完。小数据少一次显式跨rank入口/出口barrier的收益可能大于这些额外工作；不能据此断言所有小消息或所有机器都更快。

### 11.2 LL slot、标签、双缓冲和跨launch状态

`ncclLLA2ASession` 的每个block资源布局是一个持久状态单元加两半slot数组；每slot为16B，四个32bit字段顺序是 **data0、epoch、data1、epoch**。8B payload配8B标签。slot基址为 `block*(1+2*nSlots)+1+(epoch&1)*nSlots`，epoch奇偶选择半区。

发送用系统作用域向量store将payload和标签写入；`recvUnrolled`反复load并验证两个标签都等于当前epoch，且定期检查abort，然后提取data0/data1。不能把“看见一个flag”简化为任意payload都已安全，也不能只检查两个标签中的一个。标签协议避免了额外的整rank阶段barrier，**仍然是同步协议**。

[endEpoch](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/ll_a2a__funcs.h#L254) 每轮执行CTA合作同步，再推进epoch；回绕临近时清零本地半区并调整epoch跳过危险取值。session构造从持久状态取 `saved+2`，析构写回 `epoch-2` 并做CTA同步，使下次launch延续正确序列。CTA内部的同步和跨rank的tag依赖不可互换；旧说法“全程无barrier”只在明确限定“没有此算法的显式跨rank入口/出口barrier”时才成立。

双缓冲为什么够：rank准备发epoch E+2之前，必须已收齐所有peer的E+1；任何peer能发E+1，之前必须已消费完所有peer的E。因此一个sender重用E同奇偶半区时，其他接收者不再需要它的E。这是因果约束；局部CTA还要先等本CTA读者结束，不能靠“GPU速度差不大”假设。该说明限定现有send→recvReduce→endEpoch顺序与参与者一致；它不是多stream任意并发重入同一resource的证明。

### 11.3 RSxLD_AGxST：按owner tile融合远端读与结果分发

[RSxLD_AGxST / TMA](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_reduce.cuh#L394) 创建每CTA的LSA barrier session，先 `arrive(relaxed)`，再用 `flattenIx(lane,rank,block,warp)` 把所有rank/CTA/warp排成全局worker空间。不同owner处理不同tile，这是ReduceScatter的“份额”；不会先物化一份完整RS中间张量。

`allreduce()`先剥离对齐prefix，选择16B主路径或4B补充路径，剩余suffix交 `allreduceEnds`。非TMA的16B配置是4个pack、每warp32lane、最少4warp，chunk粒度8192B；4B配置对应2048B。chunk数再裁成 `nRanks*nBlocks` 倍数，保证所有owner分工一致。因此参数相同但对齐、nBlocks不同，也可能改变Deep16/Deep4/Ends比例。

[allreduceDeep](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_reduce.cuh#L15) 的操作顺序是：**预取本地输入 → 首次入口 `bar.wait(acquire)` → 循环所有peer读取同一tile → 转成累加类型并reduce → cast回T → 对所有output写同一tile → 全局warp步长推进**。本地预取可和等待重叠，远端input必须等入口边界后读取。`waitNeeded`让一个batch只付必要的首轮等待；没有deep数据时也在Ends前完成等待。[allreduceEnds](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_reduce.cuh#L265) 对prefix/suffix逐元素做相同语义。

结果写完后 `bar.sync(release)` 等待对应peer CTA都完成发布。这一出口同时保护in-place和下一次复用：如果某个rank先覆写input，而其他owner尚未完成远端读取，会发生跨rank数据竞争。不能只因每个tile有唯一owner就删掉出口协议。

RS和AG按tile融合：一个tile的输入都读完并归约后立即store各peer，**没有中间全rank“RS全完成”屏障**。two-shot是算法分解名称，不能据它说实际latency只由两个固定步骤构成。

### 11.4 RSxLDMC_AGxSTMC：硬件归约与多播

[RSxLDMC_AGxSTMC](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_reduce.cuh#L481) 仍按全局owner空间分工，入口/出口使用带multimem能力的LSA barrier。输入地址取 `input.multimemPtr`；`applyLoadMultimem`让多播映射的各物理副本参与load-reduce，输出用 `multimem_st_global`复制到多个rank。减少的是逐peerload/reduce或store指令及对应SM工作；没有消除barrier、映射条件、数据类型支持、对齐和尾部处理。

`hasLsaMultimem`在本版要求NVLS支持、LSA ranks>2且非cross-clique；LDMC还有更细的类型/op限制。累加精度可能不同于普通软件reduce，特别是低精度类型，不应只比较时间而忽略数值容差。可用NVLink不自动等价于可用Multimem。

### 11.5 TMA：改变搬运管线，保留算法责任

`RSxTmaLD_AGxTmaST`复用直接路径骨架，在适用分支以warp lane0发起 `memcpy_async_tx`、共享内存barrier等待输入；做寄存器/共享内存归约后，使用async proxy fence与 `cp_async_bulk`发起global store，再等待相应bulk group，防止过早重用共享缓冲。AG的TmaST、RS的TmaLD同理改变各自搬运段。

生成器给TMA的编译条件与运行时mask不是同一个门槛；本版本运行时还要求SM100+和显式开启TMA（默认0）。不能把Hopper支持某些TMA指令就直接写成该commit默认会选这一族。

## 12. AllGather、ReduceScatter和GIN分支的完整位置

### 12.1 LSA AllGather与ReduceScatter

AllGather-ST：入口barrier arrive，owner读取本rank input，把它写到所有rank output的 `rank*nAllElts` 区域，出口release barrier。STMC把逐peer写替换成多播，TMA变体更换搬运；LL变体把各贡献包发到scratch，再收齐写对应输出片段。它不做数值归约。

ReduceScatter-LD：当前rank只负责自己的output份额，读取各peer input里的 `rank*nAllElts` 子区间，归约到本地output；LDMC用多播load-reduce。LL则将每rank的相应输入份额发送给其owner，owner归约到本地。其直接路径出口用relaxed LSA rendezvous，和AllReduce/AllGather的release出口不同：数据写本地output，不需要通过该barrier发布“已远端写好的output”；应用后续仍依赖stream顺序，不能据此说没有完成约束。

### 12.2 GIN：本版没有一个“跨节点AllReduce Symk”ID

当LSA team不能覆盖world时，mask仅保留GIN家族，表中只有AG-RailRing和RS-RailA2A两类。**不能自动把单机AllReduce的五种ID外推到跨节点**，也不能把两个单独collective的存在描述成这份代码已实现融合的跨节点AllReduce。

[AllGather RailRing](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_gather_gin.cuh#L13)：一个warp组织rail ring传输，其余warp做本地LSA多播；沿rail发送chunk，接收signal后才传播/转发新数据。使用 `put`/signal/wait/flush 和world barrier，输出按来源rank放置；chunk常量为1MiB。signal shadow在跨launch资源中保留，不能只重置局部计数。

[ReduceScatter RailA2A](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/reduce_scatter_gin.cuh#L7)：每CTA拆两stage，各stage再拆GIN poster warp与worker warps。stage0先做局部LSA归约（MC可替换本地读归约）并通过outbox/inbox向rail peers发；stage1归约本地贡献和收到的rail部分和，最终copy/postOp到本地output。scratch/request FIFO在覆盖前等请求完成，inbox credit在finishRecvs后归还；`endRound`推进代次。Host用GIN带宽/延迟/缓冲限制决定资源与CTA，和单机LSA模型不同。

这些是源码接口与数据流核对，不是后端网络完成语义的全证明；未启动机间实验。GIN插件内部是否依赖CPU proxy、具体NIC能力和性能，仍需单独后端核验。

## 13. 两次可检查的D0/R2最小追踪

### 13.1 小消息：明确限制为AGxLL_R

构造条件：4个单LSA直连NVLink rank，float/sum，每rank16元素=64B，收发窗口注册成功，单请求；设置只允许 `AllReduce_AGxLL_R`，给定1CTA。rank r输入每元素为r+1，输出应为10。**这是源码手算，不是实际运行。**

1. tests R2提前注册send/recv；D0传裸指针。Host查表得到两端11类型，inputOff/outputOff为当前shift。
2. availability和mask满足；kernel限制令picker只有AGxLL_R候选，scheduler生成专用Args，而非普通WorkBatch。
3. 每CTA 64B=8个8B包，所以活跃thread是0–7，K=8。rank r的thread t广播到slot `8r+t`。
4. 接收rank的thread t检查slot `t,8+t,16+t,24+t`的epoch，提取每包两个float，得到 `1+2+3+4=10`，写自己output的两个元素。
5. 全CTA参加endEpoch，状态跨launch延续；kernel结束并经正确stream同步后，tests才校验output。inactive线程也必须参与CTA合作，不能直接return绕开barrier。

把4rank改为8rank时，slot sender维度、资源容量和每次归约读数都会改变；把请求聚合为多个work则LL被mask排除，不能继续套这个追踪。MC LL只改变第3步的广播方式，不能把第4步的本地reduce删掉。

### 13.2 大消息：明确限制为RSxLD_AGxST

构造条件：8rank、float/sum、输入128KiB=32768元素、两端注册、aligned offsets、给定1CTA、非TMA。1024B cell共有128个，单work完整落到1CTA，所有rank的该CTA组成全局worker集合。

16B路径的chunk是8192B，chunk数16，正好可裁成8rank×1CTA的倍数；进入Deep16。每个owner warp对自己的2048B tile取本地pack，入口wait后读另外7rank，寄存器reduce，随即把结果写8个output。每个8192B chunk由4个2048B warp tile组成，故全局共64个warp tile；跨rank分工使每rank的CTA仅负责其中份额，不是每rank都重复处理完整128KiB。

理想每rank远端payload量：读 `(7/8)*128KiB=112KiB`，写同样112KiB；入口/出口控制消息、对齐和协议成本另计。理论有效流量和模型等效busBytes可用于校验数量级，不能代替NVLink计数器。出口release LSA barrier后才跨越这一轮数据生命周期边界，tests的completeColl再等待stream完成。

改变为count=1024、模型3CTA时，用第9节的实际2CTA分片；改变offset对齐可能把数据移向Deep4/Ends。还要区分cell边界和forEachWork融合后交错的owner tile；不能只把总字节除CTA数，就当作实际设备路径。

## 14. 在CUDA机器上如何跑D0/R2、如何证明切入

以下是**待执行命令**，本机未运行。目标限定单机两卡或八卡、直连NVLink条件；没有这些条件时先记录未满足项，不强改源码绕过能力检查。现有暂停实验不因本说明而恢复。

### 14.1 冻结构建与实际加载的库

```bash
# 先在Linux CUDA机器取得两份源码，并核对commit；路径按实际安装修改。
git -C /path/to/nccl rev-parse HEAD
git -C /path/to/nccl-tests rev-parse HEAD
nvcc --version
nvidia-smi
nvidia-smi topo -m

# 先构建NCCL；架构参数应与目标GPU匹配。
make -C /path/to/nccl -j8 src.build CUDA_HOME=/usr/local/cuda
make -C /path/to/nccl-tests -j8 CUDA_HOME=/usr/local/cuda \
  NCCL_HOME=/path/to/nccl/build MPI=0

# include和运行库必须对应同一构建；不要只看shell里的源码目录。
export LD_LIBRARY_PATH=/path/to/nccl/build/lib:${LD_LIBRARY_PATH:-}
ldd /path/to/nccl-tests/build/all_reduce_perf
```

本报告期望commits分别为 `73cf112295c33aee2b895f329f592f2a9b4b0f97`、`afd59abab774a6a4b492eb344bd0c845a0b7bb4d`。这不是要求在用户已有工作树执行破坏性checkout；可以另取固定归档。实际构建记录CUDA、driver、GPU、NVLink/NVLS、MPI或单进程模式、编译选项和二进制/动态库身份。

### 14.2 先跑自动选择，固定count口径与group

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING \
/path/to/nccl-tests/build/all_reduce_perf \
  -g 2 -t 1 -D 0 -R 2 -d float -o sum \
  -b 1K -e 64M -f 2 -w 20 -n 100 -m 1 -c 1
```

`-g`是每线程GPU数，不是全局进程数；rank数=进程×线程×每线程GPU。两卡可核对非MC路径；要研究本版本内部MC候选的 `lsaRanks>2` 条件，应在有相应能力的多于两卡机器单独核对。此命令默认无Graph，且 `-m 1` 避免聚合排除LL；默认会分别测out-of-place/in-place。命令中的warmup/iteration是本说明选定的运行配置，不是nccl-tests默认值。

### 14.3 再做两个独立诊断进程，限制候选

```bash
# 小消息LL诊断：此变量限制候选，不保证平台条件满足。
NCCL_SYM_KERNEL=AllReduce_AGxLL_R NCCL_SYM_CTAS=1 \
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING \
/path/to/nccl-tests/build/all_reduce_perf \
  -g 2 -D 0 -R 2 -d float -o sum -b 1K -e 16K -f 2 \
  -w 20 -n 100 -m 1 -c 1

# 直接owner路径诊断，仍然是D0/R2。
NCCL_SYM_KERNEL=AllReduce_RSxLD_AGxST NCCL_SYM_CTAS=1 \
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING \
/path/to/nccl-tests/build/all_reduce_perf \
  -g 2 -D 0 -R 2 -d float -o sum -b 128K -e 16M -f 2 \
  -w 20 -n 100 -m 1 -c 1
```

对于固定commit，可用 `NCCL_SYM_KERNEL=0` 的独立进程作为“空mask”诊断对照：这是本版精确匹配解析器对未识别名字的结果，**不是数字枚举0**；后续版本若改变解析器应重新核验。仅把R2改R0不能保证禁止所有LL Symk。正式性能基线要关诊断日志，不混入插桩/调试构建。

### 14.4 三层证据：不能只凭参数或时间判断

1. **配置与能力证据**：运行版本、实际libnccl、拓扑和注册/初始化状态。R2返回success且Window为空的情况须识别。
2. **Host选型证据**：本版scheduler在rank0输出 `%s [Symmetric]: ... Kernel ... nchannels ... nthreads ... nWorks ...`（[ncclSymmetricTaskScheduler](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/scheduler/symmetric_sched.cc#L227)）。记录完整名字与实际channel数，区分warmup、正式、校验和两个in-place模式；没看到日志还要排除子系统过滤问题。
3. **Device执行证据**：用Nsight Systems等观察 `ncclSymkDevKernel_*` 对应launch，核对实际grid与duration；有图捕获时区分capture期Host调度与replay期设备执行。仅有 `[Symmetric]`日志不能证明kernel已成功完成，更不能证明结果正确。

```bash
# 目标机装有nsys时的短诊断样例；不是正式吞吐基线。
NCCL_SYM_KERNEL=AllReduce_RSxLD_AGxST NCCL_SYM_CTAS=1 \
nsys profile --trace=cuda,nvtx -o nccl-sym-d0r2 \
  /path/to/nccl-tests/build/all_reduce_perf \
  -g 2 -D 0 -R 2 -d float -o sum -b 128K -e 128K \
  -w 2 -n 5 -m 1 -c 1
```

若必须定位Host断点，顺序用 `AllReduceRunColl → ncclAllReduce → ncclMakeSymmetricTaskList → ncclSymkPickKernel → ncclSymmetricTaskScheduler → ncclLaunchKernel`，初始化单独看 `ncclCommWindowRegister → ncclDevrWindowRegisterInGroup → ncclSymkInitOnce`；GPU端可用生成后的具体kernel名再进入SymkRun。调试会改变时序，只用于证明分支。

### 14.5 nccl-tests时间、busbw和正确性

[BenchTime](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/common.cu#L720) 先warmup与complete，再正式计时并摊到 `iters*agg_iters`；默认非per-iteration模式使用Host计时器包住提交和最终完成，可包含Host间隙。`-G`图模式在capture后改为replay，Host picker不会每次replay重跑。per-iteration Event、blocking模式和插桩会改变边界，需逐一记录，不能把tests平均时间无条件叫作CUPTI kernel duration。

[AllReduceGetBw](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/src/all_reduce.cu#L59) 无论实际选中Ring还是LL/MC，都按 `busbw=algbw*2*(P-1)/P` 报标准化带宽。它不是LL实际线速、Multimem硬件计数字节或模型busBytes。正确性至少保存两模式的 `#wrong`、exit code、dtype/op/size与完整命令；`#wrong=0`也不构成epoch回绕/多stream/故障恢复的全面证明。

## 15. 完成、复用、清理与版本差异

Kernel内协议分别解决对端数据ready、scratch可复用、结果发布和对应CTA阶段完成；应用消费output仍靠同stream后继或显式event/sync。Host API返回、Plan回收、kernel结束、对端用户消费者已读取是四种不同事实。

Symk Plan的Host参数在 `reclaimPlan` 中free；persistent/Graph Plan要持有到相应Graph生命周期结束。普通FIFO回收分析不能直接搬到Symk Args。tests运行结束在stream完成的前提下deregister send/recv窗口、销毁用户devComm（D>0才有tests显式对象）、释放buffer与comm；comm清理触发 `ncclSymkFinalize → ncclDevCommDestroy`，再清理dev runtime映射。失败/abort路径有相应检查与goto清理，但本文未对所有失败注入进行运行验证。

| 需要区分的判断 | 本篇证据 | 保留的边界 |
| --- | --- | --- |
| D0不是tests直接launch Symk | tests case0与公开API两端核对 | 未取得GPU trace |
| R2建窗口并影响mask | 注册、FindWindow、RegType完整链接 | 平台不支持可success/null |
| Symk有专用调度/参数/执行器 | scheduler、ArgsHandler、generated wrapper | 不套普通WorkBatch链 |
| LL少显式跨rank阶段barrier | slot/epoch实现与CTA同步核对 | 非“完全无同步”，未跑回绕压力 |
| 直接路径融合RS/AG | owner/Deep/Ends/出口barrier静态追踪 | 未测带宽与精度分布 |
| 本版18ID/92生成项 | enum/生成器实际执行 | CUDA条件与设备构建未验证；AR avg分派差异保留 |
| MC/TMA/GIN候选 | mask+设备入口核对 | 无MC/TMA/GIN运行或跨节点实验 |

本次以Markdown转HTML在Tabbit浏览器检查正文、表格、代码和4张图的加载，实际查看4张SVG的栅格渲染；未在Obsidian中逐页验收。另执行[原创CPU例子与有限模型检查](../../Assets/NCCL-Symmetric-v2.30.7-D0R2-examples-check.py)：分片/slot算术与2/3/4rank、各5epoch的高层广播-接收状态模型分别遍历39/119/351状态，检查同奇偶半区复用的阶段依赖。该模型把一次广播/接收阶段抽象成原子步骤，不覆盖PTX内存序、单线程时序、回绕、abort、多stream或真实GPU调度；未做GPU实验不能写成“验证全部Symk正确”。后续实际运行与trace由 [[任务管理]] K09-2/K10承接，原K06暂停的D1–D4实验状态不变。

## 16. 回顾提纲与关联

复述时按八个问题走：①R2注册什么，为什么D0仍传裸指针？②哪个函数从普通task链摘出Symk候选？③注册四分类为何符合数据方向？④mask、模型、二次fallback各决定什么？⑤Args与普通Batch何处不同？⑥LL为什么需要epoch双缓冲与CTA同步？⑦owner直接路径怎样融合RS/AG，出口保护谁？⑧哪三层证据才能确认D0/R2实际运行了具体Symk？

主卡：[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]、[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]、[[wiki/concepts/通信/AGxLL_R 内核数据流]]、[[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]。基础Host/Device对照见 [[output/技术报告/NCCL-Host与Device调用链-分层与P2P集合通信]]；旧实验/模型仍见 [[output/技术报告/Device-API-LSA与Symmetric-AllReduce-报告]]，其中历史本地修改和实测不作为本次纯净上游运行证据。

原始定位按各节固定commit链接回溯；完整文件与函数清单见 [版本/核验清单](../../Assets/NCCL-Symmetric-v2.30.7-D0R2-source-baseline.json)。本篇是源码综合产物，不循环当作独立一手证据。
