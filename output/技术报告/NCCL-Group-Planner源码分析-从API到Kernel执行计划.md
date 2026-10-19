---
title: NCCL Group Planner 源码分析：从 API 到 Kernel 执行计划
doc_type: technical-report
subtype: source-analysis
directions: [CUDA算子开发]
tags: [AI-Infra, NCCL, 通信, 源码, 调度]
status: active
provenance: original
source_version: "NVIDIA/nccl v2.30.7-1，73cf112295c33aee2b895f329f592f2a9b4b0f97"
last_verified: 2026-10-19
sources:
  - https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97
  - raw/clippings/SDCSW-744 SDC200 group planner 方案.md
  - Assets/NCCL-Group-Planner-v2.30.7-source-baseline.json
---

# NCCL Group Planner 源码分析：从 API 到 Kernel 执行计划

## 1. 分析问题与核心结论

**Group 决定“收集到什么时候开始处理”，Planner 决定“这些请求怎样组成 GPU 能执行的一次或多次提交”。** Planner 运行在 Host 上；真正搬运、归约用户数据的是后面的设备函数以及按需参与的 transport/proxy。

先把原方案里最容易混在一起的四件事拆开：

| 问题 | 对应动作 | 改变了什么 | 保留了什么 |
| --- | --- | --- | --- |
| A/B 能否一起估算算法？ | 聚合调优 | 临时描述的 count/traffic 增加，用于共同选型 | A/B 仍是独立请求，buffer 不合并 |
| B 该由几个 block 分担？ | Channel 分配 | 写入 B 的 channelLo/Hi 和各段 count | B 的 Work 描述仍只保存一份 |
| 一个 Channel 如何执行多个请求？ | Batch 组织 | 把兼容 Work 的索引放进同一 Batch | Work 的 buffer/count 仍各自独立 |
| 是否一次 kernel 就能容纳？ | Plan 切分 | 按预算产生一份或多份 KernelPlan | 不要求一个 Group 等于一个 Plan |

本文回答：对象分别是什么、在哪一步生成、Host 怎样组织、GPU 怎样找到自己的数据，以及返回/完成/回收各是什么意思。先读 §3 的总览，再看 §7 的完整例子；函数细节可回到 §4–6 对照。

## 2. 源码基线、环境与阅读范围

分析基线为 [NVIDIA/nccl v2.30.7-1](https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97)，tag 解析到 commit `73cf112295c33aee2b895f329f592f2a9b4b0f97`。实际阅读目录为 `C:/Users/weicheng/Downloads/nccl-2.30.7-1`；它是没有 `.git` 的源码目录，不能仅凭文件夹名认定上游身份。本次将下列 8 个文件与官方 tag 内容比较，统一 CRLF/LF 后全部一致，并保存本地 SHA-256： [基线清单](../../Assets/NCCL-Group-Planner-v2.30.7-source-baseline.json)。一致性结论只覆盖这 8 个文件，不扩大到整个目录。

| 实际读取并比对的文件 | 本文用途 |
| --- | --- |
| `makefiles/version.mk` | 确认 2.30.7、包修订 1 |
| `src/collectives.cc` | AllReduce API 入口 |
| `src/include/group.h`、`src/group.cc` | Group 深度、comm 加入/离开、准备和提交 |
| `src/include/comm.h` | Task、Planner、Plan 及 Host 队列 |
| `src/enqueue.cc` | 入队、调优、Work、Channel、Batch、参数、launch、回收 |
| `src/include/device.h`、`src/device/common.h` | 设备结构、数据分片解释、Batch 加载和函数分派 |

还读取 `src/device/all_reduce.h` 的 Ring 入口，确认分片被算法使用的位置；它未纳入上述 8 文件在线一致性清单。下文源码链接固定到 commit，行号对应该版本。源码片段保留关键语句，省略部分不当作可直接编译的补丁。

主线限定：两个 rank、同一 comm、普通 SM collective、blocking、无 Graph、非空输入；显式排除被提前分流的 CE/Symmetric 等路径。本文不编译 NCCL、不运行 GPU、不连接集群。Ring+Simple、两个 Channel 等是静态例子的给定条件，不是测得的自动调优结果；没有当前硬件、CUDA 版本或编译选项的运行结论。

[[raw/clippings/SDCSW-744 SDC200 group planner 方案]] 是待理解的设计材料。它同时讨论原生流程和目标平台适配；本文先讲上游代码，再在 §9 对照设计，避免一开始混入 Runtime 改造。

## 3. 总体结构与入口定位

### 3.1 六个对象先各认一个职责

假设用户在一个 Group 里调用三次通信 API。此时存在不同层面的组织：

- **Group**：当前 Host 线程的收集范围，由嵌套深度决定。不是 GPU 上的执行对象，也不是替代 communicator 的新通信域。
- **Task**：Host 保存的“用户要求做什么”。`ncclTaskColl` 有 func、buffer、count、datatype，也有稍后才填的 algo/proto 等结果。
- **Work**：设备能读取的“怎么执行这项通信”的描述。保存地址、归约参数和分片信息；不保存整块用户数据。
- **Channel**：通信的逻辑执行通道，有自己的拓扑/连接状态；普通 kernel 中每个活跃 Channel 由一个 block 承载。它不是 CUDA stream，也不是物理 NVLink 的一根线。
- **Batch**：某个 Channel 接下来要加载的一组兼容 Work 的索引描述。兼容条件包含 workType、funcId 和容量等。
- **Plan**：一次提交所需的 Host 执行计划，包含 kernel、参数、Channel 位图、任务与 proxy 等；普通路径一份 Plan 一次 kernel launch。

**Planner 是组织这些对象的 Host 状态机。** `comm.h:429` 的 `ncclKernelPlanner` 不是一个设备 kernel，也不意味着始终有一个独立调度线程：每个 comm 有一个 planner，输入 Group 状态由调用线程管理；任务准备/连接可能使用内部异步 job，nonblocking Group 也可能由后台线程推进。

### 3.2 总览：先准备，再安排，再执行

![[Assets/NCCL-Group-Planner-v2.30.7-overview-original.svg]]

图 1｜Group 到 Device 的三个层次，本库原创机制示意。依据：`group.h:89–151`、`group.cc:598–724`、`enqueue.cc:302–576,1568–1958`、`device/common.h:356–441`，固定版本见 §2。

读图先看 Host 收集，再看准备与规划，最后进入 Device。关键关系是 Host Task 不会直接拿给 GPU 执行，中间需转成 Work 并组织索引与参数。右侧完成依赖连回用户 stream，说明调用方后续工作怎样等待通信。图中箭头是分阶段关系，未画出内部准备 job 的并行，也不表示全局所有 rank 有一个中心 Planner。

| 阶段 | 实际入口与固定源码 | 输入 → 输出 |
| --- | --- | --- |
| API 包装 | [collectives.cc:168](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/collectives.cc#L168) `ncclAllReduce` | 用户参数 → 临时 ncclInfo |
| 请求收集 | [enqueue.cc:3124](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3124) 附近 `ncclEnqueueCheck` → `taskAppend` → `collTaskAppend` | info → collSorter、用户流集合 |
| 触发处理 | [group.cc:766](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/group.cc#L766) `ncclGroupEndInternal` → `groupLaunch` | 最外层 Group 的 comm 列表 → 准备/连接/调度 |
| 调优与 Work | [enqueue.cc:363](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L363) `ncclPrepareTasks`；`:302` `ncclTasksRegAndEnqueue` | 排序/分桶请求 → 已调优 Task 和对应 Work |
| Plan 构建 | [enqueue.cc:1568](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1568) `ncclLaunchPrepare` → `scheduleCollTasksToPlan` → `finishPlan` | Task/Work 队列 → Plan 队列、参数布局、前置依赖 |
| 提交 | [group.cc:309](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/group.cc#L309) `doLaunches` | 逐 Plan upload/launch/after；末尾 LaunchFinish |
| Device 分派 | [common.h:356](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L356) `ncclKernelMain` | Channel、Batch、Work → 特化入口或函数表 |

## 4. 控制流、调度与路径选择

### 4.1 GroupStart/End：为什么 API 里面还有一层 Group？

`group.h:89–92` 的内部 Start 只增加线程局部的 `ncclGroupDepth`。`ncclEnqueueCheck` 自己调用内部 Start/End，因此单个 API 无需用户显式 Group 也可以提交；显式 Group 则把提交推迟到最外层 End。

| 动作 | depth 变化 | 此刻发生什么 |
| --- | --- | --- |
| 用户 GroupStart | 0→1 | 打开外层收集范围 |
| API A 内部 Start/End | 1→2→1 | 保存 Task A，不进入最终 groupLaunch |
| API B 内部 Start/End | 1→2→1 | 保存 Task B |
| API C 内部 Start/End | 1→2→1 | 保存 Task C |
| 用户 GroupEnd | 1→0 | 开始处理本轮任务 |

读表关注 End 之后是否还大于零。没有显式 Group 时，每次 API 的 0→1→0 就会触发自己的处理；因此 Group 首先改变提交边界，不保证减少到一个 kernel，也不会自动保证任意相互依赖的 buffer 操作安全。

comm 第一次加入本轮 Group 时，`ncclGroupCommJoin` 重置 planner 并 Push `memScoped` scope；后续同 comm 请求继续追加。每个 rank 的 Host 都组织自己的任务，通信调用顺序和匹配仍须由用户在各 rank 保持一致。

blocking 时外层 End 在调用线程推进 `groupLaunch`；nonblocking 时 `group.cc:854` 附近创建后台 GroupJob，调用方先得到 `ncclInProgress`，再查相关 comm 的异步状态。成功只表明 Host 处理/提交成功，结果是否可消费仍由 GPU 的 stream/event 完成条件决定。

### 4.2 groupLaunch：准备 Task，与构造 Plan 分开

`group.cc:674` 调用 `ncclPrepareTasksAndCollPreconnect`。根据 `SingleProcMemRegEnable`，准备可能直接执行或交给异步 job；它调用 `ncclPrepareTasks` 并按需连接。等待相关连接 job 后，`:695` 附近逐 comm 调用 `ncclTasksRegAndEnqueue`，再到 `doLaunches`。

这里有明确的先后原因：算法决定要哪些连接/缓冲，连接相关准备结束后才能做后续普通 buffer 注册及 Work 构建。**普通 Ring 的 Work 主要在 `ncclTasksRegAndEnqueue` 生成；NVLS Work 有提前准备并暂存在 tmpCollWorkQueue 的分支。** 因此不要把所有 Work 生成都简写成 `ncclPrepareTasks` 一个函数。

### 4.3 聚合调优：用临时 agg 估算，逐 Task 回填

`ncclPrepareTasks` 将 collSorter 中大致按规模降序的请求取出，可能先分流 Symmetric；剩余按 `(func, opDev.op, datatype)` 分桶。桶内反向串链形成规模升序，再把接近的任务组成临时 agg：

```cpp
struct ncclTaskColl agg = *aggBeg;
while (aggEnd != nullptr && aggEnd->trafficBytes < 4 * aggBeg->trafficBytes) {
  agg.count += aggEnd->count;
  agg.trafficBytes += aggEnd->trafficBytes;
  aggEnd = aggEnd->next;
}
```

出处：[enqueue.cc:430](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L430)。阈值是**严格小于起始 Task 的 4 倍**，不是和不断增加的 agg 总量比较。随后对 agg 调 `ncclGetAlgoInfo`，把 algorithm、protocol、nWarps、nMaxChannels、devFuncId 等逐个回填原 Task；不是把 agg 放进队列替代 A/B。

`ncclGetAlgoInfo` 在 `enqueue.cc:2123` 计算用于模型的 nBytes，初始化候选表、按能力填代价、允许 tuner 调整，再取合法低代价组合。无 tuner 的 CTA efficiency 分支可能后续改写成 NVLS，最后 tuner 的非零 Channel 建议还会覆盖相应值。实际候选并非“消息小就一定 Tree+LL”。

还要分开两个量：分桶/Channel 调度用 **trafficBytes**；模型使用 `typeSize × ncclFuncMaxSendRecvCount(...)` 等口径。AllReduce 的 traffic 乘 2，并不表示所有阶段都按两倍 nBytes 处理；`calcCollChunking` 的源码注释专门区分两者。

### 4.4 Channel 分配：决定数据份额，不是复制 Work

`scheduleCollTasksToPlan`（`enqueue.cc:576`）先估算当前 Plan 能放下哪些 Task。对普通 kind，累计每个 Task 的 `max(32 KiB, trafficBytes)`；累计 nMaxChannels 并截断到 comm 的可用上限，计算目标每 Channel 负载。

随后按 cell 切分每项数据：`cellSize = alignUp(ceil(32 KiB / trafficPerByte),16)`，单位为输入字节。Simple AllReduce 在本例 trafficPerByte=2，因此 cellSize=16 KiB。把当前 Channel 剩余目标负载填完，剩余 cell 继续进入后续 Channel；写入 `channelLo/Hi`、`cbd.countLo/Mid/Hi` 与 chunk 参数。

`nMaxChannels` 的名字容易让人误以为每个 Task 都有独立硬上限。本版本非 CollNet 的分配逻辑用它**累计全组目标 Channel 数**，实际分配按 cell/负载和可用 Channel 推导。因此本例 B 的建议数为 1，仍可跨两个 Channel。不能把这个性质推广到其他 scheduler；这里实际约束来自这段代码。

### 4.5 Batch 与 Plan：局部执行序列、整体提交预算

`ncclAddWorkBatchToPlan`（`:123`）面向**一个 Channel**尝试追加引用。workType 或 devFuncId 不同，或设备单批容量等条件不满足，就新建 Batch；位图偏移编码装不下时还存在 extension Batch，device 会合并加载。本文小例不触发 extension。

Plan 预算由 `ncclTestBudget`（`:294`）检查：设 Batch 总字节为 B、Work 总字节为 W、参数内预算为 I、参数外预算为 O，则可容纳条件为 `B+W≤I`，或 `B≤I 且 W≤O`。后者对应 Work 放参数外，不能用“4 KiB 参数装不下 Work”直接推出必须新建 Plan。

在 `ncclLaunchPrepare` 中普通路径先 drain collective，再 Broadcast 聚合，最后 P2P。源码解释了原因：P2P 请求分布可以在不同 rank 不同；若先占预算，collective 的 Plan 切分点和 Channel 分配可能不一致，造成挂起风险。该顺序首先是正确性约束。

### 4.6 同一 Group 的两条用户 stream 如何处理？

![[Assets/NCCL-Group-Planner-v2.30.7-streams-original.svg]]

图 2｜无 Graph、同 comm 的多 stream 依赖，本库原创关系示意。依据：`enqueue.cc:2585`、`:1640–1677`、`:1876–1921`。虚线为建立的事件依赖，横向位置仅区分前序/本轮/后序，不代表耗时。

先沿 s0/s1 看已有工作，再看向 launchStream 的汇合，最后看本轮完成点向各流的发散。`ncclPlannerSetCapturingGraph` 对新 stream 头插；A/B 用 s0，C 首次带入 s1 后，列表为 s1→s0，因而这个例子的 launchStream 是 s1。所有本轮 NCCL kernel 在选定流提交，另一流后续工作等待整轮完成点。

这支持“把多 stream 请求组到一起，会引入汇合和完成依赖”的结论；不能把图看成 A、B、C 按原来各自 stream 在 GPU 上独立启动。也不能据此把同一 Group 中有生产/消费关系的通信当作一个普通串行程序：源码可能排序、并批与分片，本例因此明确使用互不依赖的 buffer。

`deviceStream` 是 shared resources 上的内部 StrongStream 时间线，不是本例 kernel 所在的用户 launchStream。额外的 per-context launchOrder 受 implicit ordering 配置控制，本图省略它；Graph 下还有不同分支。

### 4.7 多 comm 与专用 scheduler 在哪里分流？

Group 可包含多个 comm，各自仍有自己的 Task 队列和 Planner。`group.h::ncclGroupCommJoin` 将相同 intraComm0 的 sibling comm 放在一起；`group.cc::doLaunches` 按这个 clique 组织提交轮次，每轮每个成员至多提交一个 Plan，当前 clique 完成后才进入下一个。单 comm 是此逻辑的简单情况，不存在跨进程的统一 Host 提交线程。

`ncclLaunchPrepare` 中先处理 RMA，再 CE，再 Symmetric，最后才走本文普通调度器；这是不同队列非空时的分支关系。提交处再按 Plan 标志调用 CE/RMA 专用入口或 kernel launch。`uploadWork` 对 Symmetric/CE/RMA 直接跳过普通描述上传。因此不要拿本文 Header+Batch+Work 布局解释所有 Plan，Graph/Symmetric 的参数与持有关系需读各自实现。

## 5. 关键结构、布局与资源生命周期

### 5.1 Host 指针与设备描述不能混为一体

| 结构/缓冲 | 定义或关键位置 | 内容/归属 | 生命周期和正确性约束 |
| --- | --- | --- | --- |
| ncclTaskColl | `comm.h:193` | Host 请求、选型结果、注册/profiler 等 | 从 Task pool 取得，移交 Plan 队列，reclaimPlan 归还；GPU 不遍历其 next |
| ncclWorkList + 内联 Work | `comm.h:178`；`enqueue.cc:302` | Host 链表头后紧接设备描述 | memScoped 分配；只复制头后描述，不复制 Host 链表指针 |
| ncclDevWorkColl | `device.h:284` 附近 | buffer 地址、channelLo/Hi、分片、归约参数 | 先填公共字段，再由 scheduler 补分片；设备读取副本 |
| ncclDevWorkBatch | `device.h:392` | funcId/workType、offsetBase/Bitset、nextJump | per-Channel Host 队列被铺成参数数组；索引须与 device 解码一致 |
| ncclKernelPlan | `comm.h:307` | kernel、参数、Work/Task/proxy 队列、回收入口 | Plan pool 分配；非持久 Plan 走 callbackQueue；Graph Plan 由图持有 |
| kernelArgs | `device.h:473`；`enqueue.cc:203` | Header + Batch + 可选 Work | 普通 Host 包从 memScoped 申请有效大小；原生 Driver 按有效长度提交 |
| Work FIFO | `enqueue.cc:1216,1248,1876` | 参数外、设备可访问的循环描述存储 | 受 produced/consumed 约束；占用空间不可在消费者安全之前覆盖 |
| 用户 send/recv buffer | API 参数 / Work 中的地址 | 真正通信的数据 | 不能随 Host Plan 回收而释放，须等设备通信完成 |

表中生命周期要分三层：Host 临时编排内存、设备仍要读的描述存储、用户 payload。它们的可复用时间不同；“Plan 已回收”不能证明“用户 buffer 已可复用”。

### 5.2 finishPlan 铺平 Batch，uploadWork 放置描述

`finishPlan` 先决定全部 Work 是否可内嵌，再确定参数有效长度。接着按 Channel ID 升序轮取 Batch：第一轮把每个活跃 Channel 的首批放在最前面。于是 device 可以从 `Batch[blockIdx.x]` 开始，之后用相对距离 nextJump 找同 Channel 的后续批。

`uploadWork` 才实际复制 Work 描述并修正 offsetBase：

- Args 模式：基址为参数包，游标从 `sizeof(Header)+batchBytes` 开始。
- FIFO 模式：基址为 Work FIFO，游标从 produced 开始，加载地址按 workMask 环绕。
- Persistent 模式：为可重放的描述提供持久存储；Graph Plan 即使 Work 内嵌 Args，也仍有持久生命周期。

**uploadWork 复制的是 buffer 地址等元数据，通信 payload 尚未因此被传给其他 rank。** Args 模式下没有这里独立的 payload H2D 拷贝；参数随 launch 提交。FIFO 也不能笼统说成“必定 cudaMemcpy 到显存”，应看实际 FIFO 映射/分配方式，本篇未审计其初始化分支。

### 5.3 Host 回收、FIFO 复用与完成是三个时间点

非持久路径的 `hostStreamPlanTask`（`:1436`）先上传按需 proxy 操作并启动 proxy，再把 Plan reclaimer 放进 callbackQueue。`reclaimPlan`（`:1462`）归还 Task、proxy、Plan 等 Host 对象并执行 cleanup；Group 离开时 `ncclGroupCommLeave` Pop memScoped。

这不要求用户通信已经全部完成：设备通过已提交的参数副本或 FIFO 描述工作。FIFO 的安全复用另走 `waitWorkFifoAvailable`；本版本 `ncclLaunchFinish` 在 produced 前进超过相应阈值时，为完成事件登记回调，事件满足后推进 consumed。不能把所有回收统称为“kernel 结束后立刻释放”。

错误路径也有独立处理：`group.cc:395` 起 `groupCleanup` 清理未完成的 Group、连接标志、非持久待处理 Plan 与 planner；`waitWorkFifoAvailable` 检查 abort，以避免无限等待。这里只读了这些分支，未做故障注入，不能保证所有适配修改的失败路径都已安全。

## 6. 核心代码分段解释

### 6.1 入队会改变内部表示：AllGather 按字节处理

```cpp
if (t->func == ncclFuncAllGather || t->func == ncclFuncBroadcast) {
  t->count *= elementSize;
  t->datatype = ncclInt8;
  elementSize = 1;
}
```

出处：[enqueue.cc:2733](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L2733) 附近 `collTaskAppend`。前提是进入这里的普通 collective，而 Broadcast 可能走更早的专门分支。AllGather 不做数值归约，可以按字节搬运；用户的 4096×Float32 在内部成为 count=16384、datatype=ncclInt8。数据没有转换数值类型，内存字节不变。

结果是 C 的 devFuncId 按内部字节类型生成。原方案给 C 标“4096 Float32”适合作为 API 输入标签，不能拿这个标签直接填写内部 Work 的 countLo。本例中 C 的 countLo 是 16384 个字节元素。

### 6.2 Work 的偏移位图：一个 Batch 不是复制一组 Work

```cpp
batch->offsetBitset |= 1ull << (offset / workSize);
```

出处：[enqueue.cc:192](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L192) 附近 `ncclAddWorkBatchToPlan`。前提是已有或刚创建兼容 Batch；offset 为当前 Work 相对 offsetBase 的字节距离。bit i 表示 `offsetBase+i×workSize` 有一个待加载 Work。它记录引用，不把 payload 填进位图，也不为 B 的第二个 Channel 再建一份 Work。

设备 `loadWorkBatchToShmem`（`common.h:140`）按置位位置解码并以 16 字节 pack 加载；Args 与参数外路径分别读取参数空间或 workBuf，最后把这一批描述放入共享内存。源码特意分开两种 load，避免编译器为泛型地址把 4 KiB 参数溢出到线程本地空间。

### 6.3 block 到 Channel：位图中的第几个 1

```cpp
if (tid < MAXCHANNELS && (args->channelMask & (1ull << tid))) {
  int n = __popcll(args->channelMask & ((1ull << tid) - 1));
  if (blockIdx.x == n) ncclShmem.channelId = tid;
}
```

出处：[common.h:370](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L370)。若 channelMask=0b1010，grid.x=2，block 0 对应 Channel 1，block 1 对应 Channel 3；并不是 block 0 对 Channel 0。`finishPlan` 保证首批数组使用活跃通道的相同次序，所以设备仍从 Batch[0]/Batch[1] 取首批。

### 6.4 一个 kernel 可以执行不同 funcId 的 Batch

```cpp
if (0 <= SpecializedFnId && ncclShmem.funcId == (unsigned)SpecializedFnId) {
  SpecializedRunWorkBatch().run();
} else {
  ncclDevFuncTable[ncclShmem.funcId]();
}
```

出处：[common.h:419](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L419)。前提是当前 Batch 已加载。匹配 kernel 的编译期特化编号就走直接路径，否则使用当前 Batch 的函数编号查表；然后沿 nextJump 加载同 Channel 的下一批。

因此看到 kernel 名字有 AllReduce，不足以断言整次 launch 只含 AllReduce。X/Y 是本文的符号名，不伪造实际整数 ID；实际值由函数映射生成体系决定。此分派也说明迁移若裁剪函数实例，必须保持 host/device 编码及函数表一致。

### 6.5 原生提交的是参数副本，不是 Host Plan 指针

```cpp
int nChannels = countOneBits(plan->channelMask);
dim3 grid = {(unsigned)nChannels, 1, 1};
dim3 block = {(unsigned)plan->threadPerBlock, 1, 1};
```

出处：[enqueue.cc:1753](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L1753)。随后把 kernel symbol 转 CUfunction，构造包含 `kernelArgs` 和 `kernelArgsSize` 的 packed extra，由 Driver launch。设备入口按值接收 `ncclDevKernelArgs4K`，不是在 GPU 上遍历 Host `ncclKernelPlan`。

普通 block 线程数取计划中需求的最大值，并受最小线程数约束；Work 自身还有 nWarps，设备执行时按项选择参与者。`grid.x=2` 只证明两个逻辑 block，不能直接推断始终占两个固定 SM 或两个 block 同时开始。

## 7. 一次最小执行追踪

### 7.1 输入与明确假设

每个 rank 执行以下同一组调用；各任务输入和输出 buffer 互不依赖，C 的 recv buffer 容量至少为 2×4096 Float32。s0/s1 均属于该 rank 对应的 CUDA device。

```cpp
ncclGroupStart();
ncclAllReduce(sendA, recvA, 4096, ncclFloat, ncclSum, comm, s0);
ncclAllReduce(sendB, recvB, 8192, ncclFloat, ncclSum, comm, s0);
ncclAllGather(sendC, recvC, 4096, ncclFloat, comm, s1);
ncclGroupEnd();
```

这是静态手工追踪，给定：全部进入普通 Ring+Simple、无 CollNet/NVLS/CE/Symmetric 分流、各 nMaxChannels=1、comm->nChannels=2、描述预算足够、无 extension Batch。普通 API 真实自动选择是否满足这些条件，需要环境日志/调试器或实际运行证明，本文没有这类证据。

### 7.2 同一任务在每阶段是什么样

| 阶段 | A | B | C |
| --- | --- | --- | --- |
| 用户 API | AR，4096×Float32，16 KiB | AR，8192×Float32，32 KiB | AG，4096×Float32，16 KiB |
| 内部 Task | count=4096，Float32 | count=8192，Float32 | count=16384，Int8；同样 16 KiB |
| traffic 权重 | 32 KiB | 64 KiB | 32 KiB，2 rank |
| 调优 | A/B 临时 agg count=12288 Float32 | 与 A 共用评估，仍独立回填 | 独立 AG/Int8 桶 |
| Work 顺序/函数 | W0、X | W1、X | W2、Y |
| 分片后 | Channel 0，4096 元素 | Channel 0/1 各 4096 元素 | Channel 1，16384 字节元素 |

读表纵向跟随 B：原始 8192 个元素没有被调优 agg 替换；到分片后才成为两个各 4096 元素的执行份额。对 C，则要同时看元素单位变化和字节总量不变。Work 顺序 A→B→C 是这组输入走该排序/分桶流程的结果，不代表一般情况永远保留 API 顺序。

### 7.3 手算 CBD：为什么 B 跨两个 Channel？

普通 kind 的目标 traffic 为 `32+64+32=128 KiB`，目标 Channel 数为 `min(1+1+1,2)=2`，每个目标 64 KiB。三项本例 trafficPerByte 均为 2，故 cellSize=16 KiB 输入、每 cell 32 KiB traffic。

1. A 为 1 cell。Channel 0 收到 A，累计 traffic=32 KiB，还剩 32 KiB 目标空间。
2. B 为 2 cell。Channel 0 接第一个，累计达到 64 KiB；第二个放入 Channel 1，Channel 1 当前为 32 KiB。
3. C 为 1 cell。Channel 1 接下它，达到 64 KiB。

一般 count 不能整除 cell 时要处理尾部，Channel 负载也未必正好相等；这里刻意选可整除输入帮助看清关系。

| Work | channelLo/Hi | countLo | countMid | countHi | 设备看到的分片起点 |
| --- | --- | --- | --- | --- | --- |
| W0 | 0/0 | 4096 Float32 | 0 | 0 | Channel 0：元素 0 |
| W1 | 0/1 | 4096 Float32 | 0 | 4096 Float32 | Channel 0：0；Channel 1：4096 |
| W2 | 1/1 | 16384 Int8 | 0 | 0 | Channel 1：字节 0 |

这是 `ncclCollCbdPart`（`device.h:337`）可以直接解出的 offset/count：B 的高 Channel 从 `countLo` 后开始。算法随后在自己的份额内按 chunk/slice/step 传输。**cell 是 Planner 分配负载的粒度，chunk/slice/step 是设备通信推进层次，不能混用。**

### 7.4 Batch 与 Plan：把同一个 B 连到两行

![[Assets/NCCL-Group-Planner-v2.30.7-batches-original.svg]]

图 3｜三份 Work、两个 Channel、三个 Batch、一个 Plan，本库原创构造示意。依据：`enqueue.cc:123,576,203` 与 §7 给定条件。

先看上方 Work 只存三份，再看中间 Channel 执行序列，最后看下方扁平 Batch 数组。B 以相同颜色出现两次表示引用同一份描述、各执行一个数据分片；不是对 B 全量重复做两遍。Channel 1 的 Y 与前面的 X 不同，所以 C 新建 Batch；它们仍在同一个 Plan 中。

| 扁平索引 | 所属 Channel | funcId | Work 引用 | nextJump |
| --- | --- | --- | --- | --- |
| 0 | 0 | X | W0、W1 | 0 |
| 1 | 1 | X | W1 | 1 |
| 2 | 1 | Y | W2 | 0 |

`finishPlan` 首轮取 Channel 0 的 Batch 0、Channel 1 的 Batch 1；下一轮取 Channel 1 的 Batch 2，因而 Batch[1].nextJump=2−1=1。零表示这一行结束，不是回到数组开头。

### 7.5 参数偏移也跟一次：为什么位图是 0b11？

![[Assets/NCCL-Group-Planner-v2.30.7-args-original.svg]]

图 4｜Args 模式的元数据布局，本库原创 ABI 手算示意。依据：`device.h` 的结构定义、`enqueue.cc:203,1248`。按本源码的常规 64 位指针/size_t 与 16 字节结构对齐推导；未通过本轮编译执行 sizeof。

按上述 ABI 推导 Header=32 B、Batch=16 B、普通 Work=128 B。3 Batch 与 3 Work 的有效参数长度为 `32+3×16+3×128=464 B`，已经 16 B 对齐。图按地址顺序排列，不按区块宽度表达字节比例；4 KiB 是 kernel 形参容量，图中的有效布局只占 464 B。

Work 在 plan 内最初偏移为 0/128/256；Args 下 `uploadWork` 把基址统一加上 Header+Batch=80 B：

| Batch | 初始 offsetBase | offsetBitset | upload 后 base | 解码到的参数地址偏移 |
| --- | --- | --- | --- | --- |
| 0：A/B | 0 | 0b11 | 80 | 80、208 |
| 1：B | 128 | 0b1 | 208 | 208 |
| 2：C | 256 | 0b1 | 336 | 336 |

读表先用 base 定位第一项，再用置位编号×128 找其余项。Batch 0 的第 0/1 位就是 A/B；两个 Batch 都指向偏移 208，所以 B 的设备描述只存一次。若 FIFO 模式，表中 base 改为 FIFO 游标加相对偏移，并应用 workMask，不能继续按参数基址解释。

### 7.6 两个 block 最后实际做什么？

`channelMask=0b11`，grid.x=2；线程数和共享内存由原生规划/架构决定，本例未给出数值。参数通过原生 Driver 接口提交到 s1。

- block 0 → Channel 0 → Batch[0]：加载 W0/W1，执行 X；A 全部，然后 B 前半。nextJump=0，结束。
- block 1 → Channel 1 → Batch[1]：执行 X 完成 B 后半；nextJump=1，转 Batch[2]，加载 W2 并执行 Y，完成 C。然后结束。

Channel 之间独立推进，因此 C 的 Channel 1 可以在 Channel 0 的 B 前半尚未结束时开始；这正是例子要求 buffers 互不依赖的原因。同一 Batch 内 `RunWorkBatch` 遍历 Work 的顺序，可见 `common.h:303`；跨 Channel 没有这个顺序保证。

完成时需要分别看三条线：Host 已经完成提交可以从 GroupEnd 返回；GPU 仍可能等待前序事件并执行这两个 block；用户 stream 中记录的完成事件满足后，调用者才可确认相应通信结果可被后续工作使用。`LaunchFinish` 在 Host 上安排等待关系，不是 CPU 同步等待 GPU 完成。

## 8. 正确性与性能影响

### 8.1 哪些“顺手简化”会破坏语义？

| 容易采用的理解/改动 | 实际风险或正确边界 | 对应位置 |
| --- | --- | --- |
| 一个 Group = 一个 kernel | 预算、不同 scheduler 和路径会产生多个 Plan | `ncclLaunchPrepare` |
| 同组 API 按原来顺序逐个完成 | sorter、分桶和多 Channel 会改变组织/局部推进；不可依赖本文不存在的全局串行顺序 | `ncclPrepareTasks`、`ncclKernelMain` |
| 多用户流就能让这几个 API 各跑各的 | 同 comm 的流会汇合到选定 launchStream，再分发完成依赖 | `ncclLaunchPrepare/Finish` |
| Work 被两个 Channel 引用就需要复制 payload | Work 是描述；由 channelLo/Hi 和 CBD 解释各自数据份额 | `ncclCollCbdPart` |
| 参数外有空间即可无限加 Batch | Batch 仍在参数内，I/O 两类预算同时限制 | `ncclTestBudget` |
| GroupEnd 成功可立即释放 buffer | Host 返回/异步状态与 GPU 完成不同 | `group.cc`、stream/event |
| Host Plan 回收就能覆盖 FIFO | FIFO 有独立的 produced/consumed 与事件条件 | `waitWorkFifoAvailable` |

这些是代码层面的约束归纳，不是本轮运行验证。非法参数、零 count、单 rank、注册/专用路径有提前返回或分支，不能硬套三 Task→三 Work 的关系。

### 8.2 哪些成本可能下降，哪些不会凭空消失？

Group 可让多个调用共享提交组织；本例三项放在一次 launch，可能节省多次 launch 的固定开销。聚合调优减少逐项评估的组织粒度，Batch 帮助设备成组加载描述，更多 Channel 可以分担通信负载。它们都不会减少集合通信语义本身要求的结果数据量。

代价也有对应位置：Host 要排序、注册和构造描述；更多 Channel 增加 Batch/连接与 block 资源需求；多 stream 汇合可能缩小原有重叠空间；FIFO 容量不足会等待；若增加 block 与计算争用 SM，端到端不一定更快。没有 profiler、计时和目标拓扑，本文不作“快多少”判断。

若后续要验证，只需在获准的单机环境记录同一输入下的 Task/Work/Batch/Plan 数、实际 algo/proto、channelMask、grid/block，以及 GroupEnd 和 stream event 两种时间边界。应同时保留不插桩基线，避免把调试输出的耗时当正常性能；本轮没有运行这些步骤。

## 9. 验证、版本差异与关联

### 9.1 把 SDC200 方案接回这条链

现在再读原方案 §7，可把改动放回准确阶段：

| 方案设计 | 对应上游环节 | 为什么不能只改表面入口 |
| --- | --- | --- |
| 关闭 Graph | capture 查询、persistent 状态、StrongStream、注册/回收 | 还存在普通路径触及的 capture-mode 调用与符号依赖；普通 event 顺序必须保留 |
| Driver 改 Runtime launch | `ncclLaunchKernel`，普通/Symmetric symbol 与参数 ABI | Runtime 的参数地址数组按形参取内容；本方案 4 KiB 按值参数需完整可读 Host 容量；有效长度不等于分配容量 |
| 普通只允许 Ring+Simple | Task 调优候选、tuner、CTA efficiency 后覆盖、最终检查 | 只过滤最初 cost table 不能保证后续覆盖仍合法；P2P 选择也不走同一张表 |
| 保留 Symmetric/CE/RMA | `ncclLaunchPrepare` 的 scheduler 分支和 `doLaunches` 入口分派 | Symmetric 可走独立参数布局；CE/RMA 不是普通 Batch→SM kernel 统一路径 |

这是设计对照，不是对目标 Runtime 的实现确认。特别是原生 Driver packed extra 传有效长度，而方案要切 Runtime 按签名复制；因此提出完整 4096 B Host 分配，同时保持 Plan 有效预算。这个修改解决的是参数读取安全，不能作为扩大 Work 预算的理由。

算法表、funcId、Batch 格式及 kernel 形参是 Host/Device 契约；裁剪实现不能随意重排编号。Graph persistent 表示图持有可重放计划，不表示常驻 GPU kernel。

### 9.2 证据核验表

| 行为判断 | 固定版本定位 | 证据身份 | 已核验范围与限制 |
| --- | --- | --- | --- |
| 最外层 End 才处理 | `group.h:89`；`group.cc:788` 附近 | 源码核对 | 深度与 blocking/nonblocking 分支；未实际调用 |
| 临时 agg 调优并回填 | `enqueue.cc:430–477` | 源码核对 | 严格 4 倍边界、Task 独立；没跑 tuner |
| AllGather 转字节计数 | `enqueue.cc:2733` 附近 | 源码核对 | 普通 collTaskAppend 分支，不是数据数值转换 |
| Work 单份、多 Channel 引用 | `enqueue.cc:576–851` | 源码核对 + 构造手算 | A/B/C 的参数和分片，真实选择结果未知 |
| 首批与 nextJump 对应 | `enqueue.cc:229–253`；`common.h:140–255,356–432` | 源码核对 | 小例无 extension；未运行 device |
| 参数 464 B 布局 | `device.h` 结构；`finishPlan/uploadWork` | ABI 手算 | 常规 64 位布局假设，未执行 sizeof |
| 前序汇合、后序等待 | `enqueue.cc:1640–1677,1876–1921` | 源码核对 | 无 Graph 同 comm；未测并发 |
| Host 回收与 FIFO 复用分离 | `enqueue.cc:1216,1436–1520,1876` | 源码核对 | 相关正常/abort 分支，未做错误注入 |
| 核心文件上游一致 | §2 基线清单 | 本地/官方文本比较 | 8 文件忽略 CRLF/LF 后一致；其他文件不包含在声明内 |

本文图 1–4 是本库原创机制/构造示意，不是官方原图或 trace。SVG 与 PNG 预览、绘图源文件均在 Assets；已检查本轮浏览器预览的正文、代码、表格和图形，Obsidian 实际主题显示仍可能不同。未运行 GPU、未验证性能与目标平台适配。

### 9.3 回到知识库与自检问题

主卡：[[wiki/concepts/通信/NCCL Group 与 Kernel Planner]]；整体入口：[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]；设计摘要：[[wiki/summaries/摘要-SDCSW-744-SDC200-group-planner方案]]。更多算法选择见 [[wiki/concepts/通信/NCCL 代价模型]]，用户流归属见 [[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]。

后续核验归 [[知识库状态管理]] 的 K09/K10，本篇仅完成固定版本静态解释，不关闭性能/可观测性任务，也不恢复暂停实验。

读完后可以用四个问题检查理解：

1. A/B 一起调优后，为什么仍需两个 Work？它们在哪一步才决定实际 Channel 份额？
2. B 只有一份 Work，两个 block 如何计算不同的数据 offset？
3. channelMask 从 0b11 改为 0b1010 后，哪个部分按 block 索引，哪个部分按 Channel ID？
4. GroupEnd 返回、Plan 回收、FIFO 可覆盖、结果可消费，为什么不能画成同一个完成点？

图形可编辑源：[绘图源文件](../../Assets/NCCL-Group-Planner-v2.30.7-diagrams.py)。静态预览：[总览](../../Assets/NCCL-Group-Planner-v2.30.7-overview-preview.png)、[流依赖](../../Assets/NCCL-Group-Planner-v2.30.7-streams-preview.png)、[Batch 组织](../../Assets/NCCL-Group-Planner-v2.30.7-batches-preview.png)、[参数布局](../../Assets/NCCL-Group-Planner-v2.30.7-args-preview.png)。
