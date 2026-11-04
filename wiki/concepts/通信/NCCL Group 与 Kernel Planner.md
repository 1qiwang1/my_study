---
title: NCCL Group 与 Kernel Planner
doc_type: concept
directions: [CUDA算子开发]
tags: [AI-Infra, 通信, NCCL, 调度]
status: active
aliases: [NCCL Group Planner]
last_reviewed: null
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-10-19
sources:
  - raw/clippings/SDCSW-744 SDC200 group planner 方案.md
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h
---

# NCCL Group 与 Kernel Planner

一句话定义：Group 确定一轮通信请求的收集与提交边界，Kernel Planner 将请求准备为设备描述、分配逻辑 Channel，并按预算组织执行计划；普通路径的一个 KernelPlan 对应一次 kernel launch。

## 1. 为什么需要这个概念

多个通信调用需要共同评估算法、分配通道并建立跨 stream 依赖，不能简单理解成“一次 API 就启动一个 kernel”。本卡聚焦 Host 调度组织；通信语义先看 [[wiki/concepts/通信/集合通信原语]]，整体执行链见 [[wiki/concepts/通信/NCCL AllReduce 源码执行链]]。

本卡先据 SDC200 设计剪藏整理，现已补充官方 NCCL v2.30.7-1（73cf1122）源码核对；原设计所对应的 commit 仍未知，目标平台未运行。下文普通主线限定为多 rank、单 comm、blocking、无 Graph、非空 collective。

## 2. 核心机制与图解

以下为本库依据原文 §3.1 整理的阶段映射表，以表代替剪藏中难以阅读的图形导出文本。

| 阅读顺序 | 对象与过程 | 这一阶段尚不能等同于什么 |
| --- | --- | --- |
| API → Task | 保存 buffer/count/datatype/op 等请求语义；登记 comm 与用户流 | 尚未形成普通 Plan |
| 最外层 GroupEnd | 嵌套深度降至 0，进入 groupLaunch | 不是 GPU 完成点 |
| Task 准备 → Work | 同 func/op/datatype 的相近规模请求聚合调优，结果回填各 Task；形成设备可读取描述 | 聚合调优不合并用户数据或取消原 Task |
| Work → Channel/Batch | 给 Work 分配 Channel 区间和数据份额；每个 Channel 组织兼容的 Batch | 一个 Work 可以被多个 Channel 引用 |
| Batch → KernelPlan | 按参数、Work 存储等预算切分；finishPlan 铺平 Batch 队列 | 一轮 Group 不保证只有一个 Plan |
| uploadWork → launch | 按 Args/FIFO 布局放置描述，提交参数与依赖 | 描述上传不是用户 payload 搬运完成 |
| device 执行 | block 映射活跃 Channel，从首批开始加载 Work，沿 nextJump 继续，按 funcId 分派 | 同一 Plan 不要求只有一个 funcId |

读表从上到下，重点区分请求、设备描述、通道执行序列和提交单元。它支持“多个 API 可进入一个 kernel”的解释；没有表达网络传输协议或实际执行时间。

普通路径中，Header 保存 comm、channelMask 与 Work 寻址信息，Batch 数组保存函数/偏移/后继，Work 保存 buffer 地址和分块参数。Work 能装入预算时内嵌 Args；否则描述进入独立 FIFO，Args 保留 Header 和 Batch。用户 payload 通过地址访问，不放入这几 KiB 参数包。

## 3. 关键性质与设计理由

- **调优与调度是两步。** 原文先按 func/op/datatype 分桶，按起始任务 trafficBytes 的 4 倍阈值聚合评估，随后回填 algorithm/protocol/nWarps/devFuncId/nMaxChannels；具体 Channel 区间由规划阶段决定。算法相关入口见 [[wiki/concepts/通信/NCCL 算法与协议]]。
- **traffic 是调度权重。** 原文 AllReduce 使用 `2 × count × typeSize`，AllGather/ReduceScatter 使用 `nRanks × count × typeSize`。不能把它直接当作某条链路上的实测字节数。
- **参数预算约束 Plan 分界。** 扩大 Host 分配容量不等于可以扩大调度预算。先安排 collective，再处理 Broadcast 聚合与 P2P，有助于避免不同 rank 的 P2P 差异扰动 collective 分界。
- **Channel 编号与 block 编号不同。** 普通 grid.x 为 channelMask 的置位数；blockIdx.x 对应第几个活跃 Channel，未必等于逻辑 Channel ID。首批位于 Batch 数组前部，同 Channel 后继由 nextJump 连接。
- **提交成功与设备完成不同。** blocking 针对 Host 处理与提交；nonblocking 改由后台 GroupJob 推进，异步状态成功也不代表 GPU 完成。完成仍需相应 stream/event；见 [[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]。

### 源码补充：内部类型与生命周期

- 普通 AllGather 在 enqueue.cc::collTaskAppend 中转为字节表示：4096×Float32 → count=16384、datatype=ncclInt8；字节内容不变。因此下例 C 的设备 CBD countLo 为 16384，不是 4096。
- nMaxChannels 在此版本非 CollNet 的 CBD 分配中参与累计目标 Channel 数，不保证逐 Task 实际 Channel 硬上限；下例 B 可由建议 1 分到实际 2。
- 普通 Ring 的 Work 主要由 ncclTasksRegAndEnqueue 构造；NVLS 有提前准备的分支。非持久 Host Plan 的回收与 GPU 完成分开，FIFO 复用另受完成事件和 produced/consumed 约束。
- 完整分步图解与固定源码：[[output/技术报告/NCCL-Group-Planner源码分析-从API到Kernel执行计划]]；一手依据保留在本卡 sources，不将 AI 报告作为独立证据。

## 4. 一个可检查例子

沿用原文 §3.1 的构造例：两个 rank、一个 comm，A/B 为 Float32 AllReduce，count 分别 4096/8192；C 为 Float32 AllGather，count=4096。A/B 在 s0，C 在 s1，三个 buffer 互不依赖。固定调优结果为 Ring+Simple、各 nMaxChannels=1、comm->nChannels=2，所有描述能装入一个 Plan 的 Args。

| Work | 每 rank 输入 | traffic 权重 | 最终分配 |
| --- | --- | --- | --- |
| W0=A | 4096×4=16 KiB | 2×16=32 KiB | Channel 0 全部 |
| W1=B | 8192×4=32 KiB | 2×32=64 KiB | Channel 0/1 各半 |
| W2=C | 4096×4=16 KiB | 2×16=32 KiB | Channel 1 全部 |

按表核算总 traffic=128 KiB，目标 Channel 数 min(1+1+1,2)=2，目标每 Channel 64 KiB。原文采用每 cell 16 KiB 输入、32 KiB traffic：Channel 0 分到 A 和 B 前半，Channel 1 分到 B 后半和 C，恰好各 64 KiB。这里是给定条件下的手算，不是性能测量；一般 cell 向上取整后不保证如此均衡。

| Batch 数组索引 | Channel | 函数 | 引用 Work | nextJump |
| --- | --- | --- | --- | --- |
| 0 | 0 | X | W0、W1 | 0 |
| 1 | 1 | X | W1 | 1 |
| 2 | 1 | Y | W2 | 0 |

读表先看 Channel 0 的首批，再看 Channel 1 的 `1→2`。两个调优组仍产生三个 Work；W1 跨两个 Channel 但只存一份；三个 Batch 仍可在一次 launch 中执行。若预算不足，就需切成多个 Plan，因此这个“一次 launch”不能推广到任意 Group。

## 5. 适用条件、常见误解与证据

| 判断 | 条件与边界 | 原始依据/身份 |
| --- | --- | --- |
| 一个 Plan 一次 kernel launch | 仅本卡普通路径；CE/RMA 使用专用提交，Symmetric 使用独立参数布局 | 原文 §3.1.9，设计材料描述 |
| Args/FIFO/Persistent 是 Work 存储选择 | Persistent Plan 是 Graph 持有的可重放生命周期，不等于 GPU 常驻 kernel | 原文 §3.1.5、§7.1.1 |
| Host 返回后 buffer 仍需有效 | 必须覆盖 GPU 实际执行，完成由 stream/event 确认 | 原文 §3.1.7–3.1.8 |
| SDC200 普通路径 Ring+Simple | 是该方案的目标约束，不是 NCCL 通用默认；P2P 单独限制，专用路径保留能力检查 | 原文 §7.3，适配设计，未验证实现 |

本次 last_verified 覆盖固定官方源码的 Group 深度、聚合回填、普通 Work 生成、Channel/Batch/Args、stream 依赖和 Host 回收，并核对例子算术。核心 8 文件与官方 tag 一致，清单和图文见下述报告；未验证目标 Runtime、性能或错误路径执行。

## 6. 关联与自检

- 上游执行链：[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]；选型代价：[[wiki/concepts/通信/NCCL 代价模型]]。
- 专用路径：[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]、[[wiki/concepts/通信/GPU DMA 引擎与 Copy Engine Collectives]]。
- 资料摘要与适配边界：[[wiki/summaries/摘要-SDCSW-744-SDC200-group-planner方案]]。
- 解释题：为什么 A/B 聚合调优不意味着 A/B buffer 合并？
- 变更题：若 channelMask=0b1010，两个 block 应分别映射哪个 Channel？为什么 Batch 首批仍按 blockIdx.x 取？

## 7. 待深挖与来源

- [[任务管理]] K09：固定源码版本，核对 traffic 分桶、调优覆盖与 P2P 独立选择；K10：建立 API→Task→Work→Batch→kernel 的可观测映射。
- Runtime 适配需验证完整 4 KiB 参数容量、symbol 注册、依赖降级及失败回收；不因摄入方案视为完成。
- 来源：[[raw/clippings/SDCSW-744 SDC200 group planner 方案]] §3.1、§4、§7；后续补充取得的上游核对基线为 v2.30.7-1/73cf1122；这不确认原设计使用同一 commit。

## P2P 编排与 Host / Device 对照补充

[[output/技术报告/NCCL-Host与Device调用链-分层与P2P集合通信]] 将现有普通 collective planner 扩展到 SendRecv 的对照，源码定位固定在同一 v2.30.7-1/73cf1122。P2P 按 peer 队列、通信 round 和 epoch 编排；不同 epoch 不并入同一 batch。普通计划先排 collective 再排 P2P，源码给出的原因是避免各 rank 的 P2P 工作量差异改变预算切点与 collective 通道分配，而不只是优先级选择。

这部分于 2026-11-04 静态核对 `enqueue.cc:ncclLaunchPrepare/scheduleP2pTasksToPlan` 与 `device/sendrecv.h`；原有 `last_verified` 仅保留原文核验范围，本次未将整卡所有细节重新验收。例子与交互见新报告，不复制另一套状态；实机 trace 仍以 [[任务管理]] 为准。
