---
title: NCCL AllReduce 源码执行链
doc_type: concept
directions: [CUDA算子开发]
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-11-04
tags: [AI-Infra, 通信, NCCL, 源码]
aliases: [ncclAllReduce call chain, NCCL planner]
status: active
last_reviewed: 2026-09-03
last_verified: 2026-10-27
sources:
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/all_reduce.h
  - https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
  - raw/PDFs/NCCL.pdf
  - codex-conversation/2026-09-01-NCCL-Ring-AllReduce-源码深读
  - raw/clippings/CUDA Stream 与 NCCL 每 GPU Rank 映射.md
---

# NCCL AllReduce 源码执行链

一句话定义:`ncclAllReduce` 从 host 侧任务入队、能力与代价选择、plan 构建，最终分裂为 GPU collective work 与可选 CPU transport proxy 并发推进。

## 核心要点

```text
ncclAllReduce → ncclEnqueueCheck → taskAppend / collTaskAppend
→ 最外层 ncclGroupEndInternal → groupLaunch
→ ncclPrepareTasks：symmetric 候选分流；普通任务 ncclGetAlgoInfo
→ ncclTasksRegAndEnqueue（普通 collective work 准备）
→ ncclLaunchPrepare → scheduleCollTasksToPlan → finishPlan
→ uploadWork → ncclLaunchKernel
→ ncclKernelMain → RunWorkBatch → RunWorkColl<AllReduce,…>
→ 算法分支 → Primitives → 搬运/归约
（按连接需要，与 CPU proxy 并发进展）
→ 应用在正确 stream 上用 event/sync 检查本地通信完成
```

- `ncclDevWorkColl` 描述 GPU 侧数据、op、channel 和 chunk；`ncclProxyOp` 描述需要 host progress 的 transport step。
- Proxy 推进网络/transport，不在 CPU 上执行 GPU reduction。
- API 返回不代表 collective 完成；完成边界是同 stream 上的 event 或显式同步。
- Ring 逻辑为 Reduce-Scatter + All-Gather，包含 `2*(nRanks-1)` 个步骤；设备 primitive 可融合阶段边界。
- 算法与协议由拓扑、能力、消息量、注册状态、channel、配置和 tuner 共同约束，不是固定的大小阈值规则。
- Ring 设备侧只用 5 个 genericOp 封装：`directSend` / `directRecvReduceDirectSend` / `directRecvReduceCopyDirectSend(postOp)` / `directRecvCopyDirectSend` / `directRecv`；模板参数 `<DirectRecv, DirectSend, Recv, Send, SrcBuf, DstBuf>` 决定"收/归约/写本地/发"的动作组合，`SrcBuf/DstBuf = Input(sendbuff)/Output(recvbuff)/-1`。

## 与其他概念的关系

- API 入口:[[wiki/concepts/通信/NCCL]]、[[wiki/concepts/通信/NCCL Device API]]
- Device/rank/stream 映射:[[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]
- 算法:[[wiki/concepts/通信/Ring AllReduce]]、[[wiki/concepts/通信/NCCL 算法与协议]]
- 选型:[[wiki/concepts/通信/NCCL 代价模型]]
- 测试路径:[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]

## 应用/示例

- 判断“CPU 是否参与”时，要分别看 API enqueue、planner、Proxy progress 和 GPU kernel，而不能用一句“GPU 通信”概括。
- 判断完成时间时，必须明确 API return、kernel completion、remote visibility 或 round-trip 中的哪一个边界。

## Group / Planner 深入入口

源码分步讲解：[[output/技术报告/NCCL-Group-Planner源码分析-从API到Kernel执行计划]]。该报告独立固定 v2.30.7-1/73cf1122，区分聚合调优、分片、并批与 Plan 切分，并说明 Host 回收不等于 GPU 完成。

新增 [[wiki/concepts/通信/NCCL Group 与 Kernel Planner]]，细分 Task、Work、Channel、Batch、Plan 与 Args/FIFO。依据 [[raw/clippings/SDCSW-744 SDC200 group planner 方案]] §3.1、§7（设计材料，未独立核对源码 commit）；平台 Ring+Simple 与 Runtime launch 改动不代表 NCCL 通用默认或已实现验证。

## 固定版本的 Host / Device 分层与 P2P 对照

详解与原始定位：[[output/技术报告/NCCL-Host与Device调用链-分层与P2P集合通信]]；[离线回顾页](../../../Assets/NCCL-Host-Device-v2.30.7-review.html)。另见全景图解：[[output/技术报告/NCCL-v2.30.7源码全景-Host与Device分层及通信执行链]]。本节依据官方 v2.30.7-1/73cf1122 静态核对（2026-11-04），不含 GPU 执行、性能或人工复习证据；旧 `last_reviewed` 保留。

Host 可按能力/连接、API/Group/Task、准备/选择、Plan 编排、上传/提交/生命周期阅读；Device 按生成入口、Channel/Batch 消费、算法或 P2P 执行器、协议 primitive、底层数据操作阅读。分层是本库解释框架，Transport 与可选 proxy 横贯两侧。

普通 AllReduce 的算法直接调用 device `Primitives`，不会逐步调用公开 `ncclSend/Recv`。后者经 per-peer FIFO、round/epoch 与 `addP2pToPlan` 形成 `ncclDevWorkP2p`，由专用 SendRecv Batch 执行器分配 channel part 和收发 warp。其分发表虽标 RING/SIMPLE，实际按方向标志选择 LL 或 Simple，不能据标签推断算法/协议。P2P API、P2P transport 与公共 Device API 分属不同维度。

可检查例子：四 rank、单窗口 Ring 时，rank 0 的 chunk 操作顺序为 3→2→1→0→3→2→1，共7次本地 primitive 调用，对应理论6轮交换；融合收发使二者不相等。改变为两个 channel 时，应先按 work 的 channel 分区，再在各自窗口走算法，不能让每个 channel 重复整个输入。这个例子是静态手算，未观测真实路径。

自检：为什么 `directSend` 不能证明 zero-copy？为什么 Host Plan 回收不代表用户 buffer 可以复用？前者还依赖协议 specialization、连接 flags 和注册；后者需区分 Host 元数据、描述 FIFO 与 payload 完成边界。待实机证据沿用 [[任务管理]] K09/K10。

## 待深挖(知识缺口)

- v2.30.7 的普通路径静态层次已有上述报告；symmetric/CE/Graph 的完整执行追踪及目标硬件运行仍按 [[任务管理]] K09/K10 的边界推进。
