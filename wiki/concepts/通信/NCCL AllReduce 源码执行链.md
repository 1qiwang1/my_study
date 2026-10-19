---
title: NCCL AllReduce 源码执行链
tags: [AI-Infra, 通信, NCCL, 源码]
aliases: [ncclAllReduce call chain, NCCL planner]
status: active
last_reviewed: 2026-09-03
sources:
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
ncclAllReduce
-> ncclEnqueueCheck / task append
-> ncclGroupEnd / groupLaunch
-> ncclPrepareTasks
-> symmetric path 或 ncclGetAlgoInfo
-> registration
-> scheduleCollTasksToPlan
-> CUDA kernel + Proxy progress
-> stream completion event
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

## 待深挖(知识缺口)

- 按 NCCL 新版本复核 symmetric scheduler、work batch 和 proxy op 的字段与源码位置。
