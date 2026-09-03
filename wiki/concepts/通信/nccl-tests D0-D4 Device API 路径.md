---
title: nccl-tests D0-D4 Device API 路径
tags: [AI-Infra, 通信, NCCL, benchmark]
aliases: [D0-D4, all_reduce_perf Device API]
status: active
last_reviewed: 2026-09-03
sources:
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
  - raw/clippings/CUDA Stream 与 NCCL 每 GPU Rank 映射.md
  - raw/clippings/nccl-tests AllReduce 端到端测试流程.md
---

# nccl-tests D0-D4 Device API 路径

一句话定义:nccl-tests 的 D0 是普通 NCCL AllReduce 路径，D1-D4 是测试代码直接实现的 Device API kernel，因此两者的 planner、能力前提和计时解释不同。

## 核心要点

- Harness 主链：`main/run -> threadRunTests -> ncclTestEngine.runTest -> AllReduceRunTest -> TimeTest -> BenchTime -> startColl -> completeColl -> CheckData`。
- D0 调用 `ncclAllReduce`，可能由 NCCL planner 选择传统或 symmetric path。
- D1/D2 显式循环 LSA peers；D1 scalar，D2 vectorized。
- D3/D4 使用 Multimem；D3 scalar，D4 vectorized。
- D1-D4 通常要求 `-R 2` 与同一 P2P/LSA team；D3/D4 额外要求 `multimemSupport`、NVLS 和 Fabric IMEX。
- `%globaltimer` CTA0/thread0 阶段记录是采样诊断，不是 per-rank/per-warp 全量 profile，也不是 whole-kernel CUDA Event 时间。
- 正式 benchmark 必须固定 mode、rank、size、warmup、iterations 和计时边界，保留未插桩 baseline 与 `#wrong`。

## 与其他概念的关系

- Harness 主流程:[[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]]
- 基准对象:[[wiki/concepts/通信/AllReduce]]、[[wiki/concepts/通信/NCCL Device API]]
- D0 执行链:[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]
- 能力检查:[[wiki/concepts/通信/NCCL 实验能力前置检查]]
- 计时解释:[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
- 多 GPU 执行队列:[[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]

## 应用/示例

- D3/D4 在 `nvlsAllocateMem` 失败时应报告为“能力前置条件未满足”，而不是补零或外推成性能结果。

## 待深挖(知识缺口)

- 恢复前重新确认已暂停的 D1-D4 per-rank trace 方案和当前源码 diff。
