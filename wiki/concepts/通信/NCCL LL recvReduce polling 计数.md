---
title: NCCL LL recvReduce polling 计数
tags: [AI-Infra, 通信, NCCL, CUDA, 性能分析]
aliases: [recvReduce polling rounds, LL epoch polling]
status: active
last_reviewed: 2026-08-24
sources:
  - Codex 对话：2026-08-24 AGxLL_R recvReduce polling 计数设计与实测
  - 已移除：output/nccl-agxll-219-build/modified/ll_a2a__funcs.h（2026-09-03 从库中移除，提交 fb25167；回溯见其父提交 1e379e9）
  - 已移除：output/nccl-agxll-8rank-report/analysis/REPORT.md（2026-09-03 从库中移除，提交 fb25167；回溯见其父提交 1e379e9）
---

# NCCL LL recvReduce polling 计数

一句话定义:polling round 是 `recvUnrolled()` 的一次 `while` 循环体，即批量 load 所有 active LL slots 并检查两个 epoch 字段是否就绪。

## 核心要点

- 轮询当前 rank 本地 LL slot，检查 peer bcast 写入的 `y==epoch && w==epoch`。
- 一轮是当前 unroll batch 中所有 active rank slot 的加载和标签判定，不等于一次 8B load。`Unroll=8`、8 ranks 时每 epoch 一次 `recvUnrolled()` 覆盖全部 rank。
- 原实现已有 `uint32_t steps`，`testAbort(abortFlag, steps)` 每轮递增，到 10000 检查 abort 并清零。低扰动方案复用该状态，只额外记录 wrap 数和余数。
- 无每轮 atomic/printf，但额外 live state 仍可能改变寄存器分配，所以数值是诊断证据，不是原生 kernel 常数。
- 首次轮询看不齐数据是正常的；`bcast()` 返回不等于所有 peer 已观察到。

## 2026-08-24 实测

| Size | Mode | rounds/epoch P50 | rounds/epoch P95 | call max P50 | call max P95 |
|---|---|---:|---:|---:|---:|
| 8B | OOP | 2.000 | 29.150 | 2.0 | 29.1 |
| 8B | IP | 2.500 | 5.000 | 2.5 | 5.0 |
| 16KB | OOP | 2.250 | 89.012 | 6.0 | 352.0 |
| 16KB | IP | 2.250 | 4.500 | 6.0 | 15.0 |
| 32KB | OOP | 1.250 | 25.781 | 3.0 | 198.2 |
| 32KB | IP | 1.375 | 3.812 | 4.0 | 23.5 |
| 64MB | OOP | 1.051 | 1.066 | 10.0 | 31.0 |
| 64MB | IP | 1.054 | 1.078 | 10.0 | 129.5 |

16KB/32KB OOP 的首个 measured iteration 有明显长尾，已保留。

## 与其他概念的关系

- [[wiki/concepts/通信/AGxLL_R 内核数据流]]
- [[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
- [[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]

## 待深挖(知识缺口)

- 对比计数版与 baseline 的寄存器数、occupancy 和 whole-kernel 时间。
