---
title: AllReduce LSA 与 Multimem 性能分区
tags: [AI-Infra, 通信, NCCL, LSA, Multimem, 性能分析]
aliases: [AllReduce D0-D4 性能, LSA Multimem benchmark]
status: active
last_reviewed: 2026-08-24
sources:
  - raw/clippings/AllReduce-LSAMultimem 性能测试及分析报告.md
---

# AllReduce LSA 与 Multimem 性能分区

一句话定义:H20 单机 8-rank AllReduce 的最优实现随消息量分区，小消息由 integrated symmetric LL 路径胜出，中消息由标量 Multimem 胜出，大消息由 NCCL planner 选中的 MC/Multimem symmetric kernel 胜出。

## 核心要点

- 8B–16KB:`D0_R2/NVLS=0` 最快，8B 6.59μs，比 D0_R0 12.91μs 低 48.95%，主要走 `AGxLL_R`。
- 32KB–2MB:`D3` 标量 Multimem 最快，2MB 15.89μs，避免软件显式遍历 8 peer。
- 4MB–64MB:`D0_R2/NVLS=1` 最快，64MB 254.9μs，较 NVLS=0 低 37.70%，planner 选择 `RSxLDMC_AGxSTMC`。
- D2 全区间未胜出:16 CTA×512 threads×8 ranks 下，向量完整主循环门槛恰为 8MB；小于此值主要走 partial predicate，66 registers/thread 又降低 occupancy。
- cost model 使用 `baseLat + busBytes/bandwidth`。`busBytes` 是等效工作量，不是链路计数器实测字节；理论值与实测偏差来自同步、调度、访存与并发等未建模成本。
- 统计保留用户原规则:每 size 五轮的最短 `time (us)`，不以 busbw 代替延迟结论。

## 关系

- [[wiki/concepts/通信/AGxLL_R 内核数据流]]
- [[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]
- [[wiki/concepts/通信/NVLink SHARP (NVLS)]]

## 待深挖(知识缺口)

- 在同一 CUDA Event 边界下复测分区交叉点和方差。
