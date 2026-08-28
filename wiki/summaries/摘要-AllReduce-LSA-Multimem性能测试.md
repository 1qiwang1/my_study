---
title: 摘要 — AllReduce LSA/Multimem 性能测试
tags: [AI-Infra, 通信, NCCL, 性能分析, 摘要]
source: raw/clippings/AllReduce-LSAMultimem 性能测试及分析报告.md
ingested: 2026-08-24
---

# 摘要:AllReduce LSA/Multimem 性能测试

该报告对比 D0_R0、D0_R2(NVLS 0/1) 与 D1–D4，保留每 size 五轮最短 `time (us)`。结果分为 8B–16KB 的 `AGxLL_R`、32KB–2MB 的 D3 Multimem、4MB–64MB 的 integrated MC/Multimem 三个优势区间；同时用 `baseLat + busBytes/bandwidth` 解释 NCCL symmetric planner 选核，并分析 D2 的向量门槛与寄存器/occupancy 代价。

- 概念卡:[[wiki/concepts/通信/AllReduce LSA 与 Multimem 性能分区]]
