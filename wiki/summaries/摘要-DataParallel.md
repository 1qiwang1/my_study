---
title: 摘要 — Data Parallel
tags: [AI-Infra, 训练, 摘要]
source: raw/ai-infra/Megatron 训练框架/Data Parallel.md
ingested: 2026-08-21
---

# 摘要:Data Parallel

## 一句话总结

DP 的经典流程(Worker 算梯度、Server 聚合、AllReduce 下发)与两大问题(存储冗余、通信瓶颈),以及异步梯度更新的取舍。

## 核心要点

- 每卡完整模型副本 + 数据子集;梯度 push/pull 聚合
- 参数服务器:Worker/Server;一个 Worker 可兼任 Server
- 存储冗余 → ZeRO;通信瓶颈 → 异步更新(延迟 k 步),延迟过大影响收敛

## 产出概念卡

- [[数据并行]]
