---
title: 摘要 — Tensor Parallel
tags: [AI-Infra, 训练, 摘要]
source: raw/ai-infra/Megatron 训练框架/Tensor Parallel.md
ingested: 2026-08-21
---

# 摘要:Tensor Parallel

## 一句话总结

Megatron TP 的完整原理:权重行/列切分、MLP 与 Attention 的切法、通信量分析、Embedding/Cross-entropy 的并行,以及 TP+DP 的经典组合与实验。

## 核心要点

- MLP:A 列切、B 行切,整层只做一次 AllReduce(4 次通信,每层 8·b·S·h)
- Attention:按 head 切 Q/K/V,输出投影行切,天然适配并行
- 行切 forward 需 AllReduce,列切需 AllGather;f/g 算子封装 forward+backward
- Embedding:word embedding 按词表切分,查表后 AllReduce
- Cross-entropy:避免 AllGather,先按行求和再 AllReduce 分母
- TP+DP:TP 单机(8×b·S·h 通信)、DP 跨机(2·h·h 通信);512 卡训练 76% 算力利用率

## 产出概念卡

- [[张量并行]]
- [[数据并行]]
