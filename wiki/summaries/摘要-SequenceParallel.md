---
title: 摘要 — Sequence Parallel
tags: [AI-Infra, 训练, 摘要]
source: raw/ai-infra/Megatron 训练框架/Sequence Parallel.md
ingested: 2026-08-21
---

# 摘要:Sequence Parallel

## 一句话总结

SP 按序列维度切分 element-wise 操作,把 AllReduce 拆成 ReduceScatter+AllGather,激活内存降 t 倍而通信量不变。

## 核心要点

- TP 局限:LayerNorm/Dropout 无法按隐藏维度切分 → 激活重复存储
- SP 做法:同一 TP 进程组,按序列维度均匀切分
- 通信:前向 ReduceScatter(只留自己分片)、反向 AllGather(恢复完整梯度),总通信量不变
- 效果:与 TP 组成二维并行,几乎消除激活重复存储

## 产出概念卡

- [[序列并行]]
