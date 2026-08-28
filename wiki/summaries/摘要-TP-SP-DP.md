---
title: 摘要 — TP/SP/DP 三种并行
tags: [AI-Infra, 训练, 摘要]
source: raw/ai-infra/Megatron 训练框架/TP-SP-DP.md
ingested: 2026-08-21
---

# 摘要:TP/SP/DP 三种并行

## 一句话总结

一张表讲清 TP(层内切)、PP(按层切)、DP(数据副本)的核心思想、优缺点与组合方式。

## 核心要点

- TP:MLP A 列切 B 行切、Attention 按头切;优点内存效率高、通信可重叠;缺点通信频繁,依赖 NVLink,限单机
- PP:按层纵向切 + micro-batch 流水;可跨节点,通信简单;缺点气泡、负载不均
- DP:TP/PP 后的模型副本各训不同数据;反向后梯度 AllReduce
- 组合:TP 不跨机、PP 跨机、DP 跨机

## 产出概念卡

- [[张量并行]]
- [[流水线并行]]
- [[数据并行]]
