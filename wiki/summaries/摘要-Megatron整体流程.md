---
title: 摘要 — Megatron 整体流程(初始化)
tags: [AI-Infra, 训练, 摘要]
source: raw/ai-infra/Megatron 训练框架/整体流程.md
ingested: 2026-08-21
---

# 摘要:Megatron 整体流程

## 一句话总结

以 CodeGeeX 为案例讲 Megatron 预训练的第一步——分布式环境初始化:进程大组 + DP/TP/PP 子组怎么建、为什么这样建。

## 核心要点

- CodeGeeX:8 头 TP、192 头 DP、1536 卡,Megatron + DeepSpeed ZeRO2
- pretrain 四步:初始化分布式 → 建模型/优化器 → 切数据 → 训练循环
- torch.distributed:rank/local_rank/world_size/backend/init_method/store/timeout
- DP 组公式:data_parallel_size = world_size // (TP×PP);TP/PP 组按 stride 建
- 分组原则:TP>DP>PP 通信量,TP 不跨机、PP 跨机
- embedding 组:PP 首尾阶段同步 word embedding 梯度

## 产出概念卡

- [[分布式训练进程组]]
- [[流水线并行]]
