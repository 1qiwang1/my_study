---
title: 摘要 — Collective Communication for 100k+ GPUs
tags: [AI-Infra, 通信, 论文, 摘要]
source: raw/ai-infra/论文/Collective Communication for 100k+ GPUs.md
ingested: 2026-08-21
---

# 摘要:Collective Communication for 100k+ GPUs

## 一句话总结

Meta 的 NCCLX:面向 10 万+ GPU 的主机驱动、零拷贝、SM-free 通信框架,训练延迟 -12%、推理解码延迟 -15%~80%、内存减半。

## 核心要点

- 挑战:初始化 O(N²)、HBM 浪费、SM 占用、推理小消息延迟
- CTran 主机驱动传输层 + stall kernel;零拷贝(D2D 复制消除、CopyEngine)
- DQPLB 动态队列对负载均衡(跨拓扑距离调优)
- AllToAllvDynamic:GPU 驻留元数据,兼容 CUDA Graph
- 初始化快 11 倍(258s→24.6s @96K);内存 8.09→4.2GB

## 产出概念卡

- [[NCCLX 大规模集合通信]]
