---
title: Ring AllReduce
tags: [AI-Infra, 通信]
aliases: [环形 AllReduce]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
  - raw/ai-infra/集合通信库（CCL）/集合通信库基础知识.md
---

# Ring AllReduce

一句话定义:把 GPU 排成环、数据切成 N 块沿环传输的 AllReduce 算法——**带宽最优,但步数多**。

## 核心要点

- 数据分 N 块,每卡只与左右邻居通信,共 2(N-1) 步完成全局同步
- 单卡通信量 2(N-1)P/N,**带宽利用率高**,与 2-Stage 相同
- 弱点:步数随卡数线性增长,**小消息延迟高**
- NCCL 中 Ring 的 busBytes 与 2-Stage 一致——它输在步数,不是带宽
- 相关变体:Tree(步数少,适合大数据/跨节点)、PXN(机内聚合)

## 图示

![[Assets/RingAllReduce.svg]]

*Ring AllReduce 数据流示意(自绘)*

## 与其他概念的关系

- 上层原语:[[AllReduce]]
- 替代方案:[[Custom AllReduce (vLLM)]](1 步)、[[Symmetric Memory 与 Symmetric Kernel]]
- 实现:[[NCCL]]

## 待深挖(知识缺口)

- Ring 与 Tree 的切换阈值(代价模型)
