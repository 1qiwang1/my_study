---
title: NCCL 算法与协议
tags: [AI-Infra, 通信, NCCL]
aliases: [NCCL_ALGO, NCCL_PROTO]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
---

# NCCL 算法与协议

一句话定义:NCCL 实现集合通信原语的 7 种算法 × 3 种协议的组合空间,由性能模型自动选择。

## 核心要点

7 种算法:

| 算法 | 说明 |
| --- | --- |
| TREE | 树形广播/规约,跨节点友好 |
| RING | 环形,最常用 |
| COLLNET_DIRECT / COLLNET_CHAIN | 集合网络(硬件加速)直连/链式 |
| NVLS / NVLS_TREE | NVLink SHARP 加速及其树混合 |
| PAT | 路径感知传输(Parallel Aggregate Transfer) |

3 种协议:

- **LL**(Low Latency):小消息低延迟(8B 数据+8B 标志)
- **LL128**:LL + 128bit,大消息低延迟
- **SIMPLE**:默认最优选择

经验选型:

- 小消息(<1KB):Tree + LL
- 中等消息(1KB~1MB):Ring + SIMPLE
- 大消息(>1MB):Ring + LL128

## 图示

![[Assets/NCCL算法协议矩阵.svg]]

*7 算法 × 3 协议组合与经验选型(自绘)*

## 与其他概念的关系

- 算法细节:[[Ring AllReduce]]、[[NVLink SHARP (NVLS)]]
- 低延迟内核:[[Symmetric Memory 与 Symmetric Kernel]]
- 宿主:[[NCCL]]

## 待深挖(知识缺口)

- PAT 算法与 Tuner 插件的选择逻辑
