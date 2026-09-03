---
title: AllReduce
tags: [AI-Infra, 通信]
aliases: [全归约]
status: active
last_reviewed: 2026-09-03
sources:
  - raw/clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
  - raw/ai-infra/集合通信库（CCL）/集合通信库基础知识.md
  - raw/clippings/nccl-tests AllReduce 端到端测试流程.md
---

# AllReduce

一句话定义:让所有 rank 的数据做归约(通常是求和),并把完整结果广播给**每一个** rank 的集合通信原语。

## 核心要点

- 数据并行里每轮迭代的梯度同步、张量并行里矩阵乘的局部和合并,都靠它
- 推理 decode 阶段单次数据量:batch × seq_len × hidden_dim × dtype;70B 模型 fp16 场景仅约 256KB → **中小数据量是 latency-bound**
- 关键指标:
  - `algbw = P / S`(应用层有效带宽)
  - `busbw = V / S`(每 GPU 实际占用链路带宽)
- 算法对比(N 卡、每卡数据 P):
  - Ring:延迟 2(N-1)L,通信量 2(N-1)P/N
  - 1-Stage:延迟 L,通信量 (N-1)P
  - 2-Stage:延迟 2L,通信量 2(N-1)P/N
  - NVLS:通信量 (1+1/N)P
- 选型:小数据求低延迟 → 1-Stage/LL;大数据 N>2 → 2-Stage/NVLS
- 属于[[集合通信原语]]体系的一部分

## 图示

![[Assets/CustomAR-TP中的AllReduce.jpg]]

*AllReduce 在张量并行中的作用:各卡局部和合并(图源:剪藏文章)*

## 与其他概念的关系

- 算法:[[Ring AllReduce]]、[[Custom AllReduce (vLLM)]]
- 硬件加速:[[NVLink SHARP (NVLS)]]
- 实现载体:[[NCCL]]
- 基准流程:[[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]]

## 待深挖(知识缺口)

- Half Butterfly 与 Butterfly 在 NCCL 中的适用场景
