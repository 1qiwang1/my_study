---
title: DualPipe 流水线调度
tags: [AI-Infra, 训练, 论文]
aliases: [双向流水线, 计算通信重叠]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/论文/DeepSeek-V3 Technical Report.md
---

# DualPipe 流水线调度

一句话定义:DeepSeek-V3 的双向流水线并行算法——从流水线两端同时输入微批次,把 MoE 的跨节点通信完全隐藏到计算里。

## 核心要点

- 问题:MoE 跨节点 all-to-all 通信让计算通信比仅 1:1
- **双向流水调度**:同时从流水线两端喂微批次,气泡比 1F1B 减少约 50%,优于 ZB1P
- 内存代价:需保持两份模型参数,但专家并行度高时开销可忽略
- **四段重叠**:把每个 chunk 拆成 Attention → All-to-All 分发 → MLP → All-to-All 合并,手动调度前后向计算与通信重叠
- 效果:所有 all-to-all 与流水线通信都被计算隐藏;保持计算通信比不变时,规模扩大通信开销不增加

## 图示

![[Assets/流水线并行.svg]]

*普通流水线的气泡概念(自绘;DualPipe 在此基础上从两端进料并重叠通信)*

## 与其他概念的关系

- 基础:[[wiki/concepts/训练/流水线并行]]
- 通信模式:[[wiki/concepts/推理/MoE 通信]]
- 宿主模型:[[wiki/concepts/论文/DeepSeek-V3]]

## 待深挖(知识缺口)

- 与 ZB1P 的调度细节对比
