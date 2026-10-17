---
title: MLA 多头潜在注意力
tags: [AI-Infra, 推理, 论文]
aliases: [MLA, Multi-head Latent Attention, 低秩 KV 压缩]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/论文/DeepSeek-V3 Technical Report.md
---

# MLA(多头潜在注意力)

一句话定义:DeepSeek 系列的高效注意力机制——把 K/V 低秩联合压缩成潜在向量,大幅降低 KV Cache 与推理内存开销。

## 核心要点

- 将 K、V 压缩为低维潜在向量 c_t^KV(维度 512),只需缓存 c_t^KV 与带位置信息的解耦键 k_t^R
- 相比标准 MHA,KV 缓存体积减少约 70%,性能相当
- 对 Q 也做低秩压缩,降低训练时激活内存
- 上下文扩展时仅对解耦共享键 k_t^R 应用 YaRN 缩放

## 与其他概念的关系

- 宿主模型:[[wiki/concepts/论文/DeepSeek-V3]]
- 解决对象:[[wiki/concepts/推理/KV Cache]]

## 待深挖(知识缺口)

- MLA 在推理引擎(vLLM 等)中的实现
