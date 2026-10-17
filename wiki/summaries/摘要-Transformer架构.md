---
title: 摘要 — Transformer 架构
tags: [AI-Infra, 基础, 摘要]
source: raw/ai-infra/大模型基础知识/Transformer 架构.md
ingested: 2026-08-21
---

# 摘要:Transformer 架构

## 一句话总结

Transformer 的输入表示、Self-Attention、Multi-Head、Encoder/Decoder 结构与位置编码的完整图解式讲解。

## 核心要点

- 输入 = 词 Embedding + 位置 Embedding(正弦公式)
- Self-Attention:Q/K/V → 缩放点积 → Softmax → ×V
- Multi-Head:多个 Self-Attention 拼接 + Linear
- Encoder:MHSA + Add&Norm + FFN + Add&Norm;Decoder:两个 MHA(Masked + Encoder K/V)
- 结论:并行训练、全局依赖;无顺序信息需位置编码

## 产出概念卡

- [[wiki/concepts/Transformer 模型/Transformer 架构]]
