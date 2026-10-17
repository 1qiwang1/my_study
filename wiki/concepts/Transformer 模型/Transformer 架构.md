---
title: Transformer 架构
tags: [AI-Infra, 基础]
aliases: [Self-Attention, Multi-Head Attention, Encoder-Decoder]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/大模型基础知识/Transformer 架构.md
---

# Transformer 架构

一句话定义:基于自注意力(Self-Attention)的序列模型,由 Encoder/Decoder 堆叠 block 组成,可并行训练并捕获全局依赖。

## 核心要点

- 输入 = 单词 Embedding + 位置 Embedding(正弦公式,可外推长序列、易算相对位置)
- Self-Attention:X → Q/K/V 线性变换 → QKᵀ/√d(缩放点积)→ Softmax → ×V
- Multi-Head:h 个 Self-Attention 并行,拼接后过 Linear;捕获多种关系
- Encoder block:Multi-Head Attention + Add&Norm + FFN + Add&Norm(残差 + LayerNorm)
- Decoder block:两个 MHA(第一个 Masked 防未来信息;第二个 K/V 来自 Encoder 输出)+ Softmax 预测
- 结论:Transformer 不自带顺序信息,必须加位置编码;重点是可并行 + 全局注意力

## 图示

![[Assets/Transformer 架构-1.png]]

*Encoder-Decoder 整体结构(图源:Transformer 架构文档)*

![[Assets/Transformer 架构-7.png]]

*Encoder/Decoder block 内部结构(图源:Transformer 架构文档)*

![[Assets/Transformer 架构-15.png]]

*Multi-Head Attention 结构(图源:Transformer 架构文档)*

![[Assets/Transformer 架构-18.png]]

*Encoder block:MHSA + Add&Norm + FFN + Add&Norm(图源:Transformer 架构文档)*

## 与其他概念的关系

- 并行化:[[张量并行]](切 Q/K/V、MLP)、[[序列并行]]
- 推理:[[wiki/concepts/推理/KV Cache]]、[[DeepSeek-V3]](MLA 变体)

## 待深挖(知识缺口)

- 位置编码的 RoPE 与原始正弦编码对比
