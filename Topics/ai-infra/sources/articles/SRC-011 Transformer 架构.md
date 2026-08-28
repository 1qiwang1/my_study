---
type: source
id: SRC-ai-infra-011
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "Transformer 架构"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/ZxwpwcGG8iOABCkRzo4c6QbqnW0"
raw_path: "Topics/ai-infra/raw/articles/Transformer 架构.md"
accessed: 2026-08-29
confidence: high
tags: [ai-infra, transformer, llm]
---

# Transformer 架构

## 来源摘要

从 Encoder-Decoder 结构出发详解 Transformer：输入表示（词嵌入 + 位置编码）、Self-Attention（Q/K/V 与缩放点积）、Multi-Head Attention、Encoder（Add & Norm、Feed Forward）、Decoder（Masked Attention、Cross-Attention、Softmax 预测）。

## 关键主张

- Transformer 无递归结构，需位置编码提供顺序信息；位置编码用正弦公式计算，可外推到更长序列并支持相对位置计算。
- Self-Attention 输出 = Softmax(QKᵀ/√d)V；多头注意力由多个 Self-Attention 拼接后过线性层。
- Decoder 第一个注意力带因果 Mask；第二个注意力的 K/V 来自 Encoder 输出（cross-attention）。

## 证据 / 数据

- 论文《Attention Is All You Need》的图解与公式推导。

## 局限

- 未覆盖 Pre-Norm/Post-Norm、RoPE、GQA 等现代变体。

## 与知识的链接

- [[KNO-008 Transformer 与模型基础]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记，原链接为飞书文档。
