---
type: knowledge
topic: ai-infra
owner: topic:ai-infra
status: active
sub_area: foundation
confidence: medium
source_ids: [SRC-ai-infra-011, SRC-ai-infra-012]
research_ids: []
created: 2026-08-29
updated: 2026-08-29
---

# Transformer 与模型基础

## 定义

Transformer 是当前 LLM 的基础架构：多头自注意力 + 前馈网络 + 残差/归一化；输入 = 词嵌入 + 位置编码。模型压缩（量化、剪枝）在不显著损失精度前提下降低存储与计算成本。

## 当前理解

- **注意力**：输出 = Softmax(QKᵀ/√d)V；多头把不同子空间关系并行建模后拼接；Decoder 用因果 Mask 与 cross-attention。
- **位置编码**：正弦公式可外推长序列并支持相对位置计算（现代变体用 RoPE）。
- **Encoder/Decoder 差异**：Decoder 有两个注意力（Masked Self-Attention + Cross-Attention）并以 Softmax 预测下一个 token。
- **压缩**：量化降低权重/激活比特数；剪枝删除冗余权重；二者都是推理成本优化的基础手段。

## 证据

- [[SRC-011 Transformer 架构]]、[[SRC-012 模型层（量化与剪枝）]]。

## 反例 / 争议

- 原论文为 Post-Norm + 绝对位置编码；现代模型普遍 Pre-Norm、RoPE、GQA/MQA，存储/带宽结构已不同。

## 不确定性

- 量化/剪枝对端到端推理收益依赖精度要求与硬件支持（如 FP8/INT8 tensor core）。

## 开放问题

- 从 Transformer 基础到 MLA（低秩 KV）的演进如何改变 KV Cache 内存模型？

## 来源

[[SRC-011 Transformer 架构]]、[[SRC-012 模型层（量化与剪枝）]]
