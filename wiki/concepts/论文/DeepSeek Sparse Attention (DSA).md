---
title: DeepSeek Sparse Attention (DSA)
tags: [AI-Infra, 推理, 论文]
aliases: [DSA, 闪电索引器, lightning indexer, DeepSeek-V3.2]
status: active
last_reviewed: 2026-09-17
sources:
  - raw/PDFs/2512.02556v1.pdf
---

# DeepSeek Sparse Attention (DSA)

一句话定义:DeepSeek-V3.2 引入的高效注意力机制——在保留长上下文性能的前提下显著降低注意力计算复杂度,并成为后续 V4(CSA/HCA)与 V4.1(CSA2 + HSI)稀疏检索体系的起点。

## 核心要点

- **定位**:解决长上下文推理中注意力计算随序列长度膨胀的问题,是 DeepSeek 稀疏注意力路线的第一代公开形态;V4 的 CSA 门控池化压缩、Indexer 打分 Top-K 选择都延续了 DSA 的"轻量索引 + 稀疏读出"骨架
- **Indexer 是后续一切跨层复用的对象**:DSA 的 Indexer 分数监督方式(用主注意力分布做教师、对教师分布 stop-gradient 做 KL 蒸馏)是理解 CSA2/HSI 后训练的关键;V4.1 未公开 HSI 的后训练损失,但形式高度类似
- **V3.2 的另外两块**:可扩展强化学习框架(高算力变体 V3.2-Speciale 在 IMO/IOI 拿到金牌级成绩)+ 大规模 Agentic 任务合成管线(系统化生成工具调用训练数据)
- **与后续版本的关系**:V4 在 DSA 的算力节省之上再加"序列维压缩"(CSA/HCA),V4.1 再加"层维复用"(CSA2),并保持 Indexer 链路一致

## 与其他概念的关系

- 前代:[[DeepSeek-V3]]
- 后继:[[DeepSeek-V4]]、[[DeepSeek-V4.1-Flash]]
- 同类方法:[[FlashAttention]](稠密 IO 优化,非稀疏选择)
- 框架:[[长上下文 KV Cache 压缩]]

## 待深挖(知识缺口)

- lightning indexer 的具体结构与 Top-K 规模(公开材料有限)
- Indexer 蒸馏损失在超长上下文下的收敛行为与打分精度
- V3.2 的 RL/Agentic 数据合成细节对推理能力的贡献归因
