---
title: DeepSeek Sparse Attention (DSA)
tags: [AI-Infra, 推理, 论文]
aliases: [DSA, 闪电索引器, lightning indexer, DeepSeek-V3.2]
status: active
last_reviewed: 2026-09-19
sources:
  - raw/PDFs/2512.02556v1.pdf
  - https://arxiv.org/html/2512.02556v1
---

# DeepSeek Sparse Attention (DSA)

一句话定义:DeepSeek-V3.2 引入的高效注意力机制——在保留长上下文性能的前提下显著降低注意力计算复杂度,并成为后续 V4(CSA/HCA)与 V4.1(CSA2 + HSI)稀疏检索体系的起点。

## 核心要点

- **定位**:解决长上下文推理中注意力计算随序列长度膨胀的问题,是 DeepSeek 稀疏注意力路线的第一代公开形态;V4 的 CSA 门控池化压缩、Indexer 打分 Top-K 选择都延续了 DSA 的"轻量索引 + 稀疏读出"骨架
- **结构(V3.2 论文 §2.1 一手细节)**:lightning indexer 打分 $I_{t,s}=\sum_j w^I_{t,j}\cdot\mathrm{ReLU}(\mathbf{q}^I_{t,j}\cdot\mathbf{k}^I_s)$(公式 (1),ReLU 为吞吐、可 FP8 实现),再对 Top-k 的 KV latent 做注意力读出(公式 (2));实现在 **MLA 的 MQA 模式**下——KV latent 被全部 query head 共享,indexer 打一次分服务所有 head
- **训练配方(§2.1.1)**:从 V3.1-Terminus(128K)继续训练,两阶段——Dense warm-up 冻结主干只训 indexer,KL 蒸馏主注意力分布(跨头求和 + L1 归一化为教师,公式 (3)),lr $10^{-3}$,1000 步共 **2.1B token**;Sparse training 全参优化,KL 只在选中集 $\mathcal{S}_t$ 上计算(公式 (4)),indexer 输入 detach 分开优化,**k=2048**,lr $7.3\times10^{-6}$,15000 步 × 480 条 128K 序列共 **943.7B token**
- **Indexer 是后续一切跨层复用的对象**:DSA 的 Indexer 分数监督方式(用主注意力分布做教师、对教师分布 stop-gradient 做 KL 蒸馏)是理解 CSA2/HSI 后训练的关键;V4.1 未公开 HSI 的后训练损失,但形式高度类似
- **V3.2 的另外两块**:可扩展强化学习框架(见 [[wiki/concepts/论文/GRPO 大规模 RL 稳定性技术]],高算力变体 V3.2-Speciale 在 IMO/IOI 拿到金牌级成绩)+ 大规模 Agentic 任务合成管线(1,800+ 环境、85,000 prompt)
- **与后续版本的关系**:V4 在 DSA 的算力节省之上再加"序列维压缩"(CSA/HCA),V4.1 再加"层维复用"(CSA2),并保持 Indexer 链路一致

## 与其他概念的关系

- 前代:[[DeepSeek-V3]]
- 后继:[[DeepSeek-V4]]、[[DeepSeek-V4.1-Flash]]
- 同篇论文:[[wiki/concepts/论文/GRPO 大规模 RL 稳定性技术]];全文精读:[[output/论文精读/DeepSeek-V3.2-论文精读-2026-09-19]]
- 同类方法:[[FlashAttention]](稠密 IO 优化,非稀疏选择)
- 框架:[[长上下文 KV Cache 压缩]]

## 待深挖(知识缺口)

- ~~lightning indexer 的 Top-K 规模~~(已解决:k=2048,V3.2 论文 §2.1.1);indexer 头数 $H^I$ 与维度 $d^I$ 论文仍未说明,需读 HuggingFace `DeepSeek-V3.2-Exp/inference` 开源实现
- Indexer 蒸馏损失在超长上下文下的收敛行为与打分精度
- DSA top-k 稀疏 gather 与 PagedAttention 类 KV 布局的配合方式(论文未说明)
