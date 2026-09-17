---
title: 摘要 — DeepSeek-V4 家族论文群(V4 / V3.2 / mHC 及其实证)
tags: [AI-Infra, 推理, 训练, 论文, 摘要]
source: raw/PDFs/2606.19348v1.pdf
also_source: raw/PDFs/2512.02556v1.pdf、raw/PDFs/2512.24880v2.pdf、raw/PDFs/2609.05309v1.pdf
ingested: 2026-09-17
---

# 摘要:DeepSeek-V4 家族论文群

## 一句话总结

四篇论文构成 DeepSeek-V4 的技术底座:V4 用 CSA+HCA 混合注意力与 mHC 把百万 token 变成常规能力(1M 下只需 V3.2 的 27% 单 token FLOPs 与 10% KV),V3.2 的 DSA 是稀疏注意力起点,mHC 论文给出恒等映射恢复的通用框架,Huawei 的分析则揭示训练后的四流残差其实只用了约 2 条流。

## 核心要点

- **DeepSeek-V4(arXiv 2606.19348v1,58 页)**:MoE 系列,Pro 1.6T/激活 49B、Flash 284B/激活 13B,均支持 1M 上下文;三项升级 = CSA+HCA 混合注意力、mHC 残差连接、Muon 优化器;32T+ token 预训练 + 完整后训练;V4-Pro-Max 刷新开源 SOTA;1M 场景下 Pro 只需 V3.2 的 27% 单 token 推理 FLOPs、10% KV Cache
- **DeepSeek-V3.2(arXiv 2512.02556v1,23 页)**:三块贡献 = DSA(DeepSeek Sparse Attention,降低长上下文注意力复杂度且保性能)、可扩展 RL 框架(高算力变体 V3.2-Speciale 的 IMO/IOI 金牌级表现)、大规模 Agentic 任务合成管线
- **mHC(arXiv 2512.24880v2,19 页)**:HC 拓宽残差流并多样化连接,性能有收益但破坏恒等映射 → 训练不稳、可扩展性受限、访存开销大;mHC 把 HC 的残差连接空间投影到特定流形以恢复恒等映射,并配基础设施优化保证效率
- **mHC 实证(arXiv 2609.05309v1,16 页,Huawei)**:对 DeepSeek-V4-Flash 四流残差通路的剖析——读写路由集中、典型位点有效使用约 2 条流;残差混合主要在前段(第 22–42 层基本只是各流独立前送);后段 mixer 换恒等仅 +1.9% PPL,前段换恒等 +41% PPL,前段固定为其 C4 均值仅 +0.2% PPL;每 token 只留 Top-3 路由权重最多 +2.7% PPL → 模型只兑现了四流灵活性的一部分
- **交叉印证**:V4-Flash 的 KV 账本(43 层 = 2 SWA + 21 CSA($m{=}4$) + 20 HCA($m{=}128$),3514 B/token)来自 zartbot 的结构分析,可与本篇的架构描述对照阅读

## 产出概念卡

- [[DeepSeek-V4]]
- [[DeepSeek Sparse Attention (DSA)]]
- [[mHC 流形约束超连接]]
- 更新 [[长上下文 KV Cache 压缩]]

## 待深挖

- HCA 的分块压缩与无 Indexer 时的寻址细节
- Muon 在此规模 MoE 上的收敛/稳定性数据
- V4 长上下文课程(64K→1M)的具体安排
