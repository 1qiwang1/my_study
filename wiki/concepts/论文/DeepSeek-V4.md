---
title: DeepSeek-V4
tags: [AI-Infra, 推理, 训练, 论文]
aliases: [DeepSeek-V4-Pro, DeepSeek-V4-Flash, CSA, HCA, Muon]
status: active
last_reviewed: 2026-10-09
sources:
  - raw/PDFs/2606.19348v1.pdf
  - raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构.md
  - output/技术报告/DeepSeek-V4技术报告-深度分析.md
  - raw/笔记同步助手/2026-10-03/拆开 DeepSeek V4：大模型是怎么切到多卡的.md
---

# DeepSeek-V4

一句话定义:支持百万 token 上下文的 MoE 系列(Pro 1.6T/激活 49B,Flash 284B/激活 13B),用 **CSA(压缩稀疏注意力)+ HCA(重压缩注意力)混合注意力**、**mHC 流形约束超连接**与 **Muon 优化器**换取长上下文效率——1M 上下文中 Pro 只需 V3.2 的 27% 单 token 推理 FLOPs 与 10% KV Cache。

## 核心要点

- **混合注意力骨架**:以滑动窗口注意力(SWA)为骨架,叠加全上下文的稀疏注意力分支——**CSA**(压缩比 4:1)负责细粒度全局检索,**HCA**(压缩比 128:1)提供极粗粒度但极省的长程覆盖
- **KV 分层结构**:每层维护 Global KV(main KV + indexer K)与 Local KV(SWA);稀疏分支用轻量 Indexer 给 main KV 条目打分、每个 query 选 Top-K,再与层内 SWA KV 拼接做一次联合 sparse attention
- **规模与训练**:两模型均在 32T+ token 上预训练,后训练管线完整;V4-Pro-Max(最高推理力度模式)刷新开源模型 SOTA
- **长上下文效率**(1M 设置):相对 DeepSeek-V3.2 只需 **27% 单 token 推理 FLOPs、10% KV Cache**
- **架构改造三件套**:CSA/HCA 混合注意力、mHC 残差连接(见 [[mHC 流形约束超连接]]);另外采用 **Muon 优化器**换取更快收敛与更强训练稳定性(尚无独立概念卡);视觉/多模态与条件记忆(Engram)在 V4.1 进一步展开
- **KV 成本量级**(以 V4-Flash 为参照,43 层 = 2 层纯 SWA + 21 层 CSA($m{=}4$) + 20 层 HCA($m{=}128$),各层独立持有全局缓存):
  - Main KV 条目 = 448 通道非 RoPE FP8(448 B) + 64 通道 RoPE BF16(128 B) + FP8 Scale(8 B) = **584 B**
  - $B_{4\text{-Flash}} = 21\times\frac{584+68}{4} + 20\times\frac{584}{128} \approx 3514$ B/token(CSA 占 97.4%)
- **被 V4.1 改进的地方**:V4 是"SWA 为骨架 + CSA/HCA 增强",V4.1 放弃 HCA 式分块高压缩、转向 CSA2 做跨层复用,并用 FP4 压 main KV(见 [[DeepSeek-V4.1-Flash]])
- **生态**:V4 家族成为外部工作的基准负载——Ascend 全参后训练([[SLAI T-Rex Ascend 后训练]])、MLA 离线在线复用([[RedKnot-MLA 离线在线复用]])、稀疏索引推理([[FlashMemory LSA 前瞻稀疏注意力]])都直接以 V4/V4-Flash 为对象
- **部署视图**(SGLang cookbook / vLLM v0.30,8×B200=1440GB):865GB 权重 = 836GB expert(FP4 约 35MB/颗、每层 384 颗)+ 29GB attention 等;TP8 每卡 108GB 权重 + 72GB KV 但 8 卡存同一份(KV head=1 切不开);DP attention + EP 每卡 133GB 权重 + 约 47GB KV、8 卡不重复合计约 372GB ≈ TP 的 5 倍(1M 上下文请求 12 → 64 个);低延迟配置 `--tp 8`,高吞吐配置 `--tp 8 --dp 8 --enable-dp-attention`(详见 [[张量并行]]、[[专家并行 EP]]、[[PD 分离]])

## 与其他概念的关系

- 前代:[[DeepSeek-V3]]、[[DeepSeek Sparse Attention (DSA)]]
- 后继:[[DeepSeek-V4.1-Flash]]
- 组件:[[mHC 流形约束超连接]]、[[MLA 多头潜在注意力]]、[[MTP 多 token 预测]]、[[DualPipe 流水线调度]]
- 压缩框架:[[长上下文 KV Cache 压缩]]

## 待深挖(知识缺口)

- CSA 的门控池化压缩器与 HCA 的具体分块/重叠实现,以及 HCA 无 Indexer 时的寻址方式
- 32T token 预训练的数据配比与长上下文扩展(64K→1M)的课程安排
- Muon 在本规模 MoE 上的收敛/稳定性数据(与 AdamW 对照)
- Pro 与 Flash 在同等上下文下的 TTFT/TPOT 实测(需推理侧数据)
