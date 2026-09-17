---
title: 摘要 — YOCO 路线与跨层稀疏注意力(含 DeepSeek-V4.1 采用 YOCO 的判断)
tags: [AI-Infra, 推理, 论文, 摘要]
source: raw/笔记同步助手/2026-09-11/DeepSeek V4.1 也转向了采用YOCO.md
also_source: raw/PDFs/2604.01220v1.pdf、raw/PDFs/2606.06467v1.pdf
ingested: 2026-09-17
---

# 摘要:YOCO 路线与跨层稀疏注意力

## 一句话总结

YOCO 用"下半段建记忆、上半段反复读记忆"把 KV Cache 压成一份并让 prefill 线性化;YOCO-U 在其上加浅层递归,CLSA(YOIO)在其上加跨层共享路由索引——到 DeepSeek-V4.1-Flash 的 CED,这条路线已经从学术构想变成旗舰模型的主干设计。

## 核心要点

- **行业判断(小红书笔记)**:DeepSeek-V4.1 Flash 采用 YOCO 作为架构灵魂,继承其在 Prefill 与 KV Cache 上的数量级优势;"模型架构创新进入下半场,从 component 创新走向 **layout 创新**"。作者同步放出 YOCO 全家桶:Universal YOCO(循环版)与 YOCO-Sparse(YOCO + 稀疏注意力)
- **YOCO 演进逻辑**:Decoder-Only 每层 attention 都产生 KV 是低效根源 → 全层 SWA 会丢全局注意力 → 深度切分 + 后半段读前半段 KV 可恢复全局注意力 → 最终确定**第 $L/2$ 层隐状态经 $W_K,W_V$ 投影**作为上半段共享 KV。工业界同构方案常叫 KV-Mirror(腾讯 WeLM 有公开描述)
- **YOCO-U(Universal YOCO,arXiv 2604.01220)**:静态 Self-Decoder 换成参数共享的 Universal Self-Decoder 多次迭代;**把递归限制在浅层高效注意力模块内**,避免全网络递归的冗余开销与显存膨胀——在固定 FLOP 预算下提升 token utility,KV 开销可忽略,并保留线性 prefill
- **CLSA / YOIO(arXiv 2606.06467)**:在 KV 共享之上**再共享路由索引**,单个 Indexer 只算一次 token 级 Top-K,跨所有 cross-decoder 层复用;兼顾块稀疏的速度与 token 稀疏的精度。128K 上下文:解码最高 **7.6×** 加速、端到端吞吐最高 **17.1×**;注意力模式分析显示共享同一索引对行为影响很小
- **对 DeepSeek 的意义**:CED 采用同构布局,但 Encoder 后 18 层用 CSA2 而非 ESA,并对 Decoder 局部 KV 做 Bounded Replay,把"半算力"与"890 B/token"两个目标同时拿下

## 产出概念卡

- [[YOCO 解码器-解码器架构]]
- [[跨层 KV 复用与索引复用]]
- 更新 [[DeepSeek-V4.1-Flash]]

## 待深挖

- YOCO-U 的递归步数与 FLOP 预算最优点
- CLSA 全网共享一份索引在"浅层语义 / 深层语法"分工下的瓶颈
- KV-Mirror 等未公开实现与 YOCO 的差异细节
