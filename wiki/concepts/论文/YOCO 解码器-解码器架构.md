---
title: YOCO 解码器-解码器架构
tags: [AI-Infra, 推理, 论文]
aliases: [YOCO, You Only Cache Once, YOCO-U, Universal YOCO, Decoder-Decoder, KV-Mirror]
status: active
last_reviewed: 2026-09-26
sources:
  - raw/PDFs/2604.01220v1.pdf
  - raw/PDFs/2606.06467v1.pdf
  - raw/笔记同步助手/2026-09-11/DeepSeek V4.1 也转向了采用YOCO.md
  - raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构.md
  - output/论文精读/YOCO-U-论文精读-2026-09-22.md
  - output/论文精读/CLSA-论文精读-2026-09-26.md
---

# YOCO 解码器-解码器架构

一句话定义:把模型按深度切成 **Self-Decoder + Cross-Decoder** 两半,下半段用高效注意力(如 SWA)只产出一份**全局 KV**,上半段各层反复读取这一份共享缓存——于是 KV Cache 变成 $O(1)$ 份、prefill 变成线性,但保留全局注意力能力。

## 核心要点

- **要解决的问题**:Decoder-Only 每层都产生自己的 KV,prefill 需要逐层建缓存;这是长上下文效率低下的根源
- **演进路径**(原著梳理的三个中间方案):
  1. 全层用 SWA 之类的 Efficient Self-Attn → 每层只产生 $O(1)$ 的 KV,但丢掉全局注意力
  2. 深度切分:前半段用 ESA 产生全局 KV,后半段用标准注意力读前半段的 KV → 恢复全局注意力
  3. 后半段的 KV 具体由哪层来:**取第 $L/2$ 层隐状态经 $W_K,W_V$ 投影得到**,即 YOCO 架构
- **Self-Decoder**:用高效注意力处理输入 token 并产出紧凑全局 KV;**Cross-Decoder**:所有层通过 cross-attention 复用该缓存,不再维护逐层 KV → 显著省显存
- **别名**:同一思想在工业界常被叫做 **KV-Mirror**(腾讯 WeLM 有公开描述),说明这条路线在基模团队中已有多方实践
- **YOCO-U(Universal YOCO,arXiv 2604.01220)**:把静态 Self-Decoder 换成**参数共享的 Universal Self-Decoder**,多次迭代;关键是**把递归限制在浅层高效注意力模块内**——相比把整个网络做递归的 Universal Transformer,既拿到递归带来的表示深度,又不额外增加 KV Cache,也不付全注意力循环的时间复杂度。一手细节见 [[output/论文精读/YOCO-U-论文精读-2026-09-22]]:
  - **公式**:USD 把 Self-Decoder($\frac{L}{2}$ 层)整体迭代 $T$ 次 → 产出全局 $\hat K=\mathrm{LN}(\mathrm{USD}(X))W_K,\ \hat V=\mathrm{LN}(\mathrm{USD}(X))W_V$,被所有 Cross-Decoder 层复用(query 逐层算、NoPE);Self-Decoder 层用 ESA(默认 SWA) 实现 $O(1)$ 推理显存
  - **复杂度(表 1)**:全局 KV Cache $O(ND)$ **与 $T$ 无关**,只有局部窗口缓存 $O(WTLD)$ 随迭代增长($W\ll N$ 故可忽略);prefill $O(\frac{L}{2}TND)$ 对 $N$ 线性
  - **默认 $T=3$(约 $2\times$ FLOPs)**:等 FLOPs 下 loss 低 $\Delta L=0.033$、下游平均 +4.45、达到同性能省约 62% tokens;Thinking SFT 后 11 个数学基准平均 +24.4%(与显式推理正交)
  - **推理效率(H100+Nano-vLLM,表 8/9/10)**:prefill 相对 vanilla Transformer 约 $10\times$、相对 RINS 约 $20\times$(256K);decode 相对非递归 YOCO 仅牺牲 5%;单序列 KV 显存相对 RINS 省约 $38\times$(256K:542 MB vs 20480 MB)
  - **消融(表 5)**:浅层(Self-Decoder)循环 > 深层(Cross-Decoder)循环;**共享 KV 是关键**(去掉后平均 47.34→46.41);性能与宽深布局几乎无关
  - **表示分析(图 8)**:USD 内各循环角距离模式一致(稳定),但平均距离递减→表示趋近**不动点**(边际递减);Self/Cross-Decoder 交界处角距离尖增→功能分工(前者精炼、后者检索解码)
- **CLSA / YOIO(Cross-Layer Sparse Attention, arXiv 2606.06467)**:在 YOCO 的 KV 共享之上**再共享路由索引**——单个 Indexer 只做一次 token 级 Top-K,结果跨所有 cross-decoder 层复用,保留 token 稀疏的细粒度选择力,同时把路由开销摊薄。一手细节见 [[wiki/concepts/论文/CLSA 跨层稀疏注意力]] 与 [[output/论文精读/CLSA-论文精读-2026-09-26]]:解码复杂度路由项从 DSA 的逐层 $\eta LN$ 降为全局一次 $\eta N$;两阶段蒸馏训练(共识目标 $\bar A$ + $\lambda=0.1$);4B/B200 实测 $W_2=2048$(1:16)覆盖约 80% 注意力打分、CE 差 ≤0.006 近无损,128K 解码 **7.6×**、端到端 **17.1×**;注意力模式分析显示"共享一份索引"对行为影响很小(合法性来自跨层打分的经验相似性,非块结构)
- **对 DeepSeek 的影响**:DeepSeek-V4.1-Flash 的 CED(Causal Encoder-Decoder)直接借鉴 YoCo,并把 Self/Cross-Decoder 换个视角称为 Causal-Encoder / Decoder;差别在 CED 的前半段后 18 层用 CSA2(带压缩的稀疏注意力 + SWA)而不是 ESA,并对 Decoder 的局部 KV 做 Bounded Replay

## 家族对照

| 工作 | 共享什么 | 递归 | 主要收益 |
| --- | --- | --- | --- |
| YOCO | 全局 KV | 无 | KV $O(1)$、线性 prefill |
| YOCO-U | 全局 KV | 浅层自解码器多次迭代(参数共享) | 同 FLOP 预算下更好的 token utility |
| CLSA / YOIO | 全局 KV + Top-K 路由索引 | 无 | 省掉逐层路由;128K 解码 7.6× |
| CED / CSA2 | 全局 KV + Indexer K + Top-K 索引 | Encoder 内 1×Full + 5×Reuse 视作递归块 | prefill 减半 + KV 890 B/token |

## 与其他概念的关系

- 实现之一:[[DeepSeek-V4.1-Flash]]、[[跨层 KV 复用与索引复用]]
- 缓存背景:[[wiki/concepts/推理/KV Cache]]、[[长上下文 KV Cache 压缩]]
- 稀疏注意力:[[DeepSeek Sparse Attention (DSA)]]
- 一手精读:[[output/论文精读/YOCO-U-论文精读-2026-09-22]](YOCO-U 递归支)

## 待深挖(知识缺口)

- 第 $L/2$ 层作为全局记忆来源的取舍:更浅/更深取 KV 对质量与成本的影响
- ~~YOCO-U 的递归步数与 FLOP 预算的最优点~~ **已部分清偿(2026-09-22,YOCO-U 精读)**:默认 $T=3$($2\times$ FLOPs),循环扩展到 $T=5$($3\times$ FLOPs)仍持续提升,但图 8 角距离显示表示趋近不动点、边际递减;**闭合的最优 $T$ 随规模/任务的变化规律论文仍未给出**
- YOCO-U 的 MoE 与被循环 Self-Decoder 的交互:若 MoE FFN 在循环块内,EP all-to-all 是否随 $T$ 倍增(论文未拆解,与通信栈最相关的缺口)
- CLSA 的"全网共享一份索引"在层的极端分工(浅层语义 vs 深层语法)下是否会成为瓶颈 —— **部分回应(2026-09-26,CLSA 精读)**:论文以跨层注意力打分的经验相似性 + 多层蒸馏共识目标 $\bar A$ 论证共享合法性,4B/128K 近无损;但 WinoGrande 上 CLSA 0.616<稠密 YOCO 0.630 是唯一明显回落项,提示层分工强时可能仍有代价(论文未解释)
