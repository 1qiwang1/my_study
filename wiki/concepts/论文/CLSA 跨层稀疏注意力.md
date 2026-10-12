---
title: CLSA 跨层稀疏注意力
tags: [AI-Infra, 推理, 论文]
aliases: [CLSA, YOIO, Cross-Layer Sparse Attention, You Only Index Once, 共享路由索引]
status: active
last_reviewed: 2026-09-26
sources:
  - raw/PDFs/2606.06467v1.pdf
  - https://arxiv.org/abs/2606.06467
---

# CLSA 跨层稀疏注意力

一句话定义:在 YOCO 的「跨层共享 KV」之上**把共享延伸到路由**——单个轻量 indexer 对共享缓存只做一次 token 级 top-$k$ 选择,全部 cross-decoder 层复用同一份索引,从而保住 token 稀疏的细粒度选择力、又把最贵的 top-$k$ 路由摊薄到整个解码栈。

## 核心要点

- **打的是哪个瓶颈**:长上下文推理是 decoding-bound;token 稀疏(DSA 一类)"准但不快",根因是 top-$k$ 路由在全长缓存上算、**逐层各自重算**、且不规则到用不上 Tensor Core——未摊薄时 top-$k$ 可与稠密注意力耗时相当甚至更大
- **机制**(式 1–4):索引分支单头,$Q_{idx}=HW^Q_{idx}$、$K_{idx}=HW^K_{idx}$ 来自**同一份共享隐状态**;$S_t=\mathrm{TopK}(Q_{idx}K_{idx}^\top)_t$ 只算一次;各层保留自己的 $Q^{(l)}$ 与 FFN,只把检索限制在 $K_{S_t},V_{S_t}$
- **怎么训**(式 5–8,两阶段蒸馏):先把全层全头稠密注意力分布聚成共识目标 $\bar A$,KL 蒸馏 indexer(骨干冻结预热)→ 再 $\mathcal L_{LM}+\lambda\mathcal L_{KD}$($\lambda=0.1$)联合适配;共享索引合法的根据是"跨层注意力打分的经验相似性",不是强加的块结构
- **复杂度定位**(表 1):DSA 解码 $\mathcal{O}(LW_2D+\eta LN)$ 且缓存仍 $\mathcal{O}(LND)$;CLSA 解码 $\mathcal{O}(\frac{L}{2}(W_1+W_2)D+\eta N)$、缓存 $\mathcal{O}((N+W_1L)D)$——**路由项从逐层 $\eta LN$ 变全局一次 $\eta N$**
- **一手数据**(4B,B200+vLLM):$W_2=2048$(1:16 激活比)覆盖约 80% 稠密注意力打分、CE 差 ≤0.006 近乎无损;128K 解码吞吐 **7.6×** Transformer、端到端 **17.1×**;逐层延迟 128K:TRM 2.28ms → YOCO Dense 1.04 → CLSA **0.31ms**;RULER 32K 平均 53.1 超过稠密 YOCO(52.3)与 TRM(46.2)
- **注意的例外**:WinoGrande 上 CLSA 0.616 明显低于两基线(论文未解释);块稀疏靠结构化访存换加速但被块归纳偏置卡质量,CLSA 走的是"细粒度 + 摊薄"第三条路

## 与其他概念的关系

- 基座架构:[[wiki/concepts/论文/YOCO 解码器-解码器架构]](家族对照表中 CLSA/YOIO 一行)
- 谱系位置:[[wiki/concepts/论文/跨层 KV 复用与索引复用]](与 IndexCache/HySparse/CSA2 对照)
- 对照组:[[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]](逐层独立 top-$k$ 的反例)
- 缓存背景:[[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/推理/长上下文 KV Cache 压缩]]
- 系统方法论:[[wiki/concepts/算子/Roofline 模型]]、[[wiki/concepts/训练/计算访存比]](理论 FLOPs ≠ wall-clock)

## 应用/示例

- 已合入 vLLM 报端到端服务数字(附录 D/E);解码收益随上下文增长扩大,prefill 与稠密 YOCO 持平——**红利集中在 decode 半区**,直接影响 PD 分离的节点配比
- 第一手精读与全部图表/公式复现:[[output/论文精读/CLSA-论文精读-2026-09-26]]

## 待深挖(知识缺口)

- 固定 $W_2=2048$ 预算缺乏任务自适应:检索型 vs 生成型对选中 token 数需求不同,论文只测 512–4096 静态点
- 4B/128K 之外的外推性:百万 token 下显著 token 数超过固定预算怎么办
- 与 YOCO-U(递归支)的正交叠加是否有效,两篇论文都未探讨
- WinoGrande 回落的机理:共享"共识显著 token"是否牺牲了层间分工
