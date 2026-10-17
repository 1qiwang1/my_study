---
title: 长上下文 KV Cache 压缩
tags: [AI-Infra, 推理, 论文]
aliases: [KV 压缩三要素, KV 总成本模型, 跨层 KV 复用]
status: active
last_reviewed: 2026-09-17
sources:
  - raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构.md
  - raw/PDFs/2606.19348v1.pdf
  - raw/PDFs/2606.06467v1.pdf
---

# 长上下文 KV Cache 压缩

一句话定义:把长上下文推理的 KV 成本拆成**条目大小 $d_{entry}$ × 序列维度 $N/m$ × 层维度 $L_{eff}$** 三个乘性维度,所有压缩手段都落在其中一维或几维上;DeepSeek-V4.1-Flash 用"三维修正 + FP4"把全局 KV 从 V4-Flash 的约 3514 B/token 压到约 890 B/token。

$$ \text{KV 总成本} = \underbrace{d_{\text{entry}}}_{\text{条目大小}} \times \underbrace{\frac{N}{m}}_{\text{序列维度}} \times \underbrace{L_{\text{eff}}}_{\text{层维度}} $$

## 核心要点

- **为什么压缩变得关键**:Long-horizon Agent 让超长上下文成为常规工作负载。稀疏注意力已经把长序列**计算**成本显著压低,于是**持久化存储与数据搬运**成为新瓶颈:全局 KV 随 $N$ 线性增长,还要为前缀复用写入 Host 内存/SSD,并占用互联带宽
- **维度一:条目大小**(每个条目多大)
  - GQA / MQA:减少 KV 头数,多 Q 头共享一组 KV
  - [[MLA 多头潜在注意力]]:多头联合低秩压缩,DeepSeek-V3 缓存相对 MHA 约 1/57
  - FP4 量化:V4.1 对 main KV 用 MXFP4(E2M1)+ 每 16 通道 E4M3 scale,RoPE 之后再量化
- **维度二:序列长度**(每几个 token 合成一个条目,压缩比 $m$)
  - CSA(V4)取 $m=4$、HCA 取 $m=128$;CSA2(V4.1)Encoder 取 $m=2$、Decoder 取 $m=1$
  - 压缩器与 Indexer 的简化:CSA 里每个主 KV 条目由 $2m$ 个原始条目**重叠**生成并带绝对位置嵌入;CSA2 去掉重叠与绝对位置嵌入,并改为**由主 KV 投影得到 Indexer K**(不再从隐状态走独立压缩通路)
- **维度三:层维度**(哪些层真正持有全局缓存)
  - 跨层注意力(CLA):部分层直接读前层 KV
  - IndexCache:层间复用 Top-K 索引以减少 Indexer 计算
  - YOIO / CLSA:稀疏路由只算一次,跨层共享
  - HySparse:稀疏层复用稠密层的 KV
  - HISA:块级粗筛 + token 级精筛的两级索引
  - **CSA2**:同时跨层共享 main KV 与 Indexer K,并解耦"缓存共享"与"索引复用" → 只有 $|\mathcal{F}|$ 个来源层真正产生 KV
  - 这些工作的局限(原著的评价):单独复用索引省不了主 KV 存储;全网共享路由限制性能;混合设计仍保留完整注意力层;都没有同时覆盖三个维度
- **复用只能在依赖链上自上而下**:$C \to S \to \text{读出}$。索引由内容打分得到,所以"可以复用内容并连带复用地址",但"不能换内容却留着旧地址"。三种模式正是"刷新哪几类自由度"的选择:Full(全刷)、Reindex(刷地址+查询)、Reuse(只刷查询)
- **算力侧的另一半:减少需要过深层的 token 数**。V4.1 的 CED 让长 prompt 大部分位置停在第 20 层;这与 KV 压缩正交,一个压"每 token 的存储",一个压"每 token 的计算深度"
- **代价与近似**:Bounded Replay 使 Decoder 局部 KV 变成近似重建;HSI 把深层 Indexer 的搜索域限制成固定大小候选池。两者都是"训练感知"的近似(训练与推理施加相同限制),而不是纯推理期魔法
- **系统层联动**:KV 变小直接改善 PD 分离场景的 KV 传输与 concurrency(见 [[FlashMemory LSA 前瞻稀疏注意力]] 的 8×H20 数据),也会改变 PD 配比选型(见 [[PD 分离]])

## 典型数值(V4.1-Flash)

| 模块 | 层 | 项 | $m$ | 每条目字节 | 每 token 字节 |
| --- | --- | --- | --- | --- | --- |
| Encoder | 2, 8, 14 | Main KV | 2 | 288 | 432 |
| Encoder | 2, 8, 14 | Indexer K | 2 | 68 | 102 |
| Decoder | 20 | Main KV | 1 | 288 | 288 |
| Decoder | 20 | Indexer K | 1 | 68 | 68 |
| **合计** | | | | | **890** |

## 与其他概念的关系

- 缓存基础:[[wiki/concepts/推理/KV Cache]]、[[MLA 多头潜在注意力]]
- 稀疏注意力:[[DeepSeek Sparse Attention (DSA)]]、[[FlashAttention]]
- 架构实现:[[DeepSeek-V4]]、[[DeepSeek-V4.1-Flash]]、[[YOCO 解码器-解码器架构]]、[[跨层 KV 复用与索引复用]]
- 服务与系统:[[Mooncake 解耦推理架构]]、[[Mooncake 分层存储与硬件交互]]、[[PD 分离]]、[[RedKnot-MLA 离线在线复用]]
- 负载动机:[[Prefill 与 Decode]]、[[LLM 推理延迟指标]]

## 待深挖(知识缺口)

- 三个维度的联合最优:放松序列压缩换跨层复用($m$ 从 4 降到 2/1)与继续跨层共享之间是否存在更优组合
- 量化对 Indexer 打分质量的影响(Indexer K 也走 MXFP4,但精度敏感度不同)
- 长上下文的"有效 KV"估计:哪些历史条目真的会被反复命中(与缓存命中率、前缀复用策略联动)
- 各方案在 H20 上实测的 HBM 占用与 TPOT 对照(目前数字多为论文/分析推导)
