---
title: 跨层 KV 复用与索引复用
tags: [AI-Infra, 推理, 论文]
aliases: [CLA, Cross-Layer Attention, IndexCache, HySparse, HISA, 跨层注意力]
status: active
last_reviewed: 2026-09-26
sources:
  - raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构.md
  - raw/PDFs/2606.06467v1.pdf
  - raw/PDFs/2606.19348v1.pdf
  - output/论文精读/CLSA-论文精读-2026-09-26.md
---

# 跨层 KV 复用与索引复用

一句话定义:在**层维度**上省 KV 与省索引计算的一组设计——让部分层不产生自己的缓存/选择结果,而是读取前面层已经算好的 Main KV、Indexer K 或 Top-K 索引。

## 核心要点

- **谱系与各自缺口**(原著逐条点评):

| 方法 | 做法 | 省了什么 | 缺口 |
| --- | --- | --- | --- |
| Cross-Layer Attention (CLA) | 部分注意力层直接读前面层产生的 KV | KV 存储 | 各层仍算自己的注意力,**算力不省** |
| IndexCache | 层间复用 Top-K 索引 | Indexer 运行次数 | 主 KV 仍按层保存,**存储不省** |
| YOIO / CLSA | 复用 YOCO 结构 + 全网只算一次稀疏路由 | 一半 KV + 路由开销(解码路由项从逐层 $\eta LN$ → 全局一次 $\eta N$) | 多层共用一次选出的 Top-K 对质量的影响:一手实测(4B/128K,$W_2=2048$)近无损(CE 差 ≤0.006),合法性系于跨层打分经验相似性 + 蒸馏共识;但 WinoGrande 唯一明显回落(0.616<0.630,论文未解释),且固定预算无任务自适应。详见 [[CLSA 跨层稀疏注意力]] |
| HySparse | 稀疏层复用稠密层 KV | 稀疏层的 KV | 仍需完整注意力层(算力与显存代价) |
| HISA | 块级粗筛 + token 级精筛两级索引 | Indexer 打分次数 | 每层都要重做块池化打分 |
| **CSA2**(DeepSeek-V4.1) | 跨层共享 main KV 与 Indexer K + 复用 Top-K,并把"缓存共享"与"索引复用"**解耦** | 三个维度同时压 | 需要训练感知的约束(HSI) |

- **CSA2 把复用拆成三种模式**,区别在"Main KV / Indexer K / Top-K 索引"各自是新算还是复用:

| 模式 | Main KV | Indexer K | Top-K indices | 说明 |
| --- | --- | --- | --- | --- |
| Full | 写(fill) | 写(fill) | 写(compute) | 完整 CSA2 通路 |
| Reindex | 读(hit) | 读(hit) | 写(recompute) | 稀疏选择可跨层变化 |
| Reuse | 读(hit) | 不访问 | 读(hit) | 只改 Q,最接近纯 load |

- **典型的层间排布**:Encoder 每个 6 层块 = `1×Full + 5×Reuse`;Decoder = 第一个 Full Mode Block(如 layer 20)+ 4 个 Reindex Mode Block。全局 KV 来源层 $\mathcal{F}=\{2,8,14,20\}$,索引来源层含 $\{24,28,32,36\}$
- **HSI(分层稀疏 Indexer)**:Decoder 的第一个 Full 层在打全量分时顺带做块级最大分归约,选出至多 2048 个块(每块 8 个位置)构成 **16384 个候选位置**的 Candidate Pool;后续 Reindex 层只在该池内选 Top-512 → 深层 Indexer 的每查询成本从"随上下文线性"变为"常数"。**仅在解码器使用**,且在**后训练阶段**引入(训练与推理施加同样的限制)
- **为什么"取块最大值"而不是均值**:均值池化会稀释峰值;块最大值对"块里有一个高相关 token"更鲁棒
- **单入口依赖链决定复用方向**:$\text{内容 }C \to \text{地址 }S \to \text{读出}$。索引由内容打分得到,所以可以"复用内容并连带复用地址",也可以"复用内容但重选地址",**不能"换内容却保留旧地址"**
- **数学视角**:Reuse 层把内容与选择冻结后,输出是固定字典的凸组合 $o(q)=\sum_j p_j(q)c_j \in \operatorname{conv}\{c_j\}$;改写 $q$ 等价于对基线分布做**指数倾斜** $p_j \propto p_j^\ast e^{t_j}$,可达倾斜集合为 $\operatorname{col}(C_A)$,维数 $\le\min(d,|A|)$(V4.1 中 $d=512 < |A| = 512+128=640$)。表达缺口正好是"召回上限(池外内容够不着)、顶点不可移、倾斜几何不可换"三件事
- **代价**:HSI 与 Bounded Replay 都是**近似**,需要训练期就对齐推理期限制,否则会出现训推分布不一致

## 与其他概念的关系

- 采用者:[[DeepSeek-V4.1-Flash]](CSA2 + HSI)、[[DeepSeek-V4]](CSA/HCA)
- 架构血脉:[[YOCO 解码器-解码器架构]]
- 一手精读的共享索引方案:[[CLSA 跨层稀疏注意力]](arXiv:2606.06467)
- 框架:[[长上下文 KV Cache 压缩]]、[[wiki/concepts/推理/KV Cache]]
- 稀疏检索:[[DeepSeek Sparse Attention (DSA)]]

## 待深挖(知识缺口)

- HSI 候选池大小的选取(2048×8=16384)对质量/成本的敏感度
- Reindex 与 Reuse 的最优层数配比是否随任务类型漂移(长链推理 vs 检索问答)
- 跨层复用与 KV 量化/offload 的交互(被复用的 KV 是否更适合走低精度)
