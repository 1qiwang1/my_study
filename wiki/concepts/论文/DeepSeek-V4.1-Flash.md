---
title: DeepSeek-V4.1-Flash
tags: [AI-Infra, 推理, 论文]
aliases: [DSv4.1 Flash, CED, CSA2, Causal Encoder-Decoder, 890B/token]
status: active
last_reviewed: 2026-09-17
sources:
  - raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构.md
  - raw/PDFs/2606.19348v1.pdf
---

# DeepSeek-V4.1-Flash

一句话定义:以"把 KV Cache 压缩推到极致"为设计目标的多模态 MoE(主干 552B + Engram 196B,Prefill 激活 8B / Decode 激活 16B),用 Causal Encoder-Decoder(CED)砍掉一半 prefill 算力、用 CSA2 在"条目大小 × 序列 × 层"三个维度同时压 KV,把长上下文全局 KV 做到约 890 B/token。

> 技术报告:《DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression》(HuggingFace: deepseek-ai/DeepSeek-V4.1-Flash)。本篇基于 zartbot 的模型结构精读整理。

## 核心要点

- **动机来自 Agent 负载**:Long-horizon Agent 频繁工具调用 → 超长上下文;KV 未命中时 prefill 算力开销沉重,且全局 KV 的 $O(N)$ 占用要向 HBM、Host 内存与 SSD 持久化,推高存储与搬运带宽成本。DeepSeek-V4.1-Flash 相对 V4-Flash:**运行时 KV ≈ 1/4,持久化 KV ≈ 1/8,整体性能更强**
- **CED(Causal Encoder-Decoder)**:40 层里前 20 层作 Causal Encoder,**Decoder 的全局 KV 不再由各层隐状态导出,而是从第 20 层隐状态 $H_{20}$ 经层相关投影 $W_l^{KV}, W_l^Z$ 得到**($C_l = H_{20}W_l^{KV}$)。长 prompt 的大部分位置只需过前 20 层 → prefill 复杂度从 $O(NL)$ 降到 $O(NL/2 + n_{win}\cdot L/2)$
- **Decoder SWA Bounded Replay**:Decoder 各层的局部 SWA KV 无法靠 Encoder 提前退出补齐(精确恢复需回看约 $R \approx D\cdot W = 20\times128 = 2560$ 个位置)。据 PowerAttention 的感受野衰减实验,**只重放最后 $W=128$ 个位置**,把每轮恢复压成固定开销,代价是 Local KV 近似。例 $N=32768$ 时计算量约为完整 prefill 的 **50.2%**
- **CSA2 的三个压缩维度**(乘性关系,见 [[长上下文 KV Cache 压缩]]):
  - 条目大小:$512$ 维 KV latent 全局共享(GQA 思路的极致)
  - 序列:Encoder 用压缩比 $m=2$,Decoder 用 $m=1$(保留逐 token 可寻址性)
  - **层:只在 4 个来源层真正存全局 KV**(`kv_source_layers=[2,8,14,20]`),索引来源层 `[2,8,14,20,24,28,32,36]`
- **CSA2 三种模式**(层维复用的执行语义):
  - **Full**:自算 Main KV + Indexer K,跑 Indexer 产出 Top-K
  - **Reindex**:复用 Main KV / Indexer K,只重算自己的 Indexer Q 与 Top-K
  - **Reuse**:Main KV 与 Top-K 全复用,**只改 Q**
  - Encoder 结构 = 2 层 SWA + 3 个 `1×Full + 5×Reuse` 的 Encoder Block;Decoder = Full Mode Block(layer 20) + 4 个 Reindex Mode Block
- **HSI(分层稀疏 Indexer)**:Decoder 中第一个 Full 层在打全量分时顺带做**块级最大分归约**(`amax` 实现 $g_r(t)=\max_{j\in B_r}s(t,j)$),选出 `candidate_topk_blocks=2048` 块 × `block_size=8` = **16384 个候选位置**构成 Candidate Pool;后续 Reindex 层只在该池内选 Top-512。最后一块强制入选(含最新可见位置的块分数置 $+\infty$),避免最新 token 被挤出;取块最大值而非均值池化是为了不稀释峰值
- **HSI 是后训练引入的、训练感知的限制**:预训练(64K→1M)阶段不含 HSI,后训练才引入,训练与推理施加完全相同的候选限制。报告未公开具体损失,合理猜测是任务损失 + Indexer 蒸馏(DSA 式 KL,对主注意力分布做 stop-gradient)
- **FP4 Main KV Cache**:OCP **MXFP4(E2M1)**,每 16 通道共享一个 E4M3 缩放因子,**省掉第二级全局缩放**——理由是可表示最大幅值 $448\times6=2688$ 远高于上界(RMSNorm 后 512 维潜变量 L2 范数 $\le\sqrt{512}$,各通道绝对值上界约 22.6,训练观测最大值约 10)。**在 RoPE 之后量化**;SWA 的 KV 对量化敏感仍保留 FP8。相对 V4 的 FP8 Main KV,HBM 与卸载到 SSD 的占用都接近减半
- **统一注意力配置**:64 Q 头,共享 512 维 KV latent(RoPE 64 + NoPE 448),Q 低秩 1280,输出投影 8 组×秩 1024,SWA 窗口 128,`index_topk=512`,RoPE `original_seq_len=65536` × `rope_factor=16` = 1M
- **配套组件**:
  - **Single-Pass mHC**:4 条残差流,残差混合矩阵用 20 次 Sinkhorn 迭代约束为近似双随机矩阵;把输入混合系数挪到"前一个块产生"以消除数据依赖,便于 kernel 融合(见 [[mHC 流形约束超连接]])
  - **Engram**(约 196B 条件记忆):第 1、14 层注入,2/3/4-gram 哈希查表,每阶 8 头、总嵌入维 2048,表约 16M 条目(表大小取互异素数),FP8 表与投影;推理时按确定性寻址用后台 RDMA 从主机内存预取
  - **DSpark**(推测解码):3 个 SWA-128 草稿 block(每层 Top-3/128 路由专家的更小 MoE),读主干 37/38/39 层入口四流均值,一次并行算 5 个草稿位置,Markov 头建模草稿间依赖、confidence 头决定验证长度
  - **视觉分支**:32 层 ViT、dim 1024、patch 14,3×3 pixel-unshuffle 使 token 数降到 1/9,两层 MLP 映射到 5120 维;单图 ≤1024 visual token;MoE 用**按模态各自维护的逐专家校正偏置**做无辅助损失负载均衡
- **KV 成本的架构视角**(原作者的分析框架):把一层 CSA2 当作一台小计算机——Main Q 与 SWA KV 是"新取操作数"(永不入共享 Cache),Main KV / Indexer K / TopK 是"可缓存状态",MoE/FFN 是大容量后端。于是 Full = 缓存填充(write-allocate)、Reindex = 数据命中但地址重算、Reuse = 全命中;三种模式对应三个刷新率:**内容 ×4、地址 ×8、查询 ×40**

## 890 B/token 的推导

单条目字节数 $b(D,G)=D\cdot\tfrac12 + \tfrac{D}{G}$(FP4 载荷 + 缩放元数据):

- Main KV:$D_{kv}=512, G=16 \Rightarrow 256+32=\mathbf{288\ B}$
- Indexer K:$D_{idx}=128, G=32 \Rightarrow 64+4=\mathbf{68\ B}$

$\sum_{\ell\in\mathcal{F}} 1/m_\ell = \tfrac12\times3 + 1 = 2.5$,故 Main KV $=2.5\times288=720$ B、Indexer K $=2.5\times68=170$ B,**合计 890 B/token**。

相对 V4-Flash(3514 B/token)的收益拆解:

| 步骤 | 变化 | B/token | 因子 |
| --- | --- | --- | --- |
| V4-Flash 基线 | 41 层独立(21×CSA $r{=}4$ + 20×HCA $r{=}128$) | 3514 | — |
| + 跨层复用 | 坍缩为 4 个存储来源 | 652 | ÷5.39 |
| − 放松序列压缩 | Encoder $r{=}2$ / Decoder $r{=}1$ | 1630 | ×2.5 |
| + FP4 Main KV | 584 B → 288 B/条目 | 890 | ÷1.83 |
| **净效果** | | **890** | **÷3.95** |

## 与其他概念的关系

- 前代:[[DeepSeek-V4]](CSA+HCA 混合)、[[DeepSeek Sparse Attention (DSA)]](V3.2 的稀疏注意力)
- 架构血脉:[[YOCO 解码器-解码器架构]](CED 的思想来源)、[[跨层 KV 复用与索引复用]](CLA/IndexCache/CLSA/HySparse/HISA 谱系)
- 组件:[[mHC 流形约束超连接]]、[[MLA 多头潜在注意力]]
- 压缩框架:[[长上下文 KV Cache 压缩]]、[[wiki/concepts/推理/KV Cache]]
- 服务侧:[[RedKnot-MLA 离线在线复用]]、[[FlashMemory LSA 前瞻稀疏注意力]]

## 待深挖(知识缺口)

- HSI 后训练的具体损失形式与 Indexer 监督支持集(报告未公开)
- Reuse 层"仅改 Q"对表达能力的影响边界:凸包顶点不可移、召回上限受 Top-K 约束(原著第三节给了指数倾斜(exponential tilting)的可达性论证,值得单独深挖)
- Reuse 的可达分布族由 $C_A$ 决定,是否存在"可学习的 Q 感知 KV 空间映射"把跨层 KV 缝回去(原著提出的猜想)
- Bounded Replay 的近似对质量的实际影响量级;SWA 有效感受野的实测标定
