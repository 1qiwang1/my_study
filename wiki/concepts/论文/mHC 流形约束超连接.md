---
title: mHC 流形约束超连接
tags: [AI-Infra, 训练, 论文]
aliases: [mHC, Manifold-Constrained Hyper-Connections, 超连接, HC, 残差流]
status: active
last_reviewed: 2026-09-28
sources:
  - raw/PDFs/2512.24880v2.pdf
  - raw/PDFs/2607.20145v3.pdf
  - raw/PDFs/2609.05309v1.pdf
  - raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构.md
  - output/论文精读/mHC-论文精读-2026-09-20.md
  - output/论文精读/mHC残差流剖析-论文精读-2026-09-21.md
  - https://arxiv.org/abs/2609.05309
---

# mHC 流形约束超连接

一句话定义:把 Hyper-Connections 拓宽的残差通路投影到特定流形上,以**恢复残差连接的恒等映射性质**,从而在大规模训练中既拿到多残差流带来的表达力,又避免训练不稳定与显存访问开销。

## 核心要点

- **要解决的问题**:传统残差连接 $x_{l+1}=x_l+\mathcal{F}_l(x_l)$ 的恒等映射是深层网络可训练的基础。Hyper-Connections(HC)把残差流从 1 条拓宽到 $n$ 条并多样化连接模式,性能有收益,但**破坏了恒等映射**,导致训练严重不稳定、可扩展性受限,且引入显存访问开销
- **解法**:对 HC 的残差连接空间施加流形约束(Res/Pre/Post 三个映射分别投影),把混合矩阵约束在稳定族内。DeepSeek-V4.1-Flash 的具体做法是**用 20 次 Sinkhorn 迭代把残差混合矩阵约束为近似双随机矩阵**
- **形式化**(每个 token 维护 $n\times d$ 的多流状态,系数由当前状态预测):

$$ X_{l+1}=B_lX_l+C_l\mathcal F_l(A_lX_l),\qquad (A_l,B_l,C_l)=\mathcal H(X_l) $$

- **Single-Pass 变体**:$A_l,B_l,C_l$ 依赖 $X_l$ 会造成数据依赖、阻碍 kernel 融合;把输入混合系数**挪到前一个块产生**即消除依赖:

$$ X_{l+1}=B_lX_l+C_l\mathcal F_l(A_{l-1}X_l),\qquad (A_l,B_l,C_l)=\mathcal H(X_l) $$

- **配置**:V4.1-Flash 取 $n=4$(`hc_mult=4`),每个 token 维持 4 条 5120 维残差流
- **训练收益**:在规模化训练中给出可测的性能提升与更好的可扩展性,是 V4/V4.1 架构改造三件套之一(另两件是 CSA/HCA 混合注意力与 Muon)

## 原始论文要点(arXiv:2512.24880v2,详见 [[mHC-论文精读-2026-09-20|output/论文精读/mHC-论文精读-2026-09-20.md]])

- **流形选择**:$\mathcal{H}^{res}$ 投影到 **Birkhoff 多面体**(双随机矩阵),三条性质:谱范数 $\leq 1$(非扩张)、对矩阵乘法封闭(任意深度复合仍稳定)、是置换矩阵凸包(残差混合 = 置换的凸组合);$n=1$ 时退化为标准恒等映射。$\mathcal{H}^{pre}=\sigma(\cdot)\in(0,1)$、$\mathcal{H}^{post}=2\sigma(\cdot)\in(0,2)$ 实现非负约束(论文式 6–8)
- **不稳定实证(27B)**:HC 复合映射 Amax Gain 峰值约 **3000**,mHC 约束后最大约 **1.6**(降三个数量级);HC 在约 12k 步出现 loss 突增(论文图 2、3、7)
- **性能(27B,论文表 4)**:mHC 相对 Baseline 最终 loss 降 0.021;相对 HC 在 BBH **+2.1**、DROP **+2.3**,8 项基准中 7 项超 Baseline(MATH 26.0 略低于 HC 26.4)
- **系统开销(论文 §4.3)**:$n=4$ 时端到端额外训练时间开销 **6.7%**。手段:RMSNorm 除法后移 + kernel fusion(应用 kernel 读 $(3n+1)C\to(n+1)C$、写 $3nC\to nC$)、TileLang 实现、SK 20 次迭代单 kernel 化、选择性重算(最优块 $L_r^{*}\approx\sqrt{nL/(n+2)}$,与 PP stage 边界对齐)、DualPipe 扩展(MLP $\mathcal{F}_{post,res}$ 走高优先级计算流,attention 禁用 persistent kernel 保证通信可抢占)
- **通信代价(论文 §3.2)**:残差流 ×n 使 PP stage 边界 P2P 通信量变为 **n 倍**;HC/mHC 的单层残差维护访存为 $(5n+1)C+n^2+2n$ 读(标准残差仅 $2C$)

## 实证:训练后的模型真的用满了 4 条流吗?

arXiv:2609.05309v1（Huawei，2026-09-04）对 **DeepSeek-V4-Flash 0731 checkpoint**（43 层 / 284B 总参 / 13B 激活 / 隐藏维 4096 / $n=4$ / 插桩 **86 个位点** = 43 层 × {attention, MoE-FFN}）做了真前向剖析。详见 [[output/论文精读/mHC残差流剖析-论文精读-2026-09-21|output/论文精读/mHC残差流剖析-论文精读-2026-09-21.md]]，方法论见 [[wiki/concepts/Transformer 模型/残差流利用率诊断与干预]]。

> 注意:该文测的是 **V4-Flash（隐藏维 4096）**,而上面「核心要点」里的 V4.1-Flash 是 **4 条 5120 维**流;两者维度不同,论文未说明二者关系。

**结构诊断（§4.2–§4.4、表 3）**

- **路由窄但随深度重组**:有效流数 $n_{\mathrm{eff}}$ 读 **1.998** / 写 **1.775**（约 2 条流,不是 4 条）;胜者一致性读 **0.871** / 写 **0.905**。但 62.5% 的相邻层对保持同一胜者 → 主导流在深度边界切换:层 0–21 由**流 0/1** 主导（44 位点中 32 个）,层 22–42 由**流 2/3** 主导（42 位点中 36 个）。**四条流都曾在某处当过主导流。**
- **路由宽度随深度变化,主要由写映射驱动**:写 $n_{\mathrm{eff}}$ 1.467 → 2.098（层 0–21 → 22–42）,读几乎不变（1.971 → 2.025）。读写胜者在 **38.4%** 的位点上不同 → 子层不必把输出写回它读取的那条流。
- **表示不塌缩**（§4.3、图 6）:第 0 层流间余弦 = 1.0,第 1 层起降到 **0.235–0.564**（均值 0.404）,且逐对异质（流 0–3 为 0.288、流 1–2 为 0.560）。**路由集中 ≠ 表示冗余。**
- **混合集中在浅层**（§4.4、图 7）:恒等偏离度 $\delta$ 全网均值 0.028;层 0–21 为 **0.046**,层 22–42 降到 **0.009**;层 23–42 的 40 个位点中 **32 个 $\delta<0.01$**。层 22 有最后一次 attention 侧尖峰。
- **高混合位点在两类子层中位置不同**（附录 B、图 9/10）:attention 在层 1–2、9、11、22;FFN 在层 0–1、13;层 23 起两者都近恒等。

**干预落判（§4.5、表 1/表 2。基线 C4 PPL **11.1587**,六任务零样本均分 **84.22%**,全程不重训练）**

| 干预 | Δ PPL | Δ 六任务均分 | 判定 |
| --- | --- | --- | --- |
| 保尺度 top-3 路由（读/写） | +2.4% / +2.7% | −0.38 / −0.05 pp | 每 token 最小那条路由**可删** |
| 保尺度 top-2 路由（读/写） | +12.1% / +14.0% | −2.92 / −6.59 pp | 第三条**不可删**;写映射的跌幅主要来自 **GSM8K 95.75 → 58.15** |
| 层 22–42 混合器 → $\bm I_4$ | **+1.9%** | **+0.04 pp** | 后段混合**功能上近乎免费可删**,可省其 Sinkhorn–Knopp 迭代 |
| 层 0–21 混合器 → $\bm I_4$ | **+41.4%** | −3.28 pp（全层口径） | 浅层混合**关键** |
| 全部层混合器 → $\bm I_4$ | +42.3% | −3.28 pp | — |
| 层 0–21 混合器 → C4 均值（Token mean） | **+0.2%**（11.1832） | −0.25 pp（83.98%） | 浅层价值在**位点特异的静态结构**,不在 token 条件化 |

**结论**【论文结论,§4.5 末 + §6】:该模型只兑现了四流 mHC 的**部分**灵活性,呈**结构化利用不足**（structured under-utilization）,而非均匀参与、也非完全塌缩。**架构宽度不决定有效多流容量,兑现程度取决于训练学到的、按组件与深度分化的组织方式。**

**对本卡「系统开销」一节的直接影响**【推断】:

- 43 层中后 21 层（约一半深度）的 **SK 20 次迭代在推理侧近乎免费可删** → 这是把 $n=4$ 的 **6.7%** 端到端开销往下压的一条有实测支撑的路径,并给 [[wiki/concepts/论文/DualPipe 流水线调度|DualPipe]] 的通信-计算重叠腾出 SM。**训练侧是否同样成立论文未说明。**
- **PP stage 边界的 $n$ 倍 P2P 无法靠静态降流数削减**:top-2 会显著掉点,且最低负载流**随位点变化**（附录 A.2、图 8:四条流都曾是某位点的最弱者）→ 不存在可全网删除的固定流。

## 昇腾侧的 kernel 化代价与收益(SLAI T-Rex §2.3.3 / §4.2,一手)

mHC 论文自报「$n=4$ 时端到端额外训练时间开销 **6.7%**」是在 CUDA/TileLang 路线上测的。SLAI T-Rex 首次在**非 CUDA(SIMD)平台**上把 mHC 路径 kernel 化,给出四条互补证据:

**① mHC 不是单个融合算子,而是一组 stage 边界。** 论文表 3 列出五个 AscendC kernel 及各自保持的数学契约:`WindMhcPostPart`(post 加权展开 $y^{\text{post}}[t,n,d]=x[t,d]h^{\text{post}}[t,n]+b_2[t,n,d]$)、`wind_rms_norm_without_weight`(前向/反向)、`WindHcPreBmmForward/Backward`(pre-BMM 收缩 $y[t,d]=\sum_{n=0}^{N-1}h^{\text{pre}}[t,n]x[t,n,d]$,$N=4$)。共同硬件契约是**二维 $T$–$D$ tiling**($T=BS$ 行跨核切分,$D$ 切成 **512 B 对齐块**界定 UB 驻留与 MTE 粒度)+ Brcb 广播权重 + MTE2/VEC/MTE3 三相流水 ping-pong。**$N=4$ 与 DeepSeek 侧 `hc_mult=4` 一致,pre-projection 含 Sinkhorn 步也一致**——两处独立实现互相印证了结构描述。

**② 实测模块级加速(表 8,GBS=1024)**:pre-projection **3.03×**(1.287→0.425 s,trace 记录 14336→8064)、pre-BMM 反向 1.88×(1.913→1.019 s)、post-projection **2.74×**(1.710→0.624 s,WindMhcPostPart 是单一最大贡献者,合计 0.313 s)。**post-projection 反向本轮未融合,明确留作 future work。**

**③ 基底切换的净贡献(表 9,单算子级)**:weight-free RMSNorm 与 pre-BMM 收缩原本是**通用 Triton kernel**,重写进 AscendC 后前向 2307→309 µs(**7.48×**)、后向 3318→439 µs(**7.55×**)——主因是 block 数从 4096 降到 48(每核处理多行);pre-BMM 前向 160→76 µs(2.10×)、后向 510→270 µs(1.89×),而 **AIV vector-compute ratio 从 0.17→0.86、0.14→0.47**,即从搬运受限转为向量计算受限。这组数字与 AuraKernel 进一步调优后的 11.90×/3.42× **是不同 shape、不同基线,论文自己警告不可叠加**。

**④ 一条与 6.7% 相对的负面证据**:SLAI T-Rex §2.1 把昇腾上的**碎片化 kernel 长尾直接归因于 V4 引入的新架构组件(点名 mHC 超连接)**——「These kernels have very short execution times, where the fixed costs of kernel launch and scheduling can no longer be effectively amortized」。mHC pre-projection stage 每步被调用 **896 forward + 448 backward** 次,其 Python 实现里过早的 `x.float()` 造成全 stage FP32 往返,而该 stage 是 MTE2 受限(vector ratio ≈0.06 vs MTE2 ≈0.87),把整链提到 FP32 **恰好翻倍了界定它的量**;改为按 BF16 穿越全局内存后,Cast 前向 241→8 ms、反向 172→6 ms(合并约移除 **400 ms** cast 流量)。

**解读【推断】**:6.7% 这个开销数字**高度依赖平台的 kernel 融合能力与前端 dtype 卫生**。在 CUDA 上有成熟融合生态时它看起来温和;在 kernel launch 与调度固定成本更高、且模型侧 Python 实现容易留下全 stage dtype 提升的平台,同样的 $n\times d$ 多流结构会放大成显著的长尾。这意味着 mHC 的开销评估应当**按平台分别报告**,而不是引用单一百分比。

## 与其他概念的关系

- 使用方:[[DeepSeek-V4]]、[[DeepSeek-V4.1-Flash]](Single-Pass mHC)
- 上游背景:[[激活重计算]](同为"用结构换训练稳定性/显存"的思路)、[[分布式训练进程组]]
- 相关组件:[[MLA 多头潜在注意力]]、[[MTP 多 token 预测]]、[[DualPipe 流水线调度]](mHC 扩展其调度以重叠 n 倍 PP 通信与重算)
- 分析方法:[[wiki/concepts/Transformer 模型/残差流利用率诊断与干预]](剖析本架构的容量兑现率)
- 昇腾 kernel 化:[[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]]、精读 [[output/论文精读/SLAI-T-Rex-论文精读-2026-09-28]]、[[wiki/concepts/论文/AuraKernel 运筹引导算子优化]]

## 待深挖(知识缺口)

- ~~Res/Pre/Post 三个投影各自约束到哪个流形的完整定义与消融~~(已解决:见上「原始论文要点」;仍缺各约束组件的消融数据,论文表 1 只消融了 HC 三映射)
- Sinkhorn 迭代次数(20)与投影精度/开销的权衡曲线;近似双随机导致的反向增益偏差(单层略偏离 1)对更深模型的影响
- Single-Pass 挪动系数的近似误差与"融合 kernel 省下的读写"的定量对照
- 后段残差混合收益小是否随模型规模/数据变化（**仍未解决**:arXiv:2609.05309v1 只测了 DeepSeek-V4-Flash 的 0731 单个 checkpoint、单一 C4 语料、六个零样本任务）;~~是否可以把四流收缩为动态 2 流~~（**已否定**:该文表 1/表 2 显示 top-2 路由使 PPL 升 12.1–14.0%、GSM8K 从 95.75 崩到 58.15,且图 8/附录 A.2 显示最低负载流随位点变化、四条流都曾是某位点最弱者 → 不存在可全网静态删除的流,只能做 per-site 自适应）
- 与 DeepSeek-V4.1-Flash 具体实现的差异(其 n-gram/Engram 侧改动是否影响残差流使用模式)
