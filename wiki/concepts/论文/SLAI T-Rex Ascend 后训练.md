---
title: SLAI T-Rex Ascend 后训练
tags: [AI-Infra, 训练, 论文]
aliases: [SLAI, T-Rex, Ascend SuperPOD, 昇腾训练平台, MFU]
status: active
last_reviewed: 2026-09-28
sources:
  - raw/PDFs/2607.20145v3.pdf
  - https://arxiv.org/abs/2607.20145
  - output/论文精读/SLAI-T-Rex-论文精读-2026-09-28.md
---

# SLAI T-Rex Ascend 后训练

一句话定义:面向万亿参数 MoE 的**全参后训练**集成框架——在 Ascend SuperPOD 上做全栈优化(模型级并行、计算-通信编排、底层 kernel),并结合"求解器可验证"的持续预训练(CPT)与监督微调(SFT)做运筹学(OR)领域特化。

> 2026-09-28 完成逐节精读:详见 [[output/论文精读/SLAI-T-Rex-论文精读-2026-09-28]](75 页全文,11 张原图 + 18 个一手表格 + 16 个公式)。本卡已从摘要级转述升级为**一手章节/表号/数字**。

## 核心要点

- **要解决的问题**:万亿参数稀疏 MoE 的全参后训练,在显存管理、通信编排、训练稳定性、kernel 效率四方面都很难;目标负载是 **DeepSeek-V4 家族**——Pro(1.6T)用于系统优化与放大验证,Flash 用于开发与剖析 OR 工作流(§1 分工约定)
- **动机缺口**:大规模 MoE 后训练几乎全绑在 CUDA(SIMT)或 TPU(脉动阵列)基础设施上,**SIMD 加速器上的万亿级全参后训练"相对未被探索"**;同时 LLM-for-OR 工作偏 agentic 系统设计,领域训练不足(§1)
- **分层优化框架**(§2.2、图 3):Parallel Execution Strategy(VPP / DualPipe / ETP / Zero-Bubble PP)→ Kernel Optimization(AuraKernel + Proactive Operator-Chain Fusion)→ Hardware Affinity(Memory Subsystem / **Interconnect Fabric: Hierarchical Ring AllReduce (HCCL)、RDMA PCIe Direct Post** / Compute Substrate)
- **延迟分解式**(§2.1):$T_{\text{step}} = T_{\text{comp}} + T^{\text{non-overlapped}}_{\text{comm}} + T_{\text{bubble}} + T_{\text{idle}}$;实测(图 2b)**Computing 41% / 未重叠通信 38% / 流水线 bubble 7% / NPU 空闲 15%**
- **通信归因(表 1)**:通信占总设备 kernel 时间 **52.2%(40.76 s)**,其中 TP+DP 归约类 48.4% > PP 点对点 36.7% > **EP AllToAllV 仅 14.5%** → 详见 [[wiki/concepts/通信/MoE 训练通信瓶颈归因]]
- **MFU 阶梯(DeepSeek-V4-Pro 1.6T, Ascend SuperPOD)**:开源 recipe 11.67% → 优化并行 25.80% → NPU-CPU 协同 27.00% → kernel 优化 **34.22%**,相比开源基线 **2.93×**(图 1a)。**归因:并行/通信编排 +14.13 pp、NPU-CPU 协同 +1.20 pp、kernel +7.22 pp——最大一块来自并行结构而非 kernel**
- **并行配方(§2.2)**:单卡 64 GB 约束下 attention **TP=2**、MoE **ETP=1**(Megatron-LM 的 Parallel Folding,ETP 折进 EP 后「the separate ETP collectives are eliminated」)、**PP=8 用 VPP 而非 DualPipeV**(两条理由:双 chunk 驻留装不下,VPP 下峰值预留显存已 51.7–54.6 GB;且 A2A 只占通信 14.5%,DualPipe 的重叠目标不是瓶颈)
- **MoE 派发调度(图 5)**:per-expert split sizes 需回 host 才能确定 → `before_ep_alltoall` 处约 **393 µs 阻塞 D2H 同步**;解法是把**与路由无关的共享专家 forward 前移**填满该同步区间
- **双缓冲 swap optimizer(§2.2)**:$\text{swap\_numel}=N_{\text{swap}}/\text{swap\_optimizer\_times}$ 切 chunk,融合 AdamW 更新当前块时预取下一块、异步写回上一块(swap-in/swap-out 专用 stream),把 H2D/D2H 移出关键路径;省下的显存换更大 micro-batch → 减少重计算与 bubble
- **kernel 瓶颈(§2.1 表 2、§2.3.1 图 6)**:单步 206,503 个计算 kernel、39.84 s 设备侧时长;SparseAttnSharedkvGrad 占 **16.86%**(图 6a 口径 16.33%)居首,稀疏注意力族约占非通信 kernel 时间**四分之一,超过 MatMulV3 + GroupedMatmul 之和**;这些核**内存与控制受限**(AIV vector-compute ratio ≈9.5%),而 GroupedMatmul 是 CUBE 近饱和(>90%)、MatMulV3 是操作数载入受限(MTE2 96.3% ≫ MAC 52.5%)
- **长尾碎片化**:non-matmul eager 算子占 **91.3% 的 launch 但只占 66.7% 时长**;**58.0% 的 launch <20 µs 却只贡献 2.2% 时长**;Cast 被调 40,063 次、平均 55 µs、占 6.02% 而 vector-compute 利用率仅 ≈1.7%。论文把这条长尾**归因于 V4 引入的新架构组件(点名 mHC)**使 kernel 太短、launch 固定成本无法摊薄
- **两条 kernel 路径**:heavy-head 交给 [[wiki/concepts/论文/AuraKernel 运筹引导算子优化]](OR 求 tiling 初值 + harness + K-Search + 技能蒸馏);碎片长尾交给**算子链融合与重写**(§2.3.3)——三条硬件规则:中间张量留 UB、接口返回整行/整级输出使 autograd scatter 链根本不被生成、dtype 迁移按 stage 数值契约而非前端保守继承
- **融合实测(§4.2 表 8)**:mHC pre-projection **3.03×**(1.287→0.425 s,trace 记录 14336→8064)、pre-BMM 反向 1.88×、post-projection 2.74×、Limited SwiGLU 前向 **8.86×**(1.480→0.167 s)、反向 3.27×(含路由梯度链 805→246 ms)、RoPE 前向 2.33×/反向 **3.54×**(记录 15744→2176)
- **Triton→AscendC 基底切换净贡献(表 9)**:RMSNorm 前向 2307→309 µs(**7.48×**)、后向 3318→439 µs(**7.55×**)——主因是 block 数从 4096 降到 48;pre-BMM 前向 2.10×、后向 1.89×,而 AIV vector ratio 从 0.17→0.86、0.14→0.47(从搬运受限转为计算受限)。**论文明确警告这组数字与 AuraKernel 的 11.90×/3.42× 是不同 shape 上的不同基线,不可叠加**
- **混合精度数据流(§2.3.3)**:mHC pre-projection 里过早的 `x.float()` 造成全 stage FP32 往返,而该 stage 是 MTE2 受限(vector ratio ≈0.06 vs MTE2 ≈0.87)、每步 896 forward + 448 backward 调用;改为**按 BF16 穿越全局内存、在 vector 核内转 FP32**,Cast 前向 241→8 ms、反向 172→6 ms(合并约移除 **400 ms** cast 流量),另有 157 ms 来自一个被加宽的 backward Mul
- **领域特化(OR)**:CPT + SFT 数据管线,把收集的领域资源与**求解器验证过的合成优化文档**结合,产出四类任务、三种问题表示(DP/DT/DPS)共 **10K 高质量 SFT 样本**(清洗后 Clean-CoT 导出 8,881);CPT 语料池约 100K OR 样本,混合为「领域主导 ~75% OR + 数学/代码/通用英文」
- **效果**:以 DeepSeek-V4-Flash 为主实验平台,特化后平均分 **71.81%**,分别高出 GPT-5.4-Mini 与原版 V4-Flash **3.98 / 11.27 pp**(表 15);同一工作流用到 V4-Pro 上把平均 OR 分从 70.16% 提到 **77.33%**(表 16),完成万亿参数级别的放大验证
- **CPT/SFT 分工的一手证据(表 12,匹配条件:同 10K 样本、220 迭代、峰值 lr 5e-6、GBS 128、seq 8192)**:SFT 单独已把 B4O-ORGEval 从 34.26→48.73,CPT 初始化再加 **+10.66 pp 至 59.39**(ORGEval 增益最大),B4O-Feasible +5.29 pp → CPT 提供的是**结构建模先验**,SFT 提供任务监督
- **一条重要负结果(§4.4 表 10)**:SFT 数据从 10K 扩到 50K **不单调**——OptiBench 从 62.67 掉到 58.68,NL4OPT 仍低于基线;团队因此**放弃扩到 100K、回到 10K 做契约感知清洗**,Clean-CoT 相对未清洗 10K 提升 NL4OPT +5.27 pp
- **稳定性(§4.3 图 20)**:8 节点 / **128 张 Ascend 910C**,50K 数据、GBS=128、MBS=1、SEQ_LEN=8192、800 步,**skipped 0 / NaN 0**,最终 lm loss ≈0.079、mtp_1 ≈0.093
- **训练配方(附录 B 表 18/19)**:CPT——seq **65,536**、GBS 128、MTP 启用、AdamW 峰值 lr 1e-6 cosine/warmup 20%、**TP=1/PP=1/CP=16/EP=32** + FSDP 式分片(reshard-after-forward)、全量激活重计算、swap optimizer;SFT——seq 8,192、峰值 lr 5e-6、wd 1e-2、clip 1.0、**TP=1/PP=4/CP=1(Ulysses)/EP=32** + 序列并行
- **意义**:说明昇腾超节点可以承载 DeepSeek-V4 级别的全参继续训练/微调,并把"训练平台效率"与"领域后训练效果"连成一条链

## 必须带上的引用限定

- **MFU 口径论文通篇未说明**(是否计入激活重计算 FLOPs、是否按 MoE 稀疏折算、是否含 MTP 头)。对 1.6T MoE + 全量重计算的负载,这些选择可造成数倍差异 → **34.22% 在口径澄清前不应与任何 GPU MFU 直接比较**
- 基线是「open-sourced recipe」而非 tuned baseline,2.93× 的分子分母都不可审计
- **Pro 训练实际用的卡数/节点数、绝对吞吐(tokens/s、step time)论文未给**;128 卡只是 Flash 稳定性运行
- 表 15 的对外比较**未做参数量对齐**(图 1b 题注自陈「smaller disclosed activated-parameter budget」),解码预算与模型版本也未说明
- **5-shot B4O-Feasible 低于基线**(78.20 → 73.55/74.78),管线在少样本可执行性上没赢;Pro 侧 SFT-only 的 LiveCodeBench(72.00)**高于**完整 CPT+SFT(67.00)
- 论文内部有四处口径不一致(16.86% vs 16.33%、7.4× vs 6.4×、222 ms vs 241 ms、401 µs vs 1797 µs),另加图 21 读数与正文方向矛盾,详见精读文档「图文核验记录」

## 与其他概念的关系

- 目标模型:[[DeepSeek-V4]]、[[DeepSeek-V4.1-Flash]]
- 架构组件:[[wiki/concepts/论文/mHC 流形约束超连接]](其 pre/post-projection 与 weight-free RMSNorm 被本文 kernel 化,并给出实测 3.03×/1.88×/2.74×)、[[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]]、[[wiki/concepts/论文/MTP 多 token 预测]]
- 训练栈:[[张量并行]]、[[流水线并行]]、[[专家并行 EP]]、[[数据并行]]、[[上下文并行 CP]]、[[序列并行]]、[[激活重计算]]
- kernel 路线:[[wiki/concepts/论文/AuraKernel 运筹引导算子优化]]
- 通信:[[wiki/concepts/通信/MoE 训练通信瓶颈归因]](本卡最重要的可迁移产出)、[[卡间互联与超节点]](昇腾 HCCS 侧仍无实测数字)、[[AllReduce]]、[[集合通信原语]]
- 调度对照:[[wiki/concepts/论文/DualPipe 流水线调度]](本文给出其**反例条件**)
- 设备发起对照:[[wiki/concepts/论文/GIN 设备发起网络通信]]、[[wiki/concepts/通信/NCCL Device API]](与「393 µs D2H 同步」同一问题的另一解法)
- 性能分析:[[wiki/concepts/算子/Roofline 模型]]、[[wiki/concepts/训练/计算访存比]]、[[wiki/concepts/CUDA与GPU/SIMT 与 SIMD]]

## 待深挖(知识缺口)

- ~~具体并行配置(TP/PP/EP/DP 的切分与 overlap 策略)与显存优化手段~~ → **已清偿**(§2.2 + 附录 B 表 18/19:attention TP=2 / MoE ETP=1 / PP=8 VPP / CP=16 / EP=32;异步 A2A + 共享专家前移遮蔽同步 + 双缓冲 swap optimizer)
- ~~34.22% MFU 的算力口径~~ → **确认为论文未说明,而非我没找到**;需要外部信息或作者澄清才能与 GPU 对齐
- 求解器验证的合成数据构造细节与对通用能力的回退风险 → 构造细节已清偿(§3.2/§3.3 + 附录 C 式 18 的九步准入条件);回退风险部分清偿(表 14/17 显示 MMLU-Pro −1.8、MATH −1.7、LiveCodeBench 上 CPT 净损 5 pp),但**无系统性遗忘评估**
- Ascend 与 NVIDIA 同规模 MoE 后训练的 MFU/成本横向对比 → 论文完全无 GPU 对照,仍需外部数据
- **HCCL 分层环 AllReduce 的算法与实测带宽/延迟**(图 3 点名 Hierarchical Ring AllReduce (HCCL) 与 RDMA PCIe Direct Post,正文无细节)
- **NPU-CPU 协同优化(+1.20 pp)的分项贡献**:分配器(TCMalloc_/JEMalloc/Arena/THP)、CPU governor、频率上限、PCIe 亲和各值多少
- **Parallel Folding 消除 ETP AG/RS 的定量通信量对比**(论文只给定性结论)
- **没有共享专家时,前移遮蔽 393 µs D2H 同步的技巧是否失效**(掩盖 vs 消除的适用边界)
- **5-shot B4O-Feasible 退化的机制**:为什么把行为固化到 Pass@1 之后,少样本可执行性反而低于基线
- **mHC post-projection 反向未融合**(论文明确留作 future work)
