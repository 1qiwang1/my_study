---
title: AuraKernel 运筹引导算子优化
tags: [AI-Infra, 算子, 论文, 昇腾, kernel-优化, LLM-agent]
aliases: [AuraKernel, OR-guided tiling, AscendC kernel agent, 运筹引导 tiling]
status: active
last_reviewed: 2026-09-28
sources:
  - raw/PDFs/2607.20145v3.pdf
  - https://arxiv.org/abs/2607.20145
---

# AuraKernel 运筹引导算子优化

一句话定义:面向昇腾 AscendC 的 kernel 优化 agent——先用**运筹学把 tiling 选择写成一个"稳态流水线各阶段占用取 max"的受约束优化问题**求出初值与瓶颈诊断,再进入「改-验-profile」闭环在真实 NPU 上搜索,并把每次已验证的增益蒸馏成可检索的技能。

## 核心要点

- **要解决的三个非 CUDA 特有困难**(SLAI T-Rex 论文 §2.3.2):① **host-kernel 分离设计**——一个完整 AscendC 算子包同时含 host 侧调度逻辑与 device 侧 kernel,agent 必须理解两侧之间的显式契约,不能只看孤立 kernel;② **长上下文 + 分层 agent 记忆**——稀疏注意力类算子有长程代码依赖、多级搬运、stream 协同与流水线调度,跨长轨迹需保留并检索设计决策/profile 观察/正确性约束;③ **启发式收敛到局部最优**——现有 AscendC 调优依赖专家手写的 tiling/buffering/pipeline 启发式,而这些启发式是硬件、shape、算子特定的,难泛化。
- **第一阶段:OR 求 tiling 初值(式 1)**。不做启发式搜索,而是给定算子 shape 先判定主导机制(compute / memory / scalar-control / communication-bound),实例化族特定参数空间,然后求解

  $$\min_{p \in \mathcal{P}(s)} \max \big\{ T_{\text{MTE1}}(p),\, T_{\text{MTE2}}(p),\, T_{\text{MAC}}(p),\, T_{\text{FixPipe}}(p),\, T_{\text{scalar}}(p) \big\}$$

  受数据覆盖、L0/L1/UB 容量、合法核切分、对齐与流水线有效性约束。**每个阶段成本是显式时钟周期级函数**(搬运/指令数 × 每单位周期常数),不是单次 wall-clock 采样;常数按存储层级分别拟合(GM、L2、L1、L0A/L0B/L0C 各有独立测量的读写带宽)。
- **`max{·}` 的假设是被测出来的,不是假设的**:四阶段(MTE1→MTE2→CUBE→FixPipe)在双缓冲 ping-pong 的周期级 trace 里**观察到重叠而非串行**,故取 max 而非串和。论文诚实标注 L2 命中率建模更粗糙,是部分 shape 上残余预测误差的来源。
- **对齐约束从拟合里导出**:MTE1/MTE2 周期数在「shape × layout × transpose × 遍历序」的系统扫描下、每配置重复测量取平均后回归到搬运数与字节量,**并直接从拟合导出搬运尺寸的对齐约束**(依据:未对齐搬运每字节周期代价畸高)。
- **求解器输出是"限制因子诊断"而非只有参数**——瓶颈在 GM→L1 搬运、L2 复用、CUBE 利用率、写回还是标量开销。原文强调这「prevents the agent from spending many iterations on plausible but irrelevant code edits」。**先在 LLM 上的 MatMul 验证:仅优化 tiling 即减 6.55% 执行时间**,从而避免后续探索的 token 浪费。
- **第二阶段:硬件接地 harness(式 2–6)**。可行集 $\mathcal{F}=\{k\in\mathcal{K}\mid C(k)=1\}$;在预算 $\sum_i b(k_i)\le B$ 下返回 $k^\star \in \arg\min_{k_i\in\mathcal{F}} T(k_i)$,其中 $T$ 是**实测**时长而非解析估计;每轮 profile 返回指标向量 $m(k)=(m_{\text{vec}}, m_{\text{cube}}, m_{\text{scalar}}, m_{\text{mte2}}, m_{\text{mte3}},\dots)$——**实测时长决定是否取代 incumbent,指标向量解释为什么**。抗噪接受准则:$T(k')\le(1-\varepsilon)T(k_b)$ 且内容哈希未出现过,$\varepsilon=0.02$。
- **两条防作弊规则(值得抄进任何 kernel-agent 评测)**:**measurement-boundary 规则**禁止把张量计算从被测 kernel 挪进 Python 脚本或 host launcher;**operator-kind lock**禁止跨范式替换(如任务要求保留 Triton-Ascend 时改写成 AscendC)。二者都防「靠改变算子契约或绕过不支持硬件路径来提速」。
- **第三阶段:K-Search 树搜索(式 7–9)**。有状态、可分支、可回滚的 world model(根=已验证 baseline,内部节点=优化方向,叶子=代码改动尝试),UCB 式采集函数同时权衡期望增益 $c_\ell\hat g_\ell$、探索项与实现难度 $\gamma d_\ell$;评估后按 $r_\ell = g_\ell/\hat g_\ell$ 做**兄弟优先级反向传播**(阈值 1.5 / 0.5,步长 0.1)把实测结果写回未评估兄弟的置信度。失败/回退/平台期则回滚到已验证 checkpoint 开新分支。
- **第四阶段:技能蒸馏(式 10–11)**。每个已验证增益蒸馏成三元组 $\sigma=(m_{\text{before}}, \Delta m, \pi)$,检索时按当前指标向量与技能 pre-image 的余弦相似度做温度 softmax 加权影响假设生成。所有运行输出可回放产物(含序列化 world model),可在另一台机器从中间 cycle 续跑。
- **一条反直觉发现(本卡最有独立价值的结论)**:与依赖预定义知识库的 CUDA kernel agent 不同,**静态知识库与 case-specific 优化技能会限制 LLM agent 的探索空间,在昇腾这类非传统计算平台上尤其如此**。AuraKernel 因此改用 self-evolved memory + 硬件验证反馈持续维护的 Skills。
- **收益的性质:削内存往返,不是提算力**。实测增益全部落在 MTE2/MTE3/标量管道而非 vector compute:稀疏注意力反向 1.24×/1.21×(cmp ratio 128/4)、前向 1.23×/1.09×、lightning-indexer 梯度 1.16×(CFA)/1.21×(SCFA);一次 campaign 把 14 个 Triton-Ascend 算子做到 100% 正确、平均 2.06×、最佳 11.90×(weight-free RMSNorm 前向)。RMSNorm 前向的 AIV 比从 vector 27.8%/scalar 31.5% 变为 67.5%/17.2%——**从标量与地址受限变成向量计算主导**。
- **定位收益来源的通用手段:top-k 局部性分析**。对真实路由索引统计发现「相邻 query 选择的压缩 KV 块几乎完全相同($K=1024$ 时 Jaccard ≈0.998),但 baseline 每 task 只处理一个 query,于是同一批共享块被逐 query 重复 gather/scatter」→ 直接指向「批处理连续 query + 因果范围内密集访问压缩侧」。这套「先测数据访问的冗余度,再决定重写方向」的做法与硬件无关。

## 与 GPU / NCCL 栈的对应关系

| AuraKernel 概念 | GPU / NCCL 对应物 |
|---|---|
| 式 (1) 的 $\min\max\{T_{\text{stage}}\}$ 稳态流水线模型 | [[wiki/concepts/通信/NCCL 代价模型]] 的 $\alpha$-$\beta$ 两项模型;[[wiki/concepts/算子/Roofline 模型]] 的 roof 取 min |
| 各存储层级独立拟合读写带宽 + 从拟合导出对齐约束 | [[wiki/concepts/CUDA与GPU/合并访存 Coalescing]]、[[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]] |
| UB 驻留、MTE2/VEC/MTE3 三相软件流水 + ping-pong | [[wiki/concepts/CUDA与GPU/共享内存分块 Tiling 优化]]、shared memory double buffering |
| 指标向量 $m(k)$ 区分 compute/memory/scalar-bound | [[wiki/concepts/训练/计算访存比]]、Nsight Compute 的 pipe utilization |
| measurement-boundary 规则 | GPU kernel benchmark 里的「计时边界」纪律(见 [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]) |
| 兄弟优先级反向传播校准搜索先验 | [[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]] 的回归校准路线 |

## 与其他概念的关系

- 一手来源:[[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]](§2.3.2、§4.1)
- 被优化的对象:[[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]]、[[wiki/concepts/论文/CLSA 跨层稀疏注意力]]、[[wiki/concepts/论文/FlashMemory LSA 前瞻稀疏注意力]](lightning indexer / shared-KV attention)、[[wiki/concepts/论文/mHC 流形约束超连接]](weight-free RMSNorm 与 pre-BMM 收缩)
- 互补路径:算子链融合与重写(处理 launch 碎片化长尾,与 AuraKernel 处理 heavy-head 相对)——见 [[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]]
- 硬件前提:[[wiki/concepts/CUDA与GPU/SIMT 与 SIMD]](昇腾为 SIMD 路线)
- 通信侧关联:[[wiki/concepts/通信/MoE 训练通信瓶颈归因]](kernel 优化只贡献 MFU 阶梯的 7.22 pp,并行编排贡献 14.13 pp)

## 待深挖(知识缺口)

- 式 (1) 的 min-max 阶段模型能否用于 **NCCL kernel 的 channel / CTA 数选择**(把每 stage 换成本地读、链路发、对端收、归约)
- 6.55% 的 MatMul tiling-only 收益是在什么 shape 集上测的?对 GEMM 之外的算子是否仍有同等起点质量
- 「静态知识库限制探索空间」这条发现能否在 GPU kernel-agent 上复现(即:知识库对成熟平台有益、对新平台有害?)
- $\varepsilon=0.02$ 的接受阈值与 14 算子 campaign 的预算 $B$ 具体值论文未给
- K-Search 的 $\kappa,\gamma,\beta$ 取值论文未给,复现需自行搜索
- 昇腾优化 kernel 论文声明「plan to separately release」,尚未发布
