---
title: DeepSeek-V3.2 论文精读
tags: [AI-Infra, 推理, 训练, 论文, output]
doc_type: paper-reading
directions: [模型, 训练, 推理]
provenance: original
status: active
last_reviewed: 2026-09-19
sources:
  - raw/PDFs/2512.02556v1.pdf
  - https://arxiv.org/abs/2512.02556
  - https://arxiv.org/html/2512.02556v1
---

# DeepSeek-V3.2 论文精读

> 精读对象：arXiv:2512.02556v1（全文 23 页，正文 §1–§5 + 参考文献 + 附录 A–E）。
> 阅读方式：arXiv HTML（LaTeXML）全文精读 + 本地 PDF 交叉核对；原文图片已从 arXiv HTML 资源下载至 `Assets/`。
> 标注约定：【论文结论】= 论文原文明确给出的结论；【推断】= 基于论文内容的延伸判断；未标注处为论文事实性陈述的转述。

## 1. 论文信息

- **标题**：DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models
  （中译：DeepSeek-V3.2——推动开源大语言模型的前沿）
- **作者与机构**（抄自 arXiv 页面与附录 E）：署名作者为 **DeepSeek-AI**（联系邮箱 research@deepseek.com）；附录 E 给出完整贡献者名单（按名字字母序排列，`*` 标注已离职成员），分为 Research & Engineering（Aixin Liu、Chong Ruan\*、Damai Dai、Daya Guo、Runxin Xu、Wenfeng Liang、Zhenda Xie、Zhihong Shao 等约 210 人）、Data Annotation（27 人）、Business & Compliance（24 人）三组。报告编号 001。
- **链接**：[arXiv:2512.02556](https://arxiv.org/abs/2512.02556)（HTML：[v1](https://arxiv.org/html/2512.02556v1)）；开源实现：[huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference)（§2.1 脚注 2）
- **发布信息**：arXiv:2512.02556 [cs.CL]，**v1 首次提交 2025-12-02**，为本仓库 PDF 对应版本；截至精读日（2026-09-19）arXiv 页面无更新版本。技术报告形式发布，论文未说明是否投稿会议。

![[Assets/DeepSeek-V3.2-图1-基准对比.svg]]

> 摘自论文图 1（摘要后首页）：DeepSeek-V3.2 与同级模型的基准对比雷达图。HMMT 2025 报告 February 场次；HLE 报告 text-only 子集。

## 2. 研究问题与动机

**核心问题**【论文结论，§1】：开源模型与闭源前沿模型的性能差距在 2025 年下半年不是收敛而是**持续拉大**。论文将开源模型的落后归因于三个关键缺陷：

1. **架构效率**：主流开源模型仍依赖 vanilla attention（Vaswani et al., 2017），长序列下计算复杂度 $O(L^2)$ 严重制约可扩展部署与后训练效率；
2. **后训练算力投入不足**：开源模型在 post-training 阶段的计算投入不够，限制了困难任务上的表现；
3. **Agent 能力滞后**：在泛化与指令跟随方面明显落后于闭源模型（EvalSys 2025; Luo et al. 2025; Li et al. 2025），阻碍真实部署。

**对应三项技术突破**【论文结论，摘要 + §1】：

| 缺陷 | 对策 | 关键数字 |
| ---- | ---- | ---- |
| 长序列注意力低效 | DeepSeek Sparse Attention（DSA） | 主注意力复杂度 $O(L^2)\to O(Lk)$（§2.3） |
| 后训练算力不足 | 稳定可扩展的 RL 协议（Scaling GRPO，§3.1） | 后训练算力预算**超过预训练成本的 10%**（§1） |
| Agent 能力滞后 | 大规模 Agentic 任务合成管线（§3.2.3） | **1,800+ 合成环境、85,000 复杂 prompt**（§1） |

**结果概览**【论文结论，§1、摘要】：DeepSeek-V3.2 在多项推理基准上与 Kimi-K2-Thinking、GPT-5 相近；放宽长度约束的高算力变体 **DeepSeek-V3.2-Speciale** 与 Gemini-3.0-Pro 打平，并在 IOI 2025、ICPC WF 2025、IMO 2025、CMO 2025 达到金牌水平。

## 3. 方法与关键技术

### 3.1 架构：DeepSeek Sparse Attention（DSA）

DeepSeek-V3.2 与 DeepSeek-V3.2-Exp 架构完全相同；相对 DeepSeek-V3.1-Terminus（V3.1 最后一版）的**唯一架构改动**就是通过继续训练引入 DSA（§2.1）。

DSA 原型由两个组件构成：**lightning indexer（闪电索引器）** + **细粒度 token 选择机制**。

**（1）Lightning indexer 打分**（论文公式 (1)，§2.1）：对查询 token $\mathbf{h}_t\in\mathbb{R}^d$ 与前文 token $\mathbf{h}_s\in\mathbb{R}^d$ 计算索引分数：

$$I_{t,s}=\sum_{j=1}^{H^{I}}w_{t,j}^{I}\cdot\mathrm{ReLU}\left(\mathbf{q}^{I}_{t,j}\cdot\mathbf{k}^{I}_{s}\right) \tag{1}$$

其中 $H^I$ 为 indexer 头数；$\mathbf{q}^I_{t,j}\in\mathbb{R}^{d^I}$、$w^I_{t,j}\in\mathbb{R}$ 由查询 token $\mathbf{h}_t$ 导出；$\mathbf{k}^I_s\in\mathbb{R}^{d^I}$ 由前文 token $\mathbf{h}_s$ 导出。选 ReLU 是出于吞吐考虑；indexer 头数少且可用 **FP8** 实现，计算开销很小【论文结论，§2.1】。indexer 的具体头数 $H^I$ 与维度 $d^I$ 论文未说明（需查开源实现）。

**（2）Top-k 稀疏读出**（论文公式 (2)，§2.1）：只取索引分数 Top-k 对应的 KV 条目 $\{\mathbf{c}_s\}$ 做注意力：

$$\mathbf{u}_{t}=\mathrm{Attn}\left(\mathbf{h}_t,\ \{\mathbf{c}_s \mid I_{t,s}\in\mathrm{Top}\text{-}k(I_{t,:})\}\right) \tag{2}$$

**（3）在 MLA 上实例化**（§2.1）：出于从 V3.1-Terminus 继续训练的考虑，DSA 基于 MLA（DeepSeek-V2 引入）实例化。内核层面要求每个 KV 条目被多个 query 共享才有计算效率（引 NSA，Yuan et al. 2025），因此 DSA 实现在 **MLA 的 MQA 模式**下——每个 latent 向量（MLA 的 KV 条目）被该查询 token 的所有 query head 共享。MHA/MQA 两种模式见附录 A 图 7：

![[Assets/DeepSeek-V3.2-图7a-MLA-MHA模式.svg]]

![[Assets/DeepSeek-V3.2-图7b-MLA-MQA模式.svg]]

> 摘自论文图 7（附录 A）：MLA 的 MHA 模式与 MQA 模式及其转换。V3.1-Terminus 训练与 prefill 用 MHA 模式，decode 用 MQA 模式。

![[Assets/DeepSeek-V3.2-图2-DSA架构.svg]]

> 摘自论文图 2（§2.1）：DeepSeek-V3.2 注意力架构——DSA 在 MLA 下实例化，绿色部分展示 indexer 驱动的 top-k KV 选择。

### 3.2 继续预训练（§2.1.1）

从上下文已扩到 128K 的 DeepSeek-V3.1-Terminus base checkpoint 出发，继续预训练 + 后训练得到 DeepSeek-V3.2。两个阶段的训练数据分布与 V3.1-Terminus 的 128K 长上下文扩展数据完全对齐。

**阶段一：Dense Warm-up（稠密热身，只训 indexer）**

- 保持稠密注意力，冻结除 lightning indexer 外的全部参数；
- 教师信号：对第 $t$ 个查询 token，把主注意力分数**跨全部注意力头求和**，再沿序列维 **L1 归一化**，得到目标分布 $p_{t,:}\in\mathbb{R}^t$；
- indexer 训练目标为 KL 散度损失（论文公式 (3)）：

$$\mathcal{L}^{I}=\sum_{t}\mathbb{D}_{\mathrm{KL}}\left(p_{t,:}\ \middle\|\ \mathrm{Softmax}\left(I_{t,:}\right)\right) \tag{3}$$

- 学习率 $10^{-3}$；仅训 **1000 步**，每步 16 条 128K 序列，共 **2.1B token**。

**阶段二：Sparse Training（稀疏训练，全参数优化）**

- 引入细粒度 token 选择机制，优化全部模型参数以适应 DSA 稀疏模式；
- indexer 对齐损失只考虑被选中集合 $\mathcal{S}_t=\{s \mid I_{t,s}\in\mathrm{Top}\text{-}k(I_{t,:})\}$（论文公式 (4)）：

$$\mathcal{L}^{I}=\sum_{t}\mathbb{D}_{\mathrm{KL}}\left(p_{t,\mathcal{S}_t}\ \middle\|\ \mathrm{Softmax}\left(I_{t,\mathcal{S}_t}\right)\right) \tag{4}$$

- **indexer 输入从计算图中 detach**，分开优化：indexer 只接受 $\mathcal{L}^I$ 的训练信号，主模型只按语言建模损失优化；
- 学习率 $7.3\times10^{-6}$；每个查询 token 选择 **k = 2048** 个 KV token；训 **15000 步**，每步 480 条 128K 序列，共 **943.7B token**。

### 3.3 平价验证与推理成本（§2.2–§2.3）

**平价验证**【论文结论，§2.2】：

- 标准基准（2025 年 9 月）：DeepSeek-V3.2-Exp 与 V3.1-Terminus 表现相近，短/长上下文任务均无可观察的明显退化；
- 人类偏好：两者共享同一后训练策略，ChatbotArena Elo（2025-11-10 评测） closely matched；
- 长上下文第三方评测：AA-LCR（Artificial Analysis Long Context Reasoning，此前未见过的测试集）中 V3.2-Exp 推理模式比 V3.1-Terminus **高 4 分**；Fiction-liveBench 上多项指标持续占优——base checkpoint 在长上下文上不退化。

**推理成本**【论文结论，§2.3】：DSA 把主模型注意力核心复杂度从 $O(L^2)$ 降到 $O(Lk)$（$k\ll L$）；lightning indexer 仍是 $O(L^2)$ 但计算量远小于 V3.1-Terminus 的 MLA。结合优化实现，长上下文场景端到端显著加速。成本按实际部署在 **H800**（租价 2 USD/GPU·小时）上的服务基准估计；短序列 prefill 专门实现了 **masked MHA 模式**来模拟 DSA，以在短上下文取得更高效率。

![[Assets/DeepSeek-V3.2-图3a-Prefill成本.svg]]

![[Assets/DeepSeek-V3.2-图3b-Decode成本.svg]]

> 摘自论文图 3（§2.3）：H800 集群上 V3.1-Terminus 与 V3.2 的 (a) Prefilling 与 (b) Decoding 单 token 成本随序列位置的变化。

### 3.4 后训练管线（§3）

继续预训练后进入后训练，同样采用与稀疏继续预训练阶段相同方式的稀疏注意力。管线 = **专家蒸馏（Specialist Distillation）+ 混合 RL 训练（Mixed RL）**，与 V3.2-Exp 相同。

**专家蒸馏**【论文结论，§3】：每个任务先训一个专属专家模型（全部从同一个 V3.2 base checkpoint 微调）。除写作与通用问答外覆盖 6 个专门领域：数学、编程、通用逻辑推理、通用 agentic 任务、agentic 编程、agentic 搜索，均支持 thinking / non-thinking 双模式；每个专家用大规模 RL 算力训练；长 CoT（thinking）与直接回答（non-thinking）用不同模型生成训练数据。实验表明：用蒸馏数据训练的模型仅略低于领域专家，差距可被后续 RL 训练基本消除。

**混合 RL**【论文结论，§3】：仍采用 **GRPO**（Shao et al. 2024; DeepSeek-AI 2025）；把推理、agent、人类对齐训练**合并为一个 RL 阶段**，以平衡多领域表现并规避多阶段训练的灾难性遗忘。推理/agent 任务用基于规则的结果奖励 + 长度惩罚 + 语言一致性奖励；通用任务用生成式奖励模型（每个 prompt 有专属 rubrics）。

**V3.2 与 V3.2-Speciale**：V3.2 整合三路蒸馏数据后再做数千步 RL 到最终 checkpoint；Speciale 是实验变体——只用推理数据、RL 中**降低长度惩罚**，并引入 DeepSeekMath-V2（Shao et al. 2025）的数据集与奖励方法以强化数学证明。

### 3.5 Scaling GRPO：四项稳定性技术（§3.1）

GRPO 目标函数（论文公式 (5)(6)）：对每个问题 $q$，从旧策略 $\pi_{\mathrm{old}}$ 采样一组回复 $\{o_1,\dots,o_G\}$：

$$\mathcal{J}_{\mathrm{GRPO}}(\theta)=\mathbb{E}_{q\sim P(Q),\{o_i\}_{i=1}^{G}\sim\pi_{\mathrm{old}}(\cdot|q)}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\left(r_{i,t}(\theta)\hat{A}_{i,t},\ \mathrm{clip}\left(r_{i,t}(\theta),1-\varepsilon,1+\varepsilon\right)\hat{A}_{i,t}\right)-\beta\mathbb{D}_{\mathrm{KL}}\left(\pi_\theta(o_{i,t})\ \middle\|\ \pi_{\mathrm{ref}}(o_{i,t})\right)\Bigg] \tag{5}$$

$$r_{i,t}(\theta)=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\mathrm{old}}(o_{i,t}\mid q,o_{i,<t})} \tag{6}$$

优势按组内归一化：奖励模型给每条输出打结果分 $R_i$，$\hat{A}_{i,t}=R_i-\mathrm{mean}(\boldsymbol{R})$。在此基础上论文给出四项扩展：

**（1）Unbiased KL Estimate（无偏 KL 估计）**——修正 K3 估计器（Schulman 2020），用当前策略与旧策略间的重要性采样比得到无偏 KL 估计（论文公式 (7)）：

$$\mathbb{D}_{\mathrm{KL}}\left(\pi_\theta(o_{i,t})\ \middle\|\ \pi_{\mathrm{ref}}(o_{i,t})\right)=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\mathrm{old}}(o_{i,t}\mid q,o_{i,<t})}\left(\frac{\pi_{\mathrm{ref}}(o_{i,t}\mid q,o_{i,<t})}{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}-\log\frac{\pi_{\mathrm{ref}}(o_{i,t}\mid q,o_{i,<t})}{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}-1\right) \tag{7}$$

【论文结论】该修正使 KL 估计的**梯度无偏**，消除系统性估计误差、稳定收敛。原 K3 在 $\pi_\theta\ll\pi_{\mathrm{ref}}$（采样 token 在当前策略下概率远低于参考策略）时会给出**无界的大权重梯度**，噪声梯度累积会劣化后续迭代的样本质量、造成训练不稳定。实践中不同领域受益的 KL 强度不同——数学等领域弱 KL 甚至无 KL 反而更好。

**（2）Off-Policy Sequence Masking（离策略序列掩码）**——大 batch rollout 切成多个 mini-batch 做多次梯度更新天然引入 off-policy；推理框架与训练框架的实现差异（train-inference inconsistency）进一步加剧。对策：按 $\pi_{\mathrm{old}}$ 与 $\pi_\theta$ 之间的 KL 度量策略偏移，把引入显著偏移的**负优势序列**掩掉（论文公式 (8)(9)）：

$$\mathcal{J}_{\mathrm{GRPO}}(\theta)=\mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\left(r_{i,t}(\theta)\hat{A}_{i,t},\ \mathrm{clip}\left(r_{i,t}(\theta),1-\varepsilon,1+\varepsilon\right)\hat{A}_{i,t}\right)M_{i,t}-\beta\mathbb{D}_{\mathrm{KL}}\left(\pi_\theta(o_{i,t})\ \middle\|\ \pi_{\mathrm{ref}}(o_{i,t})\right)\Bigg] \tag{8}$$

$$M_{i,t}=\begin{cases}0 & \hat{A}_{i,t}<0,\ \dfrac{1}{|o_i|}\sum_{t=1}^{|o_i|}\log\dfrac{\pi_{\mathrm{old}}(o_{i,t}\mid q,o_{i,<t})}{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}>\delta\\[2ex] 1 & \text{otherwise}\end{cases} \tag{9}$$

$\delta$ 为策略偏移阈值超参；$\pi_{\mathrm{old}}$ 直接取**推理框架返回的采样概率**，因此该 KL 同时覆盖 mini-batch 复用与训推不一致两个来源。只掩负优势序列——直觉是模型从自己的错误中受益最多，而高度 off-policy 的负样本可能误导、破坏优化过程。【论文结论】经验上该操作在本会不稳定的训练场景中提升了稳定性。

**（3）Keep Routing（保持专家路由）**——MoE 模型中，训推框架差异叠加策略更新会让**相同输入在推理与训练时走不同的专家路由**，导致活跃参数子空间突变、破坏优化并加剧 off-policy。对策：保留采样时推理框架用的专家路由路径，训练时强制走同一路径，保证优化的是同一批专家参数。【论文结论】该操作对 MoE 模型 RL 训练稳定性**至关重要**，自 DeepSeek-V3-0324 起已纳入其 RL 训练管线。

**（4）Keep Sampling Mask（保持采样截断掩码）**——top-p/top-k 截断采样避免采到极低概率 token，但造成 $\pi_{\mathrm{old}}$ 与 $\pi_\theta$ 动作空间不匹配，违反重要性采样原则。对策：保留采样时的截断掩码并在训练中施加到 $\pi_\theta$ 上，让两个策略共享相同的动作子空间。【论文结论】top-p 采样 + Keep Sampling Mask 的组合能有效保持 RL 训练中的语言一致性。

### 3.6 Thinking in Tool-Use（§3.2）

**思考上下文管理**（§3.2.1，图 4）【论文结论】：照搬 DeepSeek-R1「第二轮消息到达即丢弃推理内容」的策略在工具调用场景 token 效率很低——模型每次工具调用后都要重新推理整个问题。V3.2 的规则：

- 历史推理内容**仅在引入新用户消息时**丢弃；只追加工具相关消息（如工具输出）时，推理内容全程保留；
- 推理轨迹被移除时，工具调用及其结果的历史仍保留在上下文中。

注意：Roo Code、Terminus 等框架用 user 消息模拟工具交互，无法完全受益于该机制；论文建议此类架构配 non-thinking 模型。

![[Assets/DeepSeek-V3.2-图4-思考保留机制.JPEG]]

> 摘自论文图 4（§3.2.1）：工具调用场景下的思考保留机制模板。

**Cold-Start**（§3.2.2，附录 B 表 6–8）：已有推理数据（非 agentic，`<think></think>` 标签）与非推理 agentic 数据（系统提示含工具调用指引），通过精心设计的系统提示让模型**在推理过程内执行多次工具调用**（最多 20 次代码执行），把两种能力统一到单条轨迹。冷启动产出的「thinking 中调工具」模式虽不够鲁棒，但偶尔能生成期望轨迹，为后续 RL 提供基础。

**大规模 Agentic 任务合成**（§3.2.3，表 1）：

摘自论文表 1（§3.2.3）——各 agent 任务规模、环境类型与 prompt 来源：

| 任务类型 | 任务数 | 环境 | prompt 来源 |
| -------- | ------ | ---- | ----------- |
| code agent | 24,667 | 真实 | 抽取 |
| search agent | 50,275 | 真实 | 合成 |
| general agent | 4,417 | 合成 | 合成 |
| code interpreter | 5,908 | 真实 | 抽取 |

（合计 85,267，与 §1 的「85,000 复杂 prompt」一致。）

- **Search Agent**：基于 V3.2 的多智能体数据管线——从大规模网页语料采样信息量大的长尾实体 → 问题构造 agent 用搜索工具按可配置深度/广度探索实体、汇总为 QA 对 → 多个异构配置（不同 checkpoint、系统提示）的答案生成 agent 产出多样候选 → 带搜索能力的验证 agent 多轮校验，只保留「标准答案正确且所有候选可验证地错误」的样本。另从现有帮助性 RL 数据集中补充「搜索工具有可测收益」的过滤实例，并用生成式奖励模型按多维 rubrics 打分，兼顾事实可靠与实用帮助。
- **Code Agent**：从 GitHub 挖掘数百万 issue-PR 对，启发式规则 + LLM 判断过滤（要求合理 issue 描述、关联 gold patch、验证用 test patch）；由 V3.2 驱动的环境搭建 agent 自动装包、解依赖、跑测试，结果输出标准 JUnit 格式；只有「打上 gold patch 后 F2P（false-to-positive）测试数非零且 P2F（pass-to-fail）为零」的环境才算搭建成功。最终建成**数万个**可复现 issue 解决环境，覆盖 Python、Java、JavaScript、TypeScript、C、C++、Go、PHP。
- **Code Interpreter Agent**：以 Jupyter Notebook 为代码解释器，覆盖数学、逻辑、数据科学题目。
- **General Agent**：自动环境合成 agent 产出 **1,827 个**任务导向环境（任务难解但易验证），流程为「环境与工具集构建 → 任务合成 → 解法生成」：solution 函数只能调用工具函数或做逻辑计算、不能直接访问数据库（保证任务只能经工具接口解决），且必须通过 verification 函数校验；迭代加难并按需扩充工具集，得到数千 ⟨环境, 工具, 任务, 验证器⟩ 元组；用 V3.2 做 RL 后只保留 pass@100 非零的实例，最终 1,827 环境、4,417 任务。论文附一个合成旅行规划示例（约束满足型：搜索空间大但验证容易）。

## 4. 实验设置与核心结果

**评测设置**（§4.1）：temperature = 1.0，上下文窗口 128K；工具类基准用标准 function call 格式、thinking 模式；MCP-Universe 与 MCP-Mark 用内部环境评测（search/playwright 环境可能与官方略有差异）；数学类任务（AIME、HMMT、IMOAnswerBench、HLE）用模板 `{question}\nPlease reason step by step, and put your final answer within \boxed{}`；HLE 另用官方模板测得 DeepSeek-V3.2-Thinking 为 23.9。

### 4.1 主结果（表 2）

节选自论文表 2（§4.1），完整数据与全部对比模型见原文；粗体为各类别（开源/闭源）最佳，`*` 为使用上下文管理技术的 BrowseComp 成绩：

| Benchmark（Metric） | Claude-4.5-Sonnet | GPT-5 High | Gemini-3.0 Pro | Kimi-K2 Thinking | MiniMax M2 | **DeepSeek-V3.2 Thinking** |
| ------------------- | ---- | ---- | ---- | ---- | ---- | ---- |
| MMLU-Pro (EM) | 88.2 | 87.5 | **90.1** | 84.6 | 82.0 | 85.0 |
| GPQA Diamond (Pass@1) | 83.4 | 85.7 | **91.9** | 84.5 | 77.7 | 82.4 |
| HLE (Pass@1) | 13.7 | 26.3 | **37.7** | 23.9 | 12.5 | 25.1 |
| LiveCodeBench (Pass@1-COT) | 64.0 | 84.5 | **90.7** | 82.6 | 83.0 | 83.3 |
| Codeforces (Rating) | 1480 | 2537 | **2708** | – | – | 2386 |
| AIME 2025 (Pass@1) | 87.0 | 94.6 | **95.0** | 94.5 | 78.3 | 93.1 |
| HMMT Feb 2025 (Pass@1) | 79.2 | 88.3 | **97.5** | 89.4 | – | 92.5 |
| HMMT Nov 2025 (Pass@1) | 81.7 | 89.2 | **93.3** | 89.2 | – | 90.2 |
| IMOAnswerBench (Pass@1) | – | 76.0 | **83.3** | 78.6 | – | 78.3 |
| Terminal Bench 2.0 (Acc) | 42.8 | 35.2 | **54.2** | 35.7 | 30.0 | 46.4 |
| SWE Verified (Resolved) | **77.2** | 74.9 | 76.2 | 71.3 | 69.4 | 73.1 |
| SWE Multilingual (Resolved) | 68.0 | 55.3 | – | 61.1 | 56.5 | **70.2** |
| BrowseComp (Pass@1) | 24.1 | 54.9 | – | –/60.2\* | 44.0 | 51.4/**67.6\*** |
| BrowseCompZh (Pass@1) | 42.4 | 63.0 | – | 62.3 | 48.5 | **65.0** |
| HLE-Search (Pass@1) | 32.0 | 35.2 | **45.8** | 44.9 | 31.8 | 40.8 |
| τ²-Bench (Pass@1) | 84.7 | 80.2 | **85.4** | 74.3 | 76.9 | 80.3 |
| MCP-Universe (Success Rate) | 46.5 | 47.9 | **50.7** | 35.6 | 29.4 | 45.9 |
| MCP-Mark (Pass@1) | 33.3 | **50.9** | 43.1 | 20.4 | 24.4 | 38.0 |
| Tool-Decathlon (Pass@1) | 38.6 | 29.0 | **36.4** | 17.6 | 16.0 | 35.2 |

关键读数与评测细节【论文结论，§4.1】：

- 推理任务与 GPT-5-high 相近、略逊 Gemini-3.0-Pro；相比 K2-Thinking 用**显著更少的输出 token** 取得可比分数（表 3）；
- 性能提升归因于 RL 训练算力扩大——近几个月观察到性能随 RL 预算延长持续提升，**RL 预算已超预训练成本的 10%**；论文 hypothesize 追加算力还能继续提升推理能力；
- 表 2 中 V3.2 的成绩受**长度约束奖励模型**压制，移除限制后进一步提升（见 §4.2）；
- Code agent：SWE-bench Verified 与 Terminal Bench 2.0 显著领先开源模型。Terminal Bench 46.4 用 Claude Code 框架（thinking 上下文管理与 Terminus 不兼容）；Terminus + non-thinking 得 39.3。SWE Verified 主分用内部框架；Claude Code / RooCode / non-thinking 等设置下一致落在 72–74；
- Search agent：128K 上限下约 **20%+ 测试用例超限**，须用上下文管理得到最终分（无上下文管理为 51.4，见 §4.4）；
- Tool-use：τ²-bench 用模型自身作 user agent，分项 Airline 63.8 / Retail 81.1 / Telecom 96.2；MCP 基准把工具输出放在 `tool` role 消息中。观察到 V3.2 频繁**冗余自我验证**、轨迹过长，常在 MCP-Mark GitHub/Playwright 上撑爆 128K，拖累最终成绩；即便如此仍显著优于现有开源模型；
- 这些基准的环境与工具集**未在 RL 训练中出现过**，成绩证明 V3.2 能把推理策略泛化到域外 agentic 场景。non-thinking 模式对比见附录 C 表 9（如 MCP-Mark 26.5 vs 38.0、Terminal Bench 37.1 vs 46.4），non-thinking 略逊但仍具竞争力。

### 4.2 DeepSeek-V3.2-Speciale（表 3、表 4）

摘自论文表 3（§4.2）——推理模型基准表现与效率，单元格为「准确率（输出 token 数，千）」，完整表见原文：

| Benchmark | GPT-5 High | Gemini-3.0 Pro | Kimi-K2 Thinking | DeepSeek-V3.2 Thinking | **DeepSeek-V3.2-Speciale** |
| --------- | ---------- | -------------- | ---------------- | ---------------------- | -------------------------- |
| AIME 2025 (Pass@1) | 94.6 (13k) | 95.0 (15k) | 94.5 (24k) | 93.1 (16k) | **96.0 (23k)** |
| HMMT Feb 2025 (Pass@1) | 88.3 (16k) | 97.5 (16k) | 89.4 (31k) | 92.5 (19k) | **99.2 (27k)** |
| HMMT Nov 2025 (Pass@1) | 89.2 (20k) | **93.3 (15k)** | 89.2 (29k) | 90.2 (18k) | 94.4 (25k) |
| IMOAnswerBench (Pass@1) | 76.0 (31k) | 83.3 (18k) | 78.6 (37k) | 78.3 (27k) | **84.5 (45k)** |
| LiveCodeBench (Pass@1-COT) | 84.5 (13k) | **90.7 (13k)** | 82.6 (29k) | 83.3 (16k) | 88.7 (27k) |
| Codeforces (Rating) | 2537 (29k) | **2708 (22k)** | – | 2386 (42k) | 2701 (77k) |
| GPQA Diamond (Pass@1) | 85.7 (8k) | **91.9 (8k)** | 84.5 (12k) | 82.4 (7k) | 85.7 (16k) |
| HLE (Pass@1) | 26.3 (15k) | **37.7 (15k)** | 23.9 (24k) | 25.1 (21k) | 30.6 (35k) |

【论文结论，§4.2】Speciale 靠更多推理 token 在多个基准超越 SOTA Gemini-3.0-Pro；但其 **token 效率显著劣于 Gemini-3.0-Pro**——为控制部署成本与延迟，正式版 V3.2 训练时施加了更严格的 token 约束，在性能与成本间取折中；token 效率是未来关键研究方向。

摘自论文表 4（§4.2）——Speciale 在顶级数学/编程竞赛的表现（无针对性训练；ICPC WF 列数字为每道成功解出题的提交次数）：

| 竞赛 | 成绩 | 奖牌 | 备注 |
| ---- | ---- | ---- | ---- |
| IMO 2025 | 35/42（P1–P5 满分 7，P6 得 0） | Gold | 证明题用 generate-verify-refine 循环（附录 D） |
| CMO 2025 | 102/126 | Gold | 英文版 CMO 2025 |
| IOI 2025 | 492/600 | Gold | 总排名相当于第 10 名 |
| ICPC WF 2025 | 10/12 题 | Gold | 总排名相当于第 2 名 |

竞赛评测协议（附录 D）：最大生成长度 128K，无工具无联网，严格遵守比赛时间与尝试次数限制。IOI：每题采样 500 个候选 → 过滤无效提交（样例不过/超长）→ 用 V3.2-Exp 剔除明确拒答样本 → 选**思考轨迹最长的 50 个**提交（规则允许每题 50 次提交、按各子任务最高分计）。ICPC：同样过滤流程，每题 32 个候选。IMO/CMO：generate-verify-refine 循环直到自评满分或达修订上限（同 DeepSeekMath-V2）。

### 4.3 合成 Agentic 任务的消融（表 5、图 5）

摘自论文表 5（§4.3）——50 个随机采样的通用合成任务上的 Pass@K 准确率：

| Pass@K | DeepSeek-V3.2-Exp | Sonnet-4.5 | Gemini-3.0 Pro | GPT-5-Thinking |
| ------ | ----------------- | ---------- | -------------- | -------------- |
| 1 | 12% | 34% | 51% | 62% |
| 2 | 18% | 47% | 65% | 75% |
| 4 | 26% | 62% | 74% | 82% |

【论文结论，§4.3】合成任务对 V3.2-Exp 与前沿闭源模型都足够难（后者至多 62% pass@1），适合作 RL 训练素材。

泛化实验：对 SFT checkpoint（V3.2-SFT）**只用合成 general agent 数据、non-thinking 模式**做 RL（排除长 CoT 与其他 RL 数据影响），在 Tau2Bench、MCP-Mark、MCP-Universe 上均大幅超过 V3.2-SFT；而只在 code+search 场景做 RL 的 V3.2-Exp 在这些基准上没有提升——合成数据可迁移到不同下游任务与真实环境。

![[Assets/DeepSeek-V3.2-图5-合成任务RL.png]]

> 摘自论文图 5（§4.3）：仅用合成 general agent 数据对 DeepSeek-V3.2-SFT 做 RL 的训练曲线。

### 4.4 Search Agent 的上下文管理（图 6）

【论文结论，§4.4】128K 窗口下搜索型 agentic 工作流仍频繁触顶、推理被过早截断，抑制 test-time compute 的发挥。当 token 用量超过窗口的 **80%** 时触发上下文管理，三种串行策略 + 一种并行基线：

1. **Summary**：总结溢出轨迹后重新发起 rollout；
2. **Discard-75%**：丢弃轨迹中前 75% 的工具调用历史腾出空间；
3. **Discard-all**：丢弃全部工具调用历史重置上下文（类似 Anthropic 的 new context tool）；
4. **Parallel-fewest-step**（基线）：采样 N 条独立轨迹，选步数最少者。

![[Assets/DeepSeek-V3.2-图6-BrowseComp上下文管理.svg]]

> 摘自论文图 6（§4.4）：BrowseComp 上不同 test-time compute 扩展策略的准确率。

关键数字【论文结论，§4.4，图 6】：Summary 把平均步数扩展到 **364 步**、性能最高提升 **25.1 → 60.2**（结合表 2），但整体效率低；**Discard-all 兼具效率与可扩展性，达到 67.6**，用显著更少步数取得与并行扩展相当的成绩。结论：test-time compute 既可通过上下文管理**串行**扩展也可**并行**扩展，但不同策略的效率与可扩展性差异大，基准评测须计入实际算力成本；串并最优组合是未来方向。

## 5. 与 NCCL / GPU 集合通信栈的具体关联与启示

本篇是模型/后训练方法论文，不直接改集合通信库；关联集中在**训推一致的系统设计**与**推理栈效率**两条线上。以下除标注【论文结论】处均为【推断】。

1. **Keep Routing 与 MoE 专家并行通信的同源问题**【推断】：§3.1 指出训推框架差异会让同一输入激活不同专家，破坏 RL 稳定性——这与 [[wiki/concepts/推理/MoE 通信|MoE 通信]]、[[wiki/concepts/论文/DeepEP 通信内核|DeepEP]] 里 dispatch/combine 的路由一致性问题是同一根源（token→expert 分配必须在「产生数据的前向」与「消费数据的训练前向」间逐位一致）。EP all-to-all 的通信量由路由决定，路由漂移不仅影响数值还影响通信模式；做 RL 基础设施时，路由表应作为 rollout 元数据随 token 一起传给训练侧（与 [[wiki/concepts/训练/专家并行 EP]] 的容量因子/负载均衡设计相关）。
2. **训推数值不一致是系统级问题，不止是 kernel 精度问题**【推断】：Off-Policy Sequence Masking 中 $\pi_{\mathrm{old}}$ 直接取推理框架返回的采样概率（§3.1），等于承认推理引擎（如 [[wiki/concepts/推理/SGLang 推理框架|SGLang]]/vLLM 类系统）与训练框架在 batch 组织、通信规约（AllReduce 顺序，见 [[wiki/concepts/通信/AllReduce]]）、kernel 实现上的数值差异不可消除，只能在算法侧吸收。这与 [[wiki/concepts/论文/GIN 设备发起网络通信|GIN]]、[[wiki/concepts/通信/NCCL|NCCL]] 研究中「集合通信的浮点归约顺序影响可复现性」的关注点一脉相承——RL 大规模 rollout 把训推一致性从工程细节升级为算法稳定性的前置条件。
3. **DSA 对推理系统栈的影响**【推断】：主注意力 $O(L^2)\to O(Lk)$（§2.3【论文结论】）+ MQA 模式 MLA 共享 latent（§2.1【论文结论】）改变了 decode kernel 的访存模式——从顺序扫描 KV 变为「indexer 打分 + top-k gather」两阶段，KV 读取变成稀疏随机访问，对 [[wiki/concepts/推理/KV Cache|KV Cache]] 布局（分页/连续）与带宽利用提出新要求；但 DSA **不减少 KV 存储量**（全量 latent 仍须保留），因此在 [[wiki/concepts/论文/Mooncake 解耦推理架构|Mooncake]] 式 PD 分离/多级存储架构中，KV 传输与存储成本不变，节省的是注意力计算与由此产生的 prefill/decode 时延（见 [[wiki/concepts/推理/Prefill 与 Decode]]、[[wiki/concepts/推理/长上下文 KV Cache 压缩]] 中对 DSA 与 NSA/CSA 谱系的对比）。
4. **后训练算力 >10% 预训练对集群与通信栈的含义**【推断】：§1【论文结论】给出预算比例。大规模 GRPO 意味着「推理集群产 rollout + 训练集群消费」的异构流水线：rollout 侧是高并发长上下文 decode（DSA 直接降低这侧成本，§2.3 图 3 的 H800 成本曲线【论文结论】即服务侧实测），训练侧每步的梯度同步仍是数据并行 AllReduce/ZeRO 类集合通信（见 [[wiki/concepts/训练/数据并行]]）；agent 环境（1,800+ 合成环境、真实搜索 API、Jupyter 沙箱，§3.2.3【论文结论】）把大量 CPU/IO 侧调度引入 RL 系统，通信栈之外的资源编排同样成为瓶颈。
5. **GRPO 优势归一化的通信开销极小**【推断】：$\hat{A}_{i,t}=R_i-\mathrm{mean}(\boldsymbol{R})$ 只是组内（G 条回复）标量归约，与模型并行的集合通信相比可忽略；RL 扩展的通信压力主要在策略权重同步（训练→推理引擎的权重广播）与 rollout 数据回传，论文未说明其权重同步机制。

## 6. 局限与开放问题

【论文结论，§5】论文自陈三点局限（相对 Gemini-3.0-Pro 等前沿闭源模型）：

1. **世界知识广度不足**：预训练总 FLOPs 较少所致；计划未来扩大预训练算力；
2. **token 效率仍是挑战**：达到同等输出质量通常需要更长的生成轨迹；未来聚焦提升推理链的「智能密度」（intelligence density）；
3. **复杂任务求解仍逊于前沿模型**：需继续打磨基础模型与后训练配方。

论文正文与评测中暴露的其他开放问题：

- **128K 上下文上限**是 agent 场景的实际瓶颈：20%+ 搜索测试用例超限（§4.1），冗余自我验证常在 MCP-Mark 上撑爆窗口（§4.1）；上下文管理（§4.4）只是测试时补丁，串行/并行扩展的最优组合留作未来工作【论文结论】；
- **thinking 模式与部分 agent 框架不兼容**（Roo Code/Terminus 用 user 消息模拟工具调用，§3.2.1），只能退回 non-thinking【论文结论】；
- **Speciale 的 token 开销**（Codeforces 2701 分耗 77k token，表 3）说明「堆推理 token」路线的成本上界问题未解【推断】；
- 论文未说明：DSA indexer 的头数/维度等结构细节（指向开源实现）、RL 阶段的具体步数与算力规模、$\delta$/$\varepsilon$/$\beta$ 等超参取值、专家蒸馏各专家的训练数据量。

## 7. 个人点评

1. **DSA 是「工程可落地的稀疏注意力」范本**。相比 NSA 的三分支压缩/选择/滑窗组合，DSA 只做「轻量索引 + top-k 细粒度选择」，且刻意选在 MLA 的 MQA 模式下实例化——因为 KV latent 全 head 共享，indexer 打一次分即可服务所有 head，top-k gather 的 KV 条目数被压到最小。ReLU + FP8 + 少头数的 indexer 设计全部面向吞吐。更聪明的是**改造路径**：不动 V3.1-Terminus 主干，用 2.1B token 热身 + 943.7B token 稀疏继续训练（不到 V3 预训练 15T token 的 7%【推断，V3 预训练规模引自 [[wiki/concepts/论文/DeepSeek-V3]]】）完成切换，并用 ChatbotArena Elo、AA-LCR、Fiction-liveBench 三路平价验证堵住「稀疏化伤质量」的质疑。这套「继续训练换架构 + 第三方盲测背书」的方法论对任何存量模型升级都有参考价值。
2. **§3.1 四项 RL 稳定性技术是全文对 Infra 研究者最有价值的部分**。它们的共同主题是：**当 rollout 生产（推理框架）与策略更新（训练框架）分离时，一切「同输入不同行为」的差异都是毒药**——数值差异用 off-policy masking 吸收、路由差异用 Keep Routing 冻结、动作空间差异用 Keep Sampling Mask 对齐、估计器偏差用无偏 KL 修正。Keep Routing 自 V3-0324 沿用至今说明这是被生产验证的经验。这也解释了为什么 RL infra 的核心竞争力不在算法而在训推一致性工程。
3. **「后训练算力 >10% 预训练」是一个信号**【推断】：DeepSeek 明确把 RL 预算作为与预训练同量级的战略变量，并且观察到「性能随 RL 预算持续上升」尚未见顶（§4.1）。结合 Speciale（放宽长度惩罚即冲上 IMO/IOI 金牌）与正式版（收紧长度约束控成本）的双轨发布，可以看出其在「能力上限」与「token 成本」间刻意维持两个操作点——本质是把 test-time compute 的定价权留给部署方。
4. **Agentic 数据合成的「难解易验」原则值得抄作业**：general agent 的 solution 函数只能走工具接口、必须过 verifier、pass@100 非零才保留，三道闸保证 RL 信号密度；表 5 显示这些任务对 GPT-5-Thinking 也只有 62% pass@1，即合成数据头部难度足够。图 5 的对照（合成数据 RL 提升 tool-use 基准、code+search RL 不提升）是「RL 数据多样性 > 单一场景强度」的直接证据。
5. **对本知识库主线的意义**【推断】：V3.2 处在 [[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)|DSA]] → V4 CSA/HCA → V4.1 CSA2/HSI 谱系的起点（见 [[wiki/concepts/论文/DeepSeek-V4]]、[[wiki/concepts/论文/跨层 KV 复用与索引复用]]），本篇精读补齐了谱系源头的一手细节：indexer 蒸馏损失（公式 (3)(4)）、k=2048、detach 分开优化、两阶段 token 预算——这些正是理解后续版本「Indexer 跨层复用」改动的基线。

## 与其他概念卡的关系

- 架构主线：[[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]]（本篇精读的概念卡载体）、[[wiki/concepts/论文/MLA 多头潜在注意力]]、[[wiki/concepts/论文/DeepSeek-V3]]（前代）、[[wiki/concepts/论文/DeepSeek-V4]]、[[wiki/concepts/论文/DeepSeek-V4.1-Flash]]（后继）
- 推理系统：[[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/推理/Prefill 与 Decode]]、[[wiki/concepts/推理/长上下文 KV Cache 压缩]]、[[wiki/concepts/推理/FlashAttention]]、[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/论文/Mooncake 解耦推理架构]]
- 训练与并行：[[wiki/concepts/训练/专家并行 EP]]、[[wiki/concepts/训练/数据并行]]、[[wiki/concepts/论文/GRPO 大规模 RL 稳定性技术]]（本次新建）
- 通信栈：[[wiki/concepts/通信/NCCL]]、[[wiki/concepts/通信/AllReduce]]、[[wiki/concepts/论文/GIN 设备发起网络通信]]、[[wiki/concepts/论文/DeepEP 通信内核]]

## 知识缺口

- DSA lightning indexer 的头数 $H^I$、维度 $d^I$ 与 FP8 实现细节——论文未说明，需读 HuggingFace 开源实现（`DeepSeek-V3.2-Exp/inference`）
- Keep Routing 的具体实现层（rollout 元数据格式、训练侧强制路由的 kernel 支持）——论文未说明
- RL 阶段算力规模、rollout/训练集群配比、权重同步机制——论文未说明
- DSA top-k 稀疏 gather 与 PagedAttention 类 KV 布局的配合方式——论文未说明，可结合 [[wiki/concepts/推理/KV Cache]] 的待深挖项跟进
