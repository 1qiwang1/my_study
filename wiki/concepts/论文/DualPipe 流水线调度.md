---
title: DualPipe 流水线调度
tags: [AI-Infra, 训练, 论文]
aliases: [双向流水线, 计算通信重叠]
status: active
last_reviewed: 2026-09-28
sources:
  - raw/ai-infra/论文/DeepSeek-V3 Technical Report.md
  - raw/PDFs/2607.20145v3.pdf
---

# DualPipe 流水线调度

一句话定义:DeepSeek-V3 的双向流水线并行算法——从流水线两端同时输入微批次,把 MoE 的跨节点通信完全隐藏到计算里。

## 核心要点

- 问题:MoE 跨节点 all-to-all 通信让计算通信比仅 1:1
- **双向流水调度**:同时从流水线两端喂微批次,气泡比 1F1B 减少约 50%,优于 ZB1P
- 内存代价:需保持两份模型参数,但专家并行度高时开销可忽略(**注意:这条是场景相关的,超节点内 + 64 GB 单卡显存下不成立,见下方「反例条件」**)
- **四段重叠**:把每个 chunk 拆成 Attention → All-to-All 分发 → MLP → All-to-All 合并,手动调度前后向计算与通信重叠
- 效果:所有 all-to-all 与流水线通信都被计算隐藏;保持计算通信比不变时,规模扩大通信开销不增加

## 反例条件:什么时候**不该**用 DualPipe(SLAI T-Rex §2.2,一手)

昇腾 SuperPOD 上做 DeepSeek-V4-Pro(1.6T)全参训练时,团队在 PP=8 下**明确放弃 DualPipeV 改用 VPP**,两条理由都基于自己的 profile:

1. **显存不允许**:双向重叠要求每设备驻留两个 model chunk,参数与梯度大致翻倍,外加更多在飞 micro-batch 激活。实测在**更省内存的 VPP 下**峰值预留显存已达 **51.7–54.6 GB / NPU**(910C 单卡 64 GB),余量极窄;DualPipeV 的额外驻留「would readily overshoot this limit」,只能靠更小 micro-batch 或更重重计算换取,反而侵蚀其效率优势。
2. **更根本:要重叠的对象不是瓶颈**。DualPipe 的招牌能力是把专家并行 all-to-all 与计算重叠,而该场景的通信归因(表 1)显示 **A2A 只占通信时间的 14.5%**;通信由流水线 P2P(36.7%,主要是反映级间 bubble 与负载不均的**接收侧阻塞**)与 TP/DP AllReduce(48.4%)主导。VPP 用虚级细粒度交错压的恰是**主导项**(流水线 bubble)。

原文结论:「DualPipeV would incur a substantial memory penalty in exchange for accelerating a component that contributes marginally to our end-to-end latency」。团队同时声明「We will further investigate the optimal pipeline parallelism strategy in the near future」——即**这是解析推理 + 显存实测,没有真正跑过 DualPipeV 对照**。

**可迁移判据【推断】**:

$$\text{DualPipe 类双向重叠的收益} \;\approx\; \underbrace{\frac{T_{\text{A2A}}^{\text{exposed}}}{T_{\text{comm}}}}_{\text{要重叠对象的占比}} \times \underbrace{\mathbb{1}\big[\text{显存可容纳双 chunk}\big]}_{\text{可行性}}$$

两项任一接近零就该退回 VPP。对照 DeepSeek-V3 自身场景:跨节点 A2A 让计算通信比仅 1:1(占比高)、且专家并行度高使每设备驻留占比小(可行)——**两项都满足,所以那边用对了**。这说明上面「内存代价可忽略」这条经验是**场景相关**的,不是无条件成立。

## 图示

![[Assets/流水线并行.svg]]

*普通流水线的气泡概念(自绘;DualPipe 在此基础上从两端进料并重叠通信)*

## 与其他概念的关系

- 基础:[[wiki/concepts/训练/流水线并行]]
- 通信模式:[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/通信/MoE 训练通信瓶颈归因]](「A2A 占通信 14.5%」这条反例数据的来源方法)
- 宿主模型:[[wiki/concepts/论文/DeepSeek-V3]]
- 反例来源:[[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]](§2.2 选 VPP 弃 DualPipeV)、精读 [[output/论文精读/SLAI-T-Rex-论文精读-2026-09-28]]
- 相关调度:Zero-Bubble PP(在 SLAI T-Rex 图 3 中与 VPP / DualPipe / ETP 并列为可选并行执行策略)

## 待深挖(知识缺口)

- 与 ZB1P 的调度细节对比
- **VPP vs DualPipeV 的受控实测对照**:SLAI T-Rex 只给了「显存装不下 + A2A 占比小」的解析论证与 VPP 侧峰值显存(51.7–54.6 GB),作者自己声明会后续研究最优流水线策略,尚无对照实验数据
- 在 A2A 占比高但单卡显存也紧张的场景(如 H20 96 GB 上做 1T MoE),两个约束谁先失效
