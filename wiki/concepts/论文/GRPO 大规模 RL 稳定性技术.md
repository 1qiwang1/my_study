---
title: GRPO 大规模 RL 稳定性技术
tags: [AI-Infra, 训练, 论文]
aliases: [Scaling GRPO, Keep Routing, Keep Sampling Mask, Off-Policy Sequence Masking, 无偏 KL 估计]
status: active
last_reviewed: 2026-09-19
sources:
  - raw/PDFs/2512.02556v1.pdf
  - https://arxiv.org/html/2512.02556v1
---

# GRPO 大规模 RL 稳定性技术

一句话定义:DeepSeek-V3.2 §3.1 给出的四项 GRPO 扩展——无偏 KL 估计、离策略序列掩码、Keep Routing、Keep Sampling Mask——共同主题是消除「rollout 生产(推理框架)与策略更新(训练框架)分离」带来的一切不一致,以支撑超过预训练成本 10% 的 RL 算力扩展。

## 核心要点

- **无偏 KL 估计**(论文公式 (7)):对 K3 估计器乘重要性采样比 $\pi_\theta/\pi_{\mathrm{old}}$ 修正,使梯度无偏;原 K3 在 $\pi_\theta\ll\pi_{\mathrm{ref}}$ 时给出无界大权重梯度,噪声累积导致训练不稳。数学等领域弱 KL/无 KL 反而更好
- **Off-Policy Sequence Masking**(公式 (8)(9)):对「负优势且 $\frac{1}{|o_i|}\sum_t\log\frac{\pi_{\mathrm{old}}}{\pi_\theta}>\delta$」的序列置掩码 $M_{i,t}=0$;$\pi_{\mathrm{old}}$ 直接取推理框架返回的采样概率,因此同时覆盖 mini-batch 多次更新与训推数值不一致两个 off-policy 来源;只掩负优势序列(模型从自己的错误中受益最多)
- **Keep Routing**:保留采样时的 MoE 专家路由路径,训练时强制走同一路径——路由漂移会让活跃参数子空间突变、破坏优化;对 MoE RL 稳定性至关重要,自 DeepSeek-V3-0324 起沿用
- **Keep Sampling Mask**:保留 top-p/top-k 采样截断掩码并在训练中施加到 $\pi_\theta$,保证两策略动作空间一致(否则违反重要性采样前提);top-p + 该掩码能有效保持语言一致性

## 与其他概念的关系

- 出处:[[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]] 同篇论文(DeepSeek-V3.2),精读见 [[output/论文精读/DeepSeek-V3.2-论文精读-2026-09-19]]
- 相关:[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/训练/专家并行 EP]](Keep Routing 的路由即 EP dispatch 路由)
- 训推不一致的系统根源:[[wiki/concepts/通信/AllReduce]](浮点归约顺序)、[[wiki/concepts/推理/SGLang 推理框架]]

## 应用/示例

- DeepSeek-V3.2 / V3.2-Speciale 的混合 RL 阶段(GRPO,推理+agent+人类对齐合并为单阶段);RL 预算超预训练成本 10%,性能随预算持续上升未见顶(§4.1)
- 自建 RL 管线的检查清单:rollout 侧记录采样 logprob、截断掩码、专家路由表,随 token 一并传给训练侧

## 待深挖(知识缺口)

- Keep Routing 的实现层细节(rollout 元数据格式、训练侧强制路由的 kernel 支持)——论文未说明
- $\delta$、$\varepsilon$、$\beta$ 超参取值与敏感度——论文未说明
- 权重同步机制(训练→推理引擎的广播频率与通信路径)——论文未说明
