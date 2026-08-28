---
title: DeepSeek-V3
tags: [AI-Infra, 训练, 论文]
aliases: [MoE, MLA, DualPipe, FP8 训练, MTP]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/论文/DeepSeek-V3 Technical Report.md
---

# DeepSeek-V3

一句话定义:671B 参数 MoE 大模型(单 token 激活 37B),以无辅助损失负载均衡、FP8 训练、DualPipe 与 R1 蒸馏实现低成本顶级性能(278.8 万 H800 小时,约 557 万美元)。

## 核心要点

- 架构:1 共享专家 + 256 路由专家,每 token 激活 Top-8;**MLA** 低秩压缩 KV(缓存减 70%);sigmoid 亲和度
- **无辅助损失负载均衡**:动态偏置路由(γ=0.001)+ 极小序列级损失(α=0.0001),无 token 丢弃,专家专业化更高
- **MTP 多 token 预测**:串行预测模块共享嵌入/输出头,推理可丢弃;第二 token 接受率 85-90%,TPS 提升 1.8×,HumanEval +9.2%
- **DualPipe**:双向流水线调度,气泡减半;attention/dispatch/MLP/combine 手动重叠,MoE 跨节点 all-to-all 几乎完全隐藏
- **FP8 训练**:核心 GEMM 用 FP8,敏感层保留 BF16/FP32;1×128 tile 细粒度量化 + FP32 累加 + 统一 E4M3;速度翻倍、显存减半、损失误差 <0.25%
- 内存优化:重算 RMSNorm/MLA 上投影、CPU 侧 EMA、MTP 参数共享 → 无需 TP 即可训练
- 后训练:SFT(1.5M 样本,含 R1 长思维链蒸馏)+ GRPO RL + 自奖励
- 结果:首个 Arena-Hard 破 85% 的开源模型;MATH-500 90.2%

## 图示

![[Assets/DeepSeekV3-MoE.svg]]

*共享专家 + 256 路由专家,每 token 激活 Top-8(自绘)*

## 与其他概念的关系

- 通信模式:[[MoE 通信]]、[[流水线并行]]
- 推理优化:[[KV Cache]](MLA)
- 规模化参照:[[NCCLX 大规模集合通信]]

## 待深挖(知识缺口)

- YaRN 长上下文扩展细节
