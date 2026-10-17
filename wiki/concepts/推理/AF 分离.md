---
title: AF 分离（Attention-FFN 解耦）
tags: [AI-Infra, 推理, 系统架构, MoE]
aliases: [Attention-FFN Disaggregation, AFD, AF 分离]
status: active
last_reviewed: 2026-09-07
sources:
  - raw/笔记同步助手/2026-09-07/PD 分离之后，Attention-FFN（AF）分离为什么又火了？.md
  - raw/笔记同步助手/2026-09-07/一文讲透大模型并行推理架构.md
last_verified: 2026-10-17
---

# AF 分离（Attention-FFN 解耦）

一句话定义:把 Transformer block 内部的 **Attention** 与 **FFN(MoE Expert)** 拆到不同资源池,解决两者资源需求(带宽 vs 算力)失衡的问题,是 PD 分离之后的算子级解耦。

## 核心要点

- **PD 解决"什么时候算",AF 解决"谁来算"**:PD 按推理阶段拆,AF 按模型内部计算类型拆,两者非替代、可叠加
- **适用范围**:长上下文、小 batch Decode 的 Attention 常偏 KV 访存，足够多 token 的 Expert GEMM 可偏计算；小 token 专家、量化与路由不均也可能使 FFN 偏访存或调度受限，不能假定“HBM满/Tensor Core满”恒成立
- **做法**:Attention Pool(FlashAttention/KV Cache/QKV Projection)与 FFN Pool(MoE Router/Expert GEMM/Linear)之间只传 hidden state;Attention 卡优化 KV、FFN 卡优化 Tensor Core
- **通信预算**:比较每层 hidden-state 字节、链路有效带宽、启动/同步延迟及可重叠时间与 Expert 计算，标称速率不足以证明通信可忽略；机间实现暂缓
- **候选场景**:Attention/FFN 的实测资源需求分化且交接成本可接受时再评估，模型名称与星级排序不能替代同负载对照
- **判断标准**:比较同质量、同 TTFT/ITL SLO 下的 Goodput/成本；MoE、128K上下文和大集群都不是收益的充分或必要条件
- **演进路径**:业务级资源池 → 计算级资源池(Attention/FFN Worker)→ 统一推理资源池(Prefill/Decode/Attention/FFN 多池,由 AI 网关动态调度)
- **版本边界**:原资料的 RFC/成熟度只反映发表时点，本轮未核验各框架最新实现，不把历史状态当当前结论

## 与其他概念的关系

- 前置:[[PD 分离]]、[[Prefill 与 Decode]]
- 计算特性:[[Roofline 模型]](Memory vs Compute bound 的判据)
- 模型:[[专家并行 EP]](FFN 侧 MoE)、[[MoE 通信]]

## 待深挖(知识缺口)

- AF 分离中 hidden state 传输的带宽/延迟预算与 Expert 计算时间的定量关系
- SGLang/vLLM 的 AFD 生产级实现进展

> 适用边界与依据：[[wiki/concepts/推理/Prefill 与 Decode]]与 [[wiki/concepts/算子/Roofline 模型]]，需注明batch、形状、精度和计时范围；原始资料保留其来源身份。
