---
title: AF 分离（Attention-FFN 解耦）
tags: [AI-Infra, 推理, 系统架构, MoE]
aliases: [Attention-FFN Disaggregation, AFD, AF 分离]
status: active
last_reviewed: 2026-09-07
sources:
  - raw/笔记同步助手/2026-09-07/PD 分离之后，Attention-FFN（AF）分离为什么又火了？.md
  - raw/笔记同步助手/2026-09-07/一文讲透大模型并行推理架构.md
---

# AF 分离（Attention-FFN 解耦）

一句话定义:把 Transformer block 内部的 **Attention** 与 **FFN(MoE Expert)** 拆到不同资源池,解决两者资源需求(带宽 vs 算力)失衡的问题,是 PD 分离之后的算子级解耦。

## 核心要点

- **PD 解决"什么时候算",AF 解决"谁来算"**:PD 按推理阶段拆,AF 按模型内部计算类型拆,两者非替代、可叠加
- **根因**:Attention 每生成一个 token 要读全部 KV cache → **Memory Bound**(HBM 满、Tensor Core 空);FFN(MoE Expert GEMM)→ **Compute Bound**(Tensor Core 满、HBM 空);挤在一张卡上不断切换工作状态,利用率低
- **做法**:Attention Pool(FlashAttention/KV Cache/QKV Projection)与 FFN Pool(MoE Router/Expert GEMM/Linear)之间只传 hidden state;Attention 卡优化 KV、FFN 卡优化 Tensor Core
- **通信成本**:若在 NVLink/NVSwitch/100G+ RDMA 内,传 hidden state 的开销通常远小于 Expert 计算时间
- **最适合模型**:MoE(★★★★★,Attention/Expert 差异最大)> 长上下文(★★★★☆)> Agent 场景(★★★★☆)> Dense 模型(★★☆☆☆,收益低)
- **判断标准**:同时满足 MoE + 长上下文(128K+) + 大规模集群,才值得重点关注
- **演进路径**:业务级资源池 → 计算级资源池(Attention/FFN Worker)→ 统一推理资源池(Prefill/Decode/Attention/FFN 多池,由 AI 网关动态调度)
- **现状**:SGLang/vLLM 尚无成熟生产级实现,属前沿;vLLM 2025-08 有 MoE AF 分离 RFC,NVIDIA 命名 AFD,华为有对应工作

## 与其他概念的关系

- 前置:[[PD 分离]]、[[Prefill 与 Decode]]
- 计算特性:[[Roofline 模型]](Memory vs Compute bound 的判据)
- 模型:[[专家并行 EP]](FFN 侧 MoE)、[[MoE 通信]]

## 待深挖(知识缺口)

- AF 分离中 hidden state 传输的带宽/延迟预算与 Expert 计算时间的定量关系
- SGLang/vLLM 的 AFD 生产级实现进展
