---
title: 摘要 — Grouped GEMM
tags: [AI-Infra, 算子, 摘要]
source: raw/笔记同步助手/2026-09-08/为什么会有 Grouped GEMM.md
ingested: 2026-09-08
---

# 摘要:Grouped GEMM

## 一句话总结

Grouped GEMM 取消 Batch GEMM"所有组形状相同"的约束,用单 kernel 动态调度变长分组、零 padding;核心矛盾是"软件的不规则性 vs 芯片的规则性",Prefill/Decode 与 A100/H20 的优化路径截然不同。

## 核心要点

- **为什么需要**:continuous batching(各请求序列长度不同)+ MoE 路由(专家 token 数不均)使分组 M 维度极不规则,Batch GEMM padding 浪费可超 50%
- **Phase 定策略**:Prefill M 大喂 Tensor Core;Decode M 小绕对齐(WGMMA M=64 硬约束)+ 负载均衡(Block Swizzling)
- **A100(bandwidth-bound)**:mma.sync 灵活,M 无硬对齐;Group Fusion(逻辑拼小 Group)、Block Swizzling、L2 驻留、INT8/INT4 TC
- **H20(算力弱带宽高)**:wgmma M=64 硬约束 → SwapAB(把 M 限制变 N 自由,M=16 转后 N=16 只需 8 倍数);TMA 双缓冲流水线;FP8 取代 INT8/INT4
- **SwapAB 收益随 M 增大递减**(BS=2 提升 8.1% vs BS=20-56 仅 2%),FlashInfer 以 M=32 为分界
- **选型**:DeepGEMM(MoE Decode 定制 Swizzle+FP8+JIT)vs CUTLASS(全场景通用)

## 产出概念卡

- 新建 [[Grouped GEMM]]

## 待深挖

- SwapAB 与 Group Fusion 互斥的量化平衡;DeepGEMM vs CUTLASS 实测
