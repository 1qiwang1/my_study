---
title: Grouped GEMM
tags: [AI-Infra, 算子, CUDA, MoE]
aliases: [GroupedGEMM, 分组矩阵乘, Batch GEMM]
status: active
last_reviewed: 2026-09-08
sources:
  - raw/笔记同步助手/2026-09-08/为什么会有 Grouped GEMM.md
---

# Grouped GEMM

一句话定义:支持**不同形状矩阵分组**的 GEMM,取消 Batch GEMM"所有组形状必须相同"的约束,单次 kernel 启动、内部动态调度、零 padding,专门应对 LLM 推理里天然变长的分组。

## 核心要点

- **Batch GEMM 的问题**:`C[i]=A[i]×B[i]`,所有 A[i] 需同形状(M×K)、B[i] 需同形状(K×N);各组的 M 维度不同时只能 **padding 到最大值**,浪费算力(例:3 请求 M=2/4/8,pad 到 8 后浪费约 42%)
- **Grouped GEMM** `C[i]=A[i]×B[i],A[i]∈R^(Mi×K),B[i]∈R^(K×Ni)`:每组独立定形状,零 padding
- **LLM 推理两大来源**:
  - continuous batching:各请求序列长度天然不同,Decode 阶段 Q×K^T 的 M 维度就是各请求当前 token 数,组间差异极大
  - MoE 路由:每个专家分到的 token 数差异巨大(热门专家上百、冷门个位数),gate×weight 的 M 就是该专家 token 数
  - 两者叠加,分组数量≈batch_size×激活专家数 或 batch_size×heads,Padding 浪费率常超 50%
- **阶段决定策略**:Prefill M 大(128~4096)喂饱 Tensor Core;Decode M 小(1~32)要绕过对齐约束 + 负载均衡;同一策略两阶段效果可能相反(SwapAB 在 Prefill 反而加转置开销)
- **A100(bandwidth-bound,2TB/s/624TOPS)**:`mma.sync` 灵活、M 无硬对齐;优化靠 Group Fusion(小 M Group 逻辑拼成大 GEMM 一次 kernel)、Block Swizzling(打乱 CTA 提交顺序 Round-Robin 负载均衡)、L2 驻留、INT8/INT4 Tensor Core 原生
- **H20(算力弱带宽 4TB/s,148TFLOPS)**:`wgmma.mma_async` 异步、M 固定 64;SwapAb 把 `C[M,N]=A[M,K]B[K,N]` 转成 `C^T[N,M]`,把 M 的限制变成 N 的自由(M=16 不满足 M≥64,转后 N=16 只需 8 倍数);TMA 双缓冲流水线预取不同 Group 的 B;FP8 取代 INT8/INT4(吞吐 BF16 2 倍、无 K=32/64 对齐硬约束)
- **SwapAB 收益递减**:M 越大收益越小(LMSYS H20 部署 DS-R1 实测 BS=2 提升 8.1%、BS=20-56 仅 2%);理论上等变换,但 FP8 低精度下累加顺序改变可能引入舍入差,FlashInfer 以 M=32 为自动切换分界
- **三条认知**:阶段决定策略(M 大喂算力/M 小绕对齐+均衡)、架构决定路径(A100 灵活注册贵 vs H20 高效但 M 受限)、计算库因地制宜(DeepGEMM 为 MoE Decode 定制 Swizzle+FP8+JIT、CUTLASS 全场景通用)

## 与其他概念的关系

- 瓶颈判定:[[Roofline 模型]]、[[计算访存比]]
- 场景:[[MoE 通信]]、[[专家并行 EP]](MoE 路由)
- 硬件基础:[[CUDA 编程要点]]、[[SIMT 与 SIMD]]

## 待深挖(知识缺口)

- Grouped GEMM 在 H20 上 SwapAB 与 Group Fusion 互斥的量化平衡点
- DeepGEMM 的 Swizzle + JIT 与 CUTLASS 通用路径在 MoE Decode 的性能差距实测
