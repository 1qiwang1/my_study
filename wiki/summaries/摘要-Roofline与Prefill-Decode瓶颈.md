---
title: 摘要 — Roofline 与 Prefill/Decode 瓶颈
tags: [AI-Infra, 算子, 推理, 摘要]
source: raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md + raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md
ingested: 2026-09-07
last_verified: 2026-10-17
---

# 摘要:Roofline 与 Prefill/Decode 瓶颈

## 一句话总结

Roofline 用 `P = min(峰值算力, 带宽×算术强度)` 判 compute-bound vs memory-bound;Prefill 高算术强度偏算力,Decode 低算术强度偏带宽。

## 核心要点

- **算术强度校订**:FP32向量加1/12≈0.083 FLOP/B；求和忽略输出约0.25；无缓存复用的朴素FP32 GEMM约0.25；T×T shared-memory分块简化模型AI≈T/4，T=32约8，不保证跨脊点
- **脊点校订**:I*=Π/β，带宽相同时算力越高脊点越高。A100 80GB SXM稠密FP16/BF16 Tensor Core：312TFLOP/s÷2.039TB/s≈153.02 FLOP/B；详见[[Roofline 模型]]
- **阶段瓶颈**:大token批Prefill GEMM常偏计算，小batch Dense Decode常偏访存，需按模型、形状、精度、缓存和通信核验
- **量化对 Decode 更对症**:权重减半直接减搬运;对 compute-bound 的 Prefill 收益要看低精度算力是否真被利用
- **三误判**:参数字节≠实际 HBM 流量;整机峰值不能直接预测延迟;端到端不能放单卡 Roofline

## 产出概念卡

- 新建 [[Roofline 模型]]
- 更新 [[计算访存比]]、[[Prefill 与 Decode]]

## 待深挖

- H20 FP16/TC 脊点精确计算与实测带宽

> 适用边界与依据：[[wiki/concepts/算子/Roofline 模型]]及其中的官方规格/计量依据；原始资料保留其来源身份。
