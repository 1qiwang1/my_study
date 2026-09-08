---
title: 摘要 — Roofline 与 Prefill/Decode 瓶颈
tags: [AI-Infra, 算子, 推理, 摘要]
source: raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md + raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md
ingested: 2026-09-07
---

# 摘要:Roofline 与 Prefill/Decode 瓶颈

## 一句话总结

Roofline 用 `P = min(峰值算力, 带宽×算术强度)` 判 compute-bound vs memory-bound;Prefill 高算术强度偏算力,Decode 低算术强度偏带宽。

## 核心要点

- **算术强度** `I = FLOPs/Bytes`:vector add≈0.17、reduction≈0.25、朴素 matmul≈0.25(缺复用仍 memory-bound)、tiled matmul≈32
- **脊点** `I* = 峰值算力/带宽`:T4=25.3、A100=12.5、H100=15.2;FP16+TC 脊点更低
- **Prefill** 大矩阵权重复用高→compute-bound;**Decode** 每步 1 token 读全套权重+历史 KV→memory-bound
- **量化对 Decode 更对症**:权重减半直接减搬运;对 compute-bound 的 Prefill 收益要看低精度算力是否真被利用
- **三误判**:参数字节≠实际 HBM 流量;整机峰值不能直接预测延迟;端到端不能放单卡 Roofline

## 产出概念卡

- 新建 [[Roofline 模型]]
- 更新 [[计算访存比]]、[[Prefill 与 Decode]]

## 待深挖

- H20 FP16/TC 脊点精确计算与实测带宽
