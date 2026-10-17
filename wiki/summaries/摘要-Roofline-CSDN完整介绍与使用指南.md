---
title: 摘要 — Roofline CSDN 完整介绍与使用指南
tags: [AI-Infra, 算子, 性能, 摘要]
source: raw/clippings/Roofline 性能分析模型：完整介绍与使用指南-CSDN博客.md
ingested: 2026-09-20
last_verified: 2026-10-17
---

# 摘要:Roofline 性能分析模型(CSDN 完整介绍与使用指南)

## 一句话总结

CPU/HPC 视角的 Roofline 通用教程:测 OI → 查硬件峰值 → 画 `min(Π, β·OI)` → 落点判边界,再用垂直/水平优化把点推向右上,工具链为 ERT/LIKWID/Intel Advisor。

## 核心要点

- **同义术语**:Operational Intensity(OI)= 算术强度 AI,FLOPs/Byte,跨 CPU/GPU 通用
- **合成示例**:100 GFLOPS / 20 GB/s 平台脊点 = 5;vector add OI=1/12≈0.083(memory-bound)、tiling 后 GEMM OI=15(compute-bound)
- **CPU峰值校订**:物理核心数×向量元素数×每周期向量FMA指令数×2×持续频率；不沿用未核验的i5约486GFLOPS例子，不能把逻辑线程当物理核心
- **四步用法**:测 OI(算法 FLOPs ÷ 读写字节)→ 查峰值算力/带宽 → 画斜线+水平线 → kernel 落点;点远低于屋顶 = 另有瓶颈(调度/访存模式/分支/同步/pipeline stall)
- **点移动策略**:垂直优化(向量化/多线程/提频)不改算法榨算力;水平优化(loop tiling/数据复用/减少冗余访存)提高 OI;目标都是向右上
- **多层 Roofline**:L1/L2/L3/DRAM 各有一条带宽斜线,形成多级天花板
- **工具链**:ERT(微基准实测真实天花板)、LIKWID(采样、低开销)、Intel SDE(二进制插桩、精确但慢)、Intel Advisor(自动多层 roofline + loop 级建议);文附 Matplotlib 绘图代码
- **理论推导价值**:会手算峰值才能判断"理论上限"是否可信(对应 GPU 侧三误判之一)

## 产出概念卡

- 更新 [[Roofline 模型]](OI 术语、CPU 峰值手算、点在屋顶之下、垂直/水平移动、多层 roofline、工具链)

## 待深挖

- GPU 侧对应工具(Nsight Compute/ncu)的多层 roofline 实测
- 本机用 ERT/LIKWID 跑一次经验 roofline,真实脊点对照理论值

> 适用边界与依据：[[wiki/concepts/算子/Roofline 模型]]及其中的官方规格/计量依据；原始资料保留其来源身份。
