---
title: 摘要 — Vector Addition
tags: [AI-Infra, CUDA, 算子, 摘要]
source: raw/ai-infra/算子/计算算子/Vector Addition.md
ingested: 2026-08-21
---

# 摘要:Vector Addition

## 一句话总结

CUDA 向量加法示例:全局 tid + stride 步长循环 + #pragma unroll 处理 STEP 个元素,min() 防越界。

## 核心要点

- `tid = blockIdx.x*blockDim.x + threadIdx.x`;`stride = blockDim.x*gridDim.x`
- 每线程一次处理 STEP=32 个元素,`valid = min(STEP, N-base)` 防越界
- threadsPerBlock=256;blocksPerGrid 向上取整

## 产出概念卡

- [[CUDA 编程要点]]
