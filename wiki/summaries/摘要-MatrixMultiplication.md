---
title: 摘要 — Matrix Multiplication
tags: [AI-Infra, CUDA, 算子, 摘要]
source: raw/ai-infra/算子/计算算子/Matrix Multiplication.md
ingested: 2026-08-21
---

# 摘要:Matrix Multiplication

## 一句话总结

朴素的 CUDA 矩阵乘内核示例:2D block/thread 索引 + 三重循环累加。

## 核心要点

- kernel:`row = blockIdx.y*blockDim.y + threadIdx.y`,col 同理
- 每个线程算 C 的一个元素,内层循环 N 次乘加
- host 端 16×16 block,grid 按 (K,M) 向上取整
- 实际高性能矩阵乘需分块 tile + 共享内存

## 产出概念卡

- [[CUDA 编程要点]]
