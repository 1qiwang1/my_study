---
title: CUDA 编程要点
tags: [AI-Infra, CUDA]
aliases: [内存合并, Bank 冲突, Pinned Memory]
status: active
last_reviewed: 2026-09-03
sources:
  - raw/ai-infra/CUDA编程与GPU架构/CUDA 编程.md
  - raw/ai-infra/算子/计算算子/Vector Addition.md
  - raw/ai-infra/算子/计算算子/Matrix Multiplication.md
  - raw/clippings/【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置.md
  - raw/clippings/CUDA Stream 与 NCCL 每 GPU Rank 映射.md
  - Codex 对话：2026-08-24 合并访存详解
---

# CUDA 编程要点

一句话定义:写出高性能 CUDA 内核的关键实践——索引习惯、内存合并、bank 冲突、锁页内存,以及入门内核示例。

## 核心要点

- CUDA Grid 是(列,行)习惯:blockIdx.x 是列方向、y 是行方向;仍按行优先
- **内存合并(coalescing)**:保证全局内存访问连续,是最重要的性能考量之一;32 线程连续 4B = 128B 一次事务,散开则事务数膨胀(细节见 [[合并访存 Coalescing]])
- **Bank 冲突**:共享内存按 bank 组织,同一 warp 访问同一 bank 会串行化,应避免
- **Pinned 内存**:异步拷贝(`cudaMemcpyAsync`)要求主机缓冲区页锁定(`cudaMallocHost`),否则退化为同步
- 示例:Vector Addition(全局 tid + stride 步长 + `#pragma unroll` 处理 STEP 个元素,边界用 min 防越界)
- 示例:Matrix Multiplication(2D block/thread 索引,朴素三重循环,适合入门;实际用分块+共享内存)

## 图示

![[Assets/CUDA内存合并.svg]]

*合并访问 vs 非合并访问:一次事务 vs 多次事务(自绘)*

## 与其他概念的关系

- 模型:[[GPGPU 编程模型与架构]]
- 异步执行队列:[[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]
- 跨卡扩展:[[GPU P2P 内存访问与跨卡同步]]
- 全局内存:[[合并访存 Coalescing]];共享内存:[[共享内存与 Bank 冲突]]

## 待深挖(知识缺口)

- ~~分块矩阵乘(共享内存 tile)优化~~ 已由 [[共享内存与 Bank 冲突]] 与 LeetGPU-day3 剪藏覆盖
- bank 冲突之外:共享内存 padding 与 swizzle 在 tensor core kernel 里的取舍
