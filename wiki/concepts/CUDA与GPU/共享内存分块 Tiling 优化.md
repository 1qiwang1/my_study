---
title: 共享内存分块 Tiling 优化
tags: [AI-Infra, CUDA]
aliases: [Tiling, 分块, shared memory 优化, tile]
status: active
last_reviewed: 2026-09-17
sources:
  - raw/clippings/【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置.md
---

# 共享内存分块 Tiling 优化

一句话定义:把被多个线程**重复使用**的 global memory 数据先搬进 shared memory,让 block 内线程复用,从而把重复的 global 读取压成一次;对矩阵乘而言就是分块(tiling),对转置而言是"用 shared memory 把跨步写转成连续写"。

## 核心要点

- **什么时候有用:先问"数据是否被重复使用"**
  - 向量加法 $C_i = A_i + B_i$:每个线程只用一次,且 warp 内连续访问 32 个 float(128 B)自动合并成一次事务——**完美的内存访问模式**,搬进 shared memory 毫无意义
  - 矩阵乘 $C_{row,col}=\sum_k A_{row,k}B_{k,col}$:$A_{row,k}$ 被同一行的多个线程重复读、$B_{k,col}$ 被同一列的多个线程重复读 → **重复读取必须缓存**
- **合并访存的两个条件**:每个线程访问连续地址;所有线程访问方向一致
- **内存层级与代价**(原著表格):

  | 类型 | 作用范围 | 访问速度 | 典型用途 |
  | --- | --- | --- | --- |
  | Global Memory | 所有线程 | 慢(~400–800 cycles) | 大规模数据 A/B/C |
  | Shared Memory | 同 block | 快(~几十 cycles) | 中间结果、复用数据 |
  | Registers | 线程独占 | 最快 | 局部变量 |
  | Constant/Texture | 全局只读 | 中等 | 常量、纹理 |

- **分块矩阵乘的六个步骤**:定义 tile 大小 → 声明 shared memory → 分块加载(带边界保护置 0)→ `__syncthreads()` → 块内乘加 → 再 `__syncthreads()` → 写回。tile 取 16×16(256 线程/block),沿内积维分块循环
- **实测趋势(作者在 LeetGPU 题目上的提交,属玩具级基准)**:
  - naive → `TILE_SIZE=16` 分块版,约改进 200 ms
  - `TILE_SIZE` 加大到 32(一个 warp 宽,更有效利用吞吐),再改进约 120 ms
  - 题目讨论区有人做到 100 ms 以下,作者尚未吃透其技巧
- **矩阵转置的瓶颈正好相反**:朴素实现"读是连续的,但写是跨步的" → 用 shared memory 暂存 tile,让写出也变成连续;经典补充是给 shared memory 数组加 padding 以避开 bank conflict(见 [[共享内存与 Bank 冲突]])
- **与本文档其他卡片的分工**:本卡讲"用 shared memory 做复用",访存模式与合并见 [[合并访存 Coalescing]],bank conflict 的成因与规避见 [[共享内存与 Bank 冲突]];真实性能结论必须按 [[GPU 性能计时与证据边界]] 的口径给出

## 与其他概念的关系

- 基础机制:[[共享内存与 Bank 冲突]]、[[合并访存 Coalescing]]
- 架构背景:[[GPGPU 编程模型与架构]]、[[CUDA 编程要点]]
- 应用:[[Grouped GEMM]](变长分组 GEMM 的 kernel 组织)、[[L2 Cache 与 Global Memory]]

## 待深挖(知识缺口)

- 本卡数据来自题目级基准,缺 H20 上的规范实测(tile 大小、occupancy、共享内存容量约束)
- 双缓冲/异步拷贝(`cp.async`、TMA)在 tile 加载中的收益
- 转置用 padding vs swizzle 的取舍,以及 8B/16B 向量化访问下的行为
- 与 [[Grouped GEMM]] 中变长分组的 tile 调度如何结合
