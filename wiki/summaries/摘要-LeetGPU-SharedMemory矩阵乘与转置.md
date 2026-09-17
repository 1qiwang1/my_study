---
title: 摘要 — 【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置
tags: [AI-Infra, CUDA, 摘要]
source: raw/clippings/【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置.md
author: 都都涨知识
ingested: 2026-09-17
---

# 摘要:LeetGPU-day3 — Shared Memory 优化矩阵乘法和转置

## 一句话总结

从入门视角讲清"什么时候该用 shared memory":只有**被重复使用**的数据值得搬进片上缓存——向量加法是完美合并访存、搬了白搬;矩阵乘与转置才有 tile 复用的收益。

## 核心要点

- **合并访存的两个条件**:每个线程访问连续地址;所有线程访问方向一致(warp 内 32 个 float = 128 B 合并成一次事务)
- **判据**:先问数据是否重复使用。向量加法每线程只用一次 → 无收益;矩阵乘 $A_{row,k}$ 被同行线程复用、$B_{k,col}$ 被同列线程复用 → 必须缓存
- **内存层级**:Global(~400–800 cycles)、Shared(同一 block,几十 cycles)、Registers(最快)、Constant/Texture(只读,中等)
- **分块矩阵乘六步**:定义 tile → 声明 shared memory → 分块加载(边界置 0)→ `__syncthreads()` → 块内乘加 → 再同步 → 写回;tile 16×16、沿内积维循环
- **实测趋势(题目级基准,非规范实测)**:naive → tile16 约改进 200 ms;tile32 再改进约 120 ms;讨论区有人做到 100 ms 以下
- **转置的瓶颈相反**:读连续、**写跨步**;用 shared memory 暂存 tile 让写出也连续,并用 padding 避开 bank conflict

## 产出概念卡

- [[共享内存分块 Tiling 优化]]
- 相关:[[共享内存与 Bank 冲突]]、[[合并访存 Coalescing]]

## 待深挖

- H20 上的规范实测(tile 大小、occupancy、共享内存容量约束)
- `cp.async`/TMA 双缓冲在 tile 加载中的收益
