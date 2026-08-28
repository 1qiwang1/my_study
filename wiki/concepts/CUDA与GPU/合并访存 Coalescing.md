---
title: 合并访存 Coalescing
tags: [AI-Infra, CUDA, 性能]
aliases: [coalesced access, coalesced read, 内存合并, 全局内存事务]
status: active
last_reviewed: 2026-08-24
sources:
  - Codex 对话：2026-08-24 合并访存详解
  - raw/ai-infra/CUDA编程与GPU架构/CUDA 编程.md
---

# 合并访存(Coalescing)

一句话定义:一个 warp 的同一条 load/store 指令里,32 个线程访问的地址连续相邻时,硬件把请求合并成极少数内存事务一次搬完——这是全局内存(Global Memory)侧最重要的一条性能规则,与共享内存侧的 bank 冲突对应。

## 核心要点

- **硬件机制**:全局内存按 32B 扇区(sector)和 128B 缓存行组织;warp 的访存请求被内存子系统合并,落在同一扇区/缓存行的请求合为一个事务
- **理想形态**:32 线程 × 4B 连续 = 128B = 4 扇区,一次事务全部搬回,带宽利用率 100%
- **不合并形态**:大步长(`array[t*1024]`)、行优先矩阵按列访问、gather(按索引查表)、每线程跨行取同列——各自独占扇区/缓存行,事务数膨胀到最多 32 个
- **软件规则**:`threadIdx.x` 映射到连续地址(90% 场景);行优先矩阵 warp 沿 x(列方向)走 `matrix[ty*WIDTH+tx]` 即合并
- **工程手法**:
  1. threadIdx.x 连续寻址
  2. 转置先过共享内存(读入按行合并、共享内存内转置防 bank 冲突、写回按行合并)
  3. 向量化加载(float4:每线程 16B,32 线程 512B,指令与事务更少)
  4. 数据布局选 SoA(数组结构体)而非 AoS(结构体数组),保证同 warp 地址连续
- **与 bank 冲突的关系**:共享内存怕 bank 冲突(32 bank 并行,冲突→串行重放),全局内存怕不合并(扇区/缓存行事务,不合并→事务膨胀);都发生在 warp 一次访存粒度,是 kernel 优化最先检查的两件事
- **自查直觉**:盯住一个 warp 的 32 个地址——排成一排就是合并,散开就是没合并;一次 128B 事务 vs 32 次 4B 事务,搬的数据一样多,事务开销和带宽占用差 32 倍
- **注意**:合并访存是全局内存概念,全局内存没有 bank conflict(那是共享内存的);两者常被并列提及但机制不同

## 图示

![[Assets/CUDA内存合并.svg]]

*合并访问 vs 非合并访问:一次事务 vs 多次事务(自绘,图源 [[CUDA 编程要点]])*

## 与其他概念的关系

- 宿主:[[CUDA 编程要点]]、[[GPGPU 编程模型与架构]](warp 执行模型)
- 共享内存对应物:[[共享内存与 Bank 冲突]](padding/swizzle vs 连续寻址)
- 应用:矩阵转置/分块矩阵乘(先合并读入共享内存,再合并写回)
- 延迟标定:[[H20 与远端 GPU GMEM 延迟]](扇区/缓存行命中 vs miss)

## 应用/示例

```cpp
// ✅ 合并:thread t 读 array[t],地址连续
float v = array[threadIdx.x];

// ❌ 不合并:thread t 读 array[t*1024],每个线程隔 4KB
float v = array[threadIdx.x * 1024];

// ❌ 不合并:行优先矩阵按列读(warp 沿 ty 变化,stride=WIDTH)
float v = matrix[threadIdx.y * WIDTH + col];
```

## 待深挖(知识缺口)

- H20 上 32B 扇区粒度与 128B 缓存行的实测事务合并行为(ncu `l1tex__average_t_sectors_per_request` 等指标)
- gather/scatter 在 L2 命中率足够高时是否可忽略不合并的代价
- 向量化(float4)与对齐约束在非 16B 对齐 buffer 上的回退路径
