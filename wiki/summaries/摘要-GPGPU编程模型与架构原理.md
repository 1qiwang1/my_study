---
title: 摘要 — GPGPU 编程模型与架构原理
tags: [AI-Infra, CUDA, 摘要]
source: raw/ai-infra/CUDA编程与GPU架构/GPGPU 编程模型与架构原理.md
ingested: 2026-08-21
---

# 摘要:GPGPU 编程模型与架构原理

## 一句话总结

CUDA 编程模型(线程/存储/同步/协作组/流)与 GPGPU 硬件架构(SM/warp/计分牌)的系统讲解。

## 核心要点

- SIMT:32 线程 warp 执行同一指令,分支导致发散
- 存储层次:寄存器/局部/共享/L1/全局/常量/纹理/主机锁页
- 同步:__syncthreads、__threadfence、cudaDeviceSynchronize、协作组
- 架构:SM+SP、零开销 warp 切换、计分牌(顺序发射乱序完成)

## 产出概念卡

- [[GPGPU 编程模型与架构]]
