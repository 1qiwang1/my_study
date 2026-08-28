---
title: SIMT 与 SIMD
tags: [AI-Infra, CUDA, 架构]
aliases: [SIMT, SIMD, warp, 向量化]
status: active
last_reviewed: 2026-08-23
sources:
  - Codex 对话：2026-08-23 SIMT 与 SIMD 区别
  - raw/ai-infra/CUDA编程与GPU架构/GPGPU 编程模型与架构原理.md
---

# SIMT 与 SIMD

一句话定义:SIMD 是"一条指令处理多个数据"(显式向量,CPU SSE/AVX/NEON),SIMT 是"一条指令驱动多个线程"(标量编程、硬件隐式并行,GPU warp);两者底层都是单指令多数据通道,但编程抽象、发散代价与延迟隐藏完全不同。

## 核心要点

- **编程抽象**:SIMD 写向量代码(向量寄存器、显式向量化);SIMT 写标量线程代码,向量宽度由硬件隐藏(32 线程/warp)
- **硬件执行**:SIMD 单线程单 PC、向量寄存器;SIMT warp 共享取指译码、每线程独立寄存器(Volta 前共享 PC 锁步,Volta+ 独立线程调度但发射仍 warp 粒度)
- **发散代价**:SIMD 用 mask,两路都算、浪费固定比例 lane;SIMT 分支路径串行执行,惩罚正比于发散程度(warp 发散)
- **访存**:SIMD 要求连续+对齐向量;SIMT 每线程独立寻址,靠合并访存(coalescing)吃满带宽
- **延迟隐藏**:SIMD 靠 ILP/乱序/多核;SIMT 靠海量 warp 切换(TLP),零开销换入换出
- **性能关键**:SIMD 在向量化与数据布局(SoA vs AoS);SIMT 在占满 SM、避免发散、访存合并
- **关系**:SIMT 底层就是 32-lane 的 SIMD 机器 + 线程调度 + 分支处理,NVIDIA 称之为 SIMD 与 MIMD 的混合
- **类比**:SIMD 是宽传送带(要排好队才能上带);SIMT 是 32 个工人听同一句指令(各干各的零件)

## 与其他概念的关系

- 宿主:[[GPGPU 编程模型与架构]](SIMT/warp 发散)
- 存储:[[共享内存与 Bank 冲突]](warp 内访问模式决定冲突)
- 迁移:向量化 kernel → SIMT 的等价改写(每线程一个元素 + 合并访存)

## 待深挖(知识缺口)

- Hopper 上 warp 级指令(如 warpgroup MMA)与 SIMD 的关系
- SVE 等可变向量长度 SIMD 与 SIMT 的融合趋势(如 Grace 的向量化)
