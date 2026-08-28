---
title: GPGPU 编程模型与架构
tags: [AI-Infra, CUDA]
aliases: [SIMT, Warp, SM, 存储层次]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/CUDA编程与GPU架构/GPGPU 编程模型与架构原理.md
---

# GPGPU 编程模型与架构

一句话定义:CUDA 的线程/存储/同步模型与 SM 硬件架构——SIMT 多线程、分层存储、warp 调度与计分牌。

## 核心要点

- 线程模型:Grid(线程网格)→ Block(线程块)→ Thread;blockIdx/threadIdx 索引
- 硬件映射:一个 block 跑在一个 SM 上;32 线程为一个 warp,SIMT 执行,分支导致 warp 发散
- 执行空间:`__global__`(host 启动,device 运行)、`__device__`、`__host__`、`__host__ __device__`
- 存储层次:寄存器(每线程)> 局部内存(溢出到全局)> 共享内存(block 内)> L1 > 全局 > 常量/纹理;SRAM vs DRAM
- 层次语义补充:共享内存与 L1 是**每 SM 私有**(block 内共享,不跨 SM);L2 是**全 GPU 共享**的一致性点(跨 CTA/SM 可见,对端 NVLink 写入也落在本卡 L2)——参见 [[共享内存与 Bank 冲突]]、[[H20 与远端 GPU GMEM 延迟]]
- 同步:`__syncthreads()`(block 内 barrier)、`__threadfence()`(内存栅栏)、cudaDeviceSynchronize(host-device)
- 协作组:可重构粒度(shuffle/vote/match);流(stream)实现任务级并行;原子操作是穿行化访问(锁)
- 架构:SM 阵列 + SP(CUDA 核心);零开销 warp 切换掩藏长延迟;计分牌记录寄存器写完成状态,顺序发射/乱序完成
- 性能约束:寄存器/共享内存/线程数共同限制每个 SM 的活跃线程块数

## 图示

![[Assets/GPGPU 编程模型与架构原理-1.png]]

*CUDA 线程网格 / 线程块 / 线程模型(图源:GPGPU 文档)*

![[Assets/GPGPU 编程模型与架构原理-2.png]]

*Warp 发散:同一 warp 内分支导致部分线程被屏蔽(图源:GPGPU 文档)*

![[Assets/GPGPU 编程模型与架构原理-3.png]]

*CUDA 存储层次(图源:GPGPU 文档)*

![[Assets/GPGPU 编程模型与架构原理-8.png]]

*CPU-GPGPU 异构计算系统(图源:GPGPU 文档)*

## 与其他概念的关系

- 通信视角:[[GPU P2P 内存访问与跨卡同步]]
- 实践:[[CUDA 编程要点]]

## 待深挖(知识缺口)

- 计分牌多端口硬件开销的具体设计
