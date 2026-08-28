---
title: GPU P2P 内存访问与跨卡同步
tags: [AI-Infra, CUDA, 通信]
aliases: [Peer Access, IPC, VMM, acquire-release]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md
---

# GPU P2P 内存访问与跨卡同步

一句话定义:让 GPU 直接读写其他 GPU 显存的三种方式(Peer Access / IPC / VMM),以及跨卡同步所需的**内存一致性语义**。

## 核心要点

- 三种跨卡内存访问方式:
  1. **同进程 Peer Access**:`cudaDeviceEnablePeerAccess` 后直接传指针
  2. **多进程 IPC**:`cudaIpcGetMemHandle` 获取句柄 → MPI 广播 → `cudaIpcOpenMemHandle`(+`cudaIpcMemLazyEnablePeerAccess`);vLLM Custom AR 用此方式
  3. **VMM(虚拟内存管理)**:物理/虚拟地址分离;NCCL 内部主要采用
- 同步语义:
  - `volatile` 只保证绕过 L1 + 防止编译器重排,**不保证跨 GPU 的数据可见性顺序**
  - 需要严格可见性时用 **release-acquire**:写 flag 前数据必须已可见;读到 flag 后才允许读数据
- 典型场景:vLLM 2-Stage 中间同步(release-acquire 配对);1-Stage 的入口/出口 barrier 不需要

## 图示

![[Assets/CustomAR-2Stage同步.jpg]]

*2-Stage 同步流程:中间屏障需要 release-acquire 保证数据可见性(图源:剪藏文章)*

## 与其他概念的关系

- 应用:[[Custom AllReduce (vLLM)]]
- 硬件:[[PCIe 拓扑与通信性能]]、[[NVLink SHARP (NVLS)]]
- 上层库:[[NCCL]]

## 待深挖(知识缺口)

- CUDA 内存同步域(memory synchronization domains)细节
