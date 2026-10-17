---
title: GPU P2P 内存访问与跨卡同步
tags: [AI-Infra, CUDA, 通信]
aliases: [Peer Access, IPC, VMM, acquire-release]
status: active
last_reviewed: 2026-08-21
last_verified: 2026-10-17
sources:
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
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
  - CUDA C++ `volatile` 不保证原子性、内存顺序或线程间同步，不能概括为“保证绕过 L1、防止重排”。具体缓存行为需看指令和 cache modifier
  - 发布/消费协议用匹配的 **release-acquire** 及作用域：生产者写数据再 release 发布 flag，消费者 acquire 观察相应 flag 后读数据。跨 GPU 还需确认 system scope、内存/原子访问能力及 CUDA 平台约束；fence 本身不是参与者 barrier
- 典型场景:vLLM 2-Stage 中间的 producer/consumer 需要发布与消费顺序；入口/出口是否需要额外排序取决于具体实现、buffer 生命周期及调用间依赖，不能仅凭“1-Stage”名称断言不需要

## 图示

![[Assets/CustomAR-2Stage同步.jpg]]

*2-Stage 同步流程:中间屏障需要 release-acquire 保证数据可见性(图源:剪藏文章)*

## 与其他概念的关系

- 应用:[[Custom AllReduce (vLLM)]]
- 硬件:[[PCIe 拓扑与通信性能]]、[[NVLink SHARP (NVLS)]]
- 上层库:[[NCCL]]

## 待深挖(知识缺口)

- CUDA 内存同步域(memory synchronization domains)细节
