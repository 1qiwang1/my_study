---
title: GPU P2P 内存访问与跨卡同步
doc_type: concept
directions: [CUDA算子开发]
tags: [AI-Infra, CUDA, 通信]
aliases: [Peer Access, IPC, VMM]
status: active
last_reviewed: 2026-08-21
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-10-27
sources:
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/ll_a2a__funcs.h
  - https://docs.nvidia.com/cuda/parallel-thread-execution/
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html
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

## 跨卡协议的能力与生命周期前提

P2P可访问、原子作用域、发布顺序和缓冲回收是不同条件。先按 [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]] 圈出参与者，再按 [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]] 证明数据写入到读取的关系，最后按 [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]] 证明旧读取结束后才会覆盖。

对“GPU分配内存、只由GPU线程并发访问”的多GPU场景，CUDA C++ Memory Model §5.7.3要求核对相应 native P2P atomic 条件：从实际访问GPU到分配拥有者的相关有向GPU对查询 `cudaDevP2PAttrNativeAtomicSupported`，并检查API结果。`cudaDeviceCanAccessPeer` 或成功映射指针本身不能代替这项核验。managed/host-mapped等其他分配有各自前提，不能把一条P2P查询推广到全部system-scope场景。

system scope不自动提供会合、异步传输完成或进展保证；同卡device scope还需注意同步域边界。`ready=e`只说明本代可读，不能说明消费者已读完；重复调用、双缓冲、epoch及多stream共享实例都必须明确回收/隔离协议。

本次`last_verified`仅覆盖2026-10-18核对的官方原子作用域/内存类型条件与上述机制边界；没有重测Peer Access/IPC/VMM、vLLM实现或GPU通信性能。完整图解与验证方法见 [[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]。

## 读写目标与scope分开判断

GPU0用peer指针写GPU1接收区，是远程global store；GPU1轮询自己的接收区/本地inbox，是本地global load。两者都可能需要sys语义，因为scope覆盖通信参与者，地址决定物理目标。`.global`不等于“所有GPU”，`.local`是PTX每线程私有空间，不是“本卡显存”的简称。

2026-10-27核验PTX scope/state-space与NCCL v2.30.7-1的pointer、LLA2A和LSA实现：peer store与本地polling地址来源明确，原子能力/分配/生命周期仍需现场检查；未重测P2P、IPC、VMM。完整正反例见 [[output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议]] §3.1–3.2、§5.5–5.6、§7.4。

## 图示

![[Assets/CustomAR-2Stage同步.jpg]]

*2-Stage 同步流程:中间屏障需要 release-acquire 保证数据可见性(图源:剪藏文章)*

## 与其他概念的关系

- 应用:[[Custom AllReduce (vLLM)]]
- 硬件:[[PCIe 拓扑与通信性能]]、[[NVLink SHARP (NVLS)]]
- 上层库:[[NCCL]]

## 待深挖(知识缺口)

- CUDA 内存同步域(memory synchronization domains)细节
