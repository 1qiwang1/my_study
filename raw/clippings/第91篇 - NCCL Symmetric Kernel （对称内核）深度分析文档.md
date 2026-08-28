---
title: "第91篇 - NCCL Symmetric Kernel （对称内核）深度分析文档"
source: "https://zhuanlan.zhihu.com/p/1983282727542342786"
author:
  - "[[常平]]"
published:
created: 2026-08-21
description: "1. 概述1.1 什么是Symmetric KernelNVIDIA NCCL 中的 Symmetric Memory（对称内存）/Symmetric Kernel（对称内核） 是自 NCCL 2.27 版本起引入的一项核心特性。专为支持对称内存（Symmetric Memory）和LSA（Local …"
tags:
  - "clippings"
ingested: false
---
[收录于 · 大模型训练、推理与AI云平台](https://www.zhihu.com/column/c_1491039346714746880)

8 人赞同了该文章

### 1\. 概述

### 1.1 什么是Symmetric Kernel

NVIDIA NCCL 中的 **Symmetric Memory** （对称内存）/Symmetric Kernel（对称内核） 是自 NCCL 2.27 版本起引入的一项核心特性。专为支持 **对称内存（Symmetric Memory）** 和 **[LSA](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=LSA&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiJMU0EiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.kqba1Dnmr7_RuonSfgcmPaIOi4Llsy-zz_9wTOu3EUY&zhida_source=entity) （Local Shared Address）** 技术而设计。它通过一套创新的机制，使得在一个节点（Node）内，所有通过 [NVLink](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=NVLink&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiJOVkxpbmsiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.hTpJYGp8dXnJE5_3dxmPkkEG3lsqmftaGu3cpSfCmBo&zhida_source=entity) 连接的 GPU 能够以 **相同的 [虚拟地址](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E8%99%9A%E6%8B%9F%E5%9C%B0%E5%9D%80&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLomZrmi5_lnLDlnYAiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.L4U9jP6Y7DbfA-ZwcgMzVJ6rJPLIR-hEH2uAoYxbxi0&zhida_source=entity)** 来访问彼此的内存。这项技术旨在显著降低 [集合通信](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLpm4blkIjpgJrkv6EiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.zJekIbLz8RrhC3WPCyAza23LmYiuBDvli19IlDNp32Y&zhida_source=entity) 操作的延迟，特别是在小数据量通信场景下，性能提升非常显著。 **NCCL版本:**（ `master commit b17addf19bd427f349d262d7734cebde33ea992e` ）。

**核心特征**:

- 利用GPU对称内存空间进行直接跨GPU访问
- 基于NVLS（NVLink Sharp）和 [Multimem](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=Multimem&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiJNdWx0aW1lbSIsInpoaWRhX3NvdXJjZSI6ImVudGl0eSIsImNvbnRlbnRfaWQiOjI2NzYyMTI0NiwiY29udGVudF90eXBlIjoiQXJ0aWNsZSIsIm1hdGNoX29yZGVyIjoxLCJ6ZF90b2tlbiI6bnVsbH0.xdh_zi8xfRAuDgYqWqc35aFZ1XsvNtrj2H11OYVh3ns&zhida_source=entity) 硬件加速
- 单内核多任务批处理能力
- 针对小消息延迟和大消息带宽同时优化

**文件组织**:

```
nccl/src/
├── sym_kernels.cc           # 主机端调度与内核选择
├── scheduler/
│   └── symmetric_sched.cc   # 对称任务调度器
├── include/
│   └── sym_kernels.h        # 数据结构定义
└── device/symmetric/
    ├── kernel.cuh           # 内核函数声明
    ├── primitives.cuh       # 基础原语
    ├── all_reduce.cuh       # AllReduce实现
    ├── all_gather.cuh       # AllGather实现
    ├── reduce_scatter.cuh   # ReduceScatter实现
    └── generate.py          # 代码生成脚本
```

为了快速把握其核心运作方式，下图直观地展示了 Symmetric Memory 的关键 [映射机制](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E6%98%A0%E5%B0%84%E6%9C%BA%E5%88%B6&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLmmKDlsITmnLrliLYiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9._VhRDarBENsFvpn54tOHlcuaIqFSeDa2DIMopsx_M6s&zhida_source=entity) ：

![](https://picx.zhimg.com/v2-93c076dbc4b0a93ab703e24ba3926051_1440w.jpg)

sym mem

### 技术原理浅析

Symmetric Memory 的实现深度依赖于 CUDA 的 **[虚拟内存管理](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E8%99%9A%E6%8B%9F%E5%86%85%E5%AD%98%E7%AE%A1%E7%90%86&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLomZrmi5_lhoXlrZjnrqHnkIYiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.v9CTDOGN6igHr4F24maBsuxa8_mnTaj8ZoNur-u5xoQ&zhida_source=entity)** 机制。其核心思想可以概括为：在每个 GPU 上预留一大段连续的 [虚拟地址空间](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E8%99%9A%E6%8B%9F%E5%9C%B0%E5%9D%80%E7%A9%BA%E9%97%B4&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLomZrmi5_lnLDlnYDnqbrpl7QiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.4pxxemevD4PDm5r6O2sugujlQtTWAqlLaqhWMtA7TbY&zhida_source=entity) ，然后将所有参与通信的 GPU 的物理内存，按照固定的 [偏移量](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%81%8F%E7%A7%BB%E9%87%8F&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLlgY_np7vph48iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.nNdN7watf_N_v3oCbl8C0GYe1Zj78NNLAk-QvAyVxeE&zhida_source=entity) ，“映射”到每个 GPU 的这段虚拟地址空间中相同的位置。

这意味着，一块特定的 [物理内存](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=2&q=%E7%89%A9%E7%90%86%E5%86%85%E5%AD%98&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLniannkIblhoXlrZgiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MiwiemRfdG9rZW4iOm51bGx9.bm5G3hGTwQfAMY-cgga4H3m8LZbpyCmrcYX-WAjZ4lE&zhida_source=entity) 在所有 GPU 的视角下，都出现在自己虚拟地址空间的同一个地址上，从而实现了地址的“对称”。这种设计带来了两大根本性优势：

1. **直接通信与 [零拷贝](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E9%9B%B6%E6%8B%B7%E8%B4%9D&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLpm7bmi7fotJ0iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.f_dgrd-HiuF6Z8enrOvCufnD_HSyx3FY32Peb-JC6JE&zhida_source=entity)** ：GPU 在执行集合通信时，可以直接通过负载（Load）和存储（Store）指令访问其他 GPU 的对称内存区域，就像操作 [本地内存](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E6%9C%AC%E5%9C%B0%E5%86%85%E5%AD%98&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLmnKzlnLDlhoXlrZgiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.8cRUv8vqD5QsNlNPNdv03Zex-HtDaLsrgHRptZJRCdQ&zhida_source=entity) 一样。这彻底消除了 [传统通信](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E4%BC%A0%E7%BB%9F%E9%80%9A%E4%BF%A1&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLkvKDnu5_pgJrkv6EiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.P_ogNmXcc4F-mOzpFRgHGP5eaTa_D33sBmTse4ub6-A&zhida_source=entity) 模式中先将数据拷贝到 [临时缓冲区](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E4%B8%B4%E6%97%B6%E7%BC%93%E5%86%B2%E5%8C%BA&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLkuLTml7bnvJPlhrLljLoiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.kJBH4klzbivEfTxMJRt0W36oAITLUbONyaua8gb6AVM&zhida_source=entity) 的开销，即实现了“零拷贝”。
2. **硬件能力利用** ：它使得 NCCL 能够充分利用 NVSwitch 的硬件多播和归约 [计算能力](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E8%AE%A1%E7%AE%97%E8%83%BD%E5%8A%9B&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLorqHnrpfog73lipsiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.ac0zHAPTf5I0twJrpLS1XZaL3n6hKPnszsZPS7P6Mmg&zhida_source=entity) 。例如，在 AllReduce 操作时，NVSwitch 可以在 [数据交换](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E6%95%B0%E6%8D%AE%E4%BA%A4%E6%8D%A2&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLmlbDmja7kuqTmjaIiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.-HWPCk0UsEIW-YP04lEwNroLnV0DRLEdXRThaU51MWM&zhida_source=entity) 的过程中直接完成规约操作，将结果广播出去，从而极大提升效率。

### 为何性能卓越？

与传统的中转缓冲区模型相比，Symmetric Memory 带来了性能上的飞跃，主要体现在以下几点：

- **极低的延迟** ：特别是对于小数据量的通信，延迟降低效果极为明显，官方数据显示某些场景下可提升高达 **7.6 倍** 。
- **更高的 [带宽利用率](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%B8%A6%E5%AE%BD%E5%88%A9%E7%94%A8%E7%8E%87&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLluKblrr3liKnnlKjnjociLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.2Ba7OgyQgjR-UK4neRE9JuUd_iqWQTjZzwfEwQXK9Rk&zhida_source=entity)** ：避免了不必要的数据拷贝，使 NVLink 等高带宽互连的性能得到更极致的发挥。
- **更少的 [流式多处理器](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E6%B5%81%E5%BC%8F%E5%A4%9A%E5%A4%84%E7%90%86%E5%99%A8&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLmtYHlvI_lpJrlpITnkIblmagiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.kTPKW_2yTSLSqLWOzqc_GHu5FP8O-7_JNwTcXrLX5JI&zhida_source=entity) 占用** ：由于将部分归约计算卸载到了 NVSwitch，节省了 GPU 计算核心的资源，使其能更专注于模型计算。

### 1.2 核心优势

### 1.2.1 延迟优化

```
传统NCCL内核:
  1KB消息: ~11.5μs (Hopper H100)
  
Symmetric内核 (LL协议):
  1KB消息: ~8.5μs (Hopper H100, AllGather)
  
性能提升: ~26%
```

### 1.2.2 带宽优化

```
传统内核:
  AllReduce 1GB: ~600 GB/s (8-GPU Hopper)
  
Symmetric内核 (RSxLDMC_AGxSTMC):
  AllReduce 1GB: ~1000 GB/s (8-GPU Hopper, NVLS)
  
性能提升: ~67%
```

### 1.2.3 多任务批处理

传统NCCL每次启动处理一个集合操作，而Symmetric Kernel支持：

- 单次内核启动处理多个相同类型的集合操作
- 减少内核启动开销（~5-10μs per launch）
- 更好的GPU利用率

### 1.3 架构定位

```
NCCL架构层次:
┌─────────────────────────────────────────────┐
│   NCCL API (ncclAllReduce, ncclAllGather)   │
└──────────────────┬──────────────────────────┘
                   │
┌──────────────────▼──────────────────────────┐
│          Scheduler (ncclEnqueueCheck)       │
│  ┌────────────────────────────────────────┐ │
│  │  Symmetric Task Detection & Grouping   │ │
│  │  (ncclMakeSymmetricTaskList)           │ │
│  └────────────────┬───────────────────────┘ │
└───────────────────┼─────────────────────────┘
                    │
        ┌───────────┴──────────┐
        │                      │
┌───────▼──────┐     ┌─────────▼─────────┐
│  Symmetric   │     │  Traditional      │
│   Scheduler  │     │   Scheduler       │
│  (sym_sched) │     │  (channel-based)  │
└───────┬──────┘     └─────────┬─────────┘
        │                      │
┌───────▼──────────────────────▼─────────┐
│      Device Kernels Execution          │
│  ┌──────────────┐  ┌─────────────────┐ │
│  │ Symmetric    │  │ Traditional     │ │
│  │ Kernels      │  │ Kernels         │ │
│  │ (AGxLL_R,    │  │ (LL, LL128,     │ │
│  │  RSxLDMC,    │  │  Simple)        │ │
│  │  STMC)       │  │                 │ │
│  └──────────────┘  └─────────────────┘ │
└────────────────────────────────────────┘
```

**决策路径**: 1, 用户调用 `ncclAllReduce(data, count, ...)` 2, Scheduler检测是否满足Symmetric条件:

- 数据在 [对称内存窗口](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%AF%B9%E7%A7%B0%E5%86%85%E5%AD%98%E7%AA%97%E5%8F%A3&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLlr7nnp7DlhoXlrZjnqpflj6MiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.aFAM-2sig0kTFZd-MUPtLpXvtm5zu138m_W2jNuICvE&zhida_source=entity) 中 (`NCCL_WIN_COLL_SYMMETRIC`)
- 支持的集合操作类型 (AllReduce/AllGather/ReduceScatter)
- 单节点内通信 (`comm->nNodes == 1`) 3, 满足条件 → Symmetric Scheduler → 选择最优Symmetric Kernel 4, 不满足 → Traditional Scheduler → 传统Channel-based内核

### 2\. 核心数据结构

### 2.1 ncclSymkDevWork - 任务描述符

**定义** (`sym_kernels.h:62-69`):

```
struct alignas(16) ncclSymkDevWork {
  uint64_t redOpArg;                      // Reduction操作参数(如PreMulSum的multiplier)
  size_t nElts;                           // 元素数量
  struct ncclWindow_vidmem* inputWin;     // 输入内存窗口(对称内存)
  struct ncclWindow_vidmem* outputWin;    // 输出内存窗口(对称内存)
  size_t inputOff;                        // 输入偏移量(相对窗口基址)
  size_t outputOff;                       // 输出偏移量
  uint64_t rootRank;                      // Root rank (用于Broadcast/Reduce)
  uint64_t sChannelId:16;                 // 起始通道ID
  uint64_t nChannels:16;                  // 使用的通道数量
  uint64_t padding:32;
};
```

**字段详解**:

| 字段 | 类型 | 说明 | 典型值 |
| --- | --- | --- | --- |
| redOpArg | uint64\_t | Reduction操作参数，对于Sum操作通常为0 | 0 (ncclSum) |
| nElts | size\_t | 当前work处理的元素数量 | 对齐到CELL\_SIZE(1024字节) |
| inputWin | ptr | 输入数据所在的对称内存窗口指针 | GPU设备指针 |
| outputWin | ptr | 输出数据所在的对称内存窗口指针 | GPU设备指针 |
| inputOff | [size\_t](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=5&q=size_t&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiJzaXplX3QiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6NSwiemRfdG9rZW4iOm51bGx9.znKEDFwB7h33Cunmtao7QS9WVEA8cvN6Sjjw4OsapZo&zhida_source=entity) | 相对窗口基址的偏移量(字节) | 原始偏移+分区偏移 |
| outputOff | size\_t | 输出偏移量(字节) | 与inputOff可能不同 |
| sChannelId | 16bit | 该work开始使用的channel索引 | 0-63 |
| nChannels | 16bit | 该work跨越的channel数量 | 1-64 |

**[内存对齐](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%86%85%E5%AD%98%E5%AF%B9%E9%BD%90&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLlhoXlrZjlr7npvZAiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.5vvG0_8e-Pv2Uwg1KuVaLnFyIC12_tKydL89Zikc9kU&zhida_source=entity)**: 16 [字节对齐](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%AD%97%E8%8A%82%E5%AF%B9%E9%BD%90&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLlrZfoioLlr7npvZAiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.MgWqSdCzf3PBJlUIh6_YDj3zyCmdBnPFoj2DNeSr7UY&zhida_source=entity) 确保GPU高效访问，避免跨cache line访问。

**创建流程** (`sym_kernels.cc:372-383`):

```
ncclResult_t ncclSymkMakeDevWork(struct ncclComm* comm, 
                                 struct ncclTaskColl* task, 
                                 struct ncclSymkDevWork* outDevWork) {
  outDevWork->rootRank = task->root;
  outDevWork->redOpArg = task->opDev.scalarArg;  // Reduction参数
  outDevWork->nElts = task->count;               // 元素数量
  outDevWork->inputWin = task->sendWin->vidmem;  // 输入窗口
  outDevWork->inputOff = (uint8_t*)task->sendbuff - (uint8_t*)task->sendWin->userPtr;
  outDevWork->outputWin = task->recvWin->vidmem; // 输出窗口
  outDevWork->outputOff = (uint8_t*)task->recvbuff - (uint8_t*)task->recvWin->userPtr;
  outDevWork->sChannelId = 0xffff;               // 调度器稍后填充
  outDevWork->nChannels = 0;
  return ncclSuccess;
}
```

### 2.2 ncclSymkDevWorkArgs - 内核参数

**定义** (`sym_kernels.h:71-87`):

```
struct alignas(16) ncclSymkDevWorkArgs {
  struct ncclSymkDevComm kcomm;     // 设备通信器(包含devComm和lsaLLA2A)
  int nMaxChannels;                 // 最大通道数
  
  // 动态大小数组(通过辅助函数访问):
  // ncclSymkChannelWorkRange channelWorkRange[nMaxChannels];
  // ncclSymkDevWork works[nWorks];
  
  // 辅助函数
  __host__ static constexpr size_t calcArgsSize(int nChannels, int nWorks) {
    return alignUp(sizeof(ncclSymkDevWorkArgs), 16) 
         + alignUp(nChannels * sizeof(ncclSymkChannelWorkRange), 16) 
         + nWorks * sizeof(ncclSymkDevWork);
  }
  
  __host__ __device__ ncclSymkChannelWorkRange* getWorkRange() const {
    return (ncclSymkChannelWorkRange*)((uint8_t*)this + alignUp(sizeof(ncclSymkDevWorkArgs), 16));
  }
  
  __host__ __device__ ncclSymkDevWork* getWorks(int nChannels) const {
    return (ncclSymkDevWork*)((uint8_t*)this->getWorkRange() 
                            + alignUp(nChannels * sizeof(ncclSymkChannelWorkRange), 16));
  }
};
```

**内存布局**:

```
偏移量0:    ┌────────────────────────────────┐
            │  ncclSymkDevWorkArgs (固定头)  │
            │  - kcomm (devComm + lsaLLA2A)  │  ~80字节
            │  - nMaxChannels                │
            ├────────────────────────────────┤ ← 16字节对齐
偏移量80:   │  ncclSymkChannelWorkRange[0]   │
            │  ncclSymkChannelWorkRange[1]   │  4字节/条目
            │  ...                           │  (nMaxChannels条)
            │  ncclSymkChannelWorkRange[N-1] │
            ├────────────────────────────────┤ ← 16字节对齐
偏移量X:    │  ncclSymkDevWork[0]            │
            │  ncclSymkDevWork[1]            │  80字节/条目
            │  ...                           │  (nWorks条)
            │  ncclSymkDevWork[W-1]          │
            └────────────────────────────────┘
            
总大小 = alignUp(80, 16) + alignUp(nMaxChannels*4, 16) + nWorks*80
```

**4KB限制**: 使用 `ncclSymkDevWorkArgs4K` union确保参数不超过4KB（GPU常量内存限制）。

### 2.3 ncclSymkChannelWorkRange - 通道工作范围

**定义** (`sym_kernels.h:56-59`):

```
struct ncclSymkChannelWorkRange {
  uint16_t workHi;    // 结束work索引(inclusive)
  uint16_t fracHi;    // 16位分数[0, 0x10000), 表示在work内的结束位置
};
```

**分数编码**:

- `fracHi = 0x0000`: work的开始位置
- `fracHi = 0x7FFF`: work的50%位置
- `fracHi = 0xFFFF`: work的结束位置（100%）

**工作范围计算示例**:

假设:

- Channel 0: `{workHi=0, fracHi=0x7FFF}` → 处理Work 0的\[0%, 50%)
- Channel 1: `{workHi=1, fracHi=0xFFFF}` → 处理Work 0的\[50%, 100%) + Work 1的\[0%, 100%\]
- Channel 2: `{workHi=1, fracHi=0xFFFF}` → 处理Work 1的\[0%, 100%\]

**获取范围逻辑** (`primitives.cuh:44-67`):

```
template<typename T>
__device__ void getWorkRange(int block, 
                             uint16_t& workLo, size_t& indexLo,
                             uint16_t& workHi, size_t& indexHi) {
  constexpr int EltPerCell = NCCL_SYM_KERNEL_CELL_SIZE / sizeof(T);  // 1024字节/元素大小
  
  // 确定起始位置
  workLo = (block==0) ? 0 : channelWorkRange[block-1].workHi;
  uint32_t fracLo = (block==0) ? 0 : channelWorkRange[block-1].fracHi + 1;
  
  // 跨work边界处理
  if (fracLo == 0x10000) {
    workLo++;
    fracLo = 0;
  }
  
  // 计算元素索引
  ncclSymkDevWork const& dwLo = devWork[workLo];
  indexLo = ((fracLo * divUp(dwLo.nElts, EltPerCell)) >> 16) * EltPerCell;
  
  // 确定结束位置
  workHi = channelWorkRange[block].workHi;
  uint32_t fracHi = channelWorkRange[block].fracHi + 1;
  ncclSymkDevWork const& dwHi = devWork[workHi];
  indexHi = min(((fracHi * divUp(dwHi.nElts, EltPerCell)) >> 16) * EltPerCell, dwHi.nElts);
}
```

### 2.4 ncclSymkState - 通信器状态

**定义** (`sym_kernels.h:51-54`):

```
struct ncclSymkState {
  bool initialized;                // 是否已初始化
  struct ncclSymkDevComm kcomm;    // 设备通信器
};

struct ncclSymkDevComm {
  struct ncclDevComm devComm;      // 标准设备通信器
  struct ncclLLA2AHandle lsaLLA2A; // LSA的LL All-to-All句柄
};
```

**[初始化流程](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%88%9D%E5%A7%8B%E5%8C%96%E6%B5%81%E7%A8%8B&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLliJ3lp4vljJbmtYHnqIsiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.CB7w3L1tYpCtP9uB19GzhbnVKnqk4UhQxKH2arOQoUA&zhida_source=entity)** (`sym_kernels.cc:217-238`):

```
ncclResult_t ncclSymkInitOnce(struct ncclComm* comm) {
  struct ncclSymkState* symk = &comm->symkState;
  if (!symk->initialized) {
    symk->initialized = true;
    
    // 设置设备通信器需求
    struct ncclDevCommRequirements reqs = {};
    reqs.lsaMultimem = comm->nvlsSupport;           // 需要NVLS Multimem支持
    reqs.lsaBarrierCount = ncclSymkMaxBlocks;       // Barrier数量=最大CTA数(64)
    
    // 创建LL All-to-All资源(用于LL协议)
    struct ncclDevResourceRequirements lla2aReq;
    ncclLLA2ACreateRequirement(
      ncclSymkMaxBlocks,                            // 最大CTA数
      ncclLLA2ACalcSlots(
        ncclTeamLsa(comm).nRanks * ncclSymkMaxThreads,  // slot数量
        ncclSymkLLMaxEltSize                            // 元素大小(8字节)
      ),
      &symk->kcomm.lsaLLA2A,
      &lla2aReq
    );
    lla2aReq.next = reqs.resourceRequirementsList;
    reqs.resourceRequirementsList = &lla2aReq;
    
    // 仅单节点支持
    if (comm->nNodes == 1) {
      NCCLCHECK(ncclDevrCommCreateInternal(comm, &reqs, &symk->kcomm.devComm));
    }
  }
  return ncclSuccess;
}
```

**资源需求**:

- LSA Barrier: 64个（每个CTA一个）
- LL All-to-All Slots: `nRanks * 512 threads * 8 bytes`
- Multimem支持: 需 [CUDA 12.1+](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=CUDA+12.1%2B&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiJDVURBIDEyLjErIiwiemhpZGFfc291cmNlIjoiZW50aXR5IiwiY29udGVudF9pZCI6MjY3NjIxMjQ2LCJjb250ZW50X3R5cGUiOiJBcnRpY2xlIiwibWF0Y2hfb3JkZXIiOjEsInpkX3Rva2VuIjpudWxsfQ.shoWLaEnK5hUTgl1j2yX7BG0M7xAhcVZ3ytlp9kLIJk&zhida_source=entity) 和 [Hopper架构](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=Hopper%E6%9E%B6%E6%9E%84&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiJIb3BwZXLmnrbmnoQiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.fys97eB8y1z1Bg9Ys1eJlACexe3KlLrgcT0pZude7Yk&zhida_source=entity)

### 3\. 内核类型与算法

### 3.1 AllReduce内核变体

NCCL Symmetric为AllReduce提供4种内核变体（ `sym_kernels.h:27-32` ）:

### 3.1.1 AllReduce\_AGxLL\_R

**算法**: AllGather + LL协议 + Reduce

**适用场景**:

- 小消息 (<2GB总线字节)
- 单节点内通信
- 非NVLS系统

**执行流程**:

```
Rank 0: [A] ──┐
Rank 1: [B] ──┼──► [AllGather] ──► [A,B,C,D] ──► [Reduce] ──► [Sum(A,B,C,D)]
Rank 2: [C] ──┤     (LL协议)        每个Rank      (本地)         
Rank 3: [D] ──┘      广播到                      
                     所有Rank
```

**性能特点**:

- 延迟: ~11μs (1KB, Hopper H100)
- 带宽: 受LL协议开销限制（9x数据量）
- 优势: 适合<128KB消息

### 3.1.2 AllReduce\_AGxLLMC\_R

**算法**: AllGather (LL+Multimem) + Reduce

**硬件需求**:

- NVLS支持 (`comm->nvlsSupport = true`)
- CUDA 12.1+
- Hopper架构(SM 90+)

**性能提升**:

- busMultiplier = 1.1 (相比AGxLL\_R)
- 利用Multimem硬件加速

**代码标识** (`all_reduce.cuh`):

```
template<template<typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_AGxLLMC_R(
    ncclSymkDevWorkArgs const* args) {
  // 使用Multimem进行AllGather
  // ...
}
```

### 3.1.3 AllReduce\_RSxLD\_AGxST

**算法**: ReduceScatter (LD协议) + AllGather (Simple传输)

**执行流程**:

```
步骤1: ReduceScatter (LD - Low-latency Direct)
  每个Rank处理数据的1/N部分
  Rank 0: Sum([A0, B0, C0, D0]) → Result[0]
  Rank 1: Sum([A1, B1, C1, D1]) → Result[1]
  ...

步骤2: AllGather (Simple传输协议)
  每个Rank将自己的结果广播到所有其他Rank
```

**性能模型** (`sym_kernels.cc:146-148`):

```
case ncclSymkKernelId_AllReduce_RSxLD_AGxST:
  busBytes = 2*nBytes*(nRanks-1)/nRanks;  // 总线字节数
  break;
```

**baseLat**:

- Ampere: 7.8μs
- Hopper: 19.5μs

**适用**: 中等大小消息 (128KB - 16MB)

### 3.1.4 AllReduce\_RSxLDMC\_AGxSTMC

**算法**: ReduceScatter (LD+Multimem) + AllGather (Simple+Multimem)

**最高性能配置**:

- NVLS硬件加速
- `busMultiplier = nRanks` (多播能力)
- `nMaxBlocks = divUp(32, nRanks)` (Hopper最多32个NVLS通道)

**性能模型** (`sym_kernels.cc:149-153`):

```
case ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC:
  busBytes = nBytes/nRanks + nBytes;  // RS阶段 + AG阶段
  busMultiplier = nRanks;              // NVLS多播
  nMaxBlocks = divUp(32, nRanks);      // Hopper: 32个MC通道
  peakBw = 1000*GBps;                  // Hopper峰值带宽
  break;
```

**适用**: 大消息 (>16MB), NVLS系统

**数据类型限制** (`sym_kernels.cc:281-302`):

```
bool hasLDMC = false;
if (comm->nvlsSupport) {
  switch (ty) {
  case ncclFloat16:
  case ncclBfloat16:
  case ncclInt32:
  case ncclUint32:
  case ncclInt64:
  case ncclUint64:
    hasLDMC = red == ncclDevSum || red == ncclDevMinMax;
    break;
  case ncclFloat8e4m3:
  case ncclFloat8e5m2:
    hasLDMC = red == ncclDevSum || red == ncclDevMinMax;
    hasLDMC &= comm->compCap >= 100;  // 需要SM 100+ (Hopper H100)
    break;
  case ncclFloat:
  case ncclDouble:
    hasLDMC = red == ncclDevSum;
    break;
  }
}
```

### 3.2 AllGather内核变体

### 3.2.1 AllGather\_LL

**协议**: LL (Low-Latency)

**实现** (`all_gather.cuh:160-186`):

```
__device__ __forceinline__ void ncclSymkRun_AllGather_ST(
    ncclSymkDevWorkArgs const* args) {
  ncclSymkArgsHandler handler{args};
  ncclLsaBarrierSession<ncclCoopCta> bar{
    ncclCoopCta(), handler.comm, ncclTeamTagLsa(), blockIdx.x
  };
  
  bar.arrive(ncclCoopCta(), cuda::memory_order_relaxed);
  
  bool waitNeeded = true;
  handler.forEachWork<char>(
    [&]__device__(int block, int nBlocks, size_t nElts, size_t nAllElts,
                  ncclSymPtr<char> input, ncclSymPtr<char> output) {
      // 线程编号: 按rank循环
      int bt = flattenIx(threadIdx.x%WARP_SIZE, WARP_SIZE,
                         block, nBlocks,
                         threadIdx.x/WARP_SIZE, blockDim.x/WARP_SIZE);
      int btn = nBlocks*blockDim.x;
      
      bcast(handler, btn, bt, nBlocks, waitNeeded, bar, 
            input, output + rank*nAllElts, nElts);
      
      waitNeeded = false;
    }
  );
  
  bar.sync(ncclCoopCta(), cuda::memory_order_release);
}
```

**busBytes**: `nRanks * nBytes * 9` (LL factor = 9x)

### 3.2.2 AllGather\_LLMC

**协议**: LL + Multimem

**busMultiplier**: 1.1 (优于非MC版本)

### 3.2.3 AllGather\_ST

**协议**: Simple传输

**busBytes**: `(nRanks-1) * nBytes`

**broadcast实现** (`all_gather.cuh:101-158`):

```
template<typename T>
static __device__ void bcast(
    ncclSymkArgsHandler const& handler, int tn, int t, int nBlocks,
    bool waitNeeded, ncclLsaBarrierSession<ncclCoopCta>& bar,
    ncclSymPtr<T> input, ncclSymPtr<T> output, size_t nElts
  ) {
  bool inPlace = (input == output);
  size_t nBytes = nElts*sizeof(T);
  
  // 16字节对齐路径: 使用BytePack<16>
  if ((input.offset - output.offset)%16 == 0) {
    constexpr int BytePerPack = 16, UnrollPacks = 4, UnrollPeers = 2;
    constexpr int BytePerChunk = 4*UnrollPacks*WARP_SIZE*BytePerPack;  // 8192字节
    uint32_t chunks = (nBytes-cursor)/BytePerChunk;
    chunks -= imodFast32(chunks, nBlocks, nBlocks_rcp32);
    if (chunks != 0) {
      bcastDeep<BytePerPack, UnrollPacks, UnrollPeers>(...);
    }
  }
  
  // 4字节对齐路径
  if (sizeof(T) == 4 || (sizeof(T) < 4 && (input.offset - output.offset)%4 == 0)) {
    bcastDeep<4, 4, 4>(...);
  }
  
  // 处理前缀和后缀（非对齐部分）
  bcastEnds<8>(handler, tn, t, input, output, inPlace, nElts, nPreElts, nSufElts);
}
```

### 3.2.4 AllGather\_STMC

**协议**: Simple + Multimem

**Multimem广播** (`all_gather.cuh:237-258`):

```
__device__ __forceinline__ void ncclSymkRun_AllGather_STMC(
    ncclSymkDevWorkArgs const* args) {
  ncclSymkArgsHandler handler{args};
  ncclLsaBarrierSession<ncclCoopCta> bar(
    ncclCoopCta(), handler.comm, ncclTeamTagLsa(), blockIdx.x, 
    /*multimem=*/true  // 启用Multimem
  );
  
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed);
  
  handler.forEachWork<char>(
    [&]__device__(int block, int nBlocks, size_t nElts, size_t nAllElts,
                  ncclSymPtr<char> input, ncclSymPtr<char> output) {
      int t = flattenIx(threadIdx.x%WARP_SIZE, WARP_SIZE,
                        block, nBlocks,
                        threadIdx.x/WARP_SIZE, blockDim.x/WARP_SIZE);
      int tn = nBlocks*blockDim.x;
      
      bcastMultimem(handler, tn, t, input, output + rank*nAllElts, nElts);
    }
  );
  
  bar.sync(ncclCoopCta(), cuda::memory_order_release);
}
```

**bcastMultimem实现** (`all_gather.cuh:188-235`):

```
template<typename T>
static __device__ void bcastMultimem(
    ncclSymkArgsHandler& handler, int tn, int t, 
    ncclSymPtr<T> input, ncclSymPtr<T> output, size_t nElts) {
  
  // 使用multimem_st_global进行原子写入
  if ((inputUptr-outputUptr)%16 == 0) {
    constexpr int BytePerPack = 16, UnrollPacks = 8;
    #pragma unroll 1
    while (0 < nIters) {
      BytePack<BytePerPack> tmp[UnrollPacks];
      
      // 从本地内存加载
      #pragma unroll
      for (int u=0; u < UnrollPacks; u++) {
        tmp[u] = *reinterpret_cast<BytePack<BytePerPack>*>(
                    inputUptr + cursor + u*WARP_SIZE*BytePerPack);
      }
      
      // 使用Multimem写入对称内存
      #pragma unroll
      for (int u=0; u < UnrollPacks; u++) {
        multimem_st_global(outputUptr + cursor + u*WARP_SIZE*BytePerPack, tmp[u]);
      }
      
      cursor += tn*UnrollPacks*BytePerPack;
      nIters -= tn/WARP_SIZE;
    }
  }
}
```

**busMultiplier**: `0.55 * nRanks` (NVLS多播效率)

**nMaxBlocks**: `divUp(32, nRanks)` (Hopper) 或 `divUp(16, nRanks)` (Ampere)

### 3.3 ReduceScatter内核变体

### 3.3.1 ReduceScatter\_LL

**协议**: LL (Low-Latency)

**busBytes**: `nRanks * nBytes * 9`

### 3.3.2 ReduceScatter\_LD

**协议**: LD (Low-latency Direct)

**实现** (`reduce_scatter.cuh:223-250`):

```
template<template<typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_ReduceScatter_LD(
    ncclSymkDevWorkArgs const* args) {
  ncclSymkArgsHandler handler{args};
  ncclLsaBarrierSession<ncclCoopCta> bar{
    ncclCoopCta(), handler.comm, ncclTeamTagLsa(), blockIdx.x
  };
  
  Red<typename ncclSymkAccumType<Red, T, /*nvls=*/false>::Type> red(
    handler.devWork->redOpArg
  );
  
  bar.arrive(ncclCoopCta(), cuda::memory_order_relaxed);
  
  bool waitNeeded = true;
  handler.forEachWork<T>(
    [&]__device__(int block, int nBlocks, size_t nElts, size_t nAllElts,
                  ncclSymPtr<T> input, ncclSymPtr<T> output) {
      int t = flattenIx(threadIdx.x%WARP_SIZE, WARP_SIZE,
                        block, nBlocks,
                        threadIdx.x/WARP_SIZE, blockDim.x/WARP_SIZE);
      int tn = nBlocks*blockDim.x;
      
      // 每个Rank处理自己对应的数据片段
      reduce(handler, tn, t, nBlocks, waitNeeded, bar, red, 
             input + rank*nAllElts, output, nElts);
      
      waitNeeded = false;
    }
  );
  
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed);
}
```

**reduce核心循环** (`reduce_scatter.cuh:6-102`):

```
template<int BytePerPack, int UnrollPacks, int UnrollPeers, typename T, typename Red>
static __device__ void reduceDeep(...) {
  using Pack = BytePack<BytePerPack>;
  using Acc = typename Red::EltType;  // 累加器类型(如float for half)
  
  ncclTeam world = ncclTeamWorld(handler.comm);
  int rank = handler.comm.rank;
  int nRanks = handler.comm.nRanks;
  
  // 从本rank读取初始值
  Pack acc0[UnrollPacks];
  #pragma unroll
  for (int u=0; u < UnrollPacks; u++) {
    acc0[u] = inpPacks.peerPtr(world, rank)[u*WARP_SIZE];
  }
  
  if (waitNeeded) bar.wait(ncclCoopCta(), cuda::memory_order_relaxed);
  
  while (true) {
    AccPack acc1[UnrollPacks];
    
    // 循环访问所有其他rank
    int r = rank+1;
    if (r == nRanks) r = 0;
    
    // 第一个peer
    Pack tmp1[UnrollPacks];
    #pragma unroll
    for (int u=0; u < UnrollPacks; u++) {
      tmp1[u] = inpPacks.peerPtr(world, r)[u*WARP_SIZE];  // 跨GPU访问
    }
    #pragma unroll
    for (int u=0; u < UnrollPacks; u++) {
      acc1[u] = applyReduce(red, applyCast<T, Acc>(acc0[u]), 
                                 applyCast<T, Acc>(tmp1[u]));
    }
    
    // 循环展开访问UnrollPeers个peer
    #pragma unroll 2
    for (int partial=0; partial <= 1; partial++) {
      #pragma unroll 1
      for (int i = 0; ...; ...) {
        Pack tmp1[UnrollPeers][UnrollPacks];
        
        // 批量加载
        #pragma unroll
        for (int ur=0; ur < UnrollPeers; ur++) {
          #pragma unroll
          for (int u=0; u < UnrollPacks; u++) {
            tmp1[ur][u] = inpPacks.peerPtr(world, r)[u*WARP_SIZE];
          }
          if (++r == nRanks) r = 0;
        }
        
        // 批量规约
        #pragma unroll
        for (int ur=0; ur < UnrollPeers; ur++) {
          #pragma unroll
          for (int u=0; u < UnrollPacks; u++) {
            acc1[u] = applyReduce(red, acc1[u], applyCast<T, Acc>(tmp1[ur][u]));
          }
        }
      }
    }
    
    // 写回结果
    #pragma unroll
    for (int u=0; u < UnrollPacks; u++) {
      acc0[u] = applyCast<Acc, T>(acc1[u]);
      outPacks.localPtr()[u*WARP_SIZE] = acc0[u];  // 本地写入
    }
    
    // 下一个chunk
    inpPacks += wn*UnrollPacks*WARP_SIZE;
    outPacks += wn*UnrollPacks*WARP_SIZE;
    nIters -= wn;
    if (nIters <= 0) break;
    
    // 预取下一轮数据
    #pragma unroll
    for (int u=0; u < UnrollPacks; u++) {
      acc0[u] = inpPacks.peerPtr(world, rank)[u*WARP_SIZE];
    }
  }
}
```

**busBytes**: `(nRanks-1) * nBytes`

### 3.3.3 ReduceScatter\_LDMC

**协议**: LD + Multimem

**busMultiplier**: `0.55 * nRanks`

**nMaxBlocks**: `divUp(32, nRanks)` (Hopper)

### 3.4 协议与传输模式

### 3.4.1 LL (Low-Latency) 协议

**特点**:

- 使用LL All-to-All缓冲区
- 8字节标记+数据包
- 适合小消息(<128KB)
- Bus Factor = 9x

**数据结构**:

```
struct LLPacket {
  uint32_t flag;      // 标记位(用于同步)
  uint32_t data1;     // 数据字段1
  uint32_t data2;     // 数据字段2
};
```

### 3.4.2 LD (Low-latency Direct) 协议

**特点**:

- 直接访问对称内存
- 无额外缓冲区
- 适合中等消息(128KB-16MB)
- Bus Factor = 1x

### 3.4.3 ST (Simple Transfer) 协议

**特点**:

- 简单直接传输
- 大消息优化
- 支持16字节向量化

### 3.4.4 MC (MultiCast) 后缀

**标识**: LLMC, STMC, LDMC

**硬件需求**:

- NVLS (NVLink Sharp)
- CUDA 12.1+
- Hopper架构

**性能增益**:

- 多播能力: busMultiplier = nRanks
- 减少 [网络流量](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E7%BD%91%E7%BB%9C%E6%B5%81%E9%87%8F&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLnvZHnu5zmtYHph48iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.IbFz_fBzaqwe4fyLln5XOco_NCfosIFGx7vuiBB7180&zhida_source=entity)

### 4\. 调度器实现

### 4.1 对称任务识别

**入口函数** (`symmetric_sched.cc:12-107`):

```
ncclResult_t ncclMakeSymmetricTaskList(
    struct ncclComm* comm, 
    struct ncclTaskColl* task, 
    struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next>* symTaskQueue,
    struct ncclTaskColl** remainTasksHead) {
  
  int fnOpTySymCount = 0;
  struct ncclTaskColl* tasksSymByFnOpTy[ncclNumFuncs * ncclNumDevRedOps * ncclNumTypes];
  int fnOpTySymIndices[ncclNumFuncs * ncclNumDevRedOps * ncclNumTypes];
  struct ncclTaskColl* remainTasksTail = nullptr;
  bool foundSymm = false;
  
  memset(tasksSymByFnOpTy, 0, sizeof(tasksSymByFnOpTy));
  *remainTasksHead = nullptr;
  
  // 遍历所有待处理的任务
  while (task != nullptr) {
    // 计算任务索引: func * ncclNumDevRedOps * ncclNumTypes + op * ncclNumTypes + datatype
    int index = ((int)task->func*ncclNumDevRedOps + (int)task->opDev.op)*ncclNumTypes 
                + (int)task->datatype;
    struct ncclTaskColl* next = task->next;
    
    // 查找输入输出的对称内存窗口
    NCCLCHECK(ncclDevrFindWindow(comm, task->sendbuff, &task->sendWin));
    NCCLCHECK(ncclDevrFindWindow(comm, task->recvbuff, &task->recvWin));
    
    // 检查是否可用Symmetric Kernel
    bool symAvailable = ncclSymkAvailable(comm, task->func, task->opDev.op, 
                                          task->datatype, task->count);
    
    // 对称性判断条件:
    // 1. 输入输出都在对称内存窗口中
    // 2. 窗口标记为NCCL_WIN_COLL_SYMMETRIC
    // 3. ncclSymkAvailable返回true
    if (task->sendWin && task->recvWin && 
        (task->sendWin->winFlags & task->recvWin->winFlags & NCCL_WIN_COLL_SYMMETRIC) && 
        symAvailable) {
      
      // 按(func, op, datatype)分组
      if (tasksSymByFnOpTy[index] == nullptr) 
        fnOpTySymIndices[fnOpTySymCount++] = index;
      task->next = tasksSymByFnOpTy[index];
      tasksSymByFnOpTy[index] = task;
      planner->nTasksColl--;
      foundSymm = true;
    } else {
      // 不满足对称条件,放入remainTasks列表
      if (*remainTasksHead) {
        remainTasksTail->next = task;
        remainTasksTail = task;
      } else {
        *remainTasksHead = remainTasksTail = task;
      }
    }
    task = next;
  }
  if (remainTasksTail) remainTasksTail->next = nullptr;
  
  if (!foundSymm) goto exit;
  
  // ... 为对称任务选择内核 (见4.2节)
  
exit:
  return ret;
}
```

**ncclSymkAvailable判断** (`sym_kernels.cc:319-325`):

```
bool ncclSymkAvailable(struct ncclComm* comm, ncclFunc_t coll, 
                       int/*ncclDevRedOp_t*/ red,
                       ncclDataType_t ty, size_t nElts) {
  // 首先检查集合操作+数据类型是否支持
  if (!ncclSymkImplemented(coll, red, ty))
    return false;
  
  // 检查是否有可用的内核变体
  return (ncclSymkMask(comm, coll, red, ty, nElts) != 0);
}
```

**ncclSymkImplemented** (`sym_kernels.cc:248-273`):

```
static bool ncclSymkImplemented(ncclFunc_t coll, int red, ncclDataType_t ty) {
  bool isFloat;
  switch (ty) {
  case ncclFloat64:
  case ncclFloat32:
  case ncclFloat16:
  case ncclBfloat16:
  case ncclFloat8e4m3:
  case ncclFloat8e5m2:
    isFloat = true;
    break;
  default:
    isFloat = false;  // 不支持整数类型(目前)
    break;
  }
  
  switch (coll) {
  case ncclFuncAllGather:
    return true;  // AllGather支持所有数据类型
  case ncclFuncAllReduce:
  case ncclFuncReduceScatter:
    return red == ncclDevSum && isFloat && ty != ncclFloat64;  // 仅支持Sum+浮点(非FP64)
  default:
    return false;
  }
}
```

**ncclSymkMask过滤** (`sym_kernels.cc:275-317`):

```
static uint32_t ncclSymkMask(struct ncclComm* comm, ncclFunc_t coll, 
                             int red, ncclDataType_t ty, size_t nElts) {
  uint32_t kmask = kernelMask_coll(coll);  // 获取集合操作对应的内核掩码
  kmask &= kernelMask_user();              // 应用NCCL_SYM_KERNEL环境变量过滤
  
  // STMC内核需要NVLS支持
  bool hasSTMC = comm->nvlsSupport;
  bool hasLDMC = false;
  if (comm->nvlsSupport) {
    // LDMC内核对数据类型有更严格要求
    switch (ty) {
    case ncclInt32:
    case ncclUint32:
    case ncclInt64:
    case ncclUint64:
    case ncclFloat16:
    case ncclBfloat16:
      hasLDMC = red == ncclDevSum || red == ncclDevMinMax;
      break;
    case ncclFloat8e4m3:
    case ncclFloat8e5m2:
      hasLDMC = red == ncclDevSum || red == ncclDevMinMax;
      hasLDMC &= comm->compCap >= 100;  // 需要SM 100+ (FP8硬件支持)
      break;
    case ncclFloat:
    case ncclDouble:
      hasLDMC = red == ncclDevSum;
      break;
    }
  }
  if (!hasSTMC) kmask &= ~kernelMask_STMC;
  if (!hasLDMC) kmask &= ~kernelMask_LDMC;
  
  // LL内核限制: 总线字节数<2GB (32位int索引限制)
  size_t nBytes = nElts*ncclTypeSize(ty);
  size_t nBusBytes = (coll == ncclFuncAllReduce ? 1 : comm->nRanks)*nBytes;
  if (nBusBytes >= (size_t(2)<<30)) kmask &= ~kernelMask_LL;
  
  // 任何内核的chunk索引限制
  if (nBusBytes >= 32*(size_t(2)<<30)) kmask = 0;
  
  // 多节点不支持LSA
  if (comm->nNodes > 1) kmask &= ~kernelMask_LSA;
  
  return kmask;
}
```

### 4.2 内核选择策略

**内核 [选择函数](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E9%80%89%E6%8B%A9%E5%87%BD%E6%95%B0&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLpgInmi6nlh73mlbAiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.2SKZv3FyVExe2at60McPVJ0cqdYkl24u1y_cz1wdLi0&zhida_source=entity)** (`symmetric_sched.cc:54-101`):

```
// 为每个(func, op, datatype)组确定最优内核
for (int cursor = 0; cursor < fnOpTySymCount; cursor++) {
  struct ncclTaskColl* task = tasksSymByFnOpTy[fnOpTySymIndices[cursor]];
  
  while (task != NULL) {
    ncclSymkKernelId kernelId = ncclSymkKernelId_Count;
    int nChannels = MAXCHANNELS;
    int nWarps = 0;
    int nWorks = 0;
    float estTimeUs = 1.e18;
    size_t countTotal = 0, countMax = 0;
    struct ncclTaskColl* headTask = task;
    size_t cellCount = NCCL_SYM_KERNEL_CELL_SIZE / ncclTypeSize(headTask->datatype);  // 1024字节/元素大小
    
    // 批处理: 尽可能多的任务打包到单次内核启动
    while (task != nullptr) {
      nWorks++;
      size_t count = alignUp(task->count, cellCount);  // 对齐到CELL_SIZE
      countTotal += count;
      if (count > countMax) countMax = count;
      
      // 检查参数空间是否足够
      if (ncclSymkDevWorkArgs::calcArgsSize(MAXCHANNELS, nWorks + 1) > comm->workArgsBytes ||
          task->next == nullptr) {
        task->isSymLast = 1;  // 标记批次结束
        break;
      }
      task = task->next;
    }
    
    // 调用性能模型选择最优内核
    NCCLCHECK(ncclSymkPickKernel(
      comm, headTask->func, headTask->opDev.op, headTask->datatype,
      countTotal, countMax, nWorks,
      &estTimeUs, &kernelId, &nChannels, &nWarps
    ));
    
    if (kernelId == ncclSymkKernelId_Count) {
      WARN("Error: no symmetric kernel available for function %s", 
           ncclFuncToString(headTask->func));
      ret = ncclInternalError;
      goto fail;
    }
    
    // 将选定的内核ID和参数应用到批次中的所有任务
    task = headTask;
    while (task != nullptr) {
      struct ncclTaskColl* next = task->next;
      int isSymLast = task->isSymLast;
      task->devFuncId = (uint32_t)kernelId;
      task->nMaxChannels = nChannels;
      task->nWarps = nWarps;
      ncclIntruQueueEnqueue(&planner->collSymTaskQueue, task);
      task = next;
      if (isSymLast) break;
    }
  }
}
```

**ncclSymkPickKernel实现** (`sym_kernels.cc:327-362`):

```
ncclResult_t ncclSymkPickKernel(
    struct ncclComm* comm, ncclFunc_t coll, int red, ncclDataType_t ty,
    size_t nEltsTotal, size_t nEltsMax, int nWorks,
    float* estTimeUs, ncclSymkKernelId* kernelId, int* nBlocks, int* nWarps) {
  
  uint32_t kmask = ncclSymkMask(comm, coll, red, ty, nEltsMax);
  
  // LL内核不支持批处理(nWorks > 1)
  if (nWorks > 1)
    kmask &= ~kernelMask_LL;
  
  ncclSymkKernelId bestKernel = ncclSymkKernelId_Count;
  float bestTime = 1.e30f;
  int bestBlocks = 999;
  size_t nBytes = nEltsTotal*ncclTypeSize(ty);
  
  constexpr float smPenalty = .025f;  // 每个SM增加2.5%时间惩罚
  
  // 遍历所有可用内核,选择最优的
  uint32_t kmaskRemain = kmask;
  while (kmaskRemain != 0) {
    ncclSymkKernelId k = (ncclSymkKernelId)popFirstOneBit(&kmaskRemain);
    float kTime;
    int kBlocks;
    
    // 查询性能模型
    queryModel(comm, k, nBytes, &kTime, &kBlocks);
    
    // 考虑SM占用惩罚: 更少的block更好(减少GPU占用)
    if (kTime*(1.0f + smPenalty*kBlocks) < bestTime*(1.0f + smPenalty*bestBlocks)) {
      bestKernel = k;
      bestTime = kTime;
      bestBlocks = kBlocks;
    }
  }
  
  *kernelId = bestKernel;
  *estTimeUs = (kmask==0 || kernelMask_user() == (1<<ncclSymkKernelId_Count)-1) ? bestTime : 0.0f;
  *nBlocks = bestBlocks;
  *nWarps = 16;  // 固定512线程 = 16 warps
  return ncclSuccess;
}
```

### 4.3 工作分配算法

**调度主函数** (`symmetric_sched.cc:109-237`):

```
ncclResult_t ncclSymmetricTaskScheduler(
    struct ncclComm* comm, 
    struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next>* symTaskQueue,
    struct ncclKernelPlan* plan) {
  
  struct ncclTaskColl* headTask = ncclIntruQueueHead(symTaskQueue);
  int devFuncId = headTask->devFuncId;
  int workCount = 0, workIndex = 0;
  size_t totalCount = 0, logCount = 0;
  ssize_t remainCell = 0, cellPerChannel = 0;
  size_t cellCount = NCCL_SYM_KERNEL_CELL_SIZE / ncclTypeSize(headTask->datatype);  // 1024字节单元
  int curChannel = 0, curChannelWork = 0;
  int nMaxChannels = headTask->nMaxChannels;
  
  // 分配参数缓冲区
  plan->kernelArgsSize = ncclSymkDevWorkArgs::calcArgsSize(nMaxChannels, workCount);
  struct ncclSymkDevWorkArgs* argsBuf = (ncclSymkDevWorkArgs*)calloc(1, plan->kernelArgsSize);
  
  // 统计总工作量
  struct ncclTaskColl* task = headTask;
  while (task != nullptr && task->devFuncId == devFuncId) {
    workCount++;
    totalCount += alignUp(task->count, cellCount);
    logCount += task->count;
    if (task->isSymLast == 1) break;
    task = task->next;
  }
  
  // 计算每个通道的工作量(以CELL为单位)
  cellPerChannel = DIVUP(DIVUP(totalCount, nMaxChannels), cellCount);
  remainCell = cellPerChannel;
  
  struct ncclSymkChannelWorkRange* workRangePtr = argsBuf->getWorkRange();
  struct ncclSymkDevWork* workBufPtr = argsBuf->getWorks(nMaxChannels);
  argsBuf->nMaxChannels = nMaxChannels;
  
  // 逐个处理任务,分配到通道
  while (!ncclIntruQueueEmpty(symTaskQueue)) {
    if (ncclIntruQueueHead(symTaskQueue)->devFuncId != devFuncId) break;
    
    task = ncclIntruQueueDequeue(symTaskQueue);
    uint8_t isSymLast = task->isSymLast;
    
    // 创建DevWork描述符
    struct ncclSymkDevWork devWork = {};
    NCCLCHECKGOTO(ncclSymkMakeDevWork(comm, task, &devWork), ret, fail);
    
    size_t cellLeft = DIVUP(task->count, cellCount);
    size_t taskCell = cellLeft;
    
    // 分配到多个通道
    for (;curChannel < nMaxChannels;) {
      workRangePtr[curChannel].workHi = workIndex;
      
      if (curChannelWork == 0) {
        // 当前通道开始新work
        if (devWork.nChannels == 0) {
          devWork.sChannelId = curChannel;
          devWork.nChannels = 1;
        } else if (cellLeft <= remainCell) {
          // work的最后一段
          if ((remainCell - cellLeft) * NCCL_SYM_KERNEL_CELL_SIZE <= 1024 || 
              ncclIntruQueueEmpty(symTaskQueue)) {
            devWork.nChannels++;  // 融合到同一work
          }
        } else {
          devWork.nChannels++;  // 中间段
        }
      } else {
        // 当前通道有未完成的work
        if (taskCell <= remainCell) {
          devWork.sChannelId = curChannel;
          devWork.nChannels = 1;
        }
      }
      
      if (cellLeft < remainCell) {
        // 当前通道未满,work完全放入
        workRangePtr[curChannel].fracHi = uint16_t(0x10000UL - 1);  // 100%
        remainCell -= cellLeft;
        curChannelWork++;
        break;
      } else if (cellLeft == remainCell) {
        // 当前通道刚好填满
        workRangePtr[curChannel].fracHi = uint16_t(0x10000UL - 1);
        remainCell = cellPerChannel;
        curChannel++;
        curChannelWork = 0;
        break;
      } else {
        // work跨越多个通道
        cellLeft -= remainCell;
        workRangePtr[curChannel].fracHi = uint16_t(
          DIVUP(0x10000L * (taskCell - cellLeft), taskCell) - 1
        );
        remainCell = cellPerChannel;
        curChannel++;
        curChannelWork = 0;
      }
    }
    
    // 保存DevWork
    memcpy(workBufPtr + workIndex, &devWork, sizeof(struct ncclSymkDevWork));
    workIndex++;
    
    // 释放task
    ncclMemoryPoolFree<struct ncclTaskColl>(&comm->memPool_ncclTaskColl, task);
    if (isSymLast == 1) break;
  }
}
```

### 5\. 性能建模

### 5.1 延迟模型

**模型公式** (`sym_kernels.cc:117-120`):

```
double model(double busBytes, double baseLat, int nSMs, 
             double smBw, double busMultiplier, double peakBw) {
  double bw = softmin(nSMs*smBw*busMultiplier, peakBw, smBw);
  return baseLat + softplus(busBytes/bw - 1, 1);
}
```

**参数说明**:

| 参数 | 含义 | 典型值 | 单位 |
| --- | --- | --- | --- |
| busBytes | 总线字节数(最大发送/接收) | 由内核类型决定 | Bytes |
| baseLat | 基础延迟 | LL: 4.5-11μs, ST: 7.8-19.5μs | μs |
| nSMs | 使用的SM数量(=nBlocks) | 1-64 | \- |
| smBw | 每SM带宽 | Ampere: 44-65 GB/s, Hopper: 55 GB/s | GB/s |
| busMultiplier | 总线乘数(NVLS加速) | 1.0-nRanks | \- |
| peakBw | 峰值带宽 | Ampere: 320-480 GB/s, Hopper: 600-1000 GB/s | GB/s |

**数学函数定义**:

### softmin函数 - 平滑最小值

```
double softmin(double x, double ceiling, double softness) {
  // 平滑版本的 min(x, ceiling)
  return ceiling - softness*std::log1p(
    (std::exp(ceiling/softness) - 1)*std::exp(-x/softness)
  );
}
```

**特性**:

- 当 x << ceiling: softmin(x) ≈ x
- 当 x >> ceiling: softmin(x) ≈ ceiling
- 平滑过渡区间: \[ceiling-3\*softness, ceiling+3\*softness\]

**示例**:

```
softmin(100, 200, 10):
  x=100  → 99.31  (接近x)
  x=150  → 148.2  (过渡区)
  x=200  → 193.1  (接近ceiling)
  x=300  → 199.9  (接近ceiling)
```

### softplus函数 - 平滑ReLU

```
double softplus(double x, double softness) {
  // 平滑版本的 max(0, x)
  double z = x/softness;
  return 100.0 <= z ? x : softness*std::log1p(std::exp(z));
}
```

**特性**:

- 当 x << 0: softplus(x) ≈ 0
- 当 x >> 0: softplus(x) ≈ x
- 平滑过渡: 避免梯度突变

**示例**:

```
softplus(x, 1.0):
  x=-10  → 0.00005
  x=-1   → 0.313
  x=0    → 0.693
  x=1    → 1.313
  x=10   → 10.0
```

**模型解释**:

```
总延迟 = 基础延迟 + 传输时间

其中:
  有效带宽 = softmin(nSMs * smBw * busMultiplier, peakBw, smBw)
  传输时间 = softplus(busBytes / 有效带宽 - 1, 1)
```

**带宽计算逻辑**:

1. **理想带宽**: nSMs × smBw × busMultiplier (假设完美扩展)
2. **峰值限制**: peakBw (硬件上限)
3. **实际带宽**: softmin平滑地取两者中较小值

**示例计算** (AllReduce 1MB, 8-GPU Hopper):

```
输入参数:
  busBytes = 2*1MB*(8-1)/8 = 1.75 MB  (RSxLD_AGxST算法)
  baseLat = 19.5 μs                    (Hopper AllReduce)
  nSMs = 16                            (选择16个block)
  smBw = 55 GB/s                       (Hopper每SM带宽)
  busMultiplier = 1.0                  (非NVLS)
  peakBw = 600 GB/s                    (Hopper峰值)

计算过程:
  理想带宽 = 16 * 55 * 1.0 = 880 GB/s
  实际带宽 = softmin(880, 600, 55) ≈ 598 GB/s
  传输时间 = softplus(1.75/598 - 1, 1) = softplus(-0.9971, 1) ≈ 0 μs
  总延迟 = 19.5 + 0 ≈ 19.5 μs
```

### 5.2 带宽计算

### 5.2.1 AllReduce内核busBytes

**计算公式** (`sym_kernels.cc:139-153`):

| 内核 | busBytes公式 | busMultiplier | 说明 |
| --- | --- | --- | --- |
| AGxLL\_R | nRanks\*nBytes\*9 | 1.0 | LL开销9x |
| AGxLLMC\_R | nRanks\*nBytes\*9 | 1.1 | NVLS加速10% |
| RSxLD\_AGxST | 2\*nBytes\*(nRanks-1)/nRanks | 1.0 | RS+AG两阶段 |
| RSxLDMC\_AGxSTMC | nBytes/nRanks + nBytes | nRanks | NVLS多播 |

**公式推导**:

**AGxLL\_R** (AllGather + LL + Reduce):

```
阶段1 - AllGather:
  每个rank广播 nBytes 到其他 (nRanks-1) 个rank
  总传输 = nRanks * nBytes * (nRanks-1) / nRanks ≈ nRanks * nBytes
  
阶段2 - Reduce (本地):
  无网络传输
  
LL开销:
  LL协议额外开销: 2x (flag) + 数据复制 + 未对齐处理 ≈ 9x
  
busBytes = nRanks * nBytes * 9
```

**RSxLD\_AGxST** (ReduceScatter + AllGather):

```
阶段1 - ReduceScatter:
  每个rank从其他 (nRanks-1) 个rank读取 nBytes/nRanks
  每个rank传输 = (nRanks-1) * nBytes/nRanks
  
阶段2 - AllGather:
  每个rank广播 nBytes/nRanks 到其他 (nRanks-1) 个rank
  每个rank传输 = (nRanks-1) * nBytes/nRanks
  
总busBytes = 2 * (nRanks-1) * nBytes/nRanks
           = 2 * nBytes * (nRanks-1) / nRanks
```

**RSxLDMC\_AGxSTMC** (NVLS多播优化):

```
阶段1 - ReduceScatter (LDMC):
  NVLS多播: 单次写入,硬件自动复制到nRanks个GPU
  实际传输 = nBytes/nRanks (而非 (nRanks-1)*nBytes/nRanks)
  
阶段2 - AllGather (STMC):
  NVLS多播: 单次写入,硬件自动广播
  实际传输 = nBytes (而非 (nRanks-1)*nBytes)
  
busBytes = nBytes/nRanks + nBytes
busMultiplier = nRanks (反映NVLS硬件加速)
```

### 5.2.2 AllGather内核busBytes

**计算公式** (`sym_kernels.cc:155-169`):

| 内核 | busBytes公式 | busMultiplier | 说明 |
| --- | --- | --- | --- |
| LL | nRanks\*nBytes\*9 | 1.0 | LL开销9x |
| LLMC | nRanks\*nBytes\*9 | 1.1 | NVLS加速 |
| ST | (nRanks-1)\*nBytes | 1.0 | 点对点传输 |
| STMC | (nRanks-1)\*nBytes | 0.55\*nRanks | NVLS多播(故意低估) |

**STMC低估策略**:

```
case ncclSymkKernelId_AllGather_STMC:
  busBytes = (nRanks-1)*nBytes;  // 错误: 应为nRanks*nBytes
  busMultiplier = 0.55*nRanks;   // 但通过busMultiplier补偿
  // 目的: 在模型中偏向选择MC内核
```

实际有效带宽:

```
理论busBytes = nRanks * nBytes
模型busBytes = (nRanks-1) * nBytes
补偿因子 = 0.55 * nRanks

有效带宽 ≈ (nRanks-1)/nRanks * 0.55*nRanks * smBw * nSMs
         ≈ 0.55 * (nRanks-1) * smBw * nSMs
```

### 5.2.3 ReduceScatter内核busBytes

**计算公式** (`sym_kernels.cc:171-181`):

| 内核 | busBytes公式 | busMultiplier | 说明 |
| --- | --- | --- | --- |
| LL | nRanks\*nBytes\*9 | 1.0 | LL开销9x |
| LD | (nRanks-1)\*nBytes | 1.0 | 直接规约 |
| LDMC | (nRanks-1)\*nBytes | 0.55\*nRanks | NVLS多播(低估) |

**LD公式推导**:

```
ReduceScatter:
  每个rank处理 nBytes/nRanks 的输出
  需要从其他 (nRanks-1) 个rank读取各自的 nBytes/nRanks
  
每个rank传输 = (nRanks-1) * nBytes/nRanks * nRanks
             = (nRanks-1) * nBytes
```

### 5.2.4 LL Factor = 9的来源

**LL协议开销分析** (`sym_kernels.cc:126`):

```
constexpr double LL_BusFactor = 9; // 2X the bytes, plus some processing, 
                                   // plus no unrolling
```

**开销组成**:

1. **Flag字段**: 32位flag (约8字节overhead per packet) → ~2x
2. **数据复制**: LL缓冲区 ↔ 用户缓冲区 → ~2x
3. **未对齐处理**: 前缀/后缀非对齐数据 → ~1.5x
4. **原子操作**: flag的原子读写同步 → ~1.5x
5. **循环未展开**: LL不支持大chunk展开 → ~2x

**总开销**: 2 × 2 × 1.5 × 1.5 × 2 ≈ 9x

### 5.3 CTA数量优化

**queryModel函数** (`sym_kernels.cc:125-215`):

```
static void queryModel(struct ncclComm* comm, ncclSymkKernelId k, 
                       size_t nBytes, float* timeUs, int* nBlocks) {
  // 1. 确定最大block数
  int nMaxBlocks = ncclSymkMaxBlocks;  // 默认64
  int nMaxBlocksNvls = divUp((comm->cudaArch < 1000 ? 16 : 32), nRanks);
  
  // NVLS内核使用受限的block数
  if (kernelMask_STMC>>k & 1 || kernelMask_LDMC>>k & 1) {
    nMaxBlocks = nMaxBlocksNvls;
  }
  
  nMaxBlocks = std::min<int>(nMaxBlocks, comm->config.maxCTAs);
  int nMinBlocks = comm->config.minCTAs;
  
  // 2. 用户强制指定CTA数
  int nUserCTAs = std::min<int>(ncclSymkMaxBlocks, ncclParamSymCTAs());
  if (nUserCTAs > 0) nMinBlocks = nMaxBlocks = nUserCTAs;
  
  // 3. 架构相关参数
  bool isLL = kernelMask_LL>>k & 1;
  bool isAG = kernelMask_AG>>k & 1;
  bool isAR = kernelMask_AR>>k & 1;
  constexpr double GBps = (1<<30)/1.e6;  // 1 GB/s = 1073.74 MBps
  
  double baseLat, smBw, peakBw;
  if (comm->cudaArch < 1000) {  // Ampere/Ada (SM 80-89)
    baseLat = isLL ? 4.5 : 7.8;
    smBw = isAR ? 65*GBps : 44*GBps;  // AllReduce更高带宽
    peakBw = k == ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC ? 480*GBps : 320*GBps;
  } else {  // Hopper+ (SM 90+)
    baseLat = isLL ? (isAG ? 8.5 : 11) : (isAR ? 19.5 : 13.0);
    smBw = 55*GBps;
    peakBw = k == ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC ? 1000*GBps : 600*GBps;
  }
  
  // 4. 计算nMaxBlocks的性能
  *nBlocks = nMaxBlocks;
  *timeUs = model(busBytes, baseLat, nMaxBlocks, smBw, busMultiplier, peakBw);
  
  // 5. 寻找最少block数使得性能在峰值的97.6%以上 (1.025倍)
  for (int bn = nMinBlocks; bn < nMaxBlocks; bn++) {
    double time = model(busBytes, baseLat, bn, smBw, busMultiplier, peakBw);
    if (time <= 1.025*(*timeUs)) {
      *nBlocks = bn;
      *timeUs = time;
      break;
    }
  }
}
```

**优化目标**: 在保证97.6%峰值性能的前提下,最小化block数量,减少GPU资源占用。

**性能曲线示例** (AllReduce 1MB, 8-GPU Hopper, RSxLDMC\_AGxSTMC):

```
nBlocks    Time(μs)    vs Peak    选择原因
-------    --------    -------    ----------
   1        45.2       100.0%     
   2        28.1        62.2%     
   4        19.5        43.1%     
   8        16.8        37.2%     
  16        15.9        35.2%     
  24        15.7        34.7%     
  32        15.6        34.5%     ← 选择此处 (15.6 < 1.025*15.5)
  40        15.55       34.4%     
  48        15.52       34.3%     
  64        15.5        34.3%     峰值性能

解释:
- 32 blocks: 15.6μs < 1.025 * 15.5 = 15.89μs ✓
- 24 blocks: 15.7μs > 1.025 * 15.5 = 15.89μs ✗
- 因此选择32 blocks,节省50% SM资源同时保证97.6%性能
```

**架构差异**:

| 参数 | Ampere (SM 80) | Hopper (SM 90) | 说明 |
| --- | --- | --- | --- |
| baseLat (LL/AG) | 4.5 μs | 8.5 μs | Hopper LL延迟更高 |
| baseLat (LL/AR) | 4.5 μs | 11 μs | AllReduce额外开销 |
| baseLat (ST/AR) | 7.8 μs | 19.5 μs | ST协议更复杂 |
| baseLat (ST/AG) | 7.8 μs | 13.0 μs | AllGather相对简单 |
| smBw (AR) | 65 GB/s | 55 GB/s | 每SM带宽 |
| smBw (AG/RS) | 44 GB/s | 55 GB/s |  |
| peakBw (LDMC) | 480 GB/s | 1000 GB/s | NVLS峰值 |
| peakBw (other) | 320 GB/s | 600 GB/s | NVLink峰值 |
| NVLS Channels | 16 | 32 | 硬件通道数 |

### 5.4 环境变量控制

### 5.4.1 NCCL\_SYM\_KERNEL

**用途**: 强制使用特定内核

**实现** (`sym_kernels.cc:79-102`):

```
static uint32_t kernelMask_user() {
  static uint32_t cache = -1u;
  uint32_t got = __atomic_load_n(&cache, __ATOMIC_RELAXED);
  if (got == -1u) {
    char const* name = ncclGetEnv("NCCL_SYM_KERNEL");
    if (name == nullptr || strcmp(name, "^") == 0) {
      // "^" 或未设置: 启用所有内核
      got = (1<<(int)ncclSymkKernelId_Count)-1;  
    } else {
      // 查找匹配的内核名称
      got = 0;
      for (int k=0; k < (int)ncclSymkKernelId_Count; k++) {
        if (strcmp(kernelName[k], name) == 0) {
          got = 1<<k;  // 仅启用匹配的内核
          break;
        }
      }
    }
    __atomic_store_n(&cache, got, __ATOMIC_RELAXED);
  }
  return got;
}
```

**用法示例**:

```
# 强制使用NVLS内核
export NCCL_SYM_KERNEL=AllReduce_RSxLDMC_AGxSTMC

# 强制使用LL内核
export NCCL_SYM_KERNEL=AllReduce_AGxLL_R

# 启用所有内核(默认)
export NCCL_SYM_KERNEL=^
unset NCCL_SYM_KERNEL

# 禁用Symmetric Kernel(通过设置不存在的名称)
export NCCL_SYM_KERNEL=NONE
```

**可用内核名称**:

```
const char* kernelName[] = {
  "AllReduce_AGxLL_R",
  "AllReduce_AGxLLMC_R",
  "AllReduce_RSxLD_AGxST",
  "AllReduce_RSxLDMC_AGxSTMC",
  "AllGather_LL",
  "AllGather_LLMC",
  "AllGather_ST",
  "AllGather_STMC",
  "ReduceScatter_LL",
  "ReduceScatter_LD",
  "ReduceScatter_LDMC"
};
```

### 5.4.2 NCCL\_SYM\_CTAS

**用途**: 强制使用固定CTA数量

**声明** (`sym_kernels.cc:104`):

```
NCCL_PARAM(SymCTAs, "SYM_CTAS", 0)  // 默认0表示自动选择
```

**应用** (`sym_kernels.cc:187-188`):

```
int nUserCTAs = std::min<int>(ncclSymkMaxBlocks, ncclParamSymCTAs());
if (nUserCTAs > 0) nMinBlocks = nMaxBlocks = nUserCTAs;
```

**用法**:

```
# 强制使用16个CTA
export NCCL_SYM_CTAS=16

# 强制使用32个CTA
export NCCL_SYM_CTAS=32

# 自动选择(默认)
export NCCL_SYM_CTAS=0
unset NCCL_SYM_CTAS
```

**影响**:

- 覆盖自动优化逻辑
- 用于性能调优或调试
- 可能降低或提升性能,取决于workload

**调优建议**:

| 消息大小 | 推荐CTAS | 原因 |
| --- | --- | --- |
| KB | 1-4 | 减少启动开销 |
| 1-128 KB | 8-16 | 平衡延迟与带宽 |
| 128KB-16MB | 16-32 | 充分利用SM |
| \>16 MB | 32-64 | 最大化带宽 |
| NVLS系统 | 自动(divUp(32,nRanks)) | 硬件限制 |

### 5.4.3 其他相关环境变量

**NVLS相关**:

```
# 启用NVLS支持
export NCCL_NVLS_ENABLE=1       # 启用NVLS硬件
export NCCL_CUMEM_ENABLE=1      # 启用CUDA Memory Pool

# NVLS调试
export NCCL_NVLS_TREE_MAX_CHUNKSIZE=131072  # NVLS chunk大小
```

**通用NCCL参数**:

```
# 调试输出
export NCCL_DEBUG=INFO          # 日志级别: WARN/INFO/TRACE
export NCCL_DEBUG_SUBSYS=INIT,COLL  # 子系统: INIT/COLL/NET/GRAPH

# 性能调优
export NCCL_MIN_NCHANNELS=8     # 最小通道数
export NCCL_MAX_NCHANNELS=16    # 最大通道数
export NCCL_BUFFSIZE=4194304    # 缓冲区大小(4MB)
```

### 5.5 性能预测示例

### 示例1: AllReduce 4MB, 8-GPU Hopper H100

**场景**:

- 消息大小: 4 MB
- GPU: 8x Hopper H100
- 内核: AllReduce\_RSxLDMC\_AGxSTMC
- 数据类型: FP16

**参数计算**:

```
nBytes = 4 * 1024 * 1024 = 4194304 bytes
busBytes = nBytes/nRanks + nBytes = 4194304/8 + 4194304 = 4718592 bytes
baseLat = 19.5 μs  // Hopper AllReduce ST协议
smBw = 55 GB/s
busMultiplier = 8  // nRanks
peakBw = 1000 GB/s
```

**性能计算**:

```
nBlocks=4的情况:
  理想带宽 = 4 * 55 * 8 = 1760 GB/s
  实际带宽 = softmin(1760, 1000, 55) ≈ 998 GB/s
  传输时间 = softplus(4.72/998 - 1, 1) = softplus(-0.9953, 1) ≈ 0 μs
  总延迟 = 19.5 + 0 ≈ 19.5 μs

nBlocks=8的情况:
  理想带宽 = 8 * 55 * 8 = 3520 GB/s
  实际带宽 = softmin(3520, 1000, 55) ≈ 1000 GB/s
  传输时间 = softplus(4.72/1000 - 1, 1) ≈ 0 μs
  总延迟 = 19.5 + 0 ≈ 19.5 μs

结论: 4 blocks已饱和带宽,选择4 blocks节省50% SM资源
```

**实际测量** (nsys):

```
Kernel: ncclSymkDevKernel_AllReduce_RSxLDMC_AGxSTMC_sum_f16
Blocks: 4
Threads: 512
Duration: 21.3 μs  (模型: 19.5 μs, 误差: 9.2%)
Throughput: 197 GB/s  (4MB / 21.3μs)
```

### 示例2: AllGather 128KB, 8-GPU Ampere A100

**场景**:

- 消息大小: 128 KB
- GPU: 8x Ampere A100
- 内核: AllGather\_LL
- 数据类型: FP32

**参数计算**:

```
nBytes = 128 * 1024 = 131072 bytes
busBytes = nRanks * nBytes * 9 = 8 * 131072 * 9 = 9437184 bytes
baseLat = 4.5 μs  // Ampere LL协议
smBw = 44 GB/s
busMultiplier = 1.0
peakBw = 320 GB/s
```

**性能计算**:

```
nBlocks=16的情况:
  理想带宽 = 16 * 44 * 1.0 = 704 GB/s
  实际带宽 = softmin(704, 320, 44) ≈ 318 GB/s
  传输时间 = softplus(9.44/318 - 1, 1) = softplus(-0.9703, 1) ≈ 0.03 μs
  总延迟 = 4.5 + 0.03 ≈ 4.53 μs

nBlocks=8的情况:
  理想带宽 = 8 * 44 * 1.0 = 352 GB/s
  实际带宽 = softmin(352, 320, 44) ≈ 315 GB/s
  传输时间 = softplus(9.44/315 - 1, 1) ≈ 0.03 μs
  总延迟 = 4.5 + 0.03 ≈ 4.53 μs

结论: 8 blocks已接近峰值,选择8 blocks
```

**对比传统内核**:

```
传统LL内核: ~7.2 μs
Symmetric LL: ~4.5 μs
性能提升: 37.5%
```

### 6\. 设备端实现

### 6.1 Primitives原语

核心原语定义在 `primitives.cuh` 中,提供对称内存访问和工作范围计算功能。

### 6.2 AllReduce执行流程

AllReduce内核通过两阶段实现:

1. **ReduceScatter阶段**: 每个rank处理部分数据进行规约
2. **AllGather阶段**: 将规约结果广播到所有rank

### 6.3 AllGather执行流程

AllGather通过广播原语实现,每个rank将自己的数据写入所有其他rank的对称内存。

### 6.4 ReduceScatter执行流程

ReduceScatter仅执行规约阶段,每个rank处理对应的数据分片。

### 7\. LSA与对称内存

### 7.1 LSA概念

LSA (Local Shared Address) 是Hopper架构引入的硬件特性,允许GPU通过统一虚拟地址空间访问其他GPU内存。

### 7.2 Barrier同步机制

`ncclLsaBarrierSession` 提供硬件加速的跨GPU同步:

- `arrive()`: 到达barrier
- `wait()`: 等待所有rank到达
- `sync()`: 到达并等待

### 7.3 Multimem支持

NVLS Multimem提供硬件多播能力,单次写入可同时更新多个GPU的内存。

### 7.4 内存对齐要求

[最优性](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E6%9C%80%E4%BC%98%E6%80%A7&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLmnIDkvJjmgKciLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.dkGOPudfQRiHdpHOo8LovjZx7kGRmul9n-1WSLvKwx4&zhida_source=entity) 能需要16字节对齐,次优为4字节对齐,未对齐情况使用逐元素访问。

### 8\. 代码生成机制

### 8.1 generate.py工作流

`generate.py` 脚本在编译时生成:

- 内核实例化文件 (`.cu`)
- 主机端内核表 (`sym_kernels_host.cc`)
- 编译规则 (`rules.mk`)

### 8.2 内核实例化

每个内核根据集合操作、算法、归约类型和数据类型生成特化版本。

### 8.3 条件编译

根据CUDA版本和GPU架构进行条件编译,确保仅在支持的平台上编译对应内核。

### 9\. 性能优化技术

### 9.1 循环展开

使用 `#pragma unroll` 展开内层循环,减少循环开销:

- UnrollPacks: 4 (一次处理4个Pack)
- UnrollPeers: 2-8 (一次处理多个peer)

### 9.2 数据预取

在当前 [迭代计算](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E8%BF%AD%E4%BB%A3%E8%AE%A1%E7%AE%97&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLov63ku6PorqHnrpciLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.nskLGGogks1vHIoeCjaUXc6tZB-HUAx28ixeWNSI6kc&zhida_source=entity) 时加载下一迭代的数据,隐藏 [内存延迟](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%86%85%E5%AD%98%E5%BB%B6%E8%BF%9F&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLlhoXlrZjlu7bov58iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.Tjn2JVwgK9PQxcxkYdTN7owWaSFLbAqCD3oInVdFuQ8&zhida_source=entity) 。

### 9.3 向量化访问

使用 `BytePack<16>` 进行128位向量化加载/存储,提高 [内存带宽](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%86%85%E5%AD%98%E5%B8%A6%E5%AE%BD&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLlhoXlrZjluKblrr0iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.2DleiHG9ES4nmTjTGSSLhzNu_5gsrtIjUTGxJGft4Os&zhida_source=entity) 利用率。

### 9.4 计算与通信重叠

Barrier到达后立即开始本地计算,在等待期间充分利用SM资源。

### 10\. 实际应用场景

### 10.1 分布式训练

Symmetric Kernel在单节点多GPU训练中显著降低通信延迟:

- 梯度AllReduce: 减少30-50%延迟(小batch)
- 参数AllGather: NVLS加速67%(大模型)

### 10.2 混合精度支持

支持FP32/FP16/BF16/FP8,FP16/BF16使用FP32累加器防止精度损失。

### 10.3 多节点限制

当前实现仅支持单节点通信 (`comm->nNodes == 1`),多节点场景仍使用传统内核。

### 11\. 调试与诊断

### 11.1 日志输出

设置 `NCCL_DEBUG=INFO` 查看内核选择信息:

```
export NCCL_DEBUG=INFO
# 输出示例:
# AllReduce [Symmetric]: 4194304 Bytes -> Kernel AllReduce_RSxLDMC_AGxSTMC nchannels 4 nthreads 512 nWorks 1
```

### 11.2 常见问题

**Q1: Symmetric Kernel未被使用?**

A: 检查:

- 数据是否在对称内存中分配
- 是否单节点通信
- 数据类型是否支持 (FP32/FP16/BF16/FP8)
- 集合操作是否为AllReduce/AllGather/ReduceScatter
- 归约操作是否为Sum

**Q2: 性能反而下降?**

A: 可能原因:

- 消息太小 (<1KB),内核启动开销占主导
- 系统不支持NVLS,MC内核降级
- 通道数不足,使用 `NCCL_SYM_CTAS` 调整

**Q3: 编译错误?**

A: 确保:

- CUDA >= 11.7 (基础支持)
- CUDA >= 12.1 (NVLS支持)
- GPU架构 >= SM 90 (Hopper)

### 11.3 性能调优

**1\. 调整CTA数量**:

```
export NCCL_SYM_CTAS=32  # 实验不同值
```

**2\. 强制使用特定内核**:

```
export NCCL_SYM_KERNEL=AllReduce_RSxLDMC_AGxSTMC
```

**3\. 启用NVLS**:

```
export NCCL_NVLS_ENABLE=1
export NCCL_CUMEM_ENABLE=1
```

**4\. [性能分析](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLmgKfog73liIbmnpAiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.ShgSxwNCImnEhXo4JVSY30sNTX78GTw1uLX4-h21ZCY&zhida_source=entity)**:

```
nsys profile --trace=cuda,nvtx ./your_app
ncu --kernel-name="ncclSymkDevKernel" ./your_app
```

### 12\. 附录

### 12.1 术语表

| 术语 | 全称 | 说明 |
| --- | --- | --- |
| LSA | Local Shared Address | 本地共享地址,Hopper对称内存访问机制 |
| NVLS | NVLink Sharp | NVLink硬件多播加速 |
| Multimem | Multi-memory | 硬件多播内存写入 |
| LL | Low-Latency | 低延迟协议 |
| LD | Low-latency Direct | 低延迟直接传输协议 |
| ST | Simple Transfer | 简单传输协议 |
| MC | MultiCast | 多播后缀标识 |
| CTA | Cooperative Thread Array | [线程块](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E7%BA%BF%E7%A8%8B%E5%9D%97&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLnur_nqIvlnZciLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.BTEdqaHckh9DH-SgH8dq7baJah7zK54uEmctbY4t32U&zhida_source=entity) (block) |
| SM | Streaming Multiprocessor | 流多处理器 |
| LSA Barrier | LSA屏障 | LSA硬件 [同步原语](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%90%8C%E6%AD%A5%E5%8E%9F%E8%AF%AD&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLlkIzmraXljp_or60iLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.tLlem_602di9rSvhfJB5ZLqE-RaSdMipqNH064rZMfU&zhida_source=entity) |
| Cell | 单元 | 1024字节工作单元 |
| Work | 工作 | 单个集合操作任务 |
| Channel | 通道 | 并行执行单元(CTA) |
| Pack | 数据包 | 向量化访问单元(4/16字节) |
| Accumulator | 累加器 | 高精度中间计算类型 |
| Bus Bytes | 总线字节 | 网络传输的总字节数 |
| Bus Multiplier | 总线乘数 | NVLS加速因子 |
| Symmetric Memory | 对称内存 | 跨GPU可直接访问的内存 |
| NCCL\_WIN\_COLL\_SYMMETRIC | 对称窗口标志 | 内存窗口支持对称访问 |

### 12.2 参考资料

**NVIDIA官方文档**:

```
1. [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/)
2. [Hopper Architecture Whitepaper](https://www.nvidia.com/en-us/data-center/technologies/hopper-architecture/)
3. [CUDA C++ Programming Guide - Cooperative Groups](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups)
4. [CUDA Memory Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html)
```

**源代码文件**:

```
1. \`nccl/src/sym_kernels.cc\` - 主机端调度与内核选择
2. \`nccl/src/scheduler/symmetric_sched.cc\` - 对称任务调度器
3. \`nccl/src/include/sym_kernels.h\` - 数据结构定义
4. \`nccl/src/device/symmetric/kernel.cuh\` - 内核函数声明
5. \`nccl/src/device/symmetric/primitives.cuh\` - 基础原语
6. \`nccl/src/device/symmetric/all_reduce.cuh\` - AllReduce实现
7. \`nccl/src/device/symmetric/all_gather.cuh\` - AllGather实现
8. \`nccl/src/device/symmetric/reduce_scatter.cuh\` - ReduceScatter实现
9. \`nccl/src/device/symmetric/generate.py\` - 代码生成脚本
```

**相关论文**:

```
1. "NCCL: Optimized Primitives for Collective Multi-GPU Communication" (NVIDIA, 2017)
2. "Hopper Architecture In-Depth" (NVIDIA GTC 2022)
3. "NVLink and NVSwitch: Interconnecting GPUs" (NVIDIA, 2021)
```

**环境变量参考**:

- `NCCL_SYM_KERNEL`: 强制使用特定Symmetric内核
- `NCCL_SYM_CTAS`: 强制指定CTA数量
- `NCCL_NVLS_ENABLE`: 启用NVLS支持
- `NCCL_CUMEM_ENABLE`: 启用CUDA Memory Pool
- `NCCL_DEBUG`: 设置日志级别 (INFO/WARN/TRACE)
- `NCCL_DEBUG_SUBSYS`: 设置子系统调试 (INIT/COLL/NET)

### 总结

NCCL Symmetric Kernel代表了NVIDIA在集合通信优化方面的最新成果,通过以下技术实现了显著的性能提升:

**核心创新**:

- **硬件协同**: 充分利用Hopper LSA/NVLS硬件特性
- **批处理优化**: 单内核多任务减少启动开销
- **性能建模**: 自动选择最优内核和block配置
- **[内存优化](https://zhida.zhihu.com/search?content_id=267621246&content_type=Article&match_order=1&q=%E5%86%85%E5%AD%98%E4%BC%98%E5%8C%96&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3ODcxMTA2MjcsInEiOiLlhoXlrZjkvJjljJYiLCJ6aGlkYV9zb3VyY2UiOiJlbnRpdHkiLCJjb250ZW50X2lkIjoyNjc2MjEyNDYsImNvbnRlbnRfdHlwZSI6IkFydGljbGUiLCJtYXRjaF9vcmRlciI6MSwiemRfdG9rZW4iOm51bGx9.P6qbtY_AeXqsnFIgYosRbBZ1St8jCvL2z0K0C15UkY8&zhida_source=entity)**: 16字节向量化+对齐优化
- **代码生成**: 编译时生成39个特化内核

**适用场景**:

- 单节点多GPU训练
- 小消息低延迟通信
- NVLS系统大消息高带宽
- FP16/BF16/FP8混合精度
- 多节点分布式训练(待支持)
- 整数类型归约(待支持)

**性能提升**:

- 小消息延迟: 30-50% ↓
- NVLS大消息带宽: 67% ↑
- 内核启动次数: N个操作合并为1次

**未来方向**:

- 多节点LSA支持
- 更多归约操作 (Min/Max/Avg)
- 整数类型支持
- 动态通道分配优化

### 版权申明

本文的版权协议为 CC-BY-NC-ND license： [creativecommons.org/lic](https://link.zhihu.com/?target=https%3A//creativecommons.org/licenses/by-nc-nd/3.0/deed.zh)

在遵循署名、非商业使用（以获利为准）以及禁止演绎的前提下可以自由阅读、分享、转发、复制、分发等。

编辑于 2025-12-24 22:21・上海

赞同 8