---
title: CUDA 算子开发 MOC
tags: [AI-Infra, 算子, CUDA, 通信, MOC]
updated: 2026-10-18
---

# CUDA 算子开发

计算算子与通信算子统一从这里进入。当前聚焦单GPU和单机多GPU；机间通信资料保留但暂缓。现有目录和专题MOC不搬迁。

补充任务、依赖和验收见 [[任务管理]]；流程与模板见 [[知识库迭代机制方案]]，已有长文/图解见 [[output/README]]。本页维护阅读入口，不复制任务状态。

## 先修与学习顺序

| 顺序 | 需要回答的问题 | 已有入口 | 实践/证据入口 |
| --- | --- | --- | --- |
| 1. 执行模型 | thread、warp、block、SM如何对应？ | [[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]、[[wiki/concepts/CUDA与GPU/SIMT 与 SIMD]] | [[wiki/concepts/CUDA与GPU/CUDA 编程要点]] |
| 2. 内存与正确性 | 如何合并访存、同步生产者与消费者，并安全复用？ | [[wiki/concepts/CUDA与GPU/合并访存 Coalescing]]、[[wiki/concepts/CUDA与GPU/共享内存与 Bank 冲突]]；同步按 [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]] → [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]] → [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]] | [[output/技术报告/合并访存与Bank冲突-技术文章]]、[[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]] |
| 3. 计算算子 | Reduce、Transpose、GEMM的布局和通信量如何推导？ | [[wiki/MOCs/算子]]、[[wiki/concepts/CUDA与GPU/共享内存分块 Tiling 优化]] | [[wiki/concepts/算子/规约 Reduce 算子]]、[[wiki/concepts/算子/Grouped GEMM]] |
| 4. 单机通信算子 | collective语义如何落到NVLink/NVSwitch与kernel？ | [[wiki/MOCs/通信]]、[[wiki/concepts/通信/集合通信原语]]、[[wiki/concepts/通信/NCCL AllReduce 源码执行链]] | [[output/技术报告/单机8卡-AllReduce-从Host到Device完整流程]]、[[output/技术报告/H100与B200单机8卡互联拓扑对比]] |
| 5. 性能归因 | 时间量到哪里？瓶颈在带宽、计算、同步还是启动？ | [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]、[[wiki/concepts/算子/Roofline 模型]] | [[wiki/summaries/摘要-GPU性能分析方法-从计时到Roofline]]、[[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]] |
| 6. 融合与选型 | 更快的通信是否会争用SM、损害端到端性能？ | [[wiki/concepts/通信/NCCL Device API]]、[[wiki/concepts/通信/GPU DMA 引擎与 Copy Engine Collectives]] | [[output/技术报告/Device-API-LSA与Symmetric-AllReduce-报告]] |

从同步基础进入 NCCL 指令时，接读 [[output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议]]：先分地址/内存序/scope/cache，再对照协议和缓冲回收；验证任务见 [[任务管理]] K01-2、K01-1。

## 按问题查找

- NCCL 的 Host/Device 分别有哪些层、collective 与 P2P 怎么接起来：[[output/技术报告/NCCL-v2.30.7源码全景-Host与Device分层及通信执行链]] → [[wiki/concepts/通信/NCCL AllReduce 源码执行链]]；同版 Group 并批细节再读 [[output/技术报告/NCCL-Group-Planner源码分析-从API到Kernel执行计划]]。
- 结果不对/偶发错误：先看 [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]]、[[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]]；多轮后出错查 [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]]，跨卡查 [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]。不要用volatile替代同步，术语见 [[wiki/MOCs/通信#术语与检索入口]]。
- 时间异常/优化没有收益：[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]] → [[wiki/concepts/算子/Roofline 模型]] → 同负载baseline与计数器。
- AllReduce慢：[[wiki/concepts/通信/NCCL 实验能力前置检查]] → [[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]] → [[wiki/concepts/通信/NCCL 算法与协议]]。
- 每expert token少、GEMM效率低：[[wiki/concepts/算子/Grouped GEMM]]，再关联 [[wiki/MOCs/推理]] 的MoE布局。

## 专题与任务

- CUDA硬件/语言资料：[[wiki/MOCs/CUDA与GPU]]。
- 计算算子资料：[[wiki/MOCs/算子]]；通信算子资料：[[wiki/MOCs/通信]]。
- 唯一任务入口：[[任务管理]] 的K系列；MOC不另复制待办状态。
- 本页提供材料与依赖导航；内存序/复用基础见第2步，TMA、Tensor Core等按任务继续建设。建卡、图解或模型检查均不自动表示GPU实测或人工掌握。
