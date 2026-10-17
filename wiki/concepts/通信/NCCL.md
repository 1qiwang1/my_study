---
title: NCCL
tags: [AI-Infra, 通信, NCCL]
aliases: [英伟达集合通信库, NVIDIA Collective Communications Library]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
  - raw/ai-infra/集合通信库（CCL）/集合通信库基础知识.md
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
---

# NCCL

一句话定义:NVIDIA 开源的 GPU **集合通信库**,为多 GPU 提供高效、拓扑感知的集体数据交换原语。

## 核心要点

- 主要操作:AllReduce / Broadcast / AllGather / ReduceScatter / Reduce / Send-Recv
- 自动感知硬件拓扑(NVLink、PCIe、InfiniBand、RoCE),选择最优算法与路径
- 支持 GPUDirect RDMA,绕开 CPU 中转
- 经典算法:Ring(带宽最优)、Tree(跨节点/大数据)、PXN(机内聚合再跨机)
- 版本演进:2.27 引入 Symmetric Memory 与 Symmetric Kernel(低延迟);2.28 引入 Device API 与 Copy Engine collectives
- 生态:PyTorch `backend="nccl"`、Megatron-LM、DeepSpeed、vLLM 均依赖它
- 实现:7 种算法(RING/TREE/COLLNET/NVLS/PAT)× 3 种协议(LL/LL128/SIMPLE),自动调优选择
- 传输:4 层(P2P/SHM/NET/COLLNET);内部含 Channel/Bootstrap/Proxy/Planner

## 与其他概念的关系

- 核心原语:[[AllReduce]]、[[Ring AllReduce]]
- 算法协议:[[NCCL 算法与协议]]、[[NCCL 内部机制与拓扑发现]]
- 低延迟新路径:[[Symmetric Memory 与 Symmetric Kernel]]、[[NVLink SHARP (NVLS)]]
- 对比实现:[[Custom AllReduce (vLLM)]](绕开 NCCL 通用路径)
- 硬件基础:[[GPU P2P 内存访问与跨卡同步]]、[[PCIe 拓扑与通信性能]]

## 应用/示例

- 数据并行训练:每轮迭代一次梯度 AllReduce
- 推理(TP):矩阵乘后同步部分和

## 图示

![[Assets/集合通信库基础知识-1.png]]

*NCCL 在 AI 系统中的位置(图源:集合通信库基础知识)*

![[Assets/集合通信库基础知识-3.png]]

*NCCL 集合通信流程与物理拓扑建模(图源:集合通信库基础知识)*

## 待深挖(知识缺口)

- 多机 GIN 路径与 PXN 细节
- Device API与Copy Engine基础说明已有 [[NCCL Device API]]、[[GPU DMA 引擎与 Copy Engine Collectives]]；剩余接口版本与适用条件验证见 [[wiki/维护/知识缺口台账]] K07/K08
