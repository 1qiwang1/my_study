---
title: Custom AllReduce (vLLM)
tags: [AI-Infra, 通信, 推理]
aliases: [vLLM Custom AR, 1-Stage AllReduce, 2-Stage AllReduce, vLLM one-shot, vLLM two-shot]
status: active
last_reviewed: 2026-09-01
sources:
  - raw/clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md
  - raw/PDFs/vLLM.pdf
---

# Custom AllReduce (vLLM)

一句话定义:vLLM 自研的轻量 AllReduce 内核,绕开 NCCL 通用路径,面向**推理场景中小数据量**的低延迟优化(2023-12,hanzhi713 PR)。

## 核心要点

- 前提:**Full-Mesh 全互联 P2P**;vLLM 默认仅 2 卡或 NVLink 全互联时启用,PCIe 多卡默认关闭
- **1-Stage**:每卡 P2P 读齐其余卡完整数据,本地 Reduce 写本地 → 延迟仅 L(一步),通信量 (N-1)P
- **2-Stage**:ReduceScatter(每卡只归约自己那一段)+ AllGather(把结果分发给所有人)→ 延迟 2L,通信量 2(N-1)P/N,N>2 时带宽更优
- 跨卡 P2P 采用 IPC 方式:`cudaIpcGetMemHandle` + `cudaIpcOpenMemHandle(cudaIpcMemLazyEnablePeerAccess)`
- 同步机制:数据就位后全卡 barrier;1-Stage 入口+出口两次 barrier;2-Stage 中间同步用 **release-acquire**(保证数据先于 flag 可见)
- 优化巧思:求和从自身 GPU 开始(避免带宽竞争;TRT-LLM 统一从 GPU 0 开始保证浮点精度);Ping-Pong Buffer 可省第二次 barrier
- 实测(4×4090 PCIe):小数据量全面优于 NCCL;TP4 大数据 2-Stage 受跨 Switch 带宽竞争限制

## 图示

![[Assets/CustomAR-1Stage原理.jpg]]

*1-Stage:每卡读齐其余卡完整数据,本地 Reduce(图源:剪藏文章)*

![[Assets/CustomAR-2Stage原理.jpg]]

*2-Stage:ReduceScatter + AllGather(图源:剪藏文章)*

![[Assets/CustomAR-性能对比.jpg]]

*4×RTX 4090 实测:小消息碾压 NCCL,大消息 2-Stage 占优(图源:剪藏文章)*

## 与其他概念的关系

- 原语:[[AllReduce]]
- 算法对比:[[Ring AllReduce]]
- 瓶颈分析:[[PCIe 拓扑与通信性能]]
- NCCL 官方同类实现:[[Symmetric Memory 与 Symmetric Kernel]](1-Stage/2-Stage 同骨架 + LL/NVLS)

## 待深挖(知识缺口)

- TRT-LLM 的 Copy Engine / PING-PONG buffer 实现细节
- 非 NVLink 场景强开 Custom AR 的代价
