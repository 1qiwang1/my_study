---
title: 摘要 — vLLM Custom AllReduce 与拓扑优化
tags: [AI-Infra, 通信, 摘要]
source: raw/clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md
ingested: 2026-08-21
---

# 摘要:vLLM Custom AllReduce 与拓扑优化

> 原文章节概览,细节见概念卡。

## 一句话总结

以 vLLM Custom AllReduce 代码为入口,讲清 1-Stage / 2-Stage 设计、PCIe 拓扑对通信性能的影响,以及实现中的同步与优化细节。

## 核心要点

- 推理 decode 阶段 AllReduce 数据量小(~256KB@70B),**latency-bound**,NCCL 通用路径固定开销偏大
- 1-Stage(一步全交换,延迟 L)适合小消息;2-Stage(ReduceScatter+AllGather,延迟 2L)适合大数据 N>2
- 前提是全互联 P2P;PCIe 多卡默认不开启,原因见拓扑分析
- 4×RTX 4090 实测:小消息 Custom AR 碾压 NCCL;TP4 大数据 2-Stage 受跨 PCIe Switch 双向带宽竞争限制(~22GB/s vs 理论 26GB/s)
- 实现要点:IPC 方式跨卡访问;1-Stage 两次 barrier、2-Stage 中间用 release-acquire;求和顺序规避带宽竞争;Ping-Pong buffer 可免第二次同步

## 产出概念卡

- [[AllReduce]]
- [[Custom AllReduce (vLLM)]]
- [[PCIe 拓扑与通信性能]]
- [[GPU P2P 内存访问与跨卡同步]]

## 可追问

- TRT-LLM 与 vLLM 实现的差异(Copy Engine / Ping-Pong)
- 同一 PCIe Switch 下开启 Custom AR 的收益
