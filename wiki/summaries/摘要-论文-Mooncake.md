---
title: 摘要 — Mooncake(KVCache-centric Disaggregated Architecture)
tags: [AI-Infra, 推理, 论文, 摘要]
source: raw/ai-infra/论文/Mooncake- A KVCache-centric Disaggregated Architecture for LLM Serving.md
also_source: raw/PDFs/2407.00079v4.pdf
ingested: 2026-08-21
---

# 摘要:Mooncake 论文

## 一句话总结

以 KVCache 为中心的 Prefill/Decode 解耦推理架构 + 基于预测的过载调度,长上下文吞吐最高 +525%,真实负载多处理 75% 请求。

## 核心要点

- Conductor 全局调度 + Prefill/Decode 池 + 分布式 KVCache 池(CPU/DRAM/SSD + RDMA)
- 前缀复用、增量预填充、流式 KV 传输、连续批处理
- CPP 多节点预填充流水;层间预填充隐藏 KV 传输
- KVCache 中心调度(最短 TTFT)+ 热点启发式迁移
- 过载:基于预测的早期拒绝,拒绝数再降 14.2%

## 产出概念卡

- [[Mooncake 解耦推理架构]]
- [[wiki/concepts/推理/KV Cache]]
