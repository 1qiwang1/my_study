---
title: SGLang 推理框架
tags: [AI-Infra, 推理, SGLang]
aliases: [SGLang Runtime, RadixCache]
status: active
last_reviewed: 2026-09-28
sources:
  - raw/PDFs/SGLang.pdf
  - raw/clippings/zero-to-sglang-part2第1章-mini-sglang推理引擎长什么样.md
---

# SGLang 推理框架

一句话定义:面向 LLM 推理的高性能服务框架,以 **RadixCache 前缀共享**、CUDA Graph 捕获与分层 KV 存储为核心优化手段,主打结构化/多轮场景下的低冗余计算。

## 核心要点

- RadixCache:把 KV 前缀组织成 radix 树,跨请求共享公共前缀,支持 prefix caching + 动态 eviction
- CUDA Graph:把调度后的 kernel 序列捕获成图,减少 launch 开销;配合 chunked prefill
- 分层 KV 存储:GPU/CPU/磁盘多级,按访问代价路由
- 分布式执行:数据并行 + 张量并行组合,MoE 场景与 all-to-all 通信配合
- 与 vLLM 同属"连续批处理 + PagedAttention 家族",差异在调度与前缀缓存实现

## 与其他概念的关系

- 上游:[[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/推理/Prefill 与 Decode]]
- 相关:[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/论文/Mooncake 解耦推理架构]]
- 对比:[[wiki/concepts/通信/Custom AllReduce (vLLM)]]（vLLM 生态）
- 选型导览:[[wiki/summaries/摘要-推理框架对比-vLLM-SGLang-TensorFold-Strata]]（vLLM/SGLang/TensorFold/Strata 的定位差异；二手科普、无版本与实测）

## 待深挖(知识缺口)

- SGLang 与 vLLM 调度策略的量化对比（吞吐/首 token 延迟）
- RadixCache 与 Mooncake 前缀复用在实现上的异同
