---
title: KV Cache
tags: [AI-Infra, 推理]
aliases: [键值缓存]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/论文/Mooncake- A KVCache-centric Disaggregated Architecture for LLM Serving.md
---

# KV Cache

一句话定义:缓存注意力计算中的 K/V 张量,避免自回归生成时重复计算历史 token 的注意力结果。

## 核心要点

- 自回归 decode 逐 token 生成,历史 token 的 K/V 可复用 → 用缓存换算力
- 内存随序列长度和 batch 线性增长,是解码阶段的主要显存压力
- 缓存复用:相同前缀(prefix)的请求可共享 KV(前缀哈希、分页块)
- 优化方向:压缩(MLA/量化)、复用调度、跨节点池化([[Mooncake 解耦推理架构]])
- 相关:连续批处理(Continuous Batching)、PagedAttention(vLLM)

## 图示

![[Assets/KV Cache.svg]]

*decode 阶段复用历史 K/V,只计算增量注意力(自绘)*

## 与其他概念的关系

- 调度:[[Mooncake 解耦推理架构]]
- 压缩:[[DeepSeek-V3]](MLA 压缩 KV 70%)
- 延迟:[[LLM 推理延迟指标]]

## 待深挖(知识缺口)

- PagedAttention 与 RadixAttention 细节
