---
type: source
id: SRC-ai-infra-022
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: paper
sub_area: inference
source_title: "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving"
authors: ["Moonshot AI", "Tsinghua MadSys"]
published: 2024
url: "https://arxiv.org/abs/2407.00079"
raw_path: "Topics/ai-infra/raw/papers/Mooncake- A KVCache-centric Disaggregated Architecture for LLM Serving.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, inference, kv-cache, disaggregation, serving]
---

# Mooncake：KVCache 中心化解耦推理架构

## 来源摘要

月之暗面与清华 MadSys 的 Kimi 生产级推理平台：解耦 Prefill 与 Decode 集群，利用空闲 CPU/DRAM/SSD 构建分布式 KVCache 池，以 KVCache 为中心的全局调度（缓存复用、负载均衡、SLO），以及过载场景下基于预测的早期拒绝策略。

## 关键主张

- 核心矛盾：Prefill 计算密集（TTFT），Decode 显存带宽密集（TBT），耦合架构下长上下文 Prefill 会抢占解码资源。
- 吞吐提升靠 KVCache 复用与解码批次最大化，但都与 SLO 冲突，因此 KVCache 调度是 LLM 服务的核心。
- 技术创新：Chunked Pipeline Parallelism（CPP）与层间预填充解决长上下文多节点 Prefill；开源生产级请求 Trace。
- 效果：长上下文模拟吞吐最高 +525%；生产环境同 SLO 下可多处理 75% 请求。

## 证据 / 数据

- Kimi 生产负载数据与开源 Trace。

## 局限

- 面向 MaaS 场景，单卡/小集群推理的适用性有限。

## 与知识的链接

- [[KNO-005 LLM 推理延迟指标（Prefill 与 Decode）]]
- [[KNO-007 KVCache 中心化解耦推理架构]]

## Provenance 说明

论文 arXiv:2407.00079 的本地解读笔记。
