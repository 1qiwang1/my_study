---
type: knowledge
topic: ai-infra
owner: topic:ai-infra
status: active
sub_area: inference
confidence: medium
source_ids: [SRC-ai-infra-022]
research_ids: []
created: 2026-08-29
updated: 2026-08-29
---

# KVCache 中心化解耦推理架构

## 定义

Mooncake 提出的生产级 LLM 服务架构：解耦 Prefill 与 Decode 集群，用空闲 CPU/DRAM/SSD 构建分布式 KVCache 池，以 KVCache 为中心的全局调度器在缓存复用、负载均衡与 SLO 之间做决策。

## 当前理解

- 吞吐提升的两个手段（最大化 KVCache 复用、最大化 Decode 批次）都与延迟 SLO 冲突：远程复用加 TTFT、过大批次加 TBT。
- **CPP（Chunked Pipeline Parallelism）与层间预填充**解决长上下文多节点 Prefill 的加速与 VRAM 占用。
- **过载调度**：生产环境普遍过载，基于预测的早期拒绝策略比无差别接受更能满足 SLO。
- 效果：长上下文吞吐最高 +525%，生产同 SLO 下多处理 75% 请求；开源生产级请求 Trace。

## 证据

- [[SRC-022 Mooncake]]。

## 反例 / 争议

- KVCache 池依赖跨节点传输，网络会成为新瓶颈；解耦增加系统复杂度。

## 不确定性

- 收益依赖请求前缀复用率与过载程度；小规模集群是否值得解耦需评估。

## 开放问题

- KVCache 量化、重要 token 选择、跨层共享等压缩技术与全局调度的结合？

## 来源

[[SRC-022 Mooncake]]
