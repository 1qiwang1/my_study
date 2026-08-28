---
type: knowledge
topic: ai-infra
owner: topic:ai-infra
status: active
sub_area: inference
confidence: medium
source_ids: [SRC-ai-infra-003, SRC-ai-infra-014, SRC-ai-infra-022]
research_ids: []
created: 2026-08-29
updated: 2026-08-29
---

# LLM 推理延迟指标与 Prefill/Decode

## 定义

LLM 推理按阶段分 Prefill（计算密集，决定 TTFT）与 Decode（显存带宽密集，决定 TPOT/ITL/TBT）；资源瓶颈与 SLO 指标完全不同，因此服务架构常按阶段解耦。

## 当前理解

- **TTFT**：首 Token 延迟，受排队、Prompt 长度、Prefill 计算与调度影响。
- **TPOT / ITL**：Decode 阶段每输出 token 平均耗时与相邻 token 间隔；TPOT ≈ 平均 ITL，`20ms/token ≈ 50 token/s`。
- **计算访存比**：大 batch 训练/Preifll 偏计算受限；小 batch 与逐 token Decode 偏显存带宽受限。
- **架构含义**：Prefill 与 Decode 混合在同一节点会导致长上下文 Prefill 抢占解码资源（TBT 飙升）；Mooncake 等系统把两阶段解耦并围绕 KVCache 做全局调度。

## 证据

- [[SRC-003 基本概念（LLM 推理延迟指标）]]、[[SRC-014 集合通信库基础知识]]（计算访存比）、[[SRC-022 Mooncake]]。

## 反例 / 争议

- 单一指标（如平均 TPOT）不能代表体验，P99/TBT 波动与批处理策略同样关键。

## 不确定性

- 指标定义在不同服务框架（vLLM/SGLang 等）略有差异，测量边界需对齐。

## 开放问题

- 在 H20 8 卡上，Prefill/Decode 解耦与 KVCache 池化对吞吐/SLO 的实际收益？

## 来源

[[SRC-003 基本概念（LLM 推理延迟指标）]]、[[SRC-014 集合通信库基础知识]]、[[SRC-022 Mooncake]]
