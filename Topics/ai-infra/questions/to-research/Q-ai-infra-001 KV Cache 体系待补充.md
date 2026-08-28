---
type: question
topic: ai-infra
owner: topic:ai-infra
status: to-research
id: Q-ai-infra-001
created: 2026-08-29
updated: 2026-08-29
priority: medium
related_ids: [SRC-ai-infra-022]
---

# KV Cache 体系待补充

## 问题

迁移自 `my_study` 的 KV Cache 体系笔记（[[KV Cache]]、[[KV Cache 详解]]、[[Hisparse]]、[[Mooncake]]）目前只有标题与子页面链接，缺少实质内容。

## 为什么值得研究

KV Cache 是推理系统内存/带宽瓶颈的核心；Hisparse（稀疏注意力）、Mooncake（KVCache 解耦池）都是当前重要方向。

## 当前理解

- 已有 [[KNO-007 KVCache 中心化解耦推理架构]]（Mooncake 论文层面）。
- 缺失：KV Cache 基本机制、Hisparse 细节、工程量化方案。

## 什么证据可以解决它

- 论文（Hisparse、Mooncake 原文）、vLLM/SGLang 源码、KV Cache 量化资料。

## 相关知识

[[KNO-007 KVCache 中心化解耦推理架构]]、[[SRC-022 Mooncake]]

## 研究日志

- 2026-08-29：发现迁移的 KV Cache 原始笔记为空，登记待补充。
