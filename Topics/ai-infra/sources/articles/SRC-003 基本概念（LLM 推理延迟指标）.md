---
type: source
id: SRC-ai-infra-003
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: inference
source_title: "基本概念"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/Rdk1wNGfPiY8MokrDz2cbtDznsf"
raw_path: "Topics/ai-infra/raw/articles/基本概念.md"
accessed: 2026-08-29
confidence: high
tags: [ai-infra, inference, latency, llm]
---

# 基本概念（LLM 推理延迟指标）

## 来源摘要

解释 LLM 推理的三个核心延迟指标：TTFT（首 Token 延迟）、TPOT（每输出 Token 平均耗时）、ITL（Token 间延迟），并说明它们对应 Prefill 与 Decode 阶段。

## 关键主张

- TTFT 主要受排队、Prompt 长度、Prefill 计算与调度影响。
- TPOT 关注 Decode 阶段平均每 token 耗时，与生成速度近似互为倒数。
- ITL 是相邻输出 token 的时间间隔；TPOT ≈ 平均 ITL。

## 证据 / 数据

- 配有请求时序图说明各指标的测量区间。

## 局限

- 未讨论 P99/尾延迟与批处理对指标的影响。

## 与知识的链接

- [[KNO-005 LLM 推理延迟指标（Prefill 与 Decode）]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记，原链接为飞书文档。
