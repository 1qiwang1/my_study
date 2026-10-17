---
title: LLM 推理延迟指标
tags: [AI-Infra, 推理]
aliases: [TTFT, TPOT, ITL]
status: active
last_reviewed: 2026-09-27
sources:
  - raw/ai-infra/推理框架/基本概念.md
  - raw/clippings/zero-to-sglang-第5章-Benchmark入门.md
last_verified: 2026-10-17
---

# LLM 推理延迟指标

一句话定义:衡量 LLM 推理延迟体验的三个核心指标——TTFT(首字延迟)、TPOT(每输出 token 平均耗时)、ITL(token 间延迟)。

## 核心要点

- **TTFT**:请求发出到第一个 token 返回;受排队、Prompt 长度、Prefill 计算、调度影响
- **TPOT**:平均每个输出 token 耗时(≈1/生成速度),关注 decode 阶段
- **ITL**:相邻两个输出 token 的时间间隔;TPOT ≈ 平均 ITL
- 时间线:Prefill(TTFT 区间)→ Token1 → Token2 → …(ITL 序列)
- 与 [[Mooncake 解耦推理架构]] 的 SLO 对应:TTFT/TBT 双指标

## 图示

![[Assets/基本概念-1.png]]

*TTFT / TPOT / ITL 的定位与区别(图源:推理基本概念文档)*

## 与其他概念的关系

- 决定因素:[[计算访存比]](小batch Decode常见访存限制)、[[wiki/concepts/推理/KV Cache]]

## 待深挖(知识缺口)

- [x] TTFT/TPOT 的量化测量方法(2026-09-27 清偿:[[output/教程指南/LLM推理Benchmark实战指南]] §3.1 给出 E2E 算例与 100ms/token 体验下限,§4.1-4.2 给出 SGLang 四层工具与并发/预热/种子/输出长度固定清单,§5.1 给出 P50/P90/P99 分位数报告法)

> 适用边界与依据：[[output/教程指南/LLM推理Benchmark实战指南]]与 [[wiki/concepts/推理/Prefill 与 Decode]]；原始资料保留其来源身份。
