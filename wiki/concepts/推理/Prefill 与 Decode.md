---
title: Prefill 与 Decode
tags: [AI-Infra, 推理]
aliases: [预填充, 解码, 两阶段推理]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/推理框架/基本概念.md
  - raw/ai-infra/论文/Mooncake- A KVCache-centric Disaggregated Architecture for LLM Serving.md
---

# Prefill 与 Decode

一句话定义:LLM 推理的两个计算特性完全不同的阶段——Prefill 处理输入(计算密集),Decode 逐 token 生成(内存密集)。

## 核心要点

- **Prefill(预填充)**:输入 token 并行处理,计算量随输入长度超线性增长,计算密集,瓶颈在 GPU 算力,对应 **TTFT**
- **Decode(解码)**:自回归逐 token 生成,每次只处理 1 个 token,内存密集,瓶颈在显存带宽,对应 **TPOT/ITL(TBT)**
- 计算访存比:prefill 中高(偏算力),decode 低(偏带宽);小 batch 推理最访存受限
- 矛盾:长上下文 prefill 会抢占解码资源 → 违反 TBT SLO → 解耦架构的动机([[wiki/concepts/论文/Mooncake 解耦推理架构]])
- 通信侧对应:MoE 通信库按此划分算法模式——LL(低延迟)服务 decode 小批量、HT(高吞吐)服务 prefill/训练大批量,见 [[wiki/concepts/论文/NCCL EP]]

## 图示

![[Assets/基本概念-1.png]]

*Prefill(TTFT 区间)→ Decode(Token 序列)的时间线(图源:推理基本概念文档)*

## 与其他概念的关系

- 指标:[[wiki/concepts/推理/LLM 推理延迟指标]]
- 解耦:[[wiki/concepts/论文/Mooncake 解耦推理架构]]
- 性能根源:[[wiki/concepts/训练/计算访存比]]

## 待深挖(知识缺口)

- Chunked Prefill 与连续批处理的结合
