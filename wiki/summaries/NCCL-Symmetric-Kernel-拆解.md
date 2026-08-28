---
title: 摘要 — NCCL Symmetric Kernel 拆解
tags: [AI-Infra, 通信, 摘要]
source: raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
ingested: 2026-08-21
---

# 摘要:NCCL Symmetric Kernel 拆解

> 原文章节概览,细节见概念卡。

## 一句话总结

把 NCCL 2.27 小消息延迟降 9 倍这件事拆账:收益主要来自**拓扑与算法(步数)+ LL 协议(免 barrier)**,NVLS 在大消息端发力,Symmetric Memory 是地基而非直接提速项。

## 核心要点

- Symmetric Memory:统一编址、偏移一致,免 IPC 注册开销
- Kernel 命名:AG/RS、LD/ST、LL、MC、TMA、_R 词根可见名知义
- 四种玩法:AGxLL_R(小消息,数据即同步)、AGxLLMC_R(+NVSwitch 群发)、RSxLD_AGxST(大消息 2-Stage)、RSxLDMC_AGxSTMC(在网归约)
- LL 协议:8B 数据+8B epoch,无 barrier,带宽减半换延迟
- 代价模型:softmin/softplus 平滑曲线 + 每 SM 2.5% 惩罚,确保"通信少占 SM,留给计算"
- 实测分账:vLLM(同拓扑、无 LL/NVLS)小消息仍快 NCCL 默认 2~3 倍 → 拓扑贡献大头;大消息 NVLS 反超
- PCIe 4090:可强开非 MC kernel,模型绝对值失真但排序合理

## 产出概念卡

- [[NCCL]]
- [[Symmetric Memory 与 Symmetric Kernel]]
- [[NVLink SHARP (NVLS)]]
- [[AllReduce]]
- [[Ring AllReduce]]

## 可追问

- 多机 GIN 路径
- NCCL 2.28 Device API / Copy Engine
