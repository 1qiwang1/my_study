---
title: 摘要 — PD 分离与 AF 分离
tags: [AI-Infra, 推理, 摘要]
source: raw/笔记同步助手/2026-09-07/PD分离（Prefill‑Decode Disaggregation）技术详细分析.md + raw/笔记同步助手/2026-09-07/从 1-3 到 3-1：PD 分离配比选型逻辑分析.md + raw/笔记同步助手/2026-09-07/PD 分离之后，Attention-FFN（AF）分离为什么又火了？.md
ingested: 2026-09-07
---

# 摘要:PD 分离与 AF 分离

## 一句话总结

PD 分离按推理阶段解耦(Prefill 计算密集 / Decode 访存密集),AF 分离按模型内部算子解耦(Attention memory-bound / FFN compute-bound);PD 回答"什么时候算",AF 回答"谁来算",二者可叠加。

## 核心要点

- **PD 分离**:P/D 两池 + KV Cache 传输(RDMA/NVLink),消除头阻塞、硬件错配、扩缩容耦合;收益=成本降 30-40%、有效吞吐 +20-50%,代价=KV 传输/调度/故障域/配比调优
- **P:D 配比是计算结果**:`P:D ≈ (D每卡产能 ÷ P每卡产能) × (输入÷输出)`,受流量画像(输入长度/输出长度/水位 P99)决定;SGLang 96×H100 摆 3P:9D(思维链长输出),512 卡 H200 摆 2.2:1(均衡),都对
- **三条公式**:权重=参数×精度字节;KV=2×层数×KV头数×head_dim×字节×水位;TPOT=并发×单请求KV÷带宽,并发上限=min(显存容量,带宽SLA)
- **AF 分离**:Attention(HBM 满/Tensor Core 空)与 FFN/Expert(Tensor Core 满/HBM 空)拆到不同池,只传 hidden state;MoE + 长上下文 + 大规模集群收益最大;尚属前沿,vLLM RFC/NVIDIA AFD
- **演进脉络**:Continuous Batching → PagedAttention → Prefix Cache → PD 分离 → CP → AF 分离,优化粒度从请求到算子

## 产出概念卡

- 新建 [[PD 分离]]、[[AF 分离]]
- 更新 [[Prefill 与 Decode]]、[[Mooncake 解耦推理架构]]

## 待深挖

- 动态 PD 混合与跨集群 PDD 广域调度
- AF 分离 hidden state 传输带宽/延迟预算的定量模型
