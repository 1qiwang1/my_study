---
title: 上下文并行（CP）
tags: [AI-Infra, 训练, 推理]
aliases: [Context Parallelism, Context Parallel, 上下文并行]
status: active
last_reviewed: 2026-09-07
sources:
  - raw/笔记同步助手/2026-09-02/Megatron 核心十问 07｜CP.md
  - raw/笔记同步助手/2026-09-06/大模型推理并行到底怎么分？一文讲清 TP、PP、DP、EP、CP.md
---

# 上下文并行（CP）

一句话定义:把 token **序列/上下文维度**切开,让多个 rank 分别处理不同序列分片,解决超长上下文(128K~1M)下激活显存与 Attention 计算随长度膨胀的问题。

## 核心要点

- **切什么**:`[S, B, H] → [S/C, B, H]`,C=CP 度;与 TP(切隐藏维/head)正交,TP=8 不意味着每卡处理 1/8 上下文——每张 TP 卡仍面对完整序列长度
- **省什么**:主要省 **activation 显存**与单 rank 局部序列长度,不直接省 parameter/optimizer state
- **Q 留本地,KV 跨 rank**:每个 query 需要 attend 到其他 shard 的 K/V,所以 Q 可 local,但 **KV 必须跨 CP rank 流动**
- **Ring CP**:Q 留本地,KV block 沿 ring 轮转,每个 rank 依次算 local Q × 不同 KV block;因 KV 分块到达,**必须用 online softmax**(维护 running max/denominator/accumulator)
- **Ulysses CP**:通过 All-to-All 把 `[S/C, heads, d]` 转成 `[S, heads/C, d]`(sequence shard → head shard),attention 完再 reverse A2A;与 Ring 是不同通信模式
- **causal attention 负载均衡**:简单连续切分会让靠后的 shard 看更长历史、compute 更重,实际用 zig-zag/load-balanced partition
- **GQA + CP 天然契合**:CP 通信量 ≈ S × KV_heads × head_dim,GQA 减少 KV heads → CP 通信更小
- **收益 vs 代价**:收益=activation↓、local sequence↓、长上下文扩展↑;代价=KV 通信、online softmax、拓扑复杂度;CP 度太大后通信暴露增加,短上下文可能无收益

## 与其他概念的关系

- 易混区分:[[张量并行]](切 hidden/head)、[[序列并行]](SP 只切非 token-mixing 区域,attention 仍依赖完整 TP layout)、[[专家并行 EP]](切专家)
- 通信:[[集合通信原语]](All-to-All)、online softmax 与 [[FlashAttention]] 的 online 归一化同源
- 场景:长上下文推理、[[PD 分离]]

## 待深挖(知识缺口)

- Ring CP 与 Ulysses CP 在 H20/特定互联上的通信量实测对比
- CP 度与 TP 度复用同一批 rank 的进程组布局(哪些实现复用、哪些独立)
