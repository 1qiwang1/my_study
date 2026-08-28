---
type: source
id: SRC-ai-infra-007
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: training
source_title: "Sequence Parallel"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/PiwvwFoY0i35EJkWiRvcROv5n8f"
raw_path: "Topics/ai-infra/raw/articles/Sequence Parallel.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, training, sequence-parallel, megatron]
---

# Sequence Parallel

## 来源摘要

讲解 Megatron 序列并行（SP）：对 LayerNorm/Dropout 等无法按隐藏维切分的 element-wise 操作按序列维切分，解决激活重复存储问题。

## 关键主张

- TP 的局限：element-wise 操作无法按隐藏维切分，激活在所有 TP GPU 上重复存储；激活重计算可省内存但增加 30-40% 计算时间。
- SP 把 All-Reduce 拆成 Reduce-Scatter + All-Gather：总通信量不变，但前向后每卡只保存自己的序列分片激活，内存减少 t 倍（t=TP 度）。
- SP 与 TP 互补形成"二维张量并行"：TP 切隐藏维，SP 切序列维。

## 证据 / 数据

- 以序列 1024、TP=4 为例说明分片；含 SP/TP 协同示意图。

## 局限

- 未量化真实模型上的内存/性能收益。

## 与知识的链接

- [[KNO-004 大模型分布式训练并行策略]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记（Megatron 训练框架系列），原链接为飞书文档。
