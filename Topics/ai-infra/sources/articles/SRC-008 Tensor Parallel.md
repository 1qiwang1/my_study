---
type: source
id: SRC-ai-infra-008
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: training
source_title: "Tensor Parallel"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/IZwDwU897i9ee7kYVG9cCeIinuv"
raw_path: "Topics/ai-infra/raw/articles/Tensor Parallel.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, training, tensor-parallel, megatron]
---

# Tensor Parallel

## 来源摘要

详解 Megatron 张量并行（TP）：权重按行/列切分的 forward/backward 计算图、MLP（A 列切 B 行切）与 Attention（按头切）的切分方式、通信量分析，以及 TP+DP 的实验效果。

## 关键主张

- MLP 中 A 列切、B 行切可使两次矩阵乘之间无需通信，只在最后做一次 All-Reduce（forward 与 backward 各一次）。
- 通信量：TP 每层 8·b·s·h；DP 每层 2·h·h；比较 `b·s` vs `h`，因此 TP 放机内、DP 放机间。
- 纯 TP 扩展受限于单节点 GPU 数与激活显存；TP+DP 的单卡效率下降很小（DP backward 不依赖上层梯度聚合）。
- Megatron 论文在 512 卡上达到约 76% 的算力利用。

## 证据 / 数据

- 论文实验（GPT2 系列、DGX-2H/V100）与 76% 效率计算过程。

## 局限

- 笔记基于 Megatron 2020 论文，未覆盖后续 Megatron-Core 的变化。

## 与知识的链接

- [[KNO-004 大模型分布式训练并行策略]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记（Megatron 训练框架系列），原链接为飞书文档。
