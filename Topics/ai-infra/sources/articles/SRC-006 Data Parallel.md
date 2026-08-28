---
type: source
id: SRC-ai-infra-006
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: training
source_title: "Data Parallel"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/XDzZwuIyliGRq3k7q2wcWxd0nkf"
raw_path: "Topics/ai-infra/raw/articles/Data Parallel.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, training, data-parallel, megatron]
---

# Data Parallel

## 来源摘要

以参数服务器框架讲解数据并行（DP）：每卡完整模型副本、梯度 push 到聚合节点做 AllReduce、聚合后 pull 回更新权重；并讨论通讯瓶颈与梯度异步更新。

## 关键主张

- DP 存在两大开销：每卡完整模型副本的存储冗余（ZeRO 的动机）与梯度聚合节点的通讯瓶颈。
- 梯度异步更新（延迟 k 步）让 Worker 在通讯期间继续计算，提升计算/通讯比；延迟步数需保证已提交梯度都完成更新。
- 通讯量大的并行（如 TP）应尽量放在机内，DP 可跨机。

## 证据 / 数据

- 配图展示 DP 架构与不同延迟步数的异步更新时序。

## 局限

- 未覆盖 ZeRO 阶段的具体实现（笔记注明留待后续）。

## 与知识的链接

- [[KNO-004 大模型分布式训练并行策略]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记（Megatron 训练框架系列），原链接为飞书文档。
