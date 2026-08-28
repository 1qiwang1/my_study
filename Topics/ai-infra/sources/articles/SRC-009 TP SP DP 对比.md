---
type: source
id: SRC-ai-infra-009
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: training
source_title: "TP/SP/DP"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/VlW3wN80gi3yzMkdS0icnDOgnah"
raw_path: "Topics/ai-infra/raw/articles/TP-SP-DP.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, training, parallelism, megatron]
---

# TP/SP/DP

## 来源摘要

一张对比表概括 Megatron 的三种并行：TP（层内横向切分）、PP（按层纵向切分）、DP（数据分片 + 梯度同步）。

## 关键主张

- TP：MLP 的 A 列切/B 行切，Attention 按头切，最后 All-Reduce 合并；内存效率高、可重叠通信，但通信量大，通常限于单节点（NVLink/NVSwitch）。
- PP：按层切分 + 微批次流水线，可跨节点扩展、通信模式简单（相邻阶段间传激活/梯度），但有流水线气泡与负载均衡问题。
- DP：在 TP/PP 形成的模型副本间分数据，反向后跨 DP 组 All-Reduce 同步梯度。

## 证据 / 数据

- 对比表形式的原理说明。

## 局限

- 高度浓缩，缺少推导细节。

## 与知识的链接

- [[KNO-004 大模型分布式训练并行策略]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记（Megatron 训练框架系列），原链接为飞书文档。
