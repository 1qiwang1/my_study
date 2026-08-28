---
type: source
id: SRC-ai-infra-013
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: inference
source_title: "DeepEP 推理框架"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/PYlVw2HiGivo8AkDcbNcsVdsnqh"
raw_path: "Topics/ai-infra/raw/articles/DeepEP 推理框架.md"
accessed: 2026-08-29
confidence: high
tags: [ai-infra, moe, expert-parallel, communication]
---

# DeepEP 推理框架（MoE 通信）

## 来源摘要

以 MoE 专家并行（EP）为背景，系统对比 dispatch/combine 的两种数据布局路线：All-to-All（按 router 结果精准搬运 token）与 All-Gather/Reduce-Scatter（先扩展 token 视野、再本地筛选、再按 token 归约）。

## 关键主张

- MoE 通信的核心不是"所有 GPU 交换所有东西"，而是 token 临时迁移到专家所在 GPU 后再回到原顺序。
- All-to-All：只发必要 token（Top-K 决定），贴合稀疏性；但通信形状不规则、负载不均、跨节点多对多昂贵。
- AG/RS：用冗余可见性换规则通信；All-Gather 广播后本地筛选，Reduce-Scatter 把专家求和与返回 owner 合并。
- 选型看四个问题：Top-K 与 token 触达 rank 数、EP 组规模、网络拓扑、实现细节（permutation、capacity padding、负载均衡、低精度 dispatch、通信计算重叠）。

## 证据 / 数据

- 含选型直觉图（横轴 EP 规模/跨节点、纵轴 Top-K/触达 rank 数）与 MoE 输出公式。

## 局限

- 文章聚焦概念与选型，未给出 DeepEP 具体 kernel 性能数据。

## 与知识的链接

- [[KNO-006 MoE 通信：All-to-All 与 AG-RS]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记，原链接为飞书文档。
