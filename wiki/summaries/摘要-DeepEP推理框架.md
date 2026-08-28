---
title: 摘要 — DeepEP 推理框架
tags: [AI-Infra, 推理, 通信, 摘要]
source: raw/ai-infra/推理框架/DeepEP 推理框架.md
ingested: 2026-08-21
---

# 摘要:DeepEP 推理框架

## 一句话总结

把 MoE 的 dispatch/combine 讲成两种数据布局选择:All-to-All(精准搬 token)vs All-Gather/Reduce-Scatter(先共享视野再归约)。

## 核心要点

- MoE 通信本质:token 按路由去专家所在 GPU,再带着 gate 加权结果回到原分片
- All-to-All:稀疏、只发必要 token;怕负载不均与跨节点不规则流量
- AG/RS:规则通信、本地筛选;怕 EP 组大时的广播体量
- 选型看 Top-K、EP 规模、网络拓扑、实现细节四件事

## 产出概念卡

- [[MoE 通信]]
