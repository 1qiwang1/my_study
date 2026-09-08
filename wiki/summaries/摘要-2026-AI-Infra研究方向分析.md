---
title: 摘要 — 2026 AI Infra 研究方向分析
tags: [AI-Infra, 研究, 摘要]
source: raw/笔记同步助手/2026-09-04/2026 AI Infra 研究方向分析.md
ingested: 2026-09-07
---

# 摘要:2026 AI Infra 研究方向分析

## 一句话总结

基于 NSDI'26 + OSDI'26 论文聚类出 8 个 AI 系统方向,用"论文密集度/成熟度/拥挤度/业界刚需"四维评判,指出 RL/Post-training infra、Agentic infra、训练可靠性/SDC 三个有空间的切入点。

## 核心要点

- **8 方向**:RL/Post-training infra、LLM Serving 调度与 SLO、KV Cache 与长上下文、MoE 系统、训练可靠性/SDC、集合通信与 AI fabric、Agentic AI infra、集群调度/异构资源
- **研判**:LLM Serving 论文最多且成熟度最高(红海增量);RL/Post-training 论文多但成熟度低(方案未收敛,均衡);Agentic infra 论文最少(蓝海,问题定义阶段);训练可靠性/SDC 需大规模生产集群资源
- **选型框架**:论文密集度看关注、成熟度看开放程度、业界刚需看产业驱动力

## 产出概念卡

- 无新建(方向综述,作为知识缺口线索)

## 待深挖

- RL/Post-training 的 rollout 长尾、reward 解耦、异构调度
- Agentic infra 的编排与状态管理(负载与传统 serving 本质不同)
