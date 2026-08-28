---
type: question
topic: ai-infra
owner: topic:ai-infra
status: to-research
id: Q-ai-infra-004
created: 2026-08-29
updated: 2026-08-29
priority: medium
related_ids: [SRC-ai-infra-018]
---

# H20 上 D3/D4（NVLS/Multimem）正式测量恢复

## 问题

nccl-tests D3/D4 路径因容器未暴露 `fabric-imex-mgmt` 报 CUDA 802，未形成正式测量；恢复条件是什么？

## 为什么值得研究

D3/D4 是 Multimem/NVLS 路径的直接测量，是评估 H20 上低延迟通信能力的关键证据。

## 当前理解

- 恢复前需确认容器暴露 fabric-imex-mgmt、GPU/Fabric/P2P 能力、源码 revision 与 launcher。
- 已暂停的 per-rank trace 是待恢复计划，不是已完成证据。

## 什么证据可以解决它

- 具备 `fabric-imex-mgmt` 的容器 + 正式跑测记录（raw log + 配置）。

## 相关知识

[[KNO-003 AllReduce 低延迟路径：Custom AR 与 Symmetric Kernel]]

## 研究日志

- 2026-08-29：登记为待恢复实验。
