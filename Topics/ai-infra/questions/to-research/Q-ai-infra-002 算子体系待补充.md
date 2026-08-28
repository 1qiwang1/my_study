---
type: question
topic: ai-infra
owner: topic:ai-infra
status: to-research
id: Q-ai-infra-002
created: 2026-08-29
updated: 2026-08-29
priority: low
related_ids: []
---

# 算子体系待补充

## 问题

迁移的算子笔记（[[计算算子]]、[[通信算子]]）只有目录壳，子页面仅 Matrix Multiplication / Vector Addition 有内容。

## 为什么值得研究

算子是 CUDA/GPU 性能分析的抓手；计算算子与通信算子的分类有助于建立"计算访存比 + 通信模式"的统一视角。

## 当前理解

- 已有朴素 kernel 示例（[[SRC-004 Matrix Multiplication]]、[[SRC-005 Vector Addition]]）。
- 缺失：GEMM 优化（tiling、共享内存、Tensor Core）、通信算子实现（NCCL primitives）。

## 什么证据可以解决它

- CUDA 优化手册、NCCL device primitives、cuBLAS/cutlass 文档。

## 相关知识

[[KNO-001 CUDA 编程模型与性能要点]]

## 研究日志

- 2026-08-29：登记待补充。
