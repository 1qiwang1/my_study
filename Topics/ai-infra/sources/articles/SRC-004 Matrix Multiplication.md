---
type: source
id: SRC-ai-infra-004
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "Matrix Multiplication"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/AeSnw8uw5iTF2Ukn5zTcpFtjneb"
raw_path: "Topics/ai-infra/raw/articles/Matrix Multiplication.md"
accessed: 2026-08-29
confidence: high
tags: [ai-infra, cuda, gemm]
---

# Matrix Multiplication

## 来源摘要

一个最简 CUDA 矩阵乘 kernel：二维线程块映射到输出矩阵元素，每个线程串行累加 K 维，未使用共享内存/tiling。

## 关键主张

- 用 `blockIdx/threadIdx` 二维索引直接映射输出矩阵 (row, col)。
- 朴素实现每个输出元素由单线程串行计算 K 次乘加；适合理解映射关系，不是高性能实现。

## 证据 / 数据

- 完整可编译 CUDA kernel 代码（M×N×K 通用矩阵乘）。

## 局限

- 无共享内存、无 tiling、无向量化，性能远低于 cuBLAS 级实现。

## 与知识的链接

- [[KNO-001 CUDA 编程模型与性能要点]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记，原链接为飞书文档。
