---
type: source
id: SRC-ai-infra-005
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "Vector Addition"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/Ji5owp6xWi9MxmkjGqHcrKDHnqb"
raw_path: "Topics/ai-infra/raw/articles/Vector Addition.md"
accessed: 2026-08-29
confidence: high
tags: [ai-infra, cuda, kernel]
---

# Vector Addition

## 来源摘要

一个 CUDA 向量加 kernel 示例：线程网格映射 + 步长循环 + 每线程批量处理（STEP=32）+ `#pragma unroll`。

## 关键主张

- 线程全局 id = `blockIdx.x * blockDim.x + threadIdx.x`；网格大小用上取整 `(N + T - 1) / T` 防越界。
- 用 stride 循环让每个线程处理多个元素，并在内层用 `#pragma unroll` 展开。

## 证据 / 数据

- 完整可编译 CUDA kernel 代码。

## 局限

- 未讨论向量化加载（float4）与 grid-stride loop 的常规写法差异。

## 与知识的链接

- [[KNO-001 CUDA 编程模型与性能要点]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记，原链接为飞书文档。
