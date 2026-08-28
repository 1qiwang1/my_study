---
type: source
id: SRC-ai-infra-001
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "CUDA 编程"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/Aa0uw5peWioMsfkrQfmchtninKd"
raw_path: "Topics/ai-infra/raw/articles/CUDA 编程.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, cuda, gpu]
---

# CUDA 编程

## 来源摘要

以《CUDA C 编程权威指南》为底的学习笔记，提炼了 CUDA 编程中四条核心性能准则：矩阵/网格坐标习惯、全局内存合并访问、共享内存 Bank 冲突、主机端固定内存与异步复制。

## 关键主张

- CUDA 网格坐标继承图形学习惯：Grid 用（列，行），但数据仍按行优先布局。
- 全局内存的合并访问（Coalescing）是高性能 CUDA 内核最重要的性能考量之一。
- 避免共享内存 Bank 冲突是使用共享内存的高性能内核的关键。
- 异步内存复制需要 host 端 pinned（页锁定）内存，否则 `cudaMemcpyAsync()` 退化为同步行为；推荐 `cudaMallocHost()` 分配。

## 证据 / 数据

- 来源为 CUDA C 编程权威指南（PDF）配套笔记。

## 局限

- 笔记为要点摘录，缺少完整示例代码与实验数据。

## 与知识的链接

- [[KNO-001 CUDA 编程模型与性能要点]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记，原链接为飞书文档。
