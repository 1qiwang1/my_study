---
title: 摘要 — CUDA 编程
tags: [AI-Infra, CUDA, 摘要]
source: raw/ai-infra/CUDA编程与GPU架构/CUDA 编程.md
ingested: 2026-08-21
---

# 摘要:CUDA 编程

## 一句话总结

CUDA 编程要点:Grid 坐标习惯、内存合并、bank 冲突、pinned 内存;附《CUDA C 编程权威指南》PDF 资源。

## 核心要点

- Grid 是(列,行),x 水平(列)、y 垂直(行),行优先
- 内存合并是全局内存性能第一考量
- 共享内存避免 bank 冲突
- cudaMemcpyAsync 需要 pinned 内存(cudaMallocHost)才真正异步

## 产出概念卡

- [[CUDA 编程要点]]
