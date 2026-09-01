---
title: 摘要 — Mooncake 源码深度解读（五道口沈腾）
tags: [AI-Infra, 推理, Mooncake, KVCache, 源码, 摘要, 论文]
source: raw/PDFs/Mooncake.pdf
ingested: 2026-09-01
---

# 摘要：Mooncake 源码深度解读

## 一句话总结

基于 Mooncake v0.3.12.post1 源码的中文深度解读手册（10 章 · 450 页 · 50 道思考题 · 157 幅图 · 511 处要点解读），以 KVCache 为中心的分解式 LLM 服务架构为主线，覆盖 Transfer Engine 与 Mooncake Store，是 Mooncake 论文概念的工程实现精读源。

## 元信息

- 作者：五道口沈腾（ouchyang@foxmail.com），更新 2026-08-14
- 覆盖版本：Mooncake v0.3.12.post1

## 章节结构

1. 总览与架构
2. 快速上手
3. Transfer Engine 与 Python API
4. Transfer Engine 核心架构
5. 传输层
6. Mooncake Store 架构
（后续章节见 PDF 目录）

## 与现有知识库的关系

- 对应 [[wiki/concepts/论文/Mooncake 解耦推理架构]]（论文层）与 [[wiki/concepts/推理/KV Cache]]，本 PDF 是工程实现层。
- 传输层章节与 [[wiki/concepts/通信/通信层次与硬件互联]]、RDMA 相关卡片关联。

## 待深挖

- Transfer Engine 与 DeepEP 在 RDMA 传输设计上的异同
