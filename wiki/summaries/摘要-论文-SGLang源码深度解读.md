---
title: 摘要 — SGLang 源码深度解读（五道口沈腾）
tags: [AI-Infra, 推理, SGLang, 源码, 摘要, 论文]
source: raw/PDFs/SGLang.pdf
ingested: 2026-09-01
---

# 摘要：SGLang 源码深度解读

## 一句话总结

基于 SGLang v0.5.17 源码的中文深度解读手册（17 章 · 863 页 · 85 道思考题 · 286 幅图 · 1143 处要点解读），以 RadixCache 前缀共享、CUDA Graph、分层 KV 存储与分布式执行为主线，是本库新增的 SGLang 推理框架精读源。

## 元信息

- 作者：五道口沈腾（ouchyang@foxmail.com），更新 2026-08-18
- 覆盖版本：SGLang v0.5.17

## 章节结构

1. 总览与核心概念
2. 安装与部署
3. 服务器架构与请求管线
4. 调度与批处理
5. 性能优化：CUDA Graph 与 KV 缓存
6. RadixCache 前缀共享与分层存储
7. 分布式执行策略
（后续章节见 PDF 目录）

## 与现有知识库的关系

- 新建概念卡 [[wiki/concepts/推理/SGLang 推理框架]]。
- 与 [[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/推理/Prefill 与 Decode]]、[[wiki/concepts/推理/MoE 通信]] 关联。

## 待深挖

- SGLang 与 vLLM 在调度/前缀缓存上的机制对比
