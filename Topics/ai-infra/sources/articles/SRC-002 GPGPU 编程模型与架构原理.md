---
type: source
id: SRC-ai-infra-002
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "GPGPU 编程模型与架构原理"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/TNU7wfRwmi8y5okCDmec0kBWnkf"
raw_path: "Topics/ai-infra/raw/articles/GPGPU 编程模型与架构原理.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, cuda, gpgpu, architecture]
---

# GPGPU 编程模型与架构原理

## 来源摘要

系统讲解 CUDA 编程模型（host/device、线程网格-线程块-线程、SIMT）、存储层次（寄存器/共享内存/全局/常量/纹理/主机端内存）、同步机制（`__syncthreads`、memory fence、流同步）、协作组、流与事件、异构架构与 SM 记分牌调度。

## 关键主张

- CUDA 以 SIMT 方式执行：线程束（32 线程）内所有线程执行同一指令，分支会导致线程束发散。
- 线程块整体在单个 SM 上执行，块内可共享内存与同步；块之间无硬件同步保证。
- 存储资源（寄存器、共享内存）决定 SM 上活跃线程/线程块数量，直接影响延迟隐藏能力。
- 锁页内存可实现零拷贝与传输/计算并行，但属于稀缺资源。
- SM 采用顺序发射、乱序完成的简化设计，用记分牌跟踪寄存器写完成状态来调度 warp。

## 证据 / 数据

- 引用了 CUDA Programming Guide 的图与说明（线程束、协作组、存储模型）。

## 局限

- 部分章节（流与事件、异构平台）内容被截断，未覆盖完整。

## 与知识的链接

- [[KNO-001 CUDA 编程模型与性能要点]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记，原链接为飞书文档。
