---
title: L2 Cache 与 Global Memory
tags: [AI-Infra, CUDA, GPU, 内存层次]
aliases: [L2 Cache 与 GMEM, GPU L2, Global Memory]
status: active
last_reviewed: 2026-08-24
sources:
  - Codex 对话：2026-08-24 AGxLL_R 的 L2/GMEM 数据路径确认
  - 本机 NCCL 2.30.7-1 源码（all_reduce.cuh、ll_a2a.h）
---

# L2 Cache 与 Global Memory

一句话定义:Global Memory 是 GPU 程序的全局地址空间与持久存储对象，L2 Cache 是 SM 与 HBM 之间的全 GPU 共享缓存；两者不是两套程序地址，也不是同一块物理介质。

## 核心要点

- CUDA 指针指向同一 global address。硬件先查 L2 tag，命中则从 L2 SRAM 返回，miss 才访问 HBM 并回填 L2。
- “从 GMEM load”是程序语义；“实际从 L2 还是 HBM 返回”是动态微架构路径。单看源码无法确定某次访问是否命中。
- L2 hit 和 miss 的 load-to-use 时间不同；miss 额外包含 HBM 查询、传输与回填，并受排队、合并和预取影响。
- 512 threads 每个加载 8B `Pack`，逻辑负载是 `512 × 8B = 4096B`；warp 会将连续请求合并为若干内存事务，不是 512 个完全独立的 8B 事务。
- P2P store 指定 peer global address。在本次 H20/NVLink 语义分析中，目标 GPU L2 是远端写的一致性/可见性观察点；“达到 L2”不等于“已写回 HBM”。

## 在 AGxLL_R 中

- `loadPack` 读本 rank input global address，可命中本地 L2，否则从 HBM 取数。
- `bcast` 写 peer LL slot global address；`recvReduce` 轮询本 rank LL slot，通常从本 GPU L2 观察 peer 到达，不是去发送 rank 的 L2 轮询。

## 与其他概念的关系

- [[wiki/concepts/通信/AGxLL_R 内核数据流]]
- [[wiki/concepts/CUDA与GPU/H20 与远端 GPU GMEM 延迟]]
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]

## 待深挖(知识缺口)

- 将 NCU L2 hit-rate 计数器与 `%globaltimer` load-to-use 分布做同轮对照。
