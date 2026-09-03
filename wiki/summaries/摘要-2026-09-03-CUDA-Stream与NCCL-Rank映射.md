---
title: 摘要-2026-09-03-CUDA Stream 与 NCCL Rank 映射
tags: [AI-Infra, CUDA, NCCL, 摘要]
status: active
last_reviewed: 2026-09-03
sources:
  - raw/clippings/CUDA Stream 与 NCCL 每 GPU Rank 映射.md
---

# 摘要：CUDA Stream 与 NCCL Rank 映射

## 核心结论

- CUDA Stream 具有设备/上下文归属，不能把 GPU0 的 stream 当作 GPU1 的执行队列。
- NCCL 本地 rank 绑定具体 GPU，因此单进程多 GPU 通常采用 `GPU i -> rank i -> stream i` 的映射。
- 一 rank 一 stream 是 nccl-tests 常见的组织方式，不是每张 GPU 只能创建一个 stream 的限制。
- 独立 stream 让各 GPU 并行参与 collective，并在设备内维持输入准备、通信、事件和结果使用的顺序。
- MPI 一进程一 GPU 时，每个进程一般只创建本 GPU 的通信 stream；全局仍是每个 GPU 各有执行队列。

## 产出

- 概念卡:[[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]
- 相关:[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]、[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]

