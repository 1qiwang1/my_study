---
title: CUDA Stream 与 NCCL 每 GPU Rank 映射
source: Codex 对话
created: 2026-09-03
ingested: true
tags: [CUDA, NCCL, Stream, Rank]
---

# CUDA Stream 与 NCCL 每 GPU Rank 映射

## 问题

为什么多 GPU NCCL 测试通常需要每个 GPU 建立一个 CUDA Stream？

## 结论

严格来说，CUDA 并不要求“每个 GPU 只能有一个 Stream”。准确说法是：CUDA Stream 具有设备/上下文归属，而 NCCL communicator 中的每个本地 rank 绑定一张 GPU，因此每个本地 GPU/rank 至少需要一个属于该设备的执行队列。

在单进程控制多张 GPU 的模式下，通常建立如下映射：

```text
GPU0 -> NCCL rank0 -> stream0
GPU1 -> NCCL rank1 -> stream1
...
GPUn -> NCCL rankn -> streamn
```

这样可以：

- 在正确的设备上下文中提交该 rank 的 NCCL 操作；
- 让各 GPU 并行进入 collective；
- 在每张 GPU 内表达“数据准备 -> 通信 -> 消费结果”的顺序；
- 使用同一 stream 上的 CUDA Event 或同步操作判断该 GPU 的工作是否完成。

在 MPI 一进程一 GPU 模式下，每个进程通常只管理一张 GPU 和一个通信 stream；从整台机器观察，依然是每张 GPU 各有自己的 stream。

一张 GPU 可以使用多个 CUDA Stream 做计算与通信重叠；nccl-tests 常见的一 rank 一 stream 是清晰、简单的测试组织方式，不是“每张 GPU 只能有一个 stream”的硬件限制。

