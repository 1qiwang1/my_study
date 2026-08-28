---
title: 摘要 — NCCL RSxLD_AGxST Kernel 源码流程
tags: [AI-Infra, 通信, NCCL, AllReduce, 摘要]
source: 172.31.128.219:weicheng_sccl_test:/workspace/nccl-2.30.7-1/src/device/symmetric/all_reduce.cuh
ingested: 2026-08-21
---

# NCCL RSxLD_AGxST Kernel 源码流程

## 核心结论

- `RSxLD_AGxST` 表示 owner 通过远端 load 完成 ReduceScatter 分片规约，再通过远端 store 把结果 AllGather 到全部 rank。
- RS 和 AG 是逻辑两阶段，但在实现中按 tile 紧邻执行；不存在两个独立 kernel，也没有位于二者之间的全局 barrier。
- `gt/gtn` 把 warp 按 rank、block 和 thread 映射为全局 worker，所有 rank/CTA 合起来覆盖互不重叠的数据 tile。
- kernel 先 `bar.arrive(relaxed)`，允许本地输入 preload 与其他 rank 到达过程重叠；第一次远端 load 前才 `bar.wait(acquire)`。
- 主路径依次尝试 16-byte pack 和 4-byte pack；H20 非 TMA 的 16-byte chunk 是 8 KiB，4-byte chunk 是 2 KiB。
- prefix、suffix 和剩余未对齐元素由 `allreduceEnds()` 逐元素执行相同的远端 load/reduce/远端 store 数据流。
- 退出时 `bar.sync(release)` 发布此前 output stores，并等待所有对应 CTA 到达；这不是“外部消费者已经读取结果”的证明。

## 源码范围

- `src/device/symmetric/all_reduce.cuh`
  - `ncclSymkRun_AllReduce_RSxLD_AGxST`
  - `ncclSymkRun_AllReduce_RSxLD_AGxST_impl`
  - `allreduce`
  - `allreduceDeep`
  - `allreduceEnds`
- `src/include/nccl_device/impl/lsa_barrier__funcs.h`
  - `arrive`
  - `wait`
  - `sync`

## 沉淀出的概念卡

- [[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]
- [[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
- [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]

