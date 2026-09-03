---
title: CUDA Stream 的设备归属与 NCCL Rank 映射
tags: [AI-Infra, CUDA, NCCL, Stream, Rank]
aliases: [每 GPU 一个 CUDA Stream, 一 Rank 一 Stream, NCCL Stream 映射]
status: active
last_reviewed: 2026-09-03
sources:
  - raw/clippings/CUDA Stream 与 NCCL 每 GPU Rank 映射.md
  - raw/clippings/nccl-tests AllReduce 端到端测试流程.md
---

# CUDA Stream 的设备归属与 NCCL Rank 映射

一句话定义:CUDA Stream 是某个 CUDA device/context 上的有序工作队列；NCCL 的本地 rank 绑定具体 GPU，所以多 GPU 进程通常为每个本地 GPU/rank 配置独立 stream。

## 核心要点

- “每 GPU 一个 stream”不是 CUDA 对数量的限制，而是设备归属和任务组织的结果：一张 GPU 可以有多个 stream，但 GPU0 创建的 stream 不能作为 GPU1 的执行队列。
- NCCL communicator 中的一个 rank 绑定具体 CUDA device；该 rank 的 communicator、send/recv buffer 和 stream 应属于相应设备。
- 单进程多 GPU 时，host 通常循环执行 `cudaSetDevice(i)`，在设备 `i` 上创建 `stream[i]` 和 `comm[i]`，再在 `ncclGroupStart/End` 内为各 rank 提交 collective。
- `ncclGroupStart/End` 解决的是多个 NCCL 调用的成组提交与协同启动问题；各 GPU 上真正承载异步执行顺序的仍是各自的 CUDA Stream。
- 同一设备、同一 stream 内可以表达 `输入初始化 -> ncclAllReduce -> CUDA Event -> 结果消费/检查` 的先后关系；NCCL API 返回只表示工作已经入队，不表示 collective 已完成。
- MPI 一进程一 GPU 时，每个进程表面上只有一个通信 stream；从全局看仍是“一张 GPU/一个 rank/一条对应 stream”。
- default stream 也是按设备存在的。切换设备后使用 default stream，并不意味着多张 GPU 共用同一个跨设备 stream。
- 多 stream 可以用于计算通信重叠，但必须显式处理 event 依赖，并保证不同 rank 上 collective 的提交次序一致，避免顺序不匹配。

## 映射示例

```cpp
for (int i = 0; i < localGpuCount; ++i) {
  cudaSetDevice(i);
  cudaStreamCreate(&streams[i]);
  ncclCommInitRank(&comms[i], nranks, id, ranks[i]);
}

ncclGroupStart();
for (int i = 0; i < localGpuCount; ++i) {
  cudaSetDevice(i);
  ncclAllReduce(sendbuff[i], recvbuff[i], count,
                ncclFloat, ncclSum, comms[i], streams[i]);
}
ncclGroupEnd();
```

```text
GPU0/context0: stream0 -> rank0 AllReduce -> event0
GPU1/context1: stream1 -> rank1 AllReduce -> event1
GPU2/context2: stream2 -> rank2 AllReduce -> event2
```

## 与其他概念的关系

- CUDA 执行模型:[[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]、[[wiki/concepts/CUDA与GPU/CUDA 编程要点]]
- 完成与计时:[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
- NCCL 调用链:[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]
- 测试框架:[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]
- 端到端 Harness:[[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]]

## 应用/示例

- 单进程控制 8 张 GPU：建立 8 个 device-specific stream，并在每次访问对应数组元素前切换到正确设备。
- MPI 8 进程控制 8 张 GPU：每个进程设置自己的 device，并创建本进程所需的 stream；不需要每个进程创建 8 条 stream。
- 测量某个 rank 的完成时间：在该 rank 的同一 stream 上记录 stop event；若要报告整体 collective，需明确采用最大 rank、聚合计时还是 host 端统一完成边界。

## 待深挖(知识缺口)

- 对照当前 nccl-tests checkout，补充 stream 数组的创建、`startColl/completeColl` 和 CUDA Event 的准确源码行号。
- 梳理同一 communicator 跨多个 stream 提交时 NCCL 版本相关的顺序约束与隐式 launch-order 行为。
