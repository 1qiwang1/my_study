---
title: nccl-tests AllReduce 端到端流程
tags: [AI-Infra, 通信, NCCL, nccl-tests, benchmark]
aliases: [all_reduce_perf 流程, nccl-tests 测试流程, BenchTime 流程]
status: active
last_reviewed: 2026-09-03
sources:
  - raw/clippings/nccl-tests AllReduce 端到端测试流程.md
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
---

# nccl-tests AllReduce 端到端流程

一句话定义:nccl-tests 把命令行配置转换为 rank/device/stream/communicator 资源和一组测试点，经 warmup 后分别测量 OOP/IP collective，在等待 GPU 工作完成后校验结果并计算 algbw/busbw。

## 核心流程

```mermaid
flowchart TD
    A[all_reduce_perf 入口] --> B[common.cu 参数解析]
    B --> C[MPI rank 与本地 GPU 映射]
    C --> D[stream / buffer / communicator 初始化]
    D --> E[AllReduceRunTest]
    E --> F[遍历 size / datatype / op]
    F --> G[TimeTest]
    G --> H[warmup 非计时]
    H --> I[BenchTime OOP]
    I --> J[BenchTime IP]
    J --> K[CheckData]
    K --> L[algbw / busbw / wrong 输出]

    I --> M[startColl]
    J --> M
    M --> N[AllReduceRunColl]
    N --> O{Device API 模式}
    O -->|D0| P[ncclAllReduce]
    O -->|D1-D4| Q[nccl-tests 自定义 kernel]
    P --> R[completeColl 等待完成]
    Q --> R
```

## 分层理解

### 1. Runner 与参数层

- `-b/-e/-f` 控制每 rank payload 的起点、终点和增长方式。
- `-w/-n` 控制 warmup 与正式迭代；`-g` 控制每进程管理的 GPU 数量。
- datatype、reduction op、注册模式和 Device API 模式共同决定测试矩阵与能力要求。

### 2. 资源层

- MPI/process/thread 决定全局 rank 和本地 GPU 的承载关系。
- 每个本地 rank 需要匹配的 CUDA device、stream、buffer 和 NCCL communicator。
- communicator 初始化、buffer 分配、窗口注册和输入准备是测试前置工作，通常不在每次 collective 的 `time (us)` 中。

### 3. 测试控制层

- `AllReduceRunTest` 把通用 harness 接到 AllReduce 测试实现。
- `TimeTest` 对每个测试点组织 warmup、OOP 与 IP。
- `BenchTime` 在正式计时前可执行非计时预运行，然后重复 `iters * agg_iters` 次并折算单次耗时。

### 4. Collective 调用层

```text
startColl
-> args->collTest->runColl
-> AllReduceRunColl
-> ncclAllReduce(D0) 或 nccl-tests Device API kernel(D1-D4)
-> completeColl
```

- `startColl` 主要提交异步 GPU/通信工作；返回不代表 collective 已完成。
- `completeColl` 把终点推进到 harness 定义的 GPU/stream 完成边界；具体同步原语要以目标 checkout 为准。
- D0 之后仍会进入 NCCL 自己的 planner、kernel 和可选 proxy 路径；D1-D4 不等同于 D0 的 planner 路径。

### 5. 校验与报告层

- `CheckData` 对比输出和期望值；有效正式结果要求 `#wrong = 0`。
- AllReduce 的 `algbw = payload/time`。
- 常用归一化 `busbw = algbw * 2 * (nranks-1)/nranks`。
- 小消息应首先比较延迟；带宽值很低可能只是固定启动开销占主导。

## 时间边界

nccl-tests 默认表格时间是 harness 定义的 collective 端到端时间，而不是单纯 kernel 时间。它通常覆盖正式循环中的 host 提交、GPU collective、必要 transport/proxy 推进和最终完成等待，并按调用次数摊销。

通常不包括：

- communicator/window 创建；
- buffer 分配；
- 外层 warmup 和非计时预运行；
- 正确性校验；
- 吞吐结果打印。

不同版本和 blocking/nonblocking 配置可能改变 host 侧细节，因此正式报告必须记录源码 revision 和计时模式。

## 与其他概念的关系

- 测试对象:[[wiki/concepts/通信/AllReduce]]
- 模式分支:[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]
- D0 下游:[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]
- rank/stream:[[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]
- 计时证据:[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
- 运行前检查:[[wiki/concepts/通信/NCCL 实验能力前置检查]]

## 应用/示例

- 判断表格 `time (us)`：先确定 warmup、iterations、aggregate iterations、OOP/IP 和完成边界，再讨论延迟。
- 判断某个 kernel：D0 表格只说明 `ncclAllReduce` 的选择结果，不能只凭环境变量就假定一定运行某个 kernel；需要日志或 profiler 佐证。
- 比较两套实现：保持 payload/rank/topology/placement/timing boundary 一致，并同时检查 `#wrong`。

## 待深挖(知识缺口)

- 在当前目标 nccl-tests checkout 中补齐 `main/threadRunTests/runTest/TimeTest/BenchTime/startColl/completeColl` 的文件与行号。
- 分别核对 blocking 与 nonblocking 模式下 `completeColl` 的等待方式和 host 时间组成。
- 梳理 `agg_iters`、CUDA Graph、并行初始化等选项对计时边界的影响。

