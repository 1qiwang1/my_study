---
title: nccl-tests AllReduce 端到端测试流程
type: codex-conversation
created: 2026-09-03
source_scope: nccl-tests AllReduce harness、CUDA Stream 与 NCCL 调用链分析
ingested: true
tags: [NCCL, nccl-tests, AllReduce, benchmark]
---

# nccl-tests AllReduce 端到端测试流程

> 本记录基于知识库中保留的 nccl-tests 源码分析和集群运行手册整理。函数名描述框架职责；不同 checkout 的具体行号、同步实现和扩展参数可能变化，使用时应对照目标版本复核。

## 1. 总体主链

```text
all_reduce_perf 入口
-> common.cu 解析参数
-> MPI/process/thread/rank/device 建立映射
-> CUDA stream、buffer 与 NCCL communicator 初始化
-> AllReduceRunTest
-> 消息量 / datatype / reduction op 遍历
-> TimeTest
-> warmup
-> BenchTime(out-of-place)
-> BenchTime(in-place)
-> startColl -> AllReduceRunColl -> collective
-> completeColl 等待 GPU/通信完成
-> CheckData 正确性检查
-> algbw / busbw 计算与打印
-> 资源释放
```

## 2. 进程、rank、GPU 与 stream

- MPI launcher 建立全局进程/rank；一个进程可以管理一张或多张本地 GPU。
- 每个 NCCL rank 绑定具体 CUDA device、communicator、send/recv buffer 和属于该设备的 CUDA Stream。
- 单进程多 GPU 常见映射是 `GPU i -> local rank i -> comm[i] -> stream[i]`。
- MPI 一进程一 GPU 时，每个进程通常只持有本 GPU 的 communicator、buffer 和 stream。
- `ncclGroupStart/End` 用于成组提交多个 NCCL 调用；它不能替代各 GPU 的 device-specific stream。

## 3. 初始化阶段

初始化工作通常包括：

- 解析 `-b/-e/-f` 的消息量范围和增长方式，以及 `-n/-w/-g/-d/-o` 等测试配置；
- 建立 MPI/global rank 与 local GPU 的映射；
- `cudaSetDevice` 后创建 stream、分配测试 buffer；
- 通过 `ncclGetUniqueId`、MPI 广播和 `ncclCommInitRank` 等步骤建立 communicator；
- 根据注册模式准备普通 CUDA buffer、registered window 或 symmetric memory；
- 初始化输入数据和期望结果。

这些一次性初始化通常不属于表格中每次 collective 的 `time (us)`。

## 4. `AllReduceRunTest` 与测试矩阵

框架按配置遍历消息量、datatype、reduction op 和 out-of-place/in-place placement。AllReduce 的逻辑输入输出为：

```text
每个 rank 的 sendbuff
-> 对所有 rank 做 Reduce（例如 sum）
-> 每个 rank 的 recvbuff 得到相同结果
```

命令行 `-b/-e` 描述每个 rank 的 payload，不是所有 rank 数据量之和。

## 5. `TimeTest`、warmup 与 `BenchTime`

- `TimeTest` 负责一个测试点的 warmup、OOP/IP 测量和结果组织。
- warmup 的目的是让 CUDA context、module/kernel、NCCL 通道和缓存进入较稳定状态；warmup 不计入正式平均时间。
- `BenchTime` 通常还有正式计时前的非计时预运行，用来避免首轮特殊开销污染结果。
- 正式区间重复提交 `iters * agg_iters` 次 collective，并把总耗时按调用次数折算为单次时间。
- OOP 使用不同的 send/recv 地址；IP 让输入位于输出 buffer 的规定位置。两列需要分别解释，不能混成同一个样本。

## 6. `startColl` 与 `completeColl`

`startColl` 通过测试类型注册的 callback 进入 `AllReduceRunColl`，再根据模式执行实际 collective：

```text
startColl
-> args->collTest->runColl
-> AllReduceRunColl
-> D0: ncclAllReduce(..., stream)
   或 D1-D4: nccl-tests 中的 Device API kernel
```

`ncclAllReduce()` 和 CUDA kernel launch 都是异步提交。函数返回不能证明 GPU、互联或对端数据传输已经完成。

`completeColl` 负责把计时终点推进到测试所定义的 stream/GPU 完成边界。具体使用 event、stream wait 还是其他同步辅助逻辑应以当前 checkout 为准。

因此 nccl-tests 默认 `time (us)` 应理解为测试框架定义的 collective 端到端时间，通常包含：

- host 侧循环与 collective 提交开销；
- NCCL planner 已经生成的 GPU collective work 的执行；
- 必要的 transport/proxy 推进；
- GPU stream 到完成边界的等待；
- 多次聚合运行后的摊销。

它通常不包含 communicator 创建、buffer 分配和外层 warmup，也不是单独的 kernel duration、纯 NVLink/NVSwitch 线速或某个 kernel 内部阶段耗时。

## 7. D0 与 Device API 扩展路径

- D0 进入普通 `ncclAllReduce` host API；NCCL planner 再选择算法、协议、channel、传统 kernel 或满足条件时的 symmetric path。
- D1-D4 是特定 nccl-tests checkout 中直接实现的 Device API AllReduce kernel，不经过与 D0 完全相同的 planner 路径。
- `-D > 0` 常要求注册模式 `-R 2`；D3/D4 还依赖 Multimem/NVLS/Fabric IMEX 能力。
- 比较 D0 与 D1-D4 时必须统一 rank、payload、datatype、op、warmup、iterations、aggregate iterations、placement 和计时边界。

## 8. 正确性与性能输出

正式运行后，`CheckData` 比较 GPU 输出与期望结果，表格中的 `#wrong` 应为 0。正确性检查本身不应解释为 collective 的传输时间。

AllReduce 常用带宽换算为：

```text
algbw = payload_bytes / time
busbw = algbw * 2 * (nranks - 1) / nranks
```

- `algbw` 是应用看到的有效数据吞吐；
- `busbw` 使用 Ring AllReduce 的归一化通信因子，便于比较链路利用率；
- 小消息性能首先看 `time (us)`，不能仅凭很低的 busbw 判断 kernel 或链路异常。

## 9. 阅读结果时必须保留的边界

- 记录完整命令、环境变量、NCCL/nccl-tests revision、rank 与 GPU 拓扑；
- 区分 OOP/IP、blocking/nonblocking 和平均/最大 rank 统计方式；
- 区分 nccl-tests 端到端时间、CUDA Event 包围的工作、Profiler duration 与 kernel 内 `%globaltimer`；
- 保留 raw log、每轮结果和 `#wrong`，不要只保留最终带宽。

