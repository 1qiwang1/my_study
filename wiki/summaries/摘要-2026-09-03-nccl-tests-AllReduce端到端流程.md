---
title: 摘要-2026-09-03-nccl-tests AllReduce 端到端流程
tags: [AI-Infra, 通信, NCCL, nccl-tests, 摘要]
status: active
last_reviewed: 2026-09-03
sources:
  - raw/clippings/nccl-tests AllReduce 端到端测试流程.md
---

# 摘要：nccl-tests AllReduce 端到端流程

## 主链

```text
参数解析
-> rank/GPU/stream/communicator 初始化
-> AllReduceRunTest
-> TimeTest
-> warmup
-> BenchTime(OOP/IP)
-> startColl -> AllReduceRunColl -> collective
-> completeColl
-> CheckData
-> algbw/busbw
```

## 关键结论

- `-b/-e` 是每 rank payload。
- warmup、communicator/buffer 初始化和正确性检查通常不计入每次 collective 的表格时间。
- `startColl` 提交异步工作，`completeColl` 负责等待到 harness 定义的完成边界。
- nccl-tests 的 `time (us)` 不是纯 kernel duration，也不是纯互联传输时间。
- D0 调用 `ncclAllReduce`；D1-D4 是特定 checkout 中 nccl-tests 自行实现的 Device API kernel。
- 结果必须结合 OOP/IP、rank、迭代参数、计时模式和 `#wrong` 解读。

## 产出

- 概念卡:[[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]]
- 相关:[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]、[[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]

