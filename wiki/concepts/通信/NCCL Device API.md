---
title: NCCL Device API
doc_type: concept
directions: [CUDA算子开发]
tags: [AI-Infra, 通信, NCCL, Device-API]
aliases: [NCCL Device API, Device-Initiated Communication]
status: active
last_reviewed: 2026-08-23
last_verified: 2026-10-27
sources:
  - https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
  - raw/ai-infra/集合通信库（CCL）/Device API.md
  - 本机 NCCL 2.30.7-1 源码（~/Code/nccl）
---

# NCCL Device API

一句话定义:NCCL Device API 是让用户 CUDA kernel 在 device 侧直接组合通信、远端访问和同步原语的接口集合，而不是普通 `ncclAllReduce` 的自动加速开关。

## 核心要点

- 主要能力包括 LSA、Multimem、GIN 以及 Reduce/Copy/ReduceSumCopy 等构件。
- 典型收益来源：计算通信融合、tile/chunk 级流水、减少 host launch/sync 空洞、减少中间 HBM 往返、按模型布局传输。
- host/device 边界：`ncclDevCommCreate`、symmetric window 注册、资源分配仍在 host 侧；GIN Proxy 后端仍可能依赖 CPU progress。
- 正确评价对象是通信在模型关键路径上的暴露时间，以及 TTFT、TPOT、P99 和吞吐；单独 `busbw` 不能证明服务收益。
- TP、MoE 和 KV Cache 的收益属于工程映射：TP 可探索 GEMM tile + reduction；MoE 可探索 routing/pack + GIN All-to-All；Device API 不负责上层 KV Cache 管理。
- **2.30.7-1 源码全景**：Device API 不是单一功能，而是一整套体系，分七块：
  - 公共 API：`src/include/nccl_device.h` + `nccl_device/`（core/gin/gin_barrier/lsa_barrier/ll_a2a/reduce_copy/barrier/coop/ptr/net_device）；`impl/*__funcs.h` 分层实现
  - 实现：`src/nccl_device/`（core.cc、gin_barrier.cc、gin_scratch.cc、ll_a2a.cc、lsa_barrier.cc）、`src/dev_runtime.cc`（对称内存运行时）、`src/devcomm/devcomm_v22902/22907/23000.cc`（跨版本 devComm 兼容）
  - GIN 三后端：GDAKI / **GPI（2.30 新增，DOCA Verbs 系、sm90+ TMA）** / Proxy，`ncclGinPut/PutValue/Signal/Flush/Get/WaitCounter/ReadCounter/ReadSignal`
  - LSA/对称内存：`ncclSymPtr`、`ncclWindow_vidmem`、`ncclMemAlloc`、LSA barrier（unicast/multimem 双模式）
  - LL-A2A（`ll_a2a.cc`）：低延迟 all-to-all 原语，AGxLL_R 等 kernel 的底座
  - Copy Engine collectives（`ce_coll.cc`）与 RMA（`rma/rma_ce.cc`、`rma_proxy.cc`）
  - 内核边界：普通 collective/SendRecv 走 `ncclKernelMain` 的 Batch/Work 分派；内置 symmetric collective 有专用 scheduler/参数/kernel；公开 Device API 可由用户自己的 CUDA kernel 调用，不要求经过普通 Batch 框架。不能把这些入口合称为同一条 dev-kernel 分发链
- **基于 Device API 的上层库**：`contrib/nccl_ep`（MoE dispatch/combine）、`contrib/nccl_ubx`（超带宽原型+计算融合）、`contrib/nccl_m2n`（跨组 reshard）、`contrib/nccl_checkpoint`、`bindings/nccl4py`
- **官方示例**：`docs/examples/06_device_api`（allreduce_lsa / alltoall_gin / alltoall_hybrid）、`07_kernel_fusion`（rmsnorm 的 lsa/multimem/gin/hybrid）

## 与其他概念的关系

- 节点内能力:[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]、[[wiki/concepts/通信/NVLink SHARP (NVLS)]]
- 节点间能力:[[wiki/concepts/论文/GIN 设备发起网络通信]]
- 执行链:[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]
- 模型场景:[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/训练/张量并行]]、[[wiki/concepts/推理/KV Cache]]
- 完整落地:[[wiki/concepts/论文/NCCL EP]](MoE dispatch/combine 统一库,LSA 节点内 + GIN 跨节点)
- 寻址细节:[[wiki/concepts/通信/LSA 与 Multimem 寻址与同步]]
- Window准备与回收：[[wiki/concepts/通信/NCCL Window 注册与生命周期]]，区分NCCL VMM背景与SCCL IPC_TABLE适配，注册完成、payload就绪和存储回收分别判断。
- 内核实例:[[wiki/concepts/通信/AGxLL_R 内核数据流]]

## 应用/示例

```text
传统: compute -> HBM -> host enqueue NCCL -> communication -> next kernel
Device API 设计空间: compute tile -> device communication -> signal/barrier -> consume tile
```

NCCL EP 是 Device API 在 MoE 场景的完整落地:GPU kernel 内部直接发起 put/signal,CPU 不在数据路径;同 NVLink 域用 LSA load/store,跨节点用 GIN RDMA(见 [[wiki/concepts/论文/NCCL EP]])。

## v2.30.7 的目录与调用边界

`src/device/` 保存库内 kernel、算法和协议；`src/include/nccl_device.h` 与 `src/include/nccl_device/impl/` 提供公开类型/内联实现；`src/nccl_device/*.cc` 还有 Host team 查询与资源需求支持，`src/dev_runtime.cc` 处理 window/devComm，`src/devcomm/` 处理版本兼容。不能仅凭目录含有 device 就判断其代码全在 GPU 执行。

例如应用 Host 先调用 `ncclCommWindowRegister`、`ncclDevCommCreate` 准备能力，用户 kernel 再通过 `ncclSymPtr` 的 window+offset 和通信/同步构件组织数据流；普通 `ncclAllReduce` 的 Ring+Simple 则由 Host Planner 生成 WorkColl，GPU 通过 `RunWorkColl` 执行。二者可以共享基础构件，但入口与任务组织不同。

一手定位：[`dev_runtime.cc:1333`](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L1333)、[`ncclDevCommCreate:1502`](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L1502)、[`nccl_device/core.cc`](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/nccl_device/core.cc)、[`device/common.h:356`](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L356)。层次图与完整例子见 [[output/技术报告/NCCL-v2.30.7源码全景-Host与Device分层及通信执行链]]。

本次 `last_verified` 仅覆盖上述固定版本的目录/入口区分和普通路径对照，没有重核本卡所有 GIN/上层库能力、平台依赖或性能，也没有运行 GPU。

## 待深挖(知识缺口)

- 在具体模型上统一 timing boundary，对比成熟 NCCL 与 fused Device API kernel。
- 补齐不同 GIN backend 的 CPU progress 与硬件依赖矩阵。
- NCCL EP 对 LSA/GIN 的封装细节与 QP/信号资源管理。
- GPI 后端与 GDAKI 的完整能力/依赖对比矩阵。
