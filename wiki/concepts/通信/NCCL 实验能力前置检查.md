---
title: NCCL 实验能力前置检查
tags: [AI-Infra, 通信, NCCL, H20]
aliases: [NCCL preflight, Fabric IMEX 检查]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
---

# NCCL 实验能力前置检查

一句话定义:在运行 NCCL Device API、NVLS 或跨卡实验前，逐层确认容器设备暴露、CUDA P2P、Fabric/NVLS、源码 revision 和 launcher，防止把环境缺失误判成算法性能。

## 核心要点

- 容器层：确认 GPU device、UVM、Fabric IMEX capability、NIC/RDMA device 和所需挂载在容器创建时已经暴露。
- P2P 层：`nvidia-smi topo -m` 只描述拓扑；还需 `topo -p2p`、`cudaDeviceCanAccessPeer` 和实际 P2P load/transfer test。
- NVLS/Multimem 层：Fabric `Completed/Success` 不等于 CUDA P2P，也不保证容器内存在 `fabric-imex-mgmt`。
- 软件层：记录 NCCL/nccl-tests commit、CUDA/driver、MPI 路径、binary linkage、环境变量和完整 launcher。
- 结果层：能力检查失败的模式标记为 blocked，不将其当作零性能、错误算法或已有测量。
- 易漂移的集群和容器信息必须在每次重跑前 live verify。

## 与其他概念的关系

- 直接访问:[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]
- NVLS:[[wiki/concepts/通信/NVLink SHARP (NVLS)]]
- 测试模式:[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]
- 证据分类:[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]

## 应用/示例

- `nvlsAllocateMem` + CUDA 802 且容器缺少 Fabric IMEX 暴露时，应停止 D3/D4 正式测量；普通容器内重编译不能补回创建时未映射的 capability。

## 待深挖(知识缺口)

- 形成单节点与双节点各自的可执行 preflight checklist，并把结果连同 benchmark 一起归档。

