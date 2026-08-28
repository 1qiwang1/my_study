---
title: 摘要 — DeepEP V2 架构与混合通信
tags: [AI-Infra, 通信, DeepEP, GIN, 摘要]
source: DeepEP 背景、代码架构、RDMA/NVLink/GIN 通信流程与 GPU Kernel/Buffer/Token Layout 四份 Clipping
ingested: 2026-08-24
---

# 摘要:DeepEP V2 架构与混合通信

DeepEP 为 MoE dispatch/combine 提供专用 GPU kernel。V2 `ElasticBuffer` 将 Python/pybind/C++ context/JIT kernel/NCCL Device API 串起，将 rank 分解为 scaleout×scaleup:跨节点用 GIN/RDMA put-signal-flush，本地 LSA 域用 symmetric pointer/NVLink direct store。dispatch 先 layout/notify，再由 scaleout warp 与 forward warp 组成 channel；combine 按反向路径 push/reduce/writeback。BufferLayout、queue/epoch 和 warp specialization 共同定义寻址与完成协议。

- [[wiki/concepts/通信/DeepEP ElasticBuffer 与混合通信路径]]
- [[wiki/concepts/通信/DeepEP Token Layout 与 Warp Scheduling]]
