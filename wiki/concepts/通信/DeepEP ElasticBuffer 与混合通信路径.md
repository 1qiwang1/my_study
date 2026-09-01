---
title: DeepEP ElasticBuffer 与混合通信路径
tags: [AI-Infra, 通信, DeepEP, NCCL, GIN, RDMA, NVLink]
aliases: [DeepEP V2, ElasticBuffer, DeepEP hybrid dispatch]
status: active
last_reviewed: 2026-09-01
sources:
  - raw/clippings/DeepEP 背景调研.md
  - raw/clippings/DeepEP 代码架构.md
  - raw/clippings/DeepEP RDMANVLinkGIN 通信流程.md
  - raw/PDFs/DeepEP.pdf
---

# DeepEP ElasticBuffer 与混合通信路径

一句话定义:DeepEP V2 用 `ElasticBuffer` 统一高吞吐与低延迟 API，把 world rank 拆成 scaleout×scaleup 二维通信域，机内通过 LSA/NVLink 对称指针直写，跨节点通过 NCCL GIN 在 kernel 内发起 put/signal/flush。

## 核心要点

- 层次:Python `ElasticBuffer` → pybind → C++ buffer/context → JIT launcher → CUDA dispatch/combine/barrier kernel → NCCL Device API backend。V1 legacy 保留 NVSHMEM/预编译 kernel，V2 elastic 转向 NCCL GIN/JIT。
- `world_rank = scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx`。scaleup 是本地 LSA/NVLink domain，scaleout 是 node/RDMA rail 维度。
- `get_sym_ptr(...) != nullptr` 走 LSA direct store；返回 `nullptr` 时走 GIN/RDMA put、signal、flush。Hybrid 使用 `ncclTeamRail` 连接不同 LSA group 中相同 local index 的 GPU。
- dispatch:layout/notify → scaleout warp 跨节点送到目标 group → forward warp 在 scaleup 域内转发到 expert buffer。combine 是反向 push/reduce/writeback 路径；barrier 根据 team 选 LSA 或 GIN 同步。
- GIN 是 GPU-initiated network 抽象，不是 NCCL collective kernel；DeepEP 自己定义不规则 dispatch/combine kernel，只调 Device API 通信能力。

## 关系

- [[wiki/concepts/论文/DeepEP 通信内核]]
- [[wiki/concepts/论文/GIN 设备发起网络通信]]
- [[wiki/concepts/推理/MoE 通信]]

## 待深挖(知识缺口)

- 在当前 checkout 逐符号核对 V2 JIT 生成的 team/backend specialization。
