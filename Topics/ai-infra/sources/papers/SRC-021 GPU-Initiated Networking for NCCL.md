---
type: source
id: SRC-ai-infra-021
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: paper
sub_area: foundation
source_title: "GPU-Initiated Networking for NCCL"
authors: ["Khaled Hamidouche", "NVIDIA Corporation"]
published: 2025-11-19
url: "https://arxiv.org/abs/2511.15076"
raw_path: "Topics/ai-infra/raw/papers/GPU-Initiated Networking for NCCL.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, nccl, gin, device-api, rdma]
---

# GPU-Initiated Networking for NCCL（GIN）

## 来源摘要

NVIDIA 在 NCCL 2.28 引入 Device API 与 GPU-Initiated Networking（GIN），让 GPU 直接从 CUDA kernel 发起网络通信（无需 CPU 干预），适用于 MoE 动态 token 路由等计算通信深度融合场景；介绍 GDAKI（直接 GPU-NIC）与 Proxy（CPU 辅助）双后端与 DeepEP 集成案例。

## 关键主张

- 传统 NCCL 是主机发起模型：需要显式 host-device 同步、每次通信单独 launch，细粒度动态通信效率低。
- Device API 三种模式：LSA（节点内 NVLink/PCIe P2P）、Multimem（节点内 NVLink SHARP 组播）、GIN（跨节点 InfiniBand/RoCE + RDMA）。
- GIN 三层架构兼顾性能/可移植性/生态兼容；生产环境用 GDAKI 后端（ConnectX-6 Dx+、CUDA 12.2+），开发环境用 Proxy 后端。
- 仍有限制：实验性 API、需重新编译、不支持 NIC 跨 rail 拓扑、需 GPUDirect RDMA 才最佳。

## 证据 / 数据

- 论文（arXiv:2511.15076）与 DeepEP 集成案例。

## 局限

- 解读稿为主，性能数据需对照原文。

## 与知识的链接

- [[KNO-002 集合通信与 NCCL 机制]]
- [[KNO-003 AllReduce 低延迟路径：Custom AR 与 Symmetric Kernel]]

## Provenance 说明

论文 arXiv:2511.15076 的本地解读笔记。
