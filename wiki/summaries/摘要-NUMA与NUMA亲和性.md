---
title: 摘要 — NUMA 与 NUMA 亲和性
tags: [AI-Infra, CUDA, 硬件, 摘要]
source: raw/笔记同步助手/2026-09-07/写在理解 Mooncake 拓扑感知路由之前：彻底理解 NUMA 和 NUMA 亲和性（每一名AI Infra都应该了解的底层原理）.md
ingested: 2026-09-07
---

# 摘要:NUMA 与 NUMA 亲和性

## 一句话总结

多路服务器按 CPU socket 分 NUMA 节点,本地内存快、跨节点走 QPI/UPI 慢;NUMA 亲和性让"进程/GPU/内存"落同一节点,是 vLLM 与 Mooncake 从"能用"到"高性能"的关键。

## 核心要点

- **物理根源**:每颗 CPU 有独立内存控制器与 PCIe,两颗各带一半;跨节点延迟 +30-50%
- **默认陷阱**:Linux 懒分配可能让 node0 进程拿到 node1 内存,性能降 10-30%;`numactl --hardware` 查拓扑、`numastat` 看 local/remote 比例
- **亲和性三件事**:内存绑定、CPU 绑定、GPU 绑定(本地 PCIe/NVLink)
- **vLLM**:worker 绑对应 CPU core、PagedAttention 元数据本地分配,收益 15-25%
- **Mooncake**:热点 KV 预加载到请求 GPU 本地节点、调度器感知拓扑路由、热点管理结构局部化 → 降 P99 抖动

## 产出概念卡

- 新建 [[NUMA 与 NUMA 亲和性]]
- 更新 [[Mooncake 解耦推理架构]]

## 待深挖

- H20/多 NIC 机器上 NUMA 收益实测
