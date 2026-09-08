---
title: NUMA 与 NUMA 亲和性
tags: [AI-Infra, CUDA, 硬件, 性能]
aliases: [Non-Uniform Memory Access, NUMA Affinity, 非统一内存访问]
status: active
last_reviewed: 2026-09-07
sources:
  - raw/笔记同步助手/2026-09-07/写在理解 Mooncake 拓扑感知路由之前：彻底理解 NUMA 和 NUMA 亲和性（每一名AI Infra都应该了解的底层原理）.md
---

# NUMA 与 NUMA 亲和性

一句话定义:多路服务器中 CPU+内存+设备按物理插槽分成多个 NUMA 节点,访问本地节点快、跨节点(QPI/UPI 总线)慢;亲和性就是让"进程/线程/GPU 与其访问的内存/设备落在同一节点"。

## 核心要点

- **物理根源**:多 socket 服务器里每颗 CPU 有独立内存控制器与 PCIe 通道;8 GPU+4 NIC+大量内存单 CPU 带不动,所以两颗各管一半
- **本地 vs 远程**:本地内存低延迟高带宽;远程内存走 QPI/UPI 互联总线,延迟高 30-50%、带宽下降;`numactl --hardware` 可查节点拓扑
- **一个操作系统、物理分散**:Linux 内核感知 NUMA,有 NUMA Balancing 自动迁移;但默认"懒惰分配"可能让进程(在 node0)拿到 node1 内存,性能降 10-30%
- **NUMA 亲和性三件事**:内存绑定(本地分配)、CPU 绑定(core 与内存同节点)、GPU 绑定(GPU 经 PCIe/NVLink 主要与本地 CPU 通信)
- **vLLM 场景**:GPU0-3 绑 node0、GPU4-7 绑 node1,worker 进程绑定对应 CPU core,PagedAttention 元数据本地分配;正确设置亲和性可带来 15-25% 延迟降低与吞吐提升
- **Mooncake 场景**:热点 KV 块预加载到请求 GPU 的本地节点内存;调度器感知 NUMA 拓扑优先路由到本地节点空闲 GPU;热点管理结构局部化减少缓存一致性流量与全局锁竞争→降 P99 抖动
- **验证**:`numactl --hardware`/`lscpu` 看拓扑;`numastat` 看 nodeX local/remote 分配比例(remote 过高说明亲和性失效)

## 与其他概念的关系

- 场景:[[Mooncake 解耦推理架构]]、[[PD 分离]](单机部署基础)
- 硬件拓扑:[[PCIe 拓扑与通信性能]]、[[GPU P2P 内存访问与跨卡同步]]

## 待深挖(知识缺口)

- NUMA 亲和性在 H20/多 NIC 机器上的量化收益实测
- Mooncake 拓扑感知路由的 NUMA 代价模型细节
