---
title: DeepEP Token Layout 与 Warp Scheduling
tags: [AI-Infra, 通信, DeepEP, CUDA, MoE]
aliases: [DeepEP BufferLayout, DeepEP channel scheduling]
status: active
last_reviewed: 2026-08-24
sources:
  - raw/clippings/GPU KernelBufferToken layoutScheduling.md
  - raw/clippings/DeepEP 通信参数与性能模型.md
---

# DeepEP Token Layout 与 Warp Scheduling

一句话定义:DeepEP 先把 router 的 token/expert 关系转成计数、前缀和与 slot 映射，再由专职 warp/channel 完成 pack、scaleout、scaleup forward、unpack/reduce，buffer layout 同时是寻址协议和性能模型。

## 核心要点

- token 消息包含 hidden vector、可选 scale factor 和路由/源 token metadata，并按对齐规则放入 `BufferLayout`。hidden 决定每 token 字节数，top-k 主要决定命中的 expert/rank/group 数。
- 三层调度:CTA/SM 切整体任务，warp 专职 notify、scaleout、forward/reduce，channel 切 token 流。Hybrid dispatch 中一条 channel 通常由 scaleout warp + forward warp 协同。
- queue/head/tail/epoch 定义生产-消费完成协议；low-latency 路径用双缓冲避免跨轮数据相互覆盖。
- `num_sms` 决定 grid 和 GPU 资源份额，`num_channels_per_sm` 决定每 SM 的流水数；两者与 token/channel、warp 数、shared memory、TMA 及 QP 并发共同约束。
- cached dispatch 复用 layout/handle 减少重复的 notify 与 slot 计算，但必须保证路由形状和缓冲生命周期符合缓存契约。

## 关系

- [[wiki/concepts/通信/DeepEP ElasticBuffer 与混合通信路径]]
- [[wiki/concepts/通信/DeepEP 性能参数与拐点]]

## 待深挖(知识缺口)

- 将具体 JIT specialization 的 warp 数、shared-memory layout 和寄存器占用联立。
