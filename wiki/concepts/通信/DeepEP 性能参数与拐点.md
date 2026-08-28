---
title: DeepEP 性能参数与拐点
tags: [AI-Infra, 通信, DeepEP, CUDA, 性能分析]
aliases: [DeepEP num_sms tuning, DeepEP performance model]
status: active
last_reviewed: 2026-08-24
sources:
  - raw/clippings/DeepEP 性能测试.md
  - raw/clippings/DeepEP 典型场景性能分析.md
  - raw/clippings/DeepEP 通信参数与性能模型.md
---

# DeepEP 性能参数与拐点

一句话定义:DeepEP 的 SM/channel/QP 扩展不是单调的，并行度足够后会进入链路/存储平台，特定 grid/cluster、barrier 和与 GEMM 竞争还会形成局部拐点。

## 核心要点

- H20 单机 EP2 约在 500–530GB/s 进入平台；固定 tokens=1024、hidden=7168、top-k=6 时，dispatch 最低 54.566μs@SM16，combine 最低 55.137μs@SM48，均衡可取 SM48。
- 另一组 4096-token 数据中，async=0 dispatch 在 SM20→22 从 634 降到 531GB/s，SM34 回到 633GB/s；34–62 SM 约 600–635GB/s 平台。这些数字只适用各自的 shape/边界，不应混成一条通用曲线。
- SM22 低效点与 Hopper CTA cluster/placement、notify/barrier、QP 映射和相邻 kernel 调度相关；现有数据不足以唯一归因 L2、TMA、NVLink 或 barrier，需 NCU 反证。
- async=1 可让通信与 GEMM 在时间线重叠，但共享 SM/内存/链路后单个 kernel 可显著变慢；“重叠好”不保证端到端时间更短。
- 调优顺序:先固定 token/hidden/top-k/EP 与 async 边界，再扫 SM/channel/QP，分开 dispatch/combine、kernel/CUDA Event/端到端，最后用 NCU 区分同步、存储和链路瓶颈。

## 关系

- [[wiki/concepts/通信/DeepEP Token Layout 与 Warp Scheduling]]
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]

## 待深挖(知识缺口)

- 对 SM20/22/34 做同轮 NCU lockstep 对照，定位低效点。
