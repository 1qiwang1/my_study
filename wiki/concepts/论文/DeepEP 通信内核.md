---
title: DeepEP 通信内核
tags: [AI-Infra, 通信, 推理, 论文]
aliases: [DeepEP low-latency kernel, DeepEP normal 模式]
status: active
last_reviewed: 2026-08-24
sources:
  - raw/clippings/NCCL EP Towards a Unified Expert Parallel Communication API for NCCL.md
  - raw/ai-infra/推理框架/DeepEP 推理框架.md
  - https://github.com/deepseek-ai/DeepEP
  - raw/clippings/DeepEP 背景调研.md
  - raw/clippings/DeepEP 代码架构.md
---

# DeepEP 通信内核

一句话定义:DeepSeek 的 MoE 设备发起通信库,normal 模式(高吞吐,prefill)与 low-latency 模式(低延迟,decode)两套内核;本文档记录其 LL 内核设计(细节转述自 NCCL EP 论文 Section IV)。

## 核心要点

- **normal vs low-latency**:normal 面向大批量 prefill/训练,带宽优先;low-latency 面向 1–128 token decode,延迟优先,跑在少量 SM 上
- **LL 通信模型**:全 N×N mesh 直连;每 GPU 经最优通道直连任意 GPU,适配动态专家分布
- **缓冲三区域**:协调区(每 expert-rank 对专属信号计数器)、发送区(bounce buffer 组装消息)、接收区;每个合法 (e,r) 对子区域含 B 个载荷槽位
- **载荷格式**:头(源 token 索引)+ token 数据 + 可选 FP8 scales(DeepSeek-V3 示例:hidden 7168,FP8 7168B / BF16 14336B,scales 224B)
- **send/recv 相位**:send 侧把消息直接写入对端接收子区域,全部入队后做计数器 update-and-flush(dispatch 加 m+1 表示有效槽数,combine 加 1 刷新并通知 DP 侧);recv 侧轮询计数器取数据
- **并行化模型**:S 个 SM、每 SM 32 warp,按 expert-rank 对分配 warp 组;dispatch/send 分 Count Tokens → Send Tokens(每个 top-k 方向一个专用 warp)→ Update Counters 三步;combine 载荷同构用 TMA 搬运;combine/recv 用归约组(R 个 warp)做加权归约
- **内存布局弱点**:为每个专家预留 B 个槽位 → 缓冲 O(E·B·P) 且双缓冲 ×2,实际槽位大量空置(热点不均);NCCL EP 据此做内存优化(约 14×)
- **通信后端**:NVSHMEM + IBGDA 直接 RDMA;也可配置 NCCL 作为网络后端(DeepEP PR #521),论文对比实验即用此配置
- **生态影响**:催生 pplx-kernels(Perplexity)、NIXL EP(NVIDIA,集成 Dynamo)等派生库,但各自接口不兼容
- **V2 Elastic 路径**:统一 `ElasticBuffer.dispatch/combine`，用 JIT kernel + NCCL Device API，在 scaleup LSA/NVLink 与 scaleout GIN/RDMA 之间专门化

## 与其他概念的关系

- 场景:[[MoE 通信]](dispatch/combine、All-to-All 选型)
- 优化对象:[[DeepSeek-V3]]
- 替代/演进:[[NCCL EP]](用 NCCL Device API 重写其 LL 内核)
- 后端:[[GIN 设备发起网络通信]](GIN vs NVSHMEM/IBGDA)
- V2 路径:[[wiki/concepts/通信/DeepEP ElasticBuffer 与混合通信路径]]
- 布局调度:[[wiki/concepts/通信/DeepEP Token Layout 与 Warp Scheduling]]
- 实测调优:[[wiki/concepts/通信/DeepEP 性能参数与拐点]]

## 应用/示例

- SGLang / vLLM 的 `deepep` All2All 后端;DeepSeek 生产推理
- 与 NCCL EP 的公平对比:同一 NCCL 2.29 传输后端下比较内核,生产配置下 NVSHMEM/IBGDA 后端做端到端对比

## 待深挖(知识缺口)

- normal(HT)内核的 warp pipeline 与层次化归约细节(Hybrid-EP 设计,见 [[NCCL EP]] HT 模式)
- NVSHMEM/IBGDA 与 NCCL GIN 在同一算法下的真实性能差异矩阵
- pplx-kernels / NIXL EP 与 DeepEP 的具体差异
