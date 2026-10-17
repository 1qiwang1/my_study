---
title: Mooncake 解耦推理架构
tags: [AI-Infra, 推理, 论文]
aliases: [KVCache-centric, Prefill/Decode 解耦, Conductor]
status: active
last_reviewed: 2026-09-18
sources:
  - raw/ai-infra/论文/Mooncake- A KVCache-centric Disaggregated Architecture for LLM Serving.md
  - raw/PDFs/2407.00079v4.pdf
  - raw/PDFs/Mooncake.pdf
  - output/论文精读/Mooncake-论文精读-2026-09-18.md
---

# Mooncake 解耦推理架构

一句话定义:月之暗面 Kimi 的生产级推理平台,以 KVCache 为中心将 Prefill 与 Decode 集群解耦,并解决长上下文与过载调度问题。

## 核心要点

- 矛盾:Prefill 计算密集(吃算力,管 TTFT)、Decode 内存密集(吃带宽,管 TBT);耦合架构互相干扰
- 三层架构:Conductor(全局调度器)+ Prefill 实例池 + Decode 实例池 + 分布式 KVCache 池(CPU/DRAM/SSD,GPUDirect RDMA 传输)
- 请求流程:前缀复用 → 增量预填充(>1000 token 拆块流水)→ Messenger 流式传 KV → 解码连续批处理
- **CPP(Chunked Pipeline Parallelism)**:预填充多节点按 chunk 流水,低网络开销、自适应长短上下文
- 层间预填充:每算完一层立即异步传输该层 KV,与计算重叠
- 缓存调度:按最短 TTFT 选节点;热点 KV 启发式迁移(复制到负载低节点)
- 过载:基于**预测**(预填充完成时刻的解码负载)的早期拒绝,减少无效预填充,避免反相位负载波动
- 成果:长上下文吞吐最高 +525%,真实负载多处理 75% 请求;开源首个支持 KV 复用分析的生产 Trace
- 相关系统对比(§9):Splitwise 是同期先行工作(直接启发 Mooncake);DistServe 按 Goodput 优化各阶段资源与并行策略;TetriInfer = chunked prefill + 两阶段解耦 + 预测式两阶段调度;AttentionStore 是独立分层 KVCache 服务,而 Mooncake 把高效存储与 cache-aware 调度合为一体;当前线上负载复用上限 ~50%(容量与 TTFT 无限时),papers.cool 场景可达 90%
- 会议版:USENIX FAST 2025 Best Paper(会议版标题 "Trading More Storage for Less Computation...")

## 图示

![[Assets/Mooncake架构.svg]]

*Conductor + Prefill 池 + Decode 池 + 分布式 KVCache 池(自绘)*

## 与其他概念的关系

- 核心对象:[[wiki/concepts/推理/KV Cache]]
- 指标:[[LLM 推理延迟指标]](TTFT/TBT SLO)
- 对比:vLLM 耦合架构(基线)
- 架构演进:[[PD 分离]](Mooncake 是 PD 分离的代表实现)、[[AF 分离]]
- 硬件基础:[[NUMA 与 NUMA 亲和性]](拓扑感知路由与 KV 本地化)
- 存储层:[[Mooncake 分层存储与硬件交互]](KV 在 HBM/DRAM/SSD/远程 SSD 的分层与搬家)

## 待深挖(知识缺口)

- 系统级过载预测的统一 td 假设与输出长度重尾负载的偏差量化(论文未实现请求级预测)
- KVCache 复用上限(~50%)随业务形态(多轮会话占比)的漂移
- 详见 [[output/论文精读/Mooncake-论文精读-2026-09-18]] 的「知识缺口」(前缀缓存/chunked prefill/continuous batching/传输引擎均无独立概念卡)
