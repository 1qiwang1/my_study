---
title: PD 分离（Prefill-Decode 解耦）
tags: [AI-Infra, 推理, 系统架构]
aliases: [Prefill-Decode Disaggregation, P/D 分离, PD 解耦]
status: active
last_reviewed: 2026-10-09
sources:
  - raw/笔记同步助手/2026-09-07/PD分离（Prefill‑Decode Disaggregation）技术详细分析.md
  - raw/笔记同步助手/2026-09-07/从 1-3 到 3-1：PD 分离配比选型逻辑分析.md
  - raw/笔记同步助手/2026-09-07/一文讲透大模型并行推理架构.md
  - raw/笔记同步助手/2026-10-03/拆开 DeepSeek V4：大模型是怎么切到多卡的.md
---

# PD 分离（Prefill-Decode 解耦）

一句话定义:把推理的 Prefill(计算密集)与 Decode(访存密集)两个阶段部署到独立资源池,中间传输 KV Cache,让算力硬件与负载精准匹配。

## 核心要点

- **不是切模型**:PD 只拆任务执行链路,模型权重在 P/D 两池都完整加载;区别于 TP/PP 的切参数
- **动机(耦合痛点)**:头阻塞(长 prompt 的 prefill 抢占 decode 算力→TPOT 抖动/P99 恶化)、硬件错配(一张卡无法同时最优服务两种负载→Goodput 低)、扩缩容耦合
- **工作流**:请求→Prefill 节点算完并生成全层 KV→RDMA/NVLink 传 KV Cache(不传 prompt/权重)→Decode 节点接管自回归
- **分层架构**:异构硬件层(P 高算力/D 高带宽)+ 推理引擎层(disaggregated prefill)+ KV 传输层(RDMA/分布式 KV 池)+ 调度控制平面 + 业务层
- **收益**:消除头阻塞、成本降 30-40%/有效吞吐 +20-50%、P/D 独立弹性扩缩、会话迁移/持久化、盘活异构算力
- **代价**:KV 传输开销(必须 RDMA,否则抵消收益)、调度复杂度、故障域放大、配比调优难
- **P:D 配比是计算结果不是设计参数**:`P:D ≈ (D每卡产能 ÷ P每卡产能) × (输入长度 ÷ 输出长度)`;输入越长 P 越重,输出越长(思维链/Agent)D 越重;配比随流量滑动,需按 Little's Law(`D并发 = P供给速率 × 停留时长`)校验
- **三条关键公式**:权重 = 参数量 × 精度字节(FP8=1B/参数);KV = 2 × 层数 × KV头数 × head_dim × 精度字节 × 水位;TPOT = 并发 × 单请求KV ÷ 实例总带宽(并发上限 = min(显存容量,带宽 SLA),取短板)
- **代表系统**:Mooncake(KV cache 中心)、vLLM Disaggregated Prefill、NVIDIA Dynamo(KV 感知路由)、DistServe(Goodput 优先)、华为 MindIE、字节 AIBrix
- **vLLM 实现细节**:两个独立实例 + connector;P 请求 `max_tokens=1`,算完 prompt 把 KV block 留在显存并在响应 `kv_transfer_params` 带回位置;D 按位置读 KV、重算最后一个 prompt token 后开始生成(P 产出的那个 token 不用);传输主力 NixlConnector(NIXL,底层通常 RDMA)
- **传输量与重叠**:Llama-3.3-70B 0.31MB/token(4096 token ≈ 1.3GB,100Gbps 约 0.1s) vs DeepSeek-V4-Pro 5.5KB/token + 每请求固定约 23MB(1M prompt 也仅约 5.8GB);DistServe 同机 NVLink 占比 <0.1%,Splitwise 逐层算完即传、外露仅 5–8ms;vLLM 明确 PD 分离改善 ITL 稳定性而非吞吐,prompt 短/缓存命中高时 chunked prefill 或 Dynamo 本地 prefill 更划算
- **不适合场景**:纯离线短输出、几卡小规模、无 RDMA 网络

## 与其他概念的关系

- 阶段基础:[[Prefill 与 Decode]]
- 核心对象:[[KV Cache]]、[[Mooncake 解耦推理架构]]
- 更细粒度演进:[[AF 分离]]
- 硬件基础:[[NUMA 与 NUMA 亲和性]](单机部署性能)

## 待深挖(知识缺口)

- 动态 PD 混合(部分 GPU 动态切换 P/D 角色)与跨集群 PDD 广域调度
- 按业务流量画像实测校准 P:D 配比的具体操作
