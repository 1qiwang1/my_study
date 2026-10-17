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
last_verified: 2026-10-17
---

# PD 分离（Prefill-Decode 解耦）

一句话定义:把 Prefill 与 Decode 执行部署到独立资源池，经 KV 交接连接两阶段，按实测负载配置与调度；常见瓶颈不同，但不是固定的算力/带宽二分。

## 核心要点

- **不是切模型**:PD 只拆任务执行链路,模型权重在 P/D 两池都完整加载;区别于 TP/PP 的切参数
- **动机(耦合痛点)**:头阻塞(长 prompt 的 prefill 抢占 decode 算力→TPOT 抖动/P99 恶化)、硬件错配(一张卡无法同时最优服务两种负载→Goodput 低)、扩缩容耦合
- **工作流**:请求→Prefill 节点算完并生成全层 KV→RDMA/NVLink 传 KV Cache(不传 prompt/权重)→Decode 节点接管自回归
- **分层架构**:异构硬件层(P 高算力/D 高带宽)+ 推理引擎层(disaggregated prefill)+ KV 传输层(RDMA/分布式 KV 池)+ 调度控制平面 + 业务层
- **潜在收益**:减少阶段互扰、独立扩缩容和适配硬件；原资料成本降30–40%/吞吐增20–50%只属特定场景，缺一致基线时不作通用承诺
- **代价**:KV传输、调度、故障域和配比调优；关键是传输开销满足延迟预算，不应断言必须RDMA。同机或其他后端也可实现PD（机间实现本轮暂缓）
- **P:D 配比是计算结果不是设计参数**:`P:D ≈ (D每卡产能 ÷ P每卡产能) × (输入长度 ÷ 输出长度)`;输入越长 P 越重,输出越长(思维链/Agent)D 越重;配比随流量滑动,需按 Little's Law(`D并发 = P供给速率 × 停留时长`)校验
- **估算边界**:权重≈参数量×字节（另计scale/元数据）；MHA/GQA KV≈2×层数×KV头数×head_dim×元素字节×缓存token数，MLA/压缩另算。并发×单请求KV÷有效带宽只估计KV搬运项，未计权重、计算、缓存与通信，不等于完整TPOT
- **代表系统**:Mooncake(KV cache 中心)、vLLM Disaggregated Prefill、NVIDIA Dynamo(KV 感知路由)、DistServe(Goodput 优先)、华为 MindIE、字节 AIBrix
- **vLLM 实现细节**:两个独立实例 + connector;P 请求 `max_tokens=1`,算完 prompt 把 KV block 留在显存并在响应 `kv_transfer_params` 带回位置;D 按位置读 KV、重算最后一个 prompt token 后开始生成(P 产出的那个 token 不用);传输主力 NixlConnector(NIXL,底层通常 RDMA)
- **传输量与重叠**:Llama-3.3-70B 0.31MB/token(4096 token ≈ 1.3GB,100Gbps 约 0.1s) vs DeepSeek-V4-Pro 5.5KB/token + 每请求固定约 23MB(1M prompt 也仅约 5.8GB);DistServe 同机 NVLink 占比 <0.1%,Splitwise 逐层算完即传、外露仅 5–8ms;vLLM 明确 PD 分离改善 ITL 稳定性而非吞吐,prompt 短/缓存命中高时 chunked prefill 或 Dynamo 本地 prefill 更划算
- **先做耦合基线**:短输入、缓存命中高、小规模或传输预算不足时，耦合调度/Chunked Prefill可能更合适；无RDMA不自动判否

## 与其他概念的关系

- 阶段基础:[[Prefill 与 Decode]]
- 核心对象:[[wiki/concepts/推理/KV Cache]]、[[Mooncake 解耦推理架构]]
- 更细粒度演进:[[AF 分离]]
- 硬件基础:[[NUMA 与 NUMA 亲和性]](单机部署性能)

## 待深挖(知识缺口)

- 动态 PD 混合(部分 GPU 动态切换 P/D 角色)与跨集群 PDD 广域调度
- 按业务流量画像实测校准 P:D 配比的具体操作

> 适用边界与依据：[[wiki/concepts/推理/Prefill 与 Decode]]与 [[wiki/concepts/算子/Roofline 模型]]，需注明batch、形状、精度和计时范围；原始资料保留其来源身份。
