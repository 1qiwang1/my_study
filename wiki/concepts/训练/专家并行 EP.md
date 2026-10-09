---
title: 专家并行（EP）
tags: [AI-Infra, 推理, 训练, MoE]
aliases: [Expert Parallelism, EP, 专家并行]
status: active
last_reviewed: 2026-10-09
sources:
  - raw/笔记同步助手/2026-09-07/从切 8 个 KV Heads 讲透 TP、DP 和 EP.md
  - raw/笔记同步助手/2026-09-06/大模型推理并行到底怎么分？一文讲清 TP、PP、DP、EP、CP.md
  - raw/笔记同步助手/2026-09-07/一文讲透大模型并行推理架构.md
  - raw/笔记同步助手/2026-10-03/拆开 DeepSeek V4：大模型是怎么切到多卡的.md
---

# 专家并行（EP）

一句话定义:MoE 模型中把**专家权重**分布到不同 rank,每个 token 由 Router 选 Top-K 专家,通过 All-to-All(dispatch/combine)把 token 发到专家所在 rank 计算再送回。

## 核心要点

- **切什么**:切专家集合(不切 Q/K/V head、不切层);384 experts ÷ EP32 = 每 rank 12 个完整专家
- **Top-K 不除以 EP**:top-8 是 Router 每个 token 选择的专家数,与 EP 度无关
- **为什么必选**:MoE 总参数巨大(如 DeepSeek-V3 671B),但所有专家权重都得在显存待命,单卡放不下;EP 把专家权重分布开
- **TP 与 EP 常复用同一组 GPU**:非专家层(Attention/Dense)用 TP、专家层用 EP,`TP=8 EP=8` 可能仍只用 8 卡而非 64 卡——判断 GPU 数要看 world_size 与 rank 映射,不能只看参数相乘
- **通信瓶颈是 All-to-All 而非 AllReduce**:dispatch(送 token)+ combine(收回结果);流量不规则、专家负载不均时出现最慢 rank 拖累全局
- **数据流向**:EP 跨 rank 传的是**当前层 token hidden states + 路由信息**;KV cache 属于 Attention 状态,稳态留在请求所属 TP 组,只有 PD 角色交接才跨节点传
- **代价**:专家负载均衡、热门专家拥塞、每专家 token 量、Grouped GEMM 效率、跨节点网络能力;batch 过小时每专家 token 太少,GPU 计算效率反而下降
- **均衡与藏等待**:EPLB 统计每 expert 的 token 数、给热专家加副本再重排到各卡;DBO 把一个 batch 拆两半,一半等 dispatch/combine 时另一半做计算;token 分发上 vLLM 默认广播全部 token、各卡只算本地 expert 部分,DeepEP 只发往需要的卡
- **逐层同步的反对意见**:TensorRT-LLM 指出序列长度波动 20% 时等最慢卡的同步开销约 10%;其 DWDP 让 token 留在原地、按需拉远端 expert 权重计算,卡间不再需要同步

## 与其他概念的关系

- 通信机制:[[MoE 通信]](All-to-All vs AG/RS)、[[DeepEP 通信内核]]、[[NCCL EP]]
- 并行组合:[[张量并行]]、[[数据并行]](DP Attention + EP 精细划分)、[[上下文并行 CP]]
- 模型:[[DeepSeek-V3]]

## 待深挖(知识缺口)

- EP 负载均衡策略(专家重排、复制热点专家、EPLB)的权重迁移成本量化
- DP Attention + EP 的进程组设计与单请求 KV 归属边界
