---
title: Prefill 与 Decode
tags: [AI-Infra, 推理]
aliases: [预填充, 解码, 两阶段推理]
status: active
last_reviewed: 2026-09-07
sources:
  - raw/ai-infra/推理框架/基本概念.md
  - raw/ai-infra/论文/Mooncake- A KVCache-centric Disaggregated Architecture for LLM Serving.md
  - raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md
  - raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md
  - "Datawhale zero-to-sglang 第2章 推理入门 — https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.md （原剪藏文件已丢失）"
---

# Prefill 与 Decode

一句话定义:LLM 推理的两个计算特性完全不同的阶段——Prefill 处理输入(计算密集),Decode 逐 token 生成(内存密集);本质区别是**算术强度不同**(Prefill 高、Decode 低)。

## 核心要点

- **Prefill(预填充)**:输入 token 并行处理,计算量随输入长度超线性增长,计算密集,瓶颈在 GPU 算力,对应 **TTFT**
- **Decode(解码)**:自回归逐 token 生成,每次只处理 1 个 token,内存密集,瓶颈在显存带宽,对应 **TPOT/ITL(TBT)**
- 计算访存比:prefill 中高(偏算力),decode 低(偏带宽);小 batch 推理最访存受限
- **Roofline 视角的根因**:Prefill 一个权重读入服务很多 token(大 GEMM,算术强度高)→ compute-bound;Decode 每步只推进 1 token,却要读一遍整套权重 + 全部历史 KV(算术强度极低)→ memory-bound
- **量级估算**:70B fp16 权重 ≈140GB,H100 HBM ≈3.35TB/s,单请求 decode 每 token 至少读一遍权重 ≈42ms,吐字速度上限 ≈24 token/s(batch 摊薄吞吐但不改单请求延迟)
- **步间串行、步内并行**:推理每一步内部高度并行(QKV 投影/FFN/注意力矩阵运算并行处理上下文),但步与步之间必须串行自回归——这是"推理串行、训练并行"的根本区别
- **训练 vs 推理成本**:训练每 token = 前向 2N + 反向 4N = 6N FLOPs,推理仅前向 2N FLOPs;8B 模型训练一次(160B token)≈7.7×10²¹ FLOPs,单次推理(512 输入+128 输出)≈1×10¹³ FLOPs——单次便宜,但规模化服务(每天百万请求)年度累计会超过训练成本,这正是推理优化的动机
- **Prefill/Decode FLOPs**:Prefill 单层 ≈ 24Nd²+4N²d(线性投影+FFN 主导,attention 的 N²d 二次项随长序列放大);Decode 每 token ≈ L×(24d²+4Sd)(attention 随历史长度 S 线性)
- **内存流量**:Prefill ≈ 15-16GB(读权重 14GB + 写 KV 1.5GB,激活可忽略);Decode 每 token ≈ 15.5GB(读权重 14GB + 读 KV 1.5GB)→ 同样的数据量,Prefill 服务几千 token、Decode 只服务 1 token,这是算术强度差异的量化根源
- **KV Cache 累积**:decode 越长,KV Cache 越大(3000 token→1.5GB、5000 token→2.5GB),容量瓶颈随生成长度/batch 持续加重,是 SGLang 等引擎引入 KV 复用与压缩的原因
- **Batch 提高吞吐但不免费**:B 个请求合并让同一份权重服务 B 行,算术强度上升;但每请求带 KV 抬高显存、排队增加,尾延迟恶化→生产在 SLO 下求 Goodput 而非最大离线吞吐
- **量化对 Decode 更对症**:Decode 受权重带宽限制,权重减半理论上减半搬运;但低比特需解码/Tensor Core 支持,收益取决于计算是否已受限
- 矛盾:长上下文 prefill 会抢占解码资源 → 违反 TBT SLO → 解耦架构的动机([[wiki/concepts/论文/Mooncake 解耦推理架构]])
- 通信侧对应:MoE 通信库按此划分算法模式——LL(低延迟)服务 decode 小批量、HT(高吞吐)服务 prefill/训练大批量,见 [[wiki/concepts/论文/NCCL EP]]

## 图示

![[Assets/基本概念-1.png]]

*Prefill(TTFT 区间)→ Decode(Token 序列)的时间线(图源:推理基本概念文档)*

## 与其他概念的关系

- 指标:[[wiki/concepts/推理/LLM 推理延迟指标]]
- 解耦:[[wiki/concepts/论文/Mooncake 解耦推理架构]]
- 性能根源:[[wiki/concepts/训练/计算访存比]]、[[Roofline 模型]]
- 解耦架构:[[PD 分离]]、[[AF 分离]]

## 待深挖(知识缺口)

- Chunked Prefill 与连续批处理的结合
- H20 上 decode 单 token 权重搬运与 KV 读取的实际带宽占比实测
