---
title: Prefill 与 Decode
tags: [AI-Infra, 推理]
aliases: [预填充, 解码, 两阶段推理]
status: active
last_reviewed: 2026-09-07
sources:
  - https://docs.vllm.ai/en/stable/configuration/optimization/
  - raw/ai-infra/推理框架/基本概念.md
  - raw/ai-infra/论文/Mooncake- A KVCache-centric Disaggregated Architecture for LLM Serving.md
  - raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md
  - raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md
  - "Datawhale zero-to-sglang 第2章 推理入门 — https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.md （原剪藏文件已丢失）"
last_verified: 2026-10-17
---

# Prefill 与 Decode

一句话定义:Prefill 并行处理输入 token，Decode 按自回归依赖推进输出；较大 token 批 Prefill 往往权重复用高，小 batch Dense Decode 常偏访存受限，具体由形状、精度、缓存与通信决定。

## 核心要点

- **Prefill(预填充)**:输入 token 并行处理；Dense 投影项随 token 数线性增长，稠密 Attention 的序列项可二次增长。大 token 批 GEMM 常偏算力，短输入也可受访存和调度限制；对应 TTFT 的计算部分
- **Decode(解码)**:普通自回归下每请求每步新增 1 个 token，batch 内可有多个请求；小 batch 常偏权重/KV流量，长上下文、量化、大 batch、MoE 和通信会改变 TPOT/ITL 瓶颈
- 计算访存比按同一实现和内存层级计算；阶段名称不能直接决定瓶颈，需结合 [[Roofline 模型]] 和 profiler
- **Roofline 视角**:多行 token 复用权重提高 GEMM AI；小 batch Decode 权重摊销较差。缓存、稀疏、量化和融合改变实际字节数，不应断言每步总会从 HBM 完整读取全部权重与历史 KV
- **量级估算假设**:若 Dense FP16 权重为140GB、每步完整从 HBM 读一次、理想带宽按3.35TB/s，则仅权重搬运约42ms。这不是单卡可部署承诺（还需检查显存容量），TP/MoE/量化需另算；batch 会影响权重摊销、step 时间和排队延迟
- **步间串行、步内并行**:推理每一步内部高度并行(QKV 投影/FFN/注意力矩阵运算并行处理上下文),但步与步之间必须串行自回归——这是"推理串行、训练并行"的根本区别
- **训练 vs 推理成本**:训练每 token = 前向 2N + 反向 4N = 6N FLOPs,推理仅前向 2N FLOPs;8B 模型训练一次(160B token)≈7.7×10²¹ FLOPs,单次推理(512 输入+128 输出)≈1×10¹³ FLOPs——单次便宜,但规模化服务(每天百万请求)年度累计会超过训练成本,这正是推理优化的动机
- **Prefill/Decode FLOPs**:Prefill 单层 ≈ 24Nd²+4N²d(线性投影+FFN 主导,attention 的 N²d 二次项随长序列放大);Decode 每 token ≈ L×(24d²+4Sd)(attention 随历史长度 S 线性)
- **原资料7B示例**:给定模型、精度及约3000-token上下文下，权重约14GB、KV约1.5GB，简化字节账本约15–16GB；忽略中间激活和缓存差异，不是通用实测 HBM 流量
- **KV Cache 累积**:decode 越长,KV Cache 越大(3000 token→1.5GB、5000 token→2.5GB),容量瓶颈随生成长度/batch 持续加重,是 SGLang 等引擎引入 KV 复用与压缩的原因
- **Batch 提高吞吐但不免费**:B 个请求合并让同一份权重服务 B 行,算术强度上升;但每请求带 KV 抬高显存、排队增加,尾延迟恶化→生产在 SLO 下求 Goodput 而非最大离线吞吐
- **量化收益有条件**:权重流量主导时减少字节可降低带宽压力；还要计入解量化、kernel支持、KV/通信与质量变化，不保证端到端等比例加速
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

> 适用边界与依据：[[wiki/concepts/推理/Prefill 与 Decode]]与 [[wiki/concepts/算子/Roofline 模型]]，需注明batch、形状、精度和计时范围；原始资料保留其来源身份。
