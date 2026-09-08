---
title: 摘要 — 推理并行架构 TP/PP/DP/EP/CP
tags: [AI-Infra, 推理, 训练, 摘要]
source: raw/笔记同步助手/2026-09-06/大模型推理并行到底怎么分？一文讲清 TP、PP、DP、EP、CP.md + raw/笔记同步助手/2026-09-07/从切 8 个 KV Heads 讲透 TP、DP 和 EP.md + raw/笔记同步助手/2026-09-07/一文讲透大模型并行推理架构.md + raw/笔记同步助手/2026-09-02/Megatron 核心十问 07｜CP.md
ingested: 2026-09-07
---

# 摘要:推理并行架构 TP/PP/DP/EP/CP

## 一句话总结

五种并行各切一个维度:**TP 切层内矩阵/head,PP 切层,DP 切请求,EP 切专家,CP 切上下文**;它们不是互斥,同一批 rank 可在不同模块加入不同通信组(如 `TP8/DP4/EP32` 只用 32 卡)。

## 核心要点

- **TP**:一层内部横向切(Attention head、FFN 中间维、QKV 投影),单请求延迟降得最实在,但每层高频 AllReduce,只适合机内 NVLink;TP 边界由互联决定
- **PP**:按层纵向切,跨节点通信只传激活,但有小批量流水线气泡,单独推理少用、作 TP 补充
- **DP**:复制多份模型切请求流量,提吞吐不提单请求延迟;推理里 DP Attention 是"多开几个完整 TP 组分别处理不同请求"
- **EP**:MoE 切专家,`384 experts ÷ EP32 = 每卡 12 个`,top-8 是 router 选择数不除以 EP;TP/EP 常复用同一组卡
- **CP**:切序列/上下文,省 activation,Q 留本地、KV 跨 rank 流动(Ring 轮转 KV + online softmax 或 Ulysses A2A)
- **GPU 数不能只看参数相乘**:`TP=8 DP=2 EP=8 CP=2` 不等于 256 卡,要看 world_size/进程组/rank 映射
- **GQA 的 TP 上限**:MiMo-V2.5-Pro 128 Q头/8 KV头,TP8 每卡 16Q/1K/1V 刚好,TP16 要切半个 KV head——受 checkpoint 分片(FP8 scale shape 216 vs 212)与 kernel 合同限制,不是纯数学问题
- **实测**:DeepSeek V4 Flash(H20×8,TP8/EP8/CP1)输入 50K 时 Prefill 8850 token/s,1M 时掉到 2687 token/s——瓶颈从"模型怎么拆"转向"上下文怎么拆",CP 是最值得验证的方向

## 产出概念卡

- 新建 [[上下文并行 CP]]、[[专家并行 EP]]
- 更新 [[张量并行]]、[[数据并行]]、[[流水线并行]]、[[MoE 通信]]

## 待深挖

- DP Attention + EP 的进程组与单请求 KV 归属边界
- TP16/head-dimension parallel 的分布式 Attention kernel 工程
