---
title: 摘要 — MoE 推理的真正瓶颈:All-to-All 通信
tags: [AI-Infra, 推理, 通信, 摘要]
source: raw/clippings/MoE推理的真正瓶颈：不是计算，而是All-to-All通信.md
ingested: 2026-08-23
---

# 摘要:MoE 推理瓶颈

## 一句话总结

MoE 用稀疏激活省计算,却把 Token 变成跨 GPU 的动态重排问题:最终产能由最慢链路、最热点专家和最差拓扑决定,而不是 GPU 峰值 FLOPS。

## 核心要点

- 节省计算不等于节省显存:专家权重要放进整个集群 → Expert Parallel
- EP 关键路径:Router → Dispatch(All-to-All)→ Grouped GEMM → Combine(All-to-All)
- Prefill 大包求吞吐,Decode 小包求低延迟;DeepEP 分 normal / low-latency 模式
- 负载不均衡比平均利用率更危险:All-to-All 同步,端到端由最慢 GPU 决定
- 缓解:专家重排、复制热点专家、EPLB 周期性重平衡
- 并行组合:Attention 用 TP/DPA,MoE 用 EP,P/D 分离后可不同并行度
- 网络:跨节点 Token Shuffle 与 KV 传输/TP Collective 竞争带宽;专家尽量放 Scale-up 域
- 测试:分 Prefill/Decode,记录 Dispatch/GEMM/Combine 耗时与重叠比例、负载偏斜、尾部延迟

## 产出/更新概念卡

- [[wiki/concepts/推理/MoE 通信]](更新)
