---
title: 摘要 — Kairos:面向分离式服务的负载感知 Prefill 偏转
tags: [AI-Infra, 推理, 论文, 摘要]
source: raw/PDFs/2607.02043v1.pdf
artifact: output/论文精读/Kairos-Prefill-Deflection-论文深度分析.md
ingested: 2026-09-17
---

# 摘要:Kairos(Prefill Deflection)

## 一句话总结

PD 分离之后出现新的不对称:突发负载下 prefill 节点饱和、decode 节点算力闲置;生产风格 A100 2P2D 集群上 **prefill 执行只占 P95 TTFT 的 2–23%**,其余是排队与跨节点 KV 传输。Kairos 让 decode 节点以 chunked-prefill 方式就地承接被偏转的 prefill 请求,从而**消灭跨节点 KV 传输**。

## 核心要点

- **调度思路**:对每个排队请求估算它在 prefill 节点与各 decode 节点上的 TTFT;在 decode 节点上寻找"在 TBT SLO 内最大的 chunk 调度";只有当 decode 路径确实改善尾延迟时才偏转
- **收益(vLLM + DeepSeek-V2-Lite,生产风格 trace)**:P95 TTFT 最多降 **81%**,SLO 达成率最多升 **79%**
- **对照基线**:DistServe、Splitwise(分离式)与 TaiChi(聚合/统一式)
- **与 KV 压缩的关系**:两个方向互补——压缩减小每次传输的 KV 体积,Kairos 则直接消除跨节点传输

## 产出概念卡

- 详见先前产物:[[output/论文精读/Kairos-Prefill-Deflection-论文深度分析]]
- 相关:[[PD 分离]]、[[Prefill 与 Decode]]、[[wiki/concepts/推理/KV Cache]]、[[LLM 推理延迟指标]]

## 待深挖

- 在已用上跨层 KV 复用(V4.1 类模型)的重负载下,偏转决策的收益是否被压缩
- 与 chunked-prefill 参数(块大小、SLO 余量)的联合调优
