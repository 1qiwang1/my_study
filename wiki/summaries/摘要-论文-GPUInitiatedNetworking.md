---
title: 摘要 — GPU-Initiated Networking for NCCL
tags: [AI-Infra, 通信, 论文, 摘要]
source: raw/ai-infra/论文/GPU-Initiated Networking for NCCL.md
also_source: raw/PDFs/2511.15076v2.pdf
ingested: 2026-08-21
---

# 摘要:GPU-Initiated Networking for NCCL

## 一句话总结

NCCL 2.28 的 GIN:GPU 直接发起 RDMA 网络通信(put/signal),双后端(GDAKI/Proxy)兼顾性能与可移植性。

## 核心要点

- 单边通信语义 + 对称窗口内存 + 上下文/QP 并行 + 计数器/信号完成跟踪
- GDAKI:GPU→NIC 直连,16.7µs 小消息往返;Proxy:CPU 辅助,通用网卡
- 消息率比传统 NCCL 高 106 倍;DeepEP 集成性能匹敌/略超 NVSHMEM
- MoE token 路由延迟 -30~40%;计算通信重叠率 90%+

## 产出概念卡

- [[GIN 设备发起网络通信]]
