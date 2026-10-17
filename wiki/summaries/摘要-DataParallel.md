---
title: 摘要 — Data Parallel
tags: [AI-Infra, 训练, 摘要]
source: raw/ai-infra/Megatron 训练框架/Data Parallel.md
ingested: 2026-08-21
last_verified: 2026-10-17
---

# 摘要:Data Parallel

## 一句话总结

原资料混合了参数服务器、AllReduce与异步更新；校订为区分Parameter Server的push/pull和同步DDP梯度AllReduce，各rank优化器本地更新。

## 核心要点

- 同步DDP：完整副本、不同数据分片；梯度bucket就绪后AllReduce，可与后续反向重叠，没有固定Server
- 参数服务器:Worker/Server;一个 Worker 可兼任 Server
- ZeRO/FSDP分片减少冗余；通信重叠取决于bucket、计算和链路。异步SGD另有陈旧性，不等于异步提交collective

## 产出概念卡

- [[数据并行]]

> 2026-10-17校订：依据与适用边界见 [[wiki/维护/2026-10-17-基础纠错与维护修正记录]]；原始资料保持原状。
