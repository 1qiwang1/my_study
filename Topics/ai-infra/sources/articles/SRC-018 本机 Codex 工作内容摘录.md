---
type: source
id: SRC-ai-infra-018
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "本机 Codex 工作内容摘录（2026-07 至 2026-08）"
authors: []
published: null
url: null
raw_path: "Topics/ai-infra/raw/articles/本机 Codex 工作内容摘录-2026-08-21.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, codex, nccl, h20, device-api]
---

# 本机 Codex 工作内容摘录

## 来源摘要

一次性导入的本机 Codex 工作快照（2026-07 至 2026-08），覆盖 NCCL Device API 价值分析、`ncclAllReduce` 源码执行链、对称内核与代价模型、nccl-tests D0-D4 计时边界、H20 延迟与能力边界、基准/Profiler 集群运行结论。

## 关键主张

- Device API 把通信变成 CUDA kernel 内可编排的构件（LSA/Multimem/GIN/Reduce/Copy），收益来自计算通信融合与 tile 级流水，不是"启用即加速"；评价指标应是模型关键路径上的 exposed communication，而非只看 busbw。
- `ncclAllReduce` 返回仅表示入队，完成边界由同一 CUDA stream 的事件/同步定义；算法/协议选择受拓扑、消息量、注册状态、tuner 等共同约束。
- 证据分级原则：源码确认 / 直接测量 / 代理数据 / 工程推导 / 待验证计划，必须分开标记。
- H20 延迟数据多为 H800/Hopper 代理值，不能当作 H20 实测；远端 GMEM 必须按 NVLink/PCIe P2P/无 P2P 分开讨论。
- D3/D4 的 NVLS/Multimem 路径因容器未暴露 `fabric-imex-mgmt` 未形成正式测量（CUDA 802）。

## 证据 / 数据

- 引用具体任务线程 ID、NCCL 2.30.7 / nccl-tests 源码、H20 8 卡实验与 profiler 记录。

## 局限

- 运行环境（集群、容器、驱动、源码 revision）易漂移，重跑前必须重新确认。

## 与知识的链接

- [[KNO-002 集合通信与 NCCL 机制]]
- [[KNO-003 AllReduce 低延迟路径：Custom AR 与 Symmetric Kernel]]

## Provenance 说明

本机 Codex 历史任务的一次性只读快照，账号口令等敏感内容已省略。
