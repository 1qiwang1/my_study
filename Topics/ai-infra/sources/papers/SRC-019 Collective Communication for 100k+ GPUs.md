---
type: source
id: SRC-ai-infra-019
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: paper
sub_area: foundation
source_title: "Collective Communication for 100k+ GPUs"
authors: ["Min Si", "Pavan Balaji", "James Hongyi Zeng"]
published: 2025-10-27
url: "https://arxiv.org/abs/2510.20171"
raw_path: "Topics/ai-infra/raw/papers/Collective Communication for 100k+ GPUs.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, ncclx, collective-communication, large-scale]
---

# Collective Communication for 100k+ GPUs（NCCLX）

## 来源摘要

Meta 团队提出 NCCLX 集体通信框架，面向 10 万+ GPU 的 Llama4 训练与推理：多数据中心 RoCE fabric、CTran 传输层、主机驱动自定义框架、零拷贝 SM-free 通信、动态队列对负载均衡（DQPLB）、容错 AllReduce（FTAR）与拓扑感知优化。

## 关键主张

- 10 万+ GPU 挑战：跨数据中心延迟最多增加 30 倍；NCCL 内核驱动复制式架构消耗 SM/HBM；初始化时间随 GPU 数平方增长（96K 规模 >4 分钟）；10+ 并行组可耗约 10GB HBM。
- 关键成果：Llama4 训练稳定步延迟降 12%、96K GPU 初始化提速 11 倍；Maverick 端到端解码延迟降 15-80%；GPU 内存从约 10GB 降到 4.2GB。
- 训练与推理需求分离：训练要吞吐/同步/容错，推理要极低延迟/小消息/动态负载；NCCLX 统一训练与推理通信栈。

## 证据 / 数据

- Llama4 生产评估数据与开源仓库（github.com/meta-pytorch/torchcomms）。

## 局限

- 笔记为解读稿，具体机制细节需对照原文/代码。

## 与知识的链接

- [[KNO-002 集合通信与 NCCL 机制]]
- [[KNO-003 AllReduce 低延迟路径：Custom AR 与 Symmetric Kernel]]

## Provenance 说明

论文 arXiv:2510.20171 的本地解读笔记。
