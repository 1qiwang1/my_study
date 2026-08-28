---
type: source
id: SRC-ai-infra-017
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "以 vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化"
authors: ["上班吃热干面"]
published: 2026-07-31
url: "https://zhuanlan.zhihu.com/p/2036554187035644932"
raw_path: "Topics/ai-infra/raw/articles/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, vllm, allreduce, pcie, communication]
---

# vLLM Custom AllReduce

## 来源摘要

以 vLLM Custom AllReduce 代码为切入点，讲解 1-Stage / 2-Stage AllReduce 的设计原理、PCIe 拓扑（P2P、Switch、跨 Switch 带宽竞争）对通信性能的影响，以及 GPU 间同步（barrier/fence）实现细节。

## 关键主张

- TP 推理中每次矩阵乘后都需 AllReduce 聚合局部结果，通信开销常被低估。
- 1-Stage：单次 AllReduce（数据即同步）；2-Stage：Reduce-Scatter + All-Gather，分阶段减少同步开销。
- 开启条件（vLLM 代码）：需要设备支持 P2P、`torch.cuda.can_device_access_peer` 等；拓扑决定实际带宽。
- 优化巧思：Ping-Pong buffer 让连续两次 AllReduce 使用不同 buffer 去掉第二次同步；1-Stage 需要两次 barrier 的原因与求和顺序相关。
- 引入 Symmetric Memory 后，NCCL 中小消息性能已优于 Custom AllReduce。

## 证据 / 数据

- 4×RTX 4090 PCIe 拓扑实测、vLLM PR 与代码行引用。

## 局限

- 实测基于消费级 PCIe 拓扑，NVLink/NVSwitch 场景结论不同。

## 与知识的链接

- [[KNO-003 AllReduce 低延迟路径：Custom AR 与 Symmetric Kernel]]

## Provenance 说明

Web Clipper 剪藏文章，作者"上班吃热干面"，发布于知乎。
