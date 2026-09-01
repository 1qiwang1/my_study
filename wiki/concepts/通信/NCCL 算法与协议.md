---
title: NCCL 算法与协议
tags: [AI-Infra, 通信, NCCL]
aliases: [NCCL_ALGO, NCCL_PROTO]
status: active
last_reviewed: 2026-09-01
sources:
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
  - raw/PDFs/NCCL.pdf
  - codex-conversation/2026-09-01-NCCL-Ring-AllReduce-源码深读
---

# NCCL 算法与协议

一句话定义:NCCL 实现集合通信原语的 7 种算法 × 3 种协议的组合空间,由性能模型自动选择。

## 核心要点

传统路径 6 种算法 + 1 个单卡捷径（`src/device/all_reduce.h` / `onerank.cu`）：

| 算法 | 说明 |
| --- | --- |
| RING | 环形两阶段流水（RS+AG），带宽最优、延迟随 n 线性；`runRing` |
| TREE | 树上行归约+下行广播，延迟 O(log n)；`runTreeUpDown`（旧）/ `runTreeSplit`（线程劈半并行，默认） |
| COLLNET_DIRECT | 网络参与归约，线程四组（scatter/reduce/gather/bcast），按 nHeads 轮转网卡头 |
| COLLNET_CHAIN | 网络链式，半组上行归约、半组下行广播 |
| NVLS | NVSwitch 多播（multimem），无 FIFO 信用，三线程组（scatter/gather/reduce） |
| NVLS_TREE | 节点内 NVLS + 跨节点树 |
| onerank | 单卡捷径，直接 memcpy，无调度 |

3 种协议:

- **LL**(Low Latency):小消息低延迟(8B 数据+8B 标志)
- **LL128**:LL + 128bit,大消息低延迟
- **SIMPLE**:默认最优选择

经验选型:

- 小消息(<1KB):Tree + LL
- 中等消息(1KB~1MB):Ring + SIMPLE
- 大消息(>1MB):Ring + LL128

## 图示

![[Assets/NCCL算法协议矩阵.svg]]

*7 算法 × 3 协议组合与经验选型(自绘)*

## 与其他概念的关系

- 算法细节:[[Ring AllReduce]]、[[NVLink SHARP (NVLS)]]
- 低延迟内核:[[Symmetric Memory 与 Symmetric Kernel]]
- 宿主:[[NCCL]]

## 待深挖(知识缺口)

- PAT 算法与 Tuner 插件的选择逻辑
- 各算法"三层调度"（CBD 切分 / 算法步进 / 传输线程）的对照，见 [[wiki/summaries/摘要-2026-09-01-Codex对话-NCCL-Ring-AllReduce-源码深读]]
