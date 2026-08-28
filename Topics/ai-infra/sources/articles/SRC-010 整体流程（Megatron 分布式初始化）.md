---
type: source
id: SRC-ai-infra-010
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: training
source_title: "整体流程"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/G2Z2wSesEi0CSkkhdlIc3i2knqf"
raw_path: "Topics/ai-infra/raw/articles/整体流程.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, training, megatron, distributed]
---

# 整体流程（Megatron 分布式初始化）

## 来源摘要

以 CodeGeeX（Megatron + DeepSpeed ZeRO2，1536 卡）为例，拆解 Megatron 预训练入口、`initialize_megatron` 的分布式初始化和 DP/TP/PP 进程组建立逻辑。

## 关键主张

- 预训练流程 = 初始化 Megatron（进程组）→ 模型/优化器/schedule 上 GPU → 数据集切分 → 定义 step 训练。
- 分组原则：MP（TP+PP 决定）预估显存；通信量 TP > DP > PP，故 TP 不跨机、PP 跨机（CodeGeeX 用 TP+DP，DP 跨机）。
- `torch.distributed.init_process_group` 建立全局组，`new_group(ranks)` 建立 DP/TP/PP/embedding 子组；embedding 组让 PP 首尾 rank 同步 word embedding 梯度。

## 证据 / 数据

- CodeGeeX 开源项目源码路径与 16 GPU 分组示例。

## 局限

- 基于 Megatron 早期版本与 CodeGeeX 实现，API 细节可能已变化。

## 与知识的链接

- [[KNO-004 大模型分布式训练并行策略]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记（Megatron 源码解读系列），原链接为飞书文档。
