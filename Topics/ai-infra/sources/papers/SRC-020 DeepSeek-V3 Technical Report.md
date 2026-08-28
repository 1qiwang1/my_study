---
type: source
id: SRC-ai-infra-020
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: paper
sub_area: training
source_title: "DeepSeek-V3 Technical Report"
authors: ["DeepSeek-AI"]
published: 2025-02
url: "https://arxiv.org/abs/2412.19437"
raw_path: "Topics/ai-infra/raw/papers/DeepSeek-V3 Technical Report.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, deepseek, moe, training-efficiency, fp8]
---

# DeepSeek-V3 Technical Report

## 来源摘要

DeepSeek-V3（671B MoE，单 token 激活 37B）技术解读：MLA + DeepSeekMoE 架构、无辅助损失负载均衡、多 token 预测（MTP）、DualPipe 流水线、FP8 混合精度训练、预训练/后训练流程。

## 关键主张

- 总训练成本 278.8 万 H800 GPU 小时（约 557.6 万美元），14.8T tokens，2048 卡 H800，每万亿 tokens 18 万 GPU 小时。
- MLA 低秩联合压缩 KV，KV 缓存比标准 MHA 减少约 70%。
- 无辅助损失负载均衡：动态偏置路由（γ=0.001），避免辅助损失损害专家专业化。
- DualPipe 让 MoE 跨节点通信与计算近乎完全重叠；FP8 首次在超大规模验证可行性。
- MTP 同时提升模型性能与推理速度；后训练用 R1 长思维链蒸馏。

## 证据 / 数据

- 官方技术报告（arXiv:2412.19437）的关键数值。

## 局限

- 解读稿以要点为主；部署门槛较高（预填充 32 卡、解码 320 卡）。

## 与知识的链接

- [[KNO-004 大模型分布式训练并行策略]]

## Provenance 说明

论文 arXiv:2412.19437 的本地解读笔记。
