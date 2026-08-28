---
title: MTP 多 token 预测
tags: [AI-Infra, 训练, 论文]
aliases: [Multi-Token Prediction, 推测解码]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/论文/DeepSeek-V3 Technical Report.md
---

# MTP(多 token 预测)

一句话定义:同时预测未来 D 个 token 的训练目标(DeepSeek-V3 取 D=1),既提升模型能力,又可用于推测解码加速推理。

## 核心要点

- 传统 LM 只预测下一个 token;MTP 扩展为串行预测模块(保持因果链),而非并行独立头
- 共享主模型嵌入层与输出头,仅增加少量 Transformer 块与投影矩阵
- 训练目标:主损失 + 加权 MTP 损失(前 10T tokens λ=0.3,后 4.8T λ=0.1)
- 推理时 MTP 模块可直接丢弃,不增加推理开销
- 双重收益:
  - 性能:HumanEval +9.2% 等推理任务提升
  - 加速:用于推测解码,第二 token 接受率 85-90%,整体 TPS 提升 1.8×

## 与其他概念的关系

- 宿主模型:[[wiki/concepts/论文/DeepSeek-V3]]
- 加速机制:[[wiki/concepts/推理/Prefill 与 Decode]](decode 吞吐)

## 待深挖(知识缺口)

- 推测解码的 draft/verify 流程细节
