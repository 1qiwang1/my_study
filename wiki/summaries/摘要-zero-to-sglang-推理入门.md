---
title: 摘要 — zero-to-sglang 第2章 推理入门
tags: [AI-Infra, 推理, 摘要]
source: "Datawhale zero-to-sglang 第2章 推理入门 — https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.md （原剪藏 raw/clippings/zero-to-sglang-第2章-推理入门.md 已丢失）"
ingested: 2026-09-08
last_verified: 2026-10-17
---

# 摘要:zero-to-sglang 第2章 推理入门

## 一句话总结

推理是"步间串行、步内并行"的自回归前向过程;其性能瓶颈可用 Roofline 模型(算术强度 vs 拐点)判断——Prefill 高 AI 偏 compute-bound、Decode 低 AI 在该单请求Dense示例下偏memory-bound，不能外推全部batch/精度。

## 核心要点

- **训练 vs 推理**:单步预测数学形式相同(都是对词表估条件概率),差别在前文来源(真实标签 vs 模型生成)与能否并行;训练 6ND FLOPs、推理 2N×len,规模化下推理累计成本可超训练
- **训练与推理协作**:推理是训练组成部分(验证/RL 打分);训练决定推理上限(架构/隐藏维定显存,GQA/量化感知训练必须在训练时埋好)——"设计时绑定、运行时协作"
- **token 生命周期**:调度 → Prefill(并行处理整段 prompt、建 KV、采样首个 token)→ Decode(逐 token、追加 KV)→ 输出
- **Prefill**:单层 FLOPs ≈ 24Nd²+4N²d,内存流量 15-16GB,AI 高、偏 compute-bound
- **Decode**:每 token FLOPs ≈ L×(24d²+4Sd),内存流量 ≈15.5GB(权重+历史 KV),AI 极低、在该单请求Dense示例下偏memory-bound，不能外推全部batch/精度,KV Cache 随长度累积成容量瓶颈
- **Roofline**:拐点=峰值算力/带宽;GEMM AI=MKN/(MK+KN+MN);LLaMA-7B@A100 拐点≈153、Prefill AI≈100、Decode AI≈1
- **场景瓶颈**:Agent 协作(重复 Prefill + 上下文膨胀 + 跨 Agent 通信)、多轮对话(TTFT 随轮次线性增长 + KV 显存累积)都放大 Prefill/KV 压力

## 产出概念卡

- 更新 [[Prefill 与 Decode]]、[[Roofline 模型]]

## 待深挖

- RadixAttention/前缀缓存在多轮对话与 Agent 场景的具体收益量化

> 适用边界与依据：[[wiki/concepts/推理/Prefill 与 Decode]]与 [[wiki/concepts/算子/Roofline 模型]]，需注明batch、形状、精度和计时范围；原始资料保留其来源身份。
