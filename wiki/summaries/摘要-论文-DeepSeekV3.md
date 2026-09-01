---
title: 摘要 — DeepSeek-V3 Technical Report
tags: [AI-Infra, 训练, 论文, 摘要]
source: raw/ai-infra/论文/DeepSeek-V3 Technical Report.md
also_source: raw/PDFs/2412.19437v2.pdf
ingested: 2026-08-21
---

# 摘要:DeepSeek-V3 Technical Report

## 一句话总结

671B MoE + 无辅助损失负载均衡 + FP8 训练 + DualPipe + R1 蒸馏,用 278.8 万 H800 小时训出对标闭源顶尖的开源模型。

## 核心要点

- MLA 压缩 KV 70%;DeepSeekMoE(共享专家 + 256 路由专家,激活 Top-8)
- 无辅助损失:动态偏置 + 序列级小损失,无 token 丢弃
- MTP:推测解码第二 token 接受率 85-90%,TPS 1.8×
- DualPipe:双向流水 + 计算通信重叠,隐藏 all-to-all
- FP8:细粒度量化 + FP32 累加 + E4M3,速度 2×、显存 1/2
- 结果:MATH-500 90.2%,Arena-Hard 85.5%(首个破 85 的开源)

## 产出概念卡

- [[DeepSeek-V3]]
