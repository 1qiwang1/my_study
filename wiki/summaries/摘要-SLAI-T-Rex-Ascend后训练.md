---
title: 摘要 — SLAI T-Rex:DeepSeek-V4 家族在 Ascend SuperPOD 上的全参后训练
tags: [AI-Infra, 训练, 论文, 摘要]
source: raw/PDFs/2607.20145v3.pdf
ingested: 2026-09-17
---

# 摘要:SLAI T-Rex

## 一句话总结

在 Ascend SuperPOD 上把 DeepSeek-V4 家族的全参后训练做到 34.22% MFU(V4-Pro 1.6T,相对开源 recipe 2.93×),并用求解器验证的合成数据把运筹学领域能力推到 71.81%(Flash)/ 77.33%(Pro)。

## 核心要点

- **难题**:万亿参数稀疏 MoE 的全参后训练在显存管理、通信编排、训练稳定性、kernel 效率四面受限
- **分层优化**:模型级并行 → 计算-通信编排 → 底层 kernel;另含 NPU-CPU 协同优化
- **MFU 阶梯**:开源 recipe 11.67% → 优化并行 25.80% → NPU-CPU 协同 27.00% → kernel 优化 **34.22%**(2.93×),训练保持稳定
- **领域特化(OR)**:CPT + SFT 管线,领域资源 + **求解器验证**的合成优化文档 → 四类任务、三种问题表示、**10K SFT 样本**
- **效果**:V4-Flash 平均 71.81%(比 GPT-5.4-Mini 高 3.98 pp、比原版 V4-Flash 高 11.27 pp);同一流程用于 V4-Pro 把 OR 平均分从 70.16% 提到 **77.33%**,完成万亿参数级放大验证

## 产出概念卡

- [[SLAI T-Rex Ascend 后训练]]

## 待深挖

- 并行配置(TP/PP/EP/DP 切分与 overlap)与显存优化手段
- MFU 的算力口径(是否含重计算/是否按 MoE 稀疏折算)
- 与 NVIDIA 平台同规模后训练的 MFU 横向对比(需外部数据)
