---
title: 摘要 — KV Cache 显存公式与优化
tags: [AI-Infra, 推理, 摘要]
source: raw/笔记同步助手/2026-09-07/超轻量AI Infra 入门教程02——kv cache(1).md + raw/笔记同步助手/2026-09-02/KV Cache ：显存吃光.md
ingested: 2026-09-07
---

# 摘要:KV Cache 显存公式与优化

## 一句话总结

KV Cache 用显存换掉历史 token 的重算,显存随长度线性增长且"显存比算力先耗尽";优化分架构(砍 KV 头数 GQA/MQA/MLA)、系统(PagedAttention 分页)、量化/offload 三层。

## 核心要点

- **显存公式**:`KV = 2 × 层数 × 序列长度 × KV头数 × head_dim × 每元素字节`,由层数/KV头数决定而非总参数量
- **只存 K/V 不存 Q**:历史 Q 用完即弃;GQA 展开(16 头)不写回 Cache,只存 8 组原始 KV
- **Key 写入时机**:RMSNorm+RoPE 之后,历史 Key 自带位置;RoPE 前缓存或错误位置旋转都会偏离 baseline
- **架构三层**:MHA(64 KV 头全存)> GQA-8(1/16)> MQA(1/128 精度伤);MLA 不存 K/V,只存 512 维压缩向量+64 维位置通道(1/57),矩阵吸收消掉显式恢复
- **PagedAttention**:切块+块表,省预分配碎片(老系统真实利用率仅 2-4 成),非省 KV 总量;块小省显存但间接寻址碎,kernel 效率下降
- **量化/退路**:K 比 V 娇贵(K 按 channel 量化,V 按 token);FP16→FP8/INT8 减半;再不够 offload/重算/淘汰

## 产出概念卡

- 更新 [[wiki/concepts/推理/KV Cache]]

## 待深挖

- MLA 矩阵吸收在推理 kernel 的恢复开销
- KV 量化对 TTFT/TPOT 实测影响
