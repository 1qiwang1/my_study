---
title: 摘要 — CUDA Reduce 规约算子
tags: [AI-Infra, 算子, CUDA, 摘要]
source: raw/笔记同步助手/2026-09-02/CUDA编程：规约（Reduce）算子.md
ingested: 2026-09-07
---

# 摘要:CUDA Reduce 规约算子

## 一句话总结

规约是把高维输入合并成低维输出的经典线程协作算子,优化路径 v0→v7 覆盖了消除 divergence、bank conflict、展开、模板化、Grid Loop、向量化,直到贴带宽上限。

## 核心要点

- **三层框架**:Thread-level(寄存器累加)→ Block-level(shared/shuffle 树形)→ Grid-level(原子加或两段式)
- **五条硬件常识**:跨 Block 不通信、内存分级、Warp Divergence、Bank Conflict、原子加序列化
- **关键优化**:v2 反转循环方向(步长从大到小)同时消除 divergence 与 bank conflict;v3 每线程多读几元素(读 i 与 i+blockDim.x 保合并)收益最大;v4 volatile 展开末 warp;v6 Grid Loop 固定 block 数
- **数值**:树形规约比串行更准;fp16/bf16 需 fp32 累加;Softmax 先减 max、方差用 Welford
- **判断到头**:总字节÷实测带宽得理论最短时间,实测 9 成即饱和

## 产出概念卡

- 新建 [[规约 Reduce 算子]]

## 待深挖

- warp shuffle 与 Decoupled Look-back 在 H20 实测
