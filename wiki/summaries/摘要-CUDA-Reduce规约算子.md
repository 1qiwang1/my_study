---
title: 摘要 — CUDA Reduce 规约算子
tags: [AI-Infra, 算子, CUDA, 摘要]
source: raw/笔记同步助手/2026-09-02/CUDA编程：规约（Reduce）算子.md
ingested: 2026-09-07
last_verified: 2026-10-17
---

# 摘要:CUDA Reduce 规约算子

## 一句话总结

规约是把高维输入合并成低维输出的经典线程协作算子,优化路径 v0→v7 覆盖了消除 divergence、bank conflict、展开、模板化、Grid Loop、向量化,直到贴带宽上限。

## 核心要点

- **三层框架**:Thread-level(寄存器累加)→ Block-level(shared/shuffle 树形)→ Grid-level(原子加或两段式)
- **五条硬件常识**:普通block间无隐式barrier、内存分级、Warp Divergence、Bank Conflict、原子加序列化
- **关键优化**:v2 反转循环方向(步长从大到小)同时消除 divergence 与 bank conflict;v3 每线程多读几元素(读 i 与 i+blockDim.x 保合并)收益最大;v4原文为历史volatile展开，现代实现需正确mask的__syncwarp或__shfl_down_sync，volatile不提供同步;v6 Grid Loop 固定 block 数
- **数值校订**:树形求和通常改善误差界但非任意输入保证；FP16/BF16通常用FP32累加降低误差；固定合并树的可复现性仍应按平台验证
- **判断到头**:总字节÷实测带宽得理论最短时间,实测 9 成即饱和

## 产出概念卡

- 新建 [[规约 Reduce 算子]]

## 待深挖

- warp shuffle 与 Decoupled Look-back 在 H20 实测

> 适用边界与依据：[[wiki/concepts/算子/规约 Reduce 算子]]及其中的CUDA同步/语言文档；原始资料保留其来源身份。
