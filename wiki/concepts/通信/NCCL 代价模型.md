---
title: NCCL 代价模型
tags: [AI-Infra, 通信, NCCL]
aliases: [Cost Model, softmin, softplus, SM 惩罚]
status: active
last_reviewed: 2026-09-14
sources:
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
  - raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new.md
---

# NCCL 代价模型

一句话定义：NCCL 先为每个候选 Kernel 搜索模型 CTA 数并估算 `固定延迟 + 平滑传输项`，再把时间与 CTA 资源代价合成评分，选择最终 Kernel；模型 CTA 与按 cell 切分后的实际 launch CTA 不是同一个量。

## 核心要点

- NCCL 2.30.7 symmetric AllReduce 的统一形式为：`W(B)=softmin(B×smBw×m, peakBw, smBw)`，`T_k=L_k+softplus(V_k(N)/W(B)-1,1)`。
- **softmin** 让带宽随 CTA 数近似线性增长后平滑封顶；**softplus** 不会把小于 1 μs 的传输项直接清零，而是把阈值附近平滑成正值，远离阈值后才分别趋近 0 或线性项。
- H20 分支中，AGxLL_R 使用 `L=4.5 μs`、`V=9RN`；RSxLD_AGxST 使用 `L=7.8 μs`、`V=2N(R-1)/R`；两者共用 `smBw=65 GiB/s`、`peakBw=320 GiB/s`、`m=1`。这些是源码经验参数，不等同于独立硬件带宽。
- **CTA 搜索**：在候选 CTA 中找到最低预测时间，再取不超过该时间 102.5% 的最少 CTA；这是单候选内部的资源折中。
- **Kernel 评分**：`Score=T_k×(1+0.025×B)`，在候选之间比较；它和 CTA 搜索的 102.5% 规则是两个步骤。
- **模型 CTA 与实际 CTA**：`queryModel` 产生模型 `kBlocks`，scheduler 还会按 1 KiB symmetric cell 切分 work，实际 launch CTA 可能更少；分析时应同时记录两者。
- 原模型把所有工作压缩成 `V(N)` 与共同的 `W(B)`，因此无法表达 AG 最忙 CTA、有效 Warp 数，以及 RS 的 Deep16/Deep4/Ends 路径切换和启动成本。

## 图示

![[Assets/代价模型-softmin.jpg]] ![[Assets/代价模型-softplus.jpg]]

*softmin 封顶与 softplus 平滑(图源:剪藏文章)*

## 与其他概念的关系

- 服务对象:[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
- 算法选型:[[wiki/concepts/通信/NCCL 算法与协议]]
- 部署校准：[[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]]
- CTA 与路径：[[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]、[[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]

## 待深挖(知识缺口)

- 跨 GPU、rank 数、数据类型和对齐方式验证校准参数的可迁移性。
- 核对 tuner 插件与内建 symmetric `queryModel` 的覆盖边界。
