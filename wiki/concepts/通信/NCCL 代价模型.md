---
title: NCCL 代价模型
tags: [AI-Infra, 通信, NCCL]
aliases: [Cost Model, softmin, softplus, SM 惩罚]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
---

# NCCL 代价模型

一句话定义:NCCL 用于在多个候选 kernel 之间选型的性能模型——`baseLat + 传输项`,并用软函数平滑曲线、对 SM 占用施加隐性惩罚。

## 核心要点

- 朴素公式:`time = baseLat + busBytes / Bw`,两个毛病:Bw 非常数、小消息时传输项应趋近于零
- **softmin**:`bw = softmin(nSM × smBw × busMultiplier, peakBw)`——带宽随 block 数线性上涨,逼近峰值平滑封顶
- **softplus**:`softplus(busBytes/bw - 1, 1)`——传输时间 <1µs 时被抹到近零,之后渐近线性
- 为什么"软":多条代价曲线取最小值时,硬折角会让 kernel 选择随数据量抖动;磨圆后切换渐进
- **SM 惩罚(2.5%)**:
  - 单个 kernel 内:用最少 block 数达到峰值 102.5% 以内的性能即收手
  - kernel 间横向比价:`kTime × (1 + 0.025 × nBlocks)`——通信少占 SM,把 SM 留给计算
- 参数表:baseLat(LL 4.5µs / 非 LL 7.8µs,Blackwell 后更大)、smBw(AR 65GB/s)、peakBw(MC 480/1000GB/s)
- `LL_BusFactor = 9` 是工程经验系数(线上冗余 2 倍 + 处理开销折算),不是真实膨胀

## 图示

![[Assets/代价模型-softmin.jpg]] ![[Assets/代价模型-softplus.jpg]]

*softmin 封顶与 softplus 平滑(图源:剪藏文章)*

## 与其他概念的关系

- 服务对象:[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
- 算法选型:[[wiki/concepts/通信/NCCL 算法与协议]]

## 待深挖(知识缺口)

- Tuner 插件如何覆盖默认模型
