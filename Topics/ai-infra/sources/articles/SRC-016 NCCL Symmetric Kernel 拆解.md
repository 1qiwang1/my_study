---
type: source
id: SRC-ai-infra-016
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里"
authors: ["上班吃热干面"]
published: 2026-07-20
url: "https://zhuanlan.zhihu.com/p/2062623313650771532"
raw_path: "Topics/ai-infra/raw/articles/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, nccl, symmetric-memory, nvls]
---

# NCCL Symmetric Kernel 拆解

## 来源摘要

基于 NCCL 2.30 源码，拆解 Symmetric Memory 与 NVLink SHARP（NVLS）之上的 Symmetric Kernel：AGxLL_R、AGxLLMC_R、RSxLD_AGxST、RSxLDMC_AGxSTMC 等 kernel 的实现与选择逻辑，并用代价模型与实测（B300×8、4090×4）回答"NCCL 2.27 小消息延迟最高降 9 倍"的收益来源。

## 关键主张

- Symmetric Memory 把各卡内存注册成统一编址窗口，同一 buffer 在所有 rank 偏移一致，kernel 内跨卡访问只需固定偏移。
- NVLS 把 SHARP 搬进 NVLink 域：`multimem.ld_reduce`（load 并归约）、`multimem.st`（store 并多播），是 MC 类 kernel 的物理基础。
- 收益不是 Symmetric Memory/SHARP 单一特性带来的：小消息（LL 数据即同步）、拓扑算法、kernel 选择与代价模型共同贡献。
- 代价模型：`time = baseLat + transfer term`，用 softmin 平滑带宽封顶、softplus 平滑小消息传输项，并以 2.5% 容忍度选择接近最优的最少 CTA。
- 单机场景分析；多机（GIN 路径）更复杂。

## 证据 / 数据

- 官方 NCCL 2.26 vs 2.27 延迟对比、B300×8 与 4090×4 实测。

## 局限

- 作者为个人拆解（58 赞同），结论需对照 NCCL 源码验证；只讨论单机。

## 与知识的链接

- [[KNO-003 AllReduce 低延迟路径：Custom AR 与 Symmetric Kernel]]

## Provenance 说明

Web Clipper 剪藏文章，作者"上班吃热干面"，发布于知乎。
