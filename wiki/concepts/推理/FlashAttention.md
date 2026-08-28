---
title: FlashAttention
tags: [AI-Infra, 推理, Attention]
aliases: [IO-aware Attention, Online Softmax]
status: active
last_reviewed: 2026-08-23
sources:
  - raw/clippings/FlashAttention：少搬数据，比少算更重要.md
---

# FlashAttention

一句话定义:IO 感知的 Attention 实现——把 Q/K/V 切成能放进 SRAM 的小块,在片上连续完成 QKᵀ→mask→softmax→dropout→PV,完整 N×N 注意力矩阵不再落入 HBM。

## 核心要点

- 标准实现:S=QKᵀ、P=softmax(S)、O=PV 分多个 kernel,S/P 两个 N×N 矩阵反复写 HBM 再读回
- 动机:A100 片上 SRAM 带宽约 19 TB/s,HBM 仅 1.5–2.0 TB/s;算力等数据时,墙钟时间由搬运主导
- 分块:Q/K/V 切成 SRAM 可容纳的块,片上连续计算,中间量不落 HBM
- **Online Softmax**:为每行维护最大值 m、指数和 ℓ 与部分输出 O;新块到达后取 m′=max(m,m̂),按 exp(m−m′) 与 exp(m̂−m′) 缩放新旧两部分再合并——只改变求值顺序,结果与标准 Attention 一致
- 反向传播:前向只保存 O、m、ℓ 与随机数状态;反向在 SRAM 重算 S/P,用 Dᵢ=PᵢᵀdPᵢ=dOᵢᵀOᵢ 计算 softmax 梯度;多出的计算换走 N×N 中间量读写
- 数据:计算量 66.6→75.2 GFLOPs,HBM 读写 40.3→4.4 GB,时间 41.7→7.3 ms
- 代价与收益:额外显存降到 O(N),计算仍是 O(N²d);更长上下文成为可实践选择
- 核心经验:**优化模型既要看算了多少,也要看数据走了多远**(少搬数据比少算更重要)

## 图示

![[Assets/Pasted image 20260822231058.png]]

![[Assets/Pasted image 20260822231112.png]]

![[Assets/Pasted image 20260822231124.png]]

*FlashAttention 原理与 online softmax 示意(图源:剪藏)*

## 与其他概念的关系

- 计算对象:[[wiki/concepts/Transformer 模型/Transformer 架构]](注意力)
- 性能根源:[[wiki/concepts/训练/计算访存比]]
- 推理关联:[[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/推理/Prefill 与 Decode]]
- 硬件基础:[[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]](SRAM/HBM 层次)

## 待深挖(知识缺口)

- FlashAttention-2/3 与分页注意力(PagedAttention)的实现差异
