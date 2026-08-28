---
title: 摘要 — FlashAttention:少搬数据,比少算更重要
tags: [AI-Infra, 推理, 摘要]
source: raw/clippings/FlashAttention：少搬数据，比少算更重要.md
ingested: 2026-08-23
---

# 摘要:FlashAttention

## 一句话总结

把 Attention 优化从"少算"转向"少搬":Q/K/V 切成 SRAM 能放下的小块,在片上连续完成全部计算,N×N 中间矩阵不落 HBM。

## 核心要点

- 标准实现 S=QKᵀ、P=softmax(S)、O=PV 分多个 kernel,S/P 反复读写 HBM
- A100:SRAM ≈19 TB/s,HBM 仅 1.5–2.0 TB/s → 墙钟由数据搬运主导
- FlashAttention:片上完成 QKᵀ→mask→softmax→dropout→PV
- online softmax:每行维护 m/ℓ/O,新块到达按 exp(m−m′) 缩放,结果与标准一致
- 反向:只存 O/m/ℓ/随机数,在 SRAM 重算 S/P;多算换少搬
- 微基准:计算 66.6→75.2 GFLOPs,HBM 40.3→4.4 GB,时间 41.7→7.3 ms
- 额外显存降到 O(N),计算仍 O(N²d),长上下文因此可实践

## 产出概念卡

- [[wiki/concepts/推理/FlashAttention]]
