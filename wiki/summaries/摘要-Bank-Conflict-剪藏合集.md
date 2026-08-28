---
title: 摘要 — Bank Conflict 剪藏合集（知乎详解 / CUDA 概念 / 面试题）
tags: [AI-Infra, CUDA, 性能, 摘要]
source: raw/clippings/GPU 算子优化之 Bank Conflict详解.md + raw/clippings/【CUDA编程概念】一、什么是bank conflict？.md + raw/clippings/大模型面试题87：CUDA出现bank conflict，应该怎么解决？_如何解决bank conflict-CSDN博.md
ingested: 2026-08-24
---

# 摘要:Bank Conflict 三篇剪藏

## 一句话总结

三篇 bank conflict 材料覆盖"为什么分 bank(空间并行)→ 什么是冲突(同 bank 不同地址串行化)→ 怎么解决(padding/swizzle/访问模式重设计)→ 怎么验证(NCU)",其中 CSDN 面试题文存在多处事实错误,已逐条标注不采信。

## 核心要点

- **第一性原理**:GPU 是吞吐量机器,32 个 bank = 32 个并行窗口,warp 32 线程一次访问全部命中不同 bank 是设计目标
- **定义**:同 warp 同指令内多线程访问同一 bank 的不同地址 → 串行化;M-way 冲突慢 M 倍;广播(同地址)与同字访问不算冲突
- **BankSize 澄清**:4B/8B 是"连续多少字节映射到同一 bank"的配置(cudaDeviceSetSharedMemConfig),不是 bank 容量;8B 模式利于 64 位访问
- **典型场景**:矩阵转置列访问、Reduce 跨步 32、FlashAttention/GEMM 的 tile 列访问(head_dim 为 32 倍数时)
- **解决清单**:padding(N+1)首选 → 访问模式重设计 → XOR swizzle → 广播利用 → float4 向量化 → warp shuffle
- **验证**:ncu metrics(shared_load/store_bank_conflict、l1tex__data_bank_conflicts_*)、nsight 源码行高亮
- **纠错**:CSDN 文"默认 bank 32 字节"、"33 列冲突/32 列无冲突"、"unroll 消冲突"、"bank_width(16)"均为错误;不以讹传讹

## 产出概念卡

- [[共享内存与 Bank 冲突]](并入并新增"来源纠错"节)
