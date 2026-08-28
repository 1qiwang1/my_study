---
title: NVLink SHARP (NVLS)
tags: [AI-Infra, 通信, 硬件]
aliases: [NVLS, 在网归约, multimem]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
---

# NVLink SHARP (NVLS)

一句话定义:把 SHARP 在网归约从 InfiniBand 搬到 NVSwitch,让**交换机替 GPU 做归约和多播**(Hopper 起支持)。

## 核心要点

- 指令基础:`multimem` PTX 指令 + 多播地址
  - `multimem.ld_reduce`:NVSwitch 从 N 卡各取一份、内部归约,只回一个结果
  - `multimem.st`:一份数据由 NVSwitch 复制分发 N 份
- 流量账(AllReduce,每卡 P):普通版 2(N-1)P/N ↔ MC 版 (1+1/N)P;4 卡省约 17%,8 卡省约 36%,卡越多越香(极限省一半)
- **省 SM**:归约在交换机内完成,GPU 几乎零加法;`nMaxBlocks = 16或32 / N`(4 卡 Hopper 仅 4 个 block)
- 局限:
  - AllGather / ReduceScatter 的 MC 版不省流量甚至倒贴,收益来自少 SM、少步数
  - SHARP 求和会把 flag 一起加,**不适合 LL 协议**
- 对应 NCCL kernel:`RSxLDMC_AGxSTMC` 等 MC 系

## 图示

![[Assets/NVLS-multimem流量.jpg]]

*一条 multimem 指令驱动 N 份数据流动(图源:剪藏文章)*

![[Assets/Symm-RSxLDMC数据流.jpg]]

*RSxLDMC_AGxSTMC:归约在 NVSwitch 内完成(图源:剪藏文章)*

## 与其他概念的关系

- 载体:[[Symmetric Memory 与 Symmetric Kernel]]
- 对比:[[AllReduce]] 各算法流量
- 关联:[[NCCL]]

## 待深挖(知识缺口)

- 无 NVSwitch 环境(PCIe)MC 系不可用
- 聚合带宽与 SM 占用的量化收益
