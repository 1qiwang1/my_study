---
title: Ring AllReduce
tags: [AI-Infra, 通信]
aliases: [环形 AllReduce]
status: active
last_reviewed: 2026-09-01
sources:
  - raw/clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
  - raw/clippings/【NCCL】Ring Allreduce.md
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
  - raw/ai-infra/集合通信库（CCL）/集合通信库基础知识.md
  - raw/PDFs/NCCL.pdf
  - codex-conversation/2026-09-01-NCCL-Ring-AllReduce-源码深读
---

# Ring AllReduce

一句话定义:把 GPU 排成环、数据切成 N 块沿环传输的 AllReduce 算法——**带宽最优,但步数多**。

## 核心要点

- 数据分 N 块,每卡只与左右邻居通信,共 2(N-1) 步完成全局同步
- 单卡通信量 2(N-1)P/N,**带宽利用率高**,与 2-Stage 相同
- 弱点:步数随卡数线性增长,**小消息延迟高**
- NCCL 中 Ring 的 busBytes 与 2-Stage 一致——它输在步数,不是带宽
- 相关变体:Tree(步数少,适合大数据/跨节点)、PXN(机内聚合)

### 源码层（runRing，NCCL 2.30.7，`src/device/all_reduce.h`）

- **调度**：chunk 编号由 `modRanks(ringIx + nranks - j)` 决定；每 rank 序列 `r-1, r-2, ..., r-(n-2), r`（RS 阶段）→ `r-1, ..., r-(n-2), r-(n-1)`（AG 阶段）；kernel 共 2n-1 次 primitive 调用，其中发送/接收各 2(n-1) 次。
- **阶段结构**：RS n-1 步 + 融合边界（收齐 chunk r → postOp 定稿 → 写 recvbuff → 推给 next）+ AG n-1 步。
- **5 个 primitive**（genericOp 封装）：`directSend`（只发）、`directRecvReduceDirectSend`（收+归约+发）、`directRecvReduceCopyDirectSend(postOp)`（收+归约+定稿+写+发）、`directRecvCopyDirectSend`（收+写+发）、`directRecv`（只收）。"direct" 是否真直读直写由连接 flags 决定，普通路径仍走 FIFO。
- **SIMPLE 传输**：每连接 8-step FIFO，`stepSize = buffSize/8`；ring chunk = 4 steps（2 slices × 2 steps），流水深度 2 chunk；发送等 `head+8` 信用，接收等 `tail`；post 线程先 fence 再发布，worker 与 post 分工。
- **数据量**：每 rank 收发各 `2(n-1)/n × N`，全网流量 `2(n-1) × N`，带宽利用率 `n/(2(n-1))` → 大 n 趋近 50%。
- **延迟模型**（`src/graph/tuning.cc`）：`nsteps = 2(n-1)`，`latency ≈ (nsteps-nInterSteps)·intraLat + nInterSteps·interLat`（allreduce 跨节点步数 `2(nNodes-1)`）；`busBw = nChannels × bw`，LL ×0.5、LL128 ×0.92。

### 理论性质（通信量 / 冗余 / 最优性）

- **通信下界**：任何算法每设备至少发送 `(p-1)V/p`，ring 达到该下界（V 为单设备数据量，p 为设备数）。
- **时间**：双工带宽 β 下每阶段 `(p-1)V/pβ`，大消息时 ≈ `V/β`，与 p 无关；但全网总通信量 `2(p-1)V` 与冗余显存均随 p 线性增长。
- **冗余 = 通信**：reduce-scatter 省显存（每设备 V/p），allgather 造冗余（每设备 V），每设备冗余量恰好等于其通信量 `(p-1)V/p`。
- **延迟主导换 tree**：V 小 / p 大时延迟项占优，ring 让位给树状算法（NCCL double-tree）；这也是 NCCL 同时实现 ring 与 tree 的原因。

## 图示

![[Assets/RingAllReduce.svg]]

*Ring AllReduce 数据流示意(自绘)*

## 与其他概念的关系

- 上层原语:[[AllReduce]]
- 替代方案:[[Custom AllReduce (vLLM)]](1 步)、[[Symmetric Memory 与 Symmetric Kernel]]
- 实现:[[NCCL]]

## 待深挖(知识缺口)

- Ring 与 Tree 的切换阈值(代价模型)
- Ring 的 8-step FIFO 信用窗口在超长消息下的吞吐边界实测
- 冗余显存与通信量等价关系在 NVLS（多播）下的表现是否不同
