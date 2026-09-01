---
title: 摘要 — 2026-09-01 Codex 对话：NCCL Ring AllReduce 源码深读
tags: [AI-Infra, 通信, NCCL, 源码, 摘要]
source: codex-conversation/2026-09-01-NCCL-Ring-AllReduce-源码深读
ingested: 2026-09-01
---

# 摘要：NCCL Ring AllReduce 源码深读（经典路径）

## 一句话总结

基于本机 `~/Code/nccl`（2.30.7，`nccl4py-v0.3.1`）只读核对，把 Ring AllReduce 从 host 选型、channel 切分、`runRing` 调度、`genericOp` primitive 到 SIMPLE/LL/LL128 传输逐层拆解，并梳理 device 目录下全部 all-reduce 实现的差异。

## 核心要点

### device 目录 all-reduce 全貌（12 种）

经典路径 `src/device/all_reduce.h`（6 算法 + 单卡捷径）：

| 实现 | 调度机制 | 备注 |
| --- | --- | --- |
| Ring `runRing` | chunk 轮转，2(n-1) 步，两阶段流水 | 带宽最优，延迟随 n 线性 |
| Tree `runTreeUpDown`/`runTreeSplit` | 树上行归约 + 下行广播；split 版线程劈半并行 | 延迟 O(log n)，带宽利用率低 |
| CollNet Direct | 四线程组：scatter/reduce/gather/bcast，按 nHeads 轮转网卡头 | 网络参与归约，SIMPLE only |
| CollNet Chain | 半组线程上行归约、半组下行广播 | 链式拓扑，SIMPLE only |
| NVLS | 三线程组：多播散/多播收/归约，无 FIFO 信用 | NVSwitch 多播，单机 |
| NVLS_Tree | 节点内 NVLS + 跨节点树 | 多机混合 |
| onerank | 无调度，单卡直接 memcpy | nRanks==1 捷径 |

对称路径 `src/device/symmetric/all_reduce.cuh`（5 种：AGxLL_R / AGxLLMC_R / RSxLD_AGxST / RSxTmaLD_AGxTmaST / RSxLDMC_AGxSTMC）本次仅列出，未展开。

### runRing 调度（n=4 时 7 次 primitive 调用 = 2n-1）

- chunk 编号由 `modRanks(ringIx + nranks - j)` 决定；每 rank 处理序列：`r-1, r-2, ..., r-(n-2), r`（阶段1）→ `r-1, ..., r-(n-2), r-(n-1)`（阶段2）。
- 阶段1（reduce-scatter，n-1 步）+ 边界 op（最后收 + 定稿 + 首次发，融合成一次调用）+ 阶段2（all-gather，n-1 步）。
- 发送/接收各 2(n-1) 次；kernel 循环体共 2n-1 次 primitive 调用。
- 尾部处理：`remCount < loopCount` 时 `chunkCount = alignUp(divUp(remCount, nranks), 16/sizeof(T))`，保证每块非空且 16B 对齐；外层 `elemOffset += loopCount` 支持多轮。

### 5 个 primitive（genericOp 封装）

`genericOp<DirectRecv, DirectSend, Recv, Send, SrcBuf, DstBuf>`，SrcBuf=Input(sendbuff)/Output(recvbuff)/-1，DstBuf=Output/-1：

- `directSend` → `<0,1,0,1,Input,-1>`：只发不收，ring step 0
- `directRecvReduceDirectSend` → `<1,1,1,1,Input,-1>`：收+归约+发，RS 中间步
- `directRecvReduceCopyDirectSend(postOp)` → `<1,1,1,1,Input,Output>`：收+归约+定稿+写本地+发，边界步
- `directRecvCopyDirectSend` → `<1,1,1,1,-1,Output>`：收+写+发，AG 中间步
- `directRecv` → `<1,0,1,0,-1,Output>`：只收进 recvbuff，最后一步

"direct" 是模板开关；实际是否直读/直写由连接 flags（DirectWrite/DirectRead）决定，普通 SHM/IPC 仍走 FIFO。

### SIMPLE 传输层

- 每连接 8-step FIFO：`stepSize = buffSize/8`；ring chunk = 4 steps（2 slices × 2 steps），流水深度 2 chunk。
- 信用：发送等 `head+8 ≥ step+1`（next 已消费），接收等 `tail ≥ step+StepPerSlice`（prev 已写入）；post 线程先 fence 再发布。
- 线程分工：waitRecv/waitSend 各 1 线程，最后 1 warp 做 postSend/postRecv，其余 worker；subBarrier/barrier 同步。
- LL/LL128 语义相同：16B 行（8B 数据+flag）/ 128B 行（120B 数据+flag），flag 自旋代替独立信用。

### 数据量与延迟

- 每 rank 发送/接收各 `2(n-1)/n × N`；全网流量 `2(n-1) × N`；带宽利用率 `n/(2(n-1))` → 大 n 趋近 50%。
- tuning 模型（`src/graph/tuning.cc`）：`nsteps = 2(n-1)`；`latency ≈ (nsteps-nInterSteps)·intraLat + nInterSteps·interLat`，allreduce 的 `nInterSteps = 2(nNodes-1)`，SIMPLE 跨节点 netOverhead ×3。
- `busBw = nChannels × bw`，LL ×0.5、LL128 ×0.92；有效吞吐 ≈ busBw × n/(2(n-1))。

### 三层调度概念

① 工作切分（CBD：channelLo/Hi + countLo/Mid/Hi + chunkGrains，每 channel 一个 block）；② 算法步进（每算法不同，见上表）；③ 传输/线程调度（FIFO 信用 / 线程组分工）。

## 产出 / 更新概念卡

- [[wiki/concepts/通信/Ring AllReduce]]（major 更新）
- [[wiki/concepts/通信/NCCL 算法与协议]]（7 种传统算法明细）
- [[wiki/concepts/通信/NCCL AllReduce 源码执行链]]（genericOp 调用链补充）

## 待深挖

- Ring 与 Tree 的实际切换阈值（消息大小/拓扑）实测验证
- `genericOp` 内部 waitPeer/reduceCopy 的微架构开销（volatile load、barrier 成本）
- NCCL.pdf（源码深度解读）与本对话结论的交叉核对
