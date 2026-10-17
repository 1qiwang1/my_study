---
title: Symmetric Memory 与 Symmetric Kernel
tags: [AI-Infra, 通信, NCCL]
aliases: [Symmetric Memory, Symmetric Kernel, NCCL symmetric LL, NCCL symmetric one-shot, NCCL symmetric two-shot]
status: active
last_reviewed: 2026-09-17
sources:
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
  - raw/clippings/第91篇 - NCCL Symmetric Kernel （对称内核）深度分析文档.md
  - Codex 对话：2026-08-23 AGxLL_R 内核数据流
---

# Symmetric Memory 与 Symmetric Kernel

一句话定义:NCCL 2.27 引入的对称内存寻址体系与低延迟内核家族,把 AllReduce 延迟最多降低约 9 倍(小消息)。

## 核心要点

- **Symmetric Memory**:每卡预留内存集体注册为统一虚拟地址窗口,同 buffer 各 rank 偏移一致 → 免去逐 buffer 的 IPC 注册与句柄交换,跨卡访问只差一个偏移
- **内核命名词根**:AG/RS(算法阶段)、LD/ST(读远端/写远端)、LL(Low Latency 协议)、MC(Multicast/NVLS)、TMA(异步搬数)、_R(收尾本地 Reduce)
- **两副骨架**:1-Stage(小消息,一步到位)与 2-Stage(大消息,先分片归约再收集);其余是 LL/TMA/MC 的排列组合
- **one-shot / two-shot 术语**:即 1-Stage / 2-Stage——one-shot 一步全交换(通信量 (N-1)P,延迟 1 步),two-shot 先 RS 再 AG(通信量 2(N-1)P/N,延迟 2 步);two-shot 的通信量与 Ring AllReduce 相同,赢在固定 2 步
- **LL 协议**:8B 数据 + 8B epoch 打包 16B,数据即同步、全程无 barrier;代价是带宽减半,小消息稳赚
- **收益分账**(回答"9 倍从哪来"):
  1. 拓扑与算法:步数从 2(N-1) 降到 1~2 步(最大头)
  2. LL 协议:免 barrier
  3. NVLS/MC:大消息省流量 + 聚合带宽更高 + 大幅省 SM
  4. Symmetric Memory:是地基,本身不是直接提速项
- **代价模型**:`time = baseLat + softplus(busBytes/bw - 1)`;`bw = softmin(nSM×smBw×busMultiplier, peakBw)`;选 kernel 时对每个 SM 施加 2.5% 隐性惩罚(把 SM 留给计算)
- PCIe 场景:非 MC kernel 可强开(绕过 `isAllDirectNvlink` 检查),功能正常、相对排序合理,但模型绝对值失真(按 NVLink 标定)

## 图示

![[Assets/Symm-延迟对比图.jpg]]

*NCCL 2.26 vs 2.27 AllReduce 延迟,小消息最高降 9 倍(图源:剪藏文章)*

![[Assets/Symm-Memory示意.jpg]]

*Symmetric Memory:统一编址,跨卡访问只差一个偏移(图源:剪藏文章)*

![[Assets/Symm-AGxLLR数据流.jpg]]

*AGxLL_R:写远端 + LL 协议,数据即同步(图源:剪藏文章)*

![[Assets/Symm-RSxLD-AGxST数据流.jpg]]

*RSxLD_AGxST:阶段一读远端归约、阶段二直接写回(图源:剪藏文章)*

![[Assets/代价模型-softmin.jpg]] ![[Assets/代价模型-softplus.jpg]]

*代价模型:带宽 softmin 封顶、传输项 softplus 平滑(图源:剪藏文章)*

## 与其他概念的关系

- 硬件加速:[[NVLink SHARP (NVLS)]]
- 同骨架对比实现:[[Custom AllReduce (vLLM)]]
- 被超越的经典:[[Ring AllReduce]]
- 宿主库:[[NCCL]]
- AGxLL_R 阶段插桩:[[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
- 内核逐步拆解:[[wiki/concepts/通信/AGxLL_R 内核数据流]]
- 大消息两阶段源码流程:[[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]

## 修正与补充(2026-08-23 源码核对)

- **LL 协议的双缓冲余量是依赖链保证的,不是假设**:写 epoch E 前必完成 recvReduce(E-1)(等所有 peer 的 bcast(E-1)),peer 发 E-1 前必已消费 E-2 → 写某半区时无人再读它;快 rank 最多领先 1 epoch 是因果约束
- **endEpoch 的同步是 CTA 内 `__syncthreads`,不跨 rank**:对齐线程 epoch(保证会话 flag 记账)、保护回绕清零;跨 rank 协调完全靠 epoch 标签轮询
- **bcast 落点是 peer 的 L2**:写对端 GMEM 地址(其 HBM 页),store 经 NVLink 直达对端 L2(`.sys` 作用域),轮询命中 L2,淘汰才落 DRAM

## 源码级结构(2026-09-17 摄入「第91篇」逐章精读)

NCCL 自 2.27 起引入 Symmetric Memory / Symmetric Kernel,专为对称内存与 LSA 设计。该文按"数据结构 → 内核类型 → 调度器 → 性能模型 → 环境变量"逐层拆解:

- **核心数据结构**
  - `ncclSymkDevWork`:任务描述符
  - `ncclSymkDevWorkArgs`:内核参数
  - `ncclSymkChannelWorkRange`:通道工作范围
  - `ncclSymkState`:通信器状态
- **内核变体清单**(命名词根的组合)
  - AllReduce:`AGxLL_R`、`AGxLLMC_R`、`RSxLD_AGxST`、`RSxLDMC_AGxSTMC`
  - AllGather:`LL`、`LLMC`、`ST`、`STMC`
  - ReduceScatter:`LL`、`LD`、`LDMC`
- **协议层**:LL(Low-Latency)、LD(Low-latency Direct)、ST(Simple Transfer),后缀 `MC` 表示 Multicast(NVLS)——正好对应早期剪藏里的"内核命名词根"表
- **调度器三段**:对称任务识别 → 内核选择策略 → 工作分配算法
- **性能模型常量**(`sym_kernels.cc`,便于与实测对照)
  - `baseLat`:Ampere/Ada(SM 80–89)LL 4.5 µs、非 LL 7.8 µs;Hopper+(SM 90+)LL 8.5(AG)/11(AR)、非 LL 13.0(AG)/19.5(AR)
  - `smBw`:SM 80–89 下 AR 65 GB/s、其余 44 GB/s;SM 90+ 统一 55 GB/s
  - `peakBw`:SM 80–89 下 `RSxLDMC_AGxSTMC` 480 GB/s、其余 320 GB/s;SM 90+ 为 1000 / 600 GB/s
  - `busBytes` 按内核分别推导(AllReduce / AllGather / ReduceScatter 三套公式)
  - **LL Factor = 9 的来源**(`LL_BusFactor = 9`,注释为"2× bytes, plus some processing, plus no unrolling"):flag 字段 ~2×、缓冲区↔用户缓冲区数据复制 ~2×、前后缀非对齐 ~1.5×、flag 原子读写 ~1.5×、循环未展开 ~2×,相乘 ≈ 9×
- **CTA 数量优化**(`queryModel`):默认 `ncclSymkMaxBlocks=64`;NVLS 内核受 `nMaxBlocksNvls = divUp(cudaArch<1000 ? 16 : 32, nRanks)` 限制;用户可用 `NCCL_SYM_CTAS` 强制指定
- **环境变量**:`NCCL_SYM_KERNEL`(限制/强制内核族,默认启用全部)、`NCCL_SYM_CTAS`(强制 CTA 数,默认自动),以及 NVLS 相关开关

> 证据边界:上述常量来自文章引用的 `sym_kernels.cc` 片段,可作为模型标定的对照,但**不等同于**本机 checkout 或 H20 的实测值。

## 待深挖(知识缺口)

- 多机 GIN 路径的 symmetric kernel
- Device API / Copy Engine(2.28)与通信计算融合
- 第91篇的调度器三段(对称任务识别 / 内核选择 / 工作分配)与本地 `~/Code/nccl` checkout 的行号级核对
- `NCCL_SYM_KERNEL` / `NCCL_SYM_CTAS` 在 H20 8-rank 上的取值扫描
