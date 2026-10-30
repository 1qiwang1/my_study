---
title: Symmetric Memory 与 Symmetric Kernel
doc_type: concept
directions: [CUDA算子开发]
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-11-09
tags: [AI-Infra, 通信, NCCL]
aliases: [Symmetric Memory, Symmetric Kernel, NCCL symmetric LL, NCCL symmetric one-shot, NCCL symmetric two-shot]
status: active
last_reviewed: 2026-09-17
last_verified: 2026-10-30
sources:
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/sym_kernels.cc
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/scheduler/symmetric_sched.cc
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/ll_a2a__funcs.h
  - raw/clippings/SDCSW-1198 Window Register 方案 1.md
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
  - raw/clippings/第91篇 - NCCL Symmetric Kernel （对称内核）深度分析文档.md
  - Codex 对话：2026-08-23 AGxLL_R 内核数据流
---

# Symmetric Memory 与 Symmetric Kernel

一句话定义：NCCL 内部基于 Device API 的集合通信内核家族，通过窗口寻址、候选选择、专用参数与设备同步协议，实现LL、直接load/store、Multimem、TMA等路径；具体支持范围取决于源码版本与平台。

## 核心要点

- **Symmetric Memory**：在材料描述的NCCL 2.30.7背景实现中，collective注册将各peer对应区间组织到本进程固定stride的VA布局，窗口内offset参与寻址；各进程绝对VA可以不同。建立窗口仍需共享句柄、导入/映射及元数据准备，重复通信可复用已有窗口，不能概括为免去逐buffer的IPC注册与句柄交换。SCCL无VMM方案改用peer表，见 [[wiki/concepts/通信/NCCL Window 注册与生命周期]]。
- **内核命名词根**:AG/RS(算法阶段)、LD/ST(读远端/写远端)、LL(Low Latency 协议)、MC(Multicast/NVLS)、TMA(异步搬数)、_R(收尾本地 Reduce)
- **两副骨架**:1-Stage(小消息,一步到位)与 2-Stage(大消息,先分片归约再收集);其余是 LL/TMA/MC 的排列组合
- **one-shot / two-shot 术语**：分别描述输入广播后本地归约、owner分片归约后分发的算法骨架。设N为rank数、P为每rank完整输入字节，理想远端payload分别为(N-1)P与2(N-1)P/N（不计LL标签/控制）；阶段数不等于固定网络轮数或实际延迟，RS/AG可按tile融合。
- **LL 协议**：8B数据与两个32bit epoch标签组成16B slot。AGxLL_R无显式跨rank入口/出口barrier，仍有CTA合作同步、epoch轮询、半区复用与回绕处理；不保证所有小消息更快。
- **收益分账**(回答"9 倍从哪来"):
  1. 拓扑与算法:步数从 2(N-1) 降到 1~2 步(最大头)
  2. LL 协议:免显式跨rank阶段barrier
  3. NVLS/MC:大消息省流量 + 聚合带宽更高 + 大幅省 SM
  4. Symmetric Memory:是地基,本身不是直接提速项
- **代价模型**：`time = baseLat + softplus(busBytes/bw - 1)`；`bw = softmin(B×smBw×busMultiplier, peakBw)`；B为模型CTA数，候选间评分为`T×(1+0.025B)`，不直接等于实测占用SM数。
- PCIe边界：官方本版本availability要求`isAllDirectNvlink`。旧材料的绕过检查结果属于修改源码/特定环境，不能当作本轮纯净上游的可运行性或性能证据。

## 图示

![[Assets/Symm-延迟对比图.jpg]]

*NCCL 2.26 vs 2.27 AllReduce 延迟,小消息最高降 9 倍(图源:剪藏文章)*

![[Assets/Symm-Memory示意.jpg]]

*Symmetric Memory原剪藏示意：按本进程规则VA布局理解，不要求各进程相同绝对VA，也不表示注册阶段免句柄交换；图源为原剪藏，本轮未重验原图。*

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
  - `baseLat`:本次官方2.30.7分支为cudaArch<1000（含SM90）时LL 4.5 µs、非LL 7.8 µs；>=1000时LL 8.5(AG)/11(其他)、非LL 13.0(非AR)/19.5(AR)
  - `smBw`:cudaArch<1000下AR 65、其余44；>=1000统一55，源码乘GiB/s到B/µs换算量，非硬件峰值实测
  - `peakBw`:cudaArch<1000下 `RSxLDMC_AGxSTMC` 480、其余320；>=1000为1000/600，同样为模型常量
  - `busBytes` 按内核分别推导(AllReduce / AllGather / ReduceScatter 三套公式)
  - **LL Factor=9**：源码的经验惩罚，注释只概括标签、处理及未展开成本；不能用未经核对的若干倍率相乘作为推导，旧的2×2×1.5×1.5×2算术上等于18。
- **CTA 数量优化**(`queryModel`):默认 `ncclSymkMaxBlocks=64`;NVLS 内核受 `nMaxBlocksNvls = divUp(cudaArch<1000 ? 16 : 32, nRanks)` 限制;用户可用 `NCCL_SYM_CTAS` 强制指定
- **环境变量**:`NCCL_SYM_KERNEL`(限制/强制内核族,默认启用全部)、`NCCL_SYM_CTAS`(强制 CTA 数,默认自动),以及 NVLS 相关开关

> 证据边界：本节保留文章脉络，架构阈值和LL因子说明按2026-11-09官方v2.30.7-1源码核对更新；其余历史来源与图片不代表已重新验收，更不等于本次GPU实测。

## 待深挖(知识缺口)

2026-10-30的`last_verified`仅覆盖上述Window/IPC表述的定点校订及与新主卡的关联，依据最新版SDCSW-1198 §3.2–3.3、§7.3–7.4；未重核本卡历史性能、所有协议细节或图表，也未执行实验。原文的NCCL背景与SCCL适配分开解释，不把作者报告当本库源码/运行验证。

- 多机 GIN 路径的 symmetric kernel
- Device API / Copy Engine(2.28)与通信计算融合
- 第91篇的调度器三段(对称任务识别 / 内核选择 / 工作分配)与本地 `~/Code/nccl` checkout 的行号级核对
- `NCCL_SYM_KERNEL` / `NCCL_SYM_CTAS` 在 H20 8-rank 上的取值扫描

## 固定版本的全链路与D0/R2入口

完整说明见 [[output/技术报告/NCCL-Symmetric-Kernel全链路源码分析与nccl-tests-D0-R2]]。2026-11-09的核验范围为官方v2.30.7-1/73cf1122的窗口、mask/模型/回退、专用参数与LL/直接/MC/TMA/GIN设备入口；未执行GPU。

`nccl-tests -D 0 -R 2`仍从公开`ncclAllReduce`进入；R2提前注册带`NCCL_WIN_COLL_SYMMETRIC`的send/recv窗口，prepare阶段才通过FindWindow/RegType识别。选中后进入`ncclSymmetricTaskScheduler → ncclSymkDevWorkArgs → generated kernel → ncclSymkRun_*`，不走普通device WorkBatch解释器。平台不支持时注册可success/null，参数本身不证明选中。

本版有18个算法ID，实际执行生成器得到92个wrapper/索引项；运行支持还需看编译条件与硬件。外围AllReduce avg接纳与生成索引存在静态不一致，未运行验证，详见报告6.1。四rank、64B/rank的LL构造例子中，每包8B、K=8，sender r写slot `8r+t`，接收thread t读取`t,8+t,16+t,24+t`归约；这不是实测。

自检：为什么LL可以使用内部scratch支持某些普通缓冲，而直接AllReduce要求两端对称注册？为什么`NCCL_SYM_CTAS`的模型CTA与实际grid可能不同？待运行证据见 [[任务管理]] K09-2。
