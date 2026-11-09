---
title: AGxLL_R 内核数据流
doc_type: concept
directions: [CUDA算子开发]
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-11-09
tags: [AI-Infra, 通信, NCCL, CUDA, 源码]
aliases: [AllReduce_AGxLL_R, LL 协议, LL slot buffer]
status: active
last_reviewed: 2026-08-24
sources:
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_reduce.cuh
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/ll_a2a__funcs.h
  - Codex 对话：2026-08-23 AGxLL_R 内核逐步拆解
  - Codex 对话：2026-08-24 L2/GMEM、bcast 完成与 polling 计数确认
  - 本机 NCCL 2.30.7-1 源码（~/Code/nccl）
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
---

# AGxLL_R 内核数据流

一句话定义:NCCL symmetric kernel 的 one-shot AllReduce(AG = AllGather、LL = Low-Latency 协议、_R = 收齐后本地 Reduce):每卡把自己的分片经 LL slot buffer 广播给所有 peer,收齐后本地归约,全程无跨 rank barrier,同步靠数据里的 epoch 标签。

## 核心要点

- **命名**:AG(AllGather)+ LL(Low Latency 协议)+ _R(本地收尾 Reduce);姊妹 kernel AGxLLMC_R 只是把 bcast 换成 multimem 一次写所有 peer
- **LL slot buffer**:不直接写用户 buffer,写对称资源缓冲;每 block = 1 flag 字 + 2×nSlots 槽,每槽 16B = 8B 数据(x,z)+ 8B epoch 标签(y,w);`nSlots = nRanks × 512`(8 rank 时 4096 槽)
- **双缓冲**:`slotsOffset = 1 + (epoch&1)×nSlots`,epoch 奇偶交替用两个半区;会话开始 `epoch = flag + 2`,避免复用上一会话在途数据
- **每 epoch 五步**(软件视角):
  1. `loadPack`:本地 input 读 8B 进寄存器(float32 时是 2 个元素,可能拆成 2×4B 加载)
  2. `bcast`:`st.relaxed.sys.v4.u32` 写 {数据,epoch} 到**所有 peer** 的槽(环序从自己开始;MC 变体一条 multicast store)
  3. `recvReduce`:轮询本地槽直到 `y==epoch && w==epoch`(同一值,双标签防撕裂),取 8B 数据×nRanks,cast 到累加类型后归约(标签不进加法)
  4. `storePack`:结果写回本地 output
  5. `endEpoch`:CTA 内 `__syncthreads`,epoch+1,翻半区;回绕时先同步再整块清零
- **硬件视角**:bcast 写的是对端 GMEM 地址(其 HBM 物理页),但 store 事务经 NVLink 直达对端 L2(`.sys` 系统作用域,不赖在发送方缓存),对端轮询命中自己 L2;数据在 L2 写回缓存行,淘汰才落 DRAM
- **同步模型**:跨 rank 无 barrier,同步藏在数据里;快 rank 最多领先 1 个 epoch,且这个余量是**依赖链保证**的(写 E 前必完成 recvReduce(E-1),它等所有 peer 的 bcast(E-1),peer 发 E-1 前必已消费 E-2 → 写 half 时无人再读它)
- **endEpoch 的 CTA 同步目的**:对齐本 CTA 512 线程的 epoch(保证析构时 flag=epoch-2 准确,供下次会话起点)、保护回绕清零、定义"完成一个 all-to-all 区域"的边界;**不跨 rank**,慢 rank 不会拖住快 rank
- **代价模型**:`busBytes = nRanks × nBytes × LL_BusFactor(9)`;线上冗余只有 2×(16B 槽装 8B),9 是"指令碎+轮询+无 unroll"的时间折算
- **适用范围**:LL kernel 不做多任务分组(nWorks>1 排除)、`nBusBytes < 2GB`、需要 buffer 注册或 `NCCL_SYM_NOWIN_ENABLE`;`NCCL_SYM_KERNEL` 可强制
- **polling round**:`recvUnrolled()` 的一次 while-body，包含批量 load active slots 与两个 epoch 字段检查；第一轮看不齐是正常协议行为

## 图示

![[Assets/AGxLL-R-数据流与同步.svg]]

*AGxLL_R 单 epoch 数据流:loadPack → bcast(到对端 L2)→ recvReduce(轮询标签)→ storePack → endEpoch(CTA 同步)(自绘)*

## 与其他概念的关系

- 计时边界:[[AGxLL_R Kernel 阶段完成时间测量]](五步对应 load_done / bcast_sys_fenced / recvReduce_done / store_sys_fenced / epoch_sync)
- 骨架:[[Symmetric Memory 与 Symmetric Kernel]](1-Stage/2-Stage、LL 协议、收益分账)
- 地址基础:[[LSA 与 Multimem 寻址与同步]](bcast 的 L2 落点与标签轮询)
- 对比:[[Custom AllReduce (vLLM)]](1-stage/2-stage 拓扑同源)
- 设备 API:[[NCCL Device API]]
- 缓存与存储:[[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]
- 轮询实测:[[wiki/concepts/通信/NCCL LL recvReduce polling 计数]]

## 应用/示例

```text
// 一个 epoch 内每个线程 t（t < nPacks）：
Pack inp = loadPack(input, t, nPacks);              // ① 本地 8B
lla2a.bcast(nIterPacks * rank + t, inp);            // ② 写所有 peer 的槽
AccPack out = lla2a.recvReduce<8>(t, nRanks, nIterPacks, eltToAcc, reduce); // ③ 轮询+归约
storePack(output, t, nPacks, applyCast<Acc,T>(out)); // ④ 写回
lla2a.endEpoch(cta);                                 // ⑤ 翻 epoch
```

## 待深挖(知识缺口)

- 多 CTA 时 block 间 L2 竞争对轮询命中率与各阶段分布的影响
- LL 协议在非对称进度(如某 rank 被抢占)下的实际行为边界
- AGxLLMC_R(多播)在 H20 上的实测带宽与 L2 占用

## 官方固定版本的上游调用与同步边界

[[output/技术报告/NCCL-Symmetric-Kernel全链路源码分析与nccl-tests-D0-R2]] 将本卡上接窗口注册、nccl-tests D0/R2、picker与专用scheduler。2026-11-09核对范围为上述官方v2.30.7-1源码的slot/epoch与入口，未重新运行历史插桩。

“无跨rank barrier”限定AGxLL_R没有显式跨rank入口/出口barrier；endEpoch与session析构仍有CTA同步，跨rank进展依赖tag匹配。每slot字段为data0/epoch/data1/epoch，两标签同时匹配才接收；双半区复用依赖现有bcast→recvReduce→endEpoch顺序。该协议不能外推为任意多stream重入安全。完整手算与资源生命周期见新报告11节、13节，运行核验见 [[任务管理]] K09-2。
