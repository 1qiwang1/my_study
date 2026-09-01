---
title: NCCL Device API 与 LSA —— AllReduce Symmetric Kernel 深度报告
tags: [AI-Infra, 通信, NCCL, Device-API, LSA, Symmetric-Kernel, AGxLL_R, RSxLD_AGxST, 报告]
status: active
last_reviewed: 2026-09-01
source_version: NCCL 2.30.7（~/Code/nccl，nccl4py-v0.3.1）
---

# NCCL Device API 与 LSA：AllReduce Symmetric Kernel 深度报告

> 基于本机 NCCL 2.30.7 源码只读核对（`src/device/symmetric/all_reduce.cuh`、`src/sym_kernels.cc`、`src/scheduler/symmetric_sched.cc`、`src/include/nccl_device/impl/ll_a2a__funcs.h` 等），与知识库卡片交叉引用。
> 实测数据部分**预留占位**，待后续提供数据后回填。

---

## 1. NCCL Device API 介绍

### 1.1 背景

传统 NCCL 集体通信是 **host 发起模型**：用户调用 `ncclAllReduce` → CPU 入队任务 → launch CUDA kernel +（必要时）CPU proxy 推进传输。这个模型对"大块、低频"的通信足够好，但存在几个结构性开销：

- **host 往返**：每次通信都要经过 launch、stream 同步、事件等待，kernel 之间产生"空洞"；
- **通信与计算分离**：通信被封装成独立 kernel，无法在计算 kernel 内部按 tile/chunk 粒度插入；
- **中间拷贝**：数据常需要先落 HBM、再进通信路径，多一次往返；
- **CPU 协调延迟**：小消息场景下，通信本身很快，CPU 的调度/同步反而占大头。

NCCL 2.28 引入 **Device API（设备端 API）**，目标是让用户自己的 CUDA kernel 在 **device 侧直接组合通信、远端访问与同步原语**，把通信从"黑盒独立 kernel"变成"可融合进计算的基本构件"。

### 1.2 使用场景

**训练 / 通用场景**

- **计算通信融合**：如 rmsnorm + AllReduce 融合、GEMM tile 级归约，减少 kernel 边界与中间 HBM 往返；
- **小消息低延迟**：TP 维度的 AllReduce、MoE 的 token 路由等，单次消息很小，延迟由步数和 host 开销主导；
- **自定义通信模式**：Device API 提供的是构件（Reduce/Copy/远端读写/barrier），可拼装出 NCCL 没有现成实现的原语；
- **跨节点设备发起通信**：MoE 的 All-to-All、KV Cache 传输等（GIN 路径）。

**推理场景（关键）**

推理的延迟指标把通信开销"暴露"得很直接，Device API 的收益可以逐指标对应：

| 推理指标 | 通信特征 | Device API 的作用/优势 |
| --- | --- | --- |
| **TTFT**（首 token 延迟） | prefill 阶段大 batch、长上下文，通信量大 | LSA/Multimem 的带宽利用 + tile 级计算通信融合，压 prefill 关键路径；LSA barrier 让跨 rank 同步与计算重叠 |
| **TPOT / ITL**（每 token 生成时间） | decode 每步都做 TP AllReduce，消息小（几百 B~几十 KB）、频率高（每 token 一次） | 传统 host 发起模型下每步的 launch/同步/事件开销占比大；Device API 把通信内联进计算 kernel，直接压缩每 token 的通信暴露时间 |
| **P99 尾部延迟** | 抖动来自 host 调度、阻塞同步 | 设备发起（GIN）消除 CPU 协调；LL 协议"数据即同步"无 barrier，少一个抖动源 |
| **吞吐** | MoE 的 all-to-all（dispatch/combine）是每 token 必经路径 | GIN 设备发起 + 通信计算重叠：DeepEP 集成实测 token 路由延迟降 30~40%、重叠率 90%+ |
| **KV Cache 传输** | prefill/decode 解耦（如 Mooncake）中 KV 迁移是 RDMA 大块传输 | GIN 单边 put/signal 减少 CPU 协调与中间拷贝 |

> 结论：Device API 在推理侧的价值 = 把通信从"离散黑盒 kernel"变成"可重叠进计算的基本构件"，按指标对应——TTFT 看 prefill 通信融合、TPOT 看每 token 暴露时间、P99 看同步抖动、吞吐看 MoE 路由与重叠率。正确评价指标是通信在模型关键路径上的**暴露时间**，而不是单独的 busbw。

---

## 2. Device API 的三大组成：LSA / Multimem / GIN

| 组成 | 全称 / 本质 | 作用域 | 能力 | 典型场景 |
| --- | --- | --- | --- | --- |
| **LSA** | Load/Store Accessible：对称窗口扁平 VA | 节点内（NVLink/PCIe） | device 端普通 `ld/st` 直达 peer GPU 内存；配套 LSA barrier 跨 CTA 同步 | 节点内小消息 AllReduce、自定义 kernel 直读直写、TP 融合 |
| **Multimem** | NVLink SHARP 多播（sm90+） | 节点内 NVSwitch | 一条指令读写所有 peer；硬件归约（仅 Sum） | 大消息低延迟、省 SM 占用；NVLS 语义 |
| **GIN** | GPU-Initiated Networking | 跨节点（RDMA） | GPU 直接发起 `put/signal/get/counter`，无需 CPU 参与；GDAKI / GPI / Proxy 三后端 | MoE All-to-All、跨节点低延迟、通信计算重叠 |

三者的关系：**LSA 是节点内地基，Multimem 是 LSA 的 NVLink 多播加速，GIN 是 LSA 的跨节点对应物**（symmetric window 里同时存 `lsaFlatBase` 与 `ginWins`）。

---

## 3. 本文重点：LSA

### 3.1 什么是 LSA

LSA（Load/Store Accessible）把 **LSA 域（team）内所有 peer GPU 的显存映射进本地一个扁平虚拟地址空间**，device 端用普通 load/store 指令就能直接访问 peer 的显存，不需要 IPC 句柄交换、不需要 proxy、不需要逐 buffer 注册。

关键概念：

- **Symmetric Memory（对称内存）**：每卡预留一段内存，集体注册成统一 VA 窗口；同一 buffer 在各 rank 的偏移一致——跨卡访问只差一个偏移，免去句柄管理。
- **LSA team**：连续 rank、各节点 GPU 数相等的规则（`gcd` 规则），`LSA_TEAM_SIZE` 可覆盖；每 rank 记录 `lsaSelf / lsaSize / nLsaTeams`。
- **ncclSymPtr**：`{window, offset}` 的指针抽象，四种映射：
  - `localPtr()`：自己的地址
  - `lsaPtr(peer)`：LSA 域内 peer 的地址
  - `peerPtr(worldRank)`：世界 rank → 域内换算
  - `multimemPtr(mm)`：多播地址（Multimem 路径）
- **bigSize / stride4G**：每 rank 对称 VA 段大小（取所有 peer 显存最大值、4GB 对齐），`stride4G = bigSize >> 32`。

### 3.2 Host 建域流程（摘要）

```text
ncclDevrInitOnce               # 算 team / bigSize
→ ncclCommWindowRegister / ncclDevrWindowRegisterInGroup
   （collective：注册 → intra-node allgather 交换 mem handle
    → cuMemAddressReserve 预留 lsaSize×bigSize 扁平 VA（lsaFlatBase）
    → import + map 各 rank 物理段 → 填 ncclWindow_vidmem）
→ ncclDevCommCreate            # symTeamObtain 建多播组、分配资源缓冲、内联 resourceWindow
```

### 3.3 LSA barrier

跨 rank CTA 级 barrier，双模式：

- **unicast**：`arrive` 向每个 peer 的 inbox 写 epoch+1，`wait` 轮询自己的槽；
- **multimem**：`arrive` 用 `multimem.red.release.sys.add.u32` 让所有副本 +1，`wait` 读本地副本（CTK < 12.6 强制回落 unicast）。

### 3.4 能力边界

- 节点内（NVLink/PCIe），跨节点要用 GIN；
- 普通 ld/st 语义，无硬件归约（归约是 kernel 里自己做的）；硬件归约要上 Multimem；
- 依赖对称窗口（buffer 需在对称 window 内，或 `NCCL_SYM_NOWIN_ENABLE` 强制走未注册路径）。

---

## 4. 以 AllReduce 为例：Symmetric Kernel 家族

### 4.1 总览

AllReduce 有 5 个 symmetric kernel（`src/include/sym_kernels.h`）：

| kernel | 骨架 | 说明 |
| --- | --- | --- |
| `AllReduce_AGxLL_R` | 1-Stage（one-shot） | AllGather（LL 槽广播）+ 本地 Reduce；小消息 |
| `AllReduce_AGxLLMC_R` | 1-Stage | 同上，bcast 换成 multimem 多播 |
| `AllReduce_RSxLD_AGxST` | 2-Stage（two-shot） | ReduceScatter by Load + AllGather by Store；中大消息 |
| `AllReduce_RSxTmaLD_AGxTmaST` | 2-Stage | 同上，LD/ST 换 TMA（sm_100） |
| `AllReduce_RSxLDMC_AGxSTMC` | 2-Stage | 同上，multimem 多播读写 |

命名规则：`AG/RS`（算法阶段）+ `LD/ST`（读/写远端）+ `LL`（低延迟协议）+ `MC`（多播）+ `TMA`（异步搬数）+ `_R`（收尾本地 Reduce）。

### 4.2 使用条件（前置门禁）

来自 `ncclSymkAvailable` + `ncclSymkPickKernel` + `ncclMakeSymmetricTaskList`：

1. `comm->symmetricSupport` 且非 `p2pCrossClique`；
2. `isAllDirectNvlink`（PCIe 场景非 MC kernel 可强开）；
3. `ncclSymkImplemented(coll, red, ty)`；
4. buffer 在对称窗口（`winRegType`）：AllReduce 下 **非「send/recv 都注册」时只保留 LL kernel（AGxLL_R / AGxLLMC_R）**；
5. LL kernel 附加条件：`nWorks == 1`（不做多任务分组）、buffer 注册或 `NCCL_SYM_NOWIN_ENABLE` 或用户强制 `NCCL_SYM_KERNEL`、`busBytes < 2GB`；
6. 窗口不含 sysmem 段；多播路径还需 NVLS 支持 + CTK ≥ 12.1。

### 4.3 Host 如何选型（`ncclSymkPickKernel`）

选型分两段：先算 **mask（候选集合）**，再对每个候选跑 **cost model** 比价。

#### ① 候选集合（`ncclSymkMask`，sym_kernels.cc L540）

```text
kmask = kernelMask_coll(AllReduce) & kernelMask_user()   # 用户 NCCL_SYM_KERNEL 可强制
# 架构/能力过滤：
if !hasLsaMultimem:              kmask &= ~(STMC | LDMC)  # 多播 kernel（NVLS + lsa nRanks>2 + 非 cross-clique）
if !hasLDMC(ty, red):            kmask &= ~LDMC           # f32/f64 仅 Sum/SumPostDiv；i32/u32/i64/u64/f16/bf16 另有 MinMax
if nBusBytes >= 2GB:             kmask &= ~kernelMask_LL  # LL 用 32bit 计数（AllReduce 时 nBusBytes = 1×nBytes）
if !(compCap>=100 && SYM_TMA):   kmask &= ~kernelMask_Tma # TMA 仅 sm_100+ 且 NCCL_SYM_TMA_ENABLE
if lsa nRanks == nRanks:         kmask &= ~kernelMask_Gin # 单节点无 GIN
```

随后 `ncclSymkPickKernel`（L599）再叠加两个约束：

```text
if nWorks > 1: kmask &= ~kernelMask_LL                 # LL kernel 不支持分组
if AllReduce 且 winRegType != SendRegRecvReg: kmask &= kernelMask_LL  # buffer 未全部注册只能走 LL
```

#### ② 成本模型（`queryModel_lsa`，L338）

核心三件套（源码原样）：

```text
softmin(x, ceiling, softness) = ceiling − softness·log1p((exp(ceiling/softness)−1)·exp(−x/softness))
softplus(x, softness)          = x,                      若 x/softness ≥ 100
                               = softness·log1p(exp(x/softness))
model(busBytes, baseLat, nBlocks, smBw, busMultiplier, peakBw):
    bw  = softmin(nBlocks·smBw·busMultiplier, peakBw, smBw)
    return baseLat + softplus(busBytes/bw − 1, 1)
```

含义：带宽随 block 数线性上涨（每块贡献 smBw）并 softmin 平滑封顶到 peakBw；传输项 `busBytes/bw` 用 softplus 抹平小消息折角（x<1µs 时渐进趋零，最小仍有 ≈0.31µs 余量）；`baseLat` 是固定启动延迟。

**参数表**（`queryModel_lsa`，Hopper 列；Blackwell 括号内）：

| kernel | busBytes（字节） | busMultiplier | baseLat | smBw | peakBw | nMaxBlocks |
| --- | --- | --- | --- | --- | --- | --- |
| AGxLL_R | `nRanks×nBytes×9`（LL_BusFactor） | 1 | 4.5µs（LL） | 65GB/s（AR） | 320GB/s | min(maxCTAs, 64) |
| AGxLLMC_R | 同 AGxLL_R | 1.1（刻意压过非 MC） | 4.5µs | 65GB/s | 320GB/s | 同左 |
| RSxLD_AGxST | `2×nBytes×(nRanks−1)/nRanks` | 1 | 7.8µs | 65GB/s | 320GB/s | 同左 |
| RSxTmaLD_AGxTmaST | 同 RSxLD_AGxST | 1 | 19.5µs（Blackwell 非 LL 系） | 55GB/s | 600GB/s | 同左（仅 sm_100） |
| RSxLDMC_AGxSTMC | `nBytes/nRanks + nBytes` | nRanks | 7.8µs | 65GB/s | 480GB/s | `ceil(16/nRanks)`（Hopper） |

单位说明：`GBps = (1<<30)/1e6 = 1073.74`（字节/µs，即 GiB/s 换算），`busBytes/bw` 直接得 µs。`LL_BusFactor=9` 是经验系数：LL 槽 16B 只装 8B 数据（线上 2×）+ 指令碎 + 轮询 + 无 unroll 的时间折算。

#### ③ block 数（CTA）与最终比价

```text
nMaxBlocks = min(maxCTAs, ncclSymkMaxBlocks=64)   # MC 变体再压到 ceil(16/nRanks)
nMinBlocks = minCTAs（默认 CTA 策略下取 1）

# 1) 先用 nMaxBlocks 算参考时间
timeMax = model(busBytes, baseLat, nMaxBlocks, smBw, busMultiplier, peakBw)
# 2) 从 nMinBlocks 向上找"最少的 block 数"：其时间 ≤ 1.025×timeMax
for bn in [nMinBlocks, nMaxBlocks):
    if model(busBytes, baseLat, bn, ...) ≤ 1.025×timeMax:  nBlocks = bn; break
# 3) 横向比价：每个候选 kernel 用"带 SM 惩罚"的估计时间
score = kTime × (1 + 2.5% × kBlocks)              # SM 惩罚：通信少占 SM，留给计算
选 score 最小的 kernel（严格 <，同分取 mask 中先枚举者）
```

> 结论性规律：小消息 → LL 系（baseLat 4.5µs 占优）；大消息 → 2-Stage 系（busBytes 小、带宽利用率高）；多播可用时 MC 变体以更小 busBytes/更高 peakBw 胜出；TMA 只在 Blackwell 且开启 `NCCL_SYM_TMA_ENABLE` 时进入候选。

### 4.4 建模算例：8 rank，4KB~64MB 两倍递增

**假设**：Hopper（sm90）、单节点 8 卡 NVLink、NVLS 支持（`hasLsaMultimem=true`）、f32 Sum、send/recv buffer 均注册、`nWorks=1`、默认 CTA 策略（minCTAs=1、maxCTAs=64）、无 `NCCL_SYM_KERNEL/SYM_CTAS` 强制。TMA 变体在 sm90 被 mask 掉，不参与。

逐档跑 `queryModel_lsa + ncclSymkPickKernel`（格子格式：`估计时间 µs / block 数`）：

| 消息大小 | AGxLL_R | AGxLLMC_R | RSxLD_AGxST | RSxLDMC_AGxSTMC | **选中 kernel** | **CTA** |
| --- | --- | --- | --- | --- | --- | --- |
| 4KB | 5.19 / 5 | 5.09 / 5 | 8.14 / 1 | 8.12 / 1 | AGxLLMC_R | 5 |
| 8KB | 5.69 / 6 | 5.39 / 6 | 8.17 / 1 | 8.12 / 1 | AGxLLMC_R | 6 |
| 16KB | 7.09 / 7 | 6.18 / 7 | 8.24 / 1 | 8.12 / 1 | AGxLLMC_R | 7 |
| 32KB | 10.54 / 7 | 8.24 / 8 | 8.24 / 2 | 8.13 / 1 | RSxLDMC_AGxSTMC | 1 |
| 64KB | 17.57 / 7 | 12.93 / 8 | 8.42 / 2 | 8.16 / 1 | RSxLDMC_AGxSTMC | 1 |
| 128KB | 31.64 / 7 | 22.01 / 9 | 8.44 / 4 | 8.20 / 1 | RSxLDMC_AGxSTMC | 1 |
| 256KB | 59.77 / 7 | 40.51 / 9 | 8.80 / 5 | 8.32 / 1 | RSxLDMC_AGxSTMC | 1 |
| 512KB | 116.0 / 7 | 77.5 / 9 | 9.79 / 6 | 8.61 / 1 | RSxLDMC_AGxSTMC | 1 |
| 1MB | 228.6 / 7 | 151.5 / 9 | 12.28 / 7 | 9.45 / 1 | RSxLDMC_AGxSTMC | 1 |
| 2MB | 453.7 / 7 | 299.6 / 9 | 17.74 / 7 | 11.68 / 1 | RSxLDMC_AGxSTMC | 1 |
| 4MB | 903.9 / 7 | 595.7 / 9 | 28.68 / 7 | 15.96 / 2 | RSxLDMC_AGxSTMC | 2 |
| 8MB | 1804 / 7 | 1188 / 9 | 50.57 / 7 | 25.11 / 2 | RSxLDMC_AGxSTMC | 2 |
| 16MB | 3605 / 7 | 2372 / 9 | 94.33 / 7 | 43.42 / 2 | RSxLDMC_AGxSTMC | 2 |
| 32MB | 7206 / 7 | 4741 / 9 | 181.9 / 7 | 80.04 / 2 | RSxLDMC_AGxSTMC | 2 |
| 64MB | 14409 / 7 | 9478 / 9 | 356.9 / 7 | 153.3 / 2 | RSxLDMC_AGxSTMC | 2 |

**解读**：

1. **≤16KB：LL 系（AGxLLMC_R）**。baseLat 4.5µs 压过 2-Stage 的 7.8µs，传输项还远未追上；MC 版靠 `busMultiplier=1.1` 在带宽未饱和时略占优（4KB 时 5.09 vs 5.19µs）。CTA 5~7 个是"102.5% 容差内最少 block"——小消息下 1 个 block 会差 2~4µs，不值得省。
2. **≥32KB：RSxLDMC_AGxSTMC**。切换点由 busBytes 决定：LL 系每字节要过 `nRanks×9=72×`，2-Stage 只要 `2(n−1)/n=1.75×`，MC 更只有 `1/n+1=1.125×` 且 peakBw 480GB/s。32KB 起 LDMC 的估计时间反超。
3. **CTA 数规律**：2-Stage 系 32KB~2MB 用 1 个 block（1 块即可进入 102.5% 容差）；4MB 起需要 2 个（LDMC 的 nMaxBlocks 上限就是 `ceil(16/8)=2`）；LL 系始终 7~9 个。若 maxCTAs 更小，block 数会被压更低、估计时间略升。
4. **灵敏度**：若无 NVLS（`hasLsaMultimem=false`），MC 变体全部移出 mask，≤16KB 由 AGxLL_R 当选、≥32KB 由 RSxLD_AGxST 当选（每档约 +0.3~3µs）；若 buffer 未注册，整个 mask 只剩 LL 系。
5. **这些是"相对比价"用的估计值**，绝对数值（尤其 baseLat）按架构标定，实测应以插桩为准（见 5.3/6.4）。

---

## 5. Kernel 一：AGxLL_R（AllReduce_AGxLL_R）

### 5.1 是什么

one-shot AllReduce：每卡把自己的分片经 **LL slot buffer** 广播给所有 peer，收齐后**本地归约**，全程**无跨 rank barrier**，同步靠数据里的 epoch 标签。

### 5.2 完整执行流程

#### ① 入口与资源

```text
ncclSymkRun_AllReduce_AGxLL_R
→ ncclSymkRun_AllReduce_AGxLL_R_impl(args, multimem=false)
  → ncclSymkArgsHandler handler{args}
  → ncclLLA2ASession<ncclCoopCta> lla2a(
        ncclCoopCta(), comm, ncclTeamLsa(comm), handler.lsaLLA2A,
        blockIdx.x, ncclSymkMaxThreads, multimem, comm.lsaMultimem)
  → handler.singleWork<T>(...)   # 单 work，整个 kernel 处理一段连续数据
```

- **LL slot buffer**（对称资源缓冲）：每 block = 1 个 flag 字 + 2×nSlots 槽；每槽 16B = 8B 数据（x,z）+ 8B epoch 标签（y,w）；`nSlots = nRanks × 512`（`ncclSymkMaxThreads=512`，8 rank 时 4096 槽）。
- **双缓冲**：`slotsOffset = 1 + (epoch&1) × nSlots`，epoch 奇偶交替使用两个半区。
- **epoch 起点**：会话开始 `epoch = flag + 2`，避免复用上一会话在途数据。

#### ② 线程映射

- `t = threadIdx.x`，`tn = ncclSymkMaxThreads (512)`；
- `nPacks = divUp(nElts, EltPerPack)`，`EltPerPack = 8/sizeof(T)`（float32 时一个 pack 装 2 个元素）；
- 若 `packAligned`（8B 对齐）走快路径；否则逐元素路径；
- 每轮：`nIterPacks = min(nPacks, tn)`，线程 `t` 负责 pack `t`，**slot 编号 = nIterPacks × rank + t**（每个 rank 占据连续 `nIterPacks` 个槽，避免冲突）。

#### ③ 每 epoch 五步（源码 `all_reduce.cuh` L507-584 + `ll_a2a__funcs.h`）

```text
while (0 < nPacks) {
  if (t < nPacks) {
    Pack inp = loadPack<Pack>(input, t, nPacks);            // ① 读本地 input 8B
    lla2a.bcast(nIterPacks*rank + t, inp);                  // ② 写所有 peer 的槽
    AccPack out = lla2a.recvReduce<8>(                      // ③ 轮询自己的槽 + 归约
        t, nRanks, nIterPacks, eltToAcc, reduce);
    storePack(output, t, nPacks, cast<Acc,T>(out));         // ④ 写回本地 output
  }
  lla2a.endEpoch(cta);                                      // ⑤ CTA 内同步，翻 epoch
  input  += tn*EltPerPack;  output += tn*EltPerPack;  nPacks -= tn;
}
```

逐步说明：

1. **loadPack**：本地 input 读 8B 进寄存器（float32 是 2 元素，可能拆 2×4B）。
2. **bcast**：`st.relaxed.sys.v4.u32` 把 `{数据, epoch}` 写到**所有 peer** 的槽；从自己开始按环序展开（8 个 peer 一批 unroll）；MC 变体写 multimem 地址，一条多播 store。落点是 peer 的 **L2**（`.sys` 系统作用域，不赖在发送方缓存）。
3. **recvReduce**：轮询本地槽直到 `y == epoch && w == epoch`（同一 epoch 写两处，双标签防撕裂），取 nRanks 个 8B 数据 cast 到累加类型（Acc）后 `applyReduce`；`recvUnrolled<8>` 一次批量加载 8 个槽再检查标签。**第一轮看不齐是正常协议行为**。
4. **storePack**：把归约结果 cast 回 T，写回本地 output。
5. **endEpoch**：`__syncthreads` 对齐本 CTA 线程的 epoch；`epoch += (epoch == -1u) ? 3 : 1`；`slotsOffset` 翻半区；epoch 回绕时先同步再整块清零。

#### ④ 同步模型

- **数据即同步**：跨 rank 无 barrier，收齐 = 等到 peer 的 bcast 写完了自己的槽；
- **快 rank 最多领先 1 个 epoch**，且该余量是**依赖链保证**的：写 E 前必完成 recvReduce(E−1)，peer 发 E−1 前必已消费 E−2 → 写某半区时无人再读它；
- **endEpoch 只做 CTA 内同步**，慢 rank 不会拖住快 rank；
- 完成边界：会话结束时 flag 更新为 `epoch−2`，供下次会话作为起点。

### 5.3 理论值 vs 实测值（预留）

> 以下表格待后续提供实测数据后回填。理论值按 cost model（`queryModel_lsa`，Hopper / 8 rank）给出。

**指标定义**（与已有 AGxLL_R 分阶段插桩口径一致，见 [[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]）：

- `load_done`：loadPack 完成
- `bcast_sys_fenced`：bcast 全部发出并 fence
- `recvReduce_done`：所有 epoch 收齐并归约完成
- `store_sys_fenced`：storePack 全部落盘并 fence
- `epoch_sync`：endEpoch 完成

| 指标 | 理论值（cost model，8 rank） | 实测值 | 备注 |
| --- | --- | --- | --- |
| 总延迟 @4KB | 5.19µs（AGxLL_R）/ 5.09µs（AGxLLMC_R） | TBD | 含一次会话全部 epoch |
| 总延迟 @8KB | 5.69 / 5.39µs | TBD | |
| 总延迟 @16KB | 7.09 / 6.18µs | TBD | |
| 总延迟 @32KB | 10.54 / 8.24µs | TBD | 32KB 起模型切到 2-Stage |
| 总延迟 @64KB | 17.57 / 12.93µs | TBD | |
| loadPack 阶段 | TBD | TBD | |
| bcast 阶段（含 fence） | TBD | TBD | |
| recvReduce 阶段（含轮询） | TBD | TBD | |
| storePack 阶段（含 fence） | TBD | TBD | |
| endEpoch / epoch_sync | TBD | TBD | |
| 单 epoch 时间 | TBD | TBD | |
| polling round 数（recvReduce） | TBD | TBD | 首轮看不齐为正常 |
| 有效带宽（busBytes/time） | TBD | TBD | busBytes = nRanks×nBytes×9 |
| 消息大小扫描（1B~64KB） | 见 4.4 表 | TBD | 待补数据 |
| rank 数扫描（2/4/8） | TBD | TBD | 待补数据 |

---

## 6. Kernel 二：RSxLD_AGxST（AllReduce_RSxLD_AGxST）

### 6.1 是什么

two-shot AllReduce（2-Stage）：**RS by Load + AG by Store**。每个 owner rank 通过远端 load 读取所有 rank 的同一分片并归约，再通过远端 store 把结果分片写到所有 rank 的 output；两个逻辑阶段在每个分片上**紧邻执行**，不是两个独立 kernel。

### 6.2 使用条件与选型

- 前置门禁同 4.2；与 AGxLL_R 的关键差异：**要求 send/recv buffer 都注册**（`winRegType == SendRegRecvReg`），否则只剩 LL kernel；
- 选型 busBytes = `2 × nBytes × (nRanks−1)/nRanks`（与 Ring 相同），baseLat 7.8µs（非 LL，Hopper）；
- 大消息下总线利用率高，是小消息 LL kernel 的"长大了"的版本。

### 6.3 完整执行流程

```text
ncclSymkRun_AllReduce_RSxLD_AGxST
→ ncclSymkRun_AllReduce_RSxLD_AGxST_impl<Red, T, EnableTma=false>
  → ncclSymkArgsHandler handler{args}
  → ncclLsaBarrierSession<ncclCoopCta> bar{..., blockIdx.x}
  → bar.arrive(relaxed)                       # 预取与 barrier 等待重叠
  → handler.forEachWork<T>
      → gt = flattenIx(lane, WARP_SIZE, rank, nRanks, block, nBlocks, warp, warpsPerBlock)
      → gtn = nRanks × nBlocks × blockDim.x   # 线程按 rank 再按 block 交错
      → allreduce<Red, T, false>
          → allreduceDeep(...)                # 对齐后的大块主路径（16B/4B pack）
          → allreduceEnds(...)                # 前缀/后缀/剩余元素
  → bar.sync(release)
```

`allreduceDeep` 主循环（源码 L18-215）：

```text
每个线程负责输入分片 inpPacks；
acc0 = 读自己的分片（peerPtr(world, rank)）；
for r = rank+1, rank+2, ...（环序，UnrollPeers 批量）:
    tmp = 读 peer r 的同一分片（peerPtr(world, r)）；
    acc1 = reduce(acc0, tmp)                  # 远端 load + 寄存器归约
循环内再按 dr 继续收剩余 peer（partial 处理 nRanks 非倍数）；
得到最终 acc1 后：
for r = rank, rank+1, ...（环序）:
    outPacks.peerPtr(world, r) = acc1         # 远端 store 写到所有 rank 的 output
```

- **读**：`inpPacks.peerPtr(world, r)[u*WARP_SIZE]` 直读 peer 对称内存（`ld.relaxed.sys` 语义，普通 load）；
- **写**：`outPacks.peerPtr(world, r)` 直写所有 peer 的 output；
- **同步**：跨 rank 用 **LSA barrier**（`ncclLsaBarrierSession`，按 `blockIdx.x` 对齐不同 rank 的对应 CTA），不是数据即同步；
- **对齐**：按 `nPreBytes`（16B 对齐余量）分主路径 + `allreduceEnds` 处理头尾；
- **线程交错**：`flattenIx` 把 warp 按 rank 再按 block 全局编号，保证同一时刻各 rank 的线程处理同一分片，load/store 均匀打散到各 peer。

### 6.4 理论值 vs 实测值（预留）

| 指标 | 理论值（cost model，8 rank） | 实测值 | 备注 |
| --- | --- | --- | --- |
| 总延迟 @128KB | 8.44µs（RSxLD）/ 8.20µs（LDMC） | TBD | |
| 总延迟 @512KB | 9.79 / 8.61µs | TBD | |
| 总延迟 @1MB | 12.28 / 9.45µs | TBD | |
| 总延迟 @4MB | 28.68 / 15.96µs | TBD | LDMC 4MB 起 2 CTA |
| 总延迟 @16MB | 94.33 / 43.42µs | TBD | |
| 总延迟 @64MB | 356.9 / 153.3µs | TBD | |
| RS 阶段（远端 load + 归约） | TBD | TBD | |
| AG 阶段（远端 store） | TBD | TBD | |
| LSA barrier 开销 | TBD | TBD | |
| 单分片处理时间 | TBD | TBD | |
| 有效带宽（busBytes/time） | TBD | TBD | busBytes = 2(n−1)/n×N |
| 消息大小扫描（64KB~512MB） | 见 4.4 表 | TBD | 待补数据 |
| 与 AGxLL_R 的交叉点（延迟曲线交点） | ≈16~32KB（8 rank） | TBD | 模型切换点 |

---

## 7. AGxLL_R vs RSxLD_AGxST 对比

| 维度 | AGxLL_R | RSxLD_AGxST |
| --- | --- | --- |
| 骨架 | 1-Stage（one-shot） | 2-Stage（two-shot：RS+AG） |
| 通信量 | `nRanks × nBytes × 9`（LL 代价） | `2(n−1)/n × N`（与 Ring 同） |
| 步数（跨 rank 同步点） | 每 epoch 一次 all-to-all，无 barrier | 每个分片读齐所有 peer + 写齐所有 peer |
| 同步机制 | 数据内 epoch 标签轮询 | LSA barrier（跨 rank CTA） |
| 传输 | `st.relaxed.sys.v4` 写 peer L2 | 普通 ld/st 直读直写 peer 对称内存 |
| 消息适配 | 小消息（baseLat 4.5µs） | 中大消息（baseLat 7.8µs） |
| buffer 要求 | 注册或 `NCCL_SYM_NOWIN_ENABLE`，`nWorks==1` | 必须 send/recv 都注册 |
| 归约位置 | 收齐后在本地做 | 在读数据时边读边归约（owner 负责分片） |

---

## 8. 兄弟 kernel 补充

- **AGxLLMC_R**：AGxLL_R 的 bcast 换成一条 `multimem` 多播 store（`bufmc`），写一次触达所有 peer；选型时 busMultiplier=1.1 刻意压过非 MC 版。
- **RSxTmaLD_AGxTmaST**：RSxLD_AGxST 的 sm_100 版，LD/ST 换 TMA（`memcpy_async_tx` / `cp_async_bulk`），经 smem 中转，Unroll 4→8，异步拷贝与归约重叠。
- **RSxLDMC_AGxSTMC**：multimem 版，`applyLoadMultimem` 一次读所有 peer（硬件求和）、`multimem_st_global` 一次写所有 peer；busBytes = `N/n + N`，peakBw 480GB/s（Hopper）。

---

## 9. 术语表

| 术语 | 含义 |
| --- | --- |
| LSA | Load/Store Accessible：对称窗口扁平 VA，device 普通 ld/st 访问 peer |
| Symmetric Memory | 集体注册、统一 VA、同 buffer 各 rank 偏移一致的显存体系 |
| LSA team | LSA 域：连续 rank、各节点 GPU 数相等的集合 |
| ncclSymPtr | `{window, offset}` 指针抽象，四种映射 localPtr/lsaPtr/peerPtr/multimemPtr |
| LSA barrier | 跨 rank CTA barrier（unicast / multimem 双模式） |
| LLA2A | Low-Latency All-to-All 原语，AGxLL_R 的底座（bcast / recvReduce / endEpoch） |
| LL 协议 | 8B 数据 + 8B epoch 打包 16B，数据即同步、无 barrier |
| winRegType | 对称窗口注册类型（send/recv 是否都注册） |
| busBytes / busMultiplier | 成本模型中"经过瓶颈的数据量"与乘数 |
| LL_BusFactor=9 | LL 模型经验系数（线上 2× + 处理/轮询折算） |
| one-shot / two-shot | 1-Stage / 2-Stage 的别名 |

---

## 10. 来源追溯

- 源码（只读核对，NCCL 2.30.7）：
  - `src/device/symmetric/all_reduce.cuh`（AGxLL_R L507-584、RSxLD_AGxST L394-430、allreduceDeep L18-215）
  - `src/include/nccl_device/impl/ll_a2a__funcs.h`（bcast / recvUnrolled / recvReduce / endEpoch）
  - `src/sym_kernels.cc`（queryModel_lsa、ncclSymkPickKernel、ncclSymkAvailable）
  - `src/scheduler/symmetric_sched.cc`（ncclMakeSymmetricTaskList、needFallback 逻辑）
- 知识库卡片：
  - [[wiki/concepts/通信/NCCL Device API]]
  - [[wiki/concepts/通信/LSA 与 Multimem 寻址与同步]]
  - [[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
  - [[wiki/concepts/通信/AGxLL_R 内核数据流]]
  - [[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]
  - [[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
  - [[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]
  - [[wiki/concepts/通信/NCCL 代价模型]]

---

## 附：待回填清单（实测数据）

- [ ] AGxLL_R：各阶段耗时 / polling round / 消息大小与 rank 数扫描
- [ ] RSxLD_AGxST：RS/AG 分阶段耗时 / barrier 开销 / 消息大小扫描
- [ ] 两 kernel 的延迟交叉点（选型切换点）实测
- [ ] 4.4 算例中模型估计值与实测的偏差（验证 baseLat/smBw/peakBw 标定）
- [ ] （可选）AGxLLMC_R / RSxTmaLD_AGxTmaST / RSxLDMC 对照
