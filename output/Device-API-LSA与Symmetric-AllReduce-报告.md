---
title: NCCL Device API 与 LSA —— AllReduce Symmetric Kernel 深度报告
tags: [AI-Infra, 通信, NCCL, Device-API, LSA, Symmetric-Kernel, AGxLL_R, RSxLD_AGxST, 报告]
status: active
last_reviewed: 2026-09-14
source_version: NCCL 2.30.7（~/Code/nccl，nccl4py-v0.3.1）
---

# NCCL Device API 与 LSA：AllReduce Symmetric Kernel 深度报告

> 基于本机 NCCL 2.30.7 源码只读核对（`src/device/symmetric/all_reduce.cuh`、`src/sym_kernels.cc`、`src/scheduler/symmetric_sched.cc`、`src/include/nccl_device/impl/ll_a2a__funcs.h` 等），与知识库卡片交叉引用。
> 实测数据部分**预留占位**，待后续提供数据后回填。
> 2026-09-14 增补：依据 [[raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new]] 追加 H20 8-rank 实测、基础/部署模型修正和交互图表；原有正文与历史理论表保留，便于对照。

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

### 4.3 Host 如何选型：成本模型详解（`ncclSymkPickKernel`）

选型分两步：第一步确定**候选集合**（哪些 kernel 有资格），第二步用**成本模型**给每个候选估一个时间、再按 SM 占用修正，取最小者。成本模型本身只有一个总公式，下面先给公式，再逐项拆解"成本有哪几项、每项由什么组成、受什么影响"。

#### 4.3.1 总公式

设消息大小 N（字节）、rank 数 n、候选 kernel k，估计时间：

**T_k(N) = L_k + S( B_k(N) / W_k(c_k) − 1 )**

其中每一项的含义：

| 符号 | 名称 | 一句话解释 |
| --- | --- | --- |
| L_k | 固定启动延迟（baseLat） | 与数据量无关的固定开销 |
| B_k(N) | 总线流量（busBytes） | 数据在瓶颈路径上被搬运的总字节数 |
| W_k(c) | 有效带宽 | 随 CTA 数 c 增长、被硬件封顶的实际带宽 |
| S(x) | 小消息修正（softplus） | 对"裸传输时间"的平滑修正 |
| c_k | CTA 数（block 数） | 该 kernel 实际使用的线程块数 |

两个辅助函数（源码原样，改成数学写法）：

- **softmin**（平滑的"取小"）：softmin(x, cap, σ) = cap − σ·ln( 1 + (e^(cap/σ) − 1)·e^(−x/σ) )
- **softplus**（平滑的"取正"）：S(x) = x（x ≥ 100 时），否则 S(x) = ln(1 + e^x)

**有效带宽**：W_k(c) = softmin( c · s_k · m_k , p_k , s_k )，其中 s_k 是单 CTA 的 SM 搬运带宽，m_k 是 busMultiplier，p_k 是架构带宽上限。

**最终选型**：k* = argmin_k  T_k(N) · (1 + 0.025 · c_k)

下面把公式里的每一项拆开讲。

---

#### 4.3.2 成本第一项：固定启动延迟 L_k

公式：L_k = 4.5µs（LL 系）/ 7.8µs（非 LL 系）——Hopper；Blackwell 更高：LL 系 AllReduce 11µs、非 LL 系 19.5µs（LL 的 AllGather 类 8.5µs）。

- **是什么**：与消息大小完全无关的固定开销，对应 kernel 启动、会话（session）建立、第一轮同步/轮询就绪的时间。
- **由什么组成**：kernel 启动 + 资源会话初始化 + 首个同步点（LL 系是"写第一槽并等标签"，非 LL 系是"等 LSA barrier 集合"）。
- **影响因素**：
  1. **协议族**：LL 系为什么低？LL"数据即同步"，没有跨 rank barrier，少一个等待回合；非 LL 系要先等所有 rank 的 CTA 到齐（LSA barrier）才开始干活，启动成本更高。
  2. **架构代际**：Blackwell 的硬件延迟标定整体更大，所以 L 抬高一倍以上。
  3. **kernel 类别**：同为 LL 系，AllGather 类（8.5µs）比 AllReduce 类（11µs）低，因为归约 kernel 的累加/标签检查逻辑更重。
- **对选型的影响**：消息越小，L 占估计时间的比重越大 → 小消息天然偏向 L 小的 LL 系。

---

#### 4.3.3 成本第二项：总线流量 B_k(N)

公式：B_k(N) = N · α_k(n)，其中 α_k 是"每 1 字节用户数据要经过瓶颈几次"。

各 kernel 的 α_k（含 8 rank 时的数值与拆解）：

| kernel | α_k 表达式 | 8 rank | 这个"几次"是怎么来的 |
| --- | --- | --- | --- |
| AGxLL_R | n × 9 | 72 | 每个 rank 的数据要复制给全部 n 个 rank（n 份，来自 nRanks×nBytes）；每份在 LL 路径上再乘折算系数 9 |
| AGxLLMC_R | n × 9 | 72 | 同上（多播只改变"一条指令写多个 peer"，流量模型里仍按 n×9 计，便宜在带宽项） |
| RSxLD_AGxST | 2(n−1)/n | 1.75 | 每个字节被 owner 读一次（RS）+ 写一次（AG）= 2 次，均摊到 n 个 owner 头上 ×(n−1)/n；与 Ring 相同 |
| RSxTmaLD_AGxTmaST | 2(n−1)/n | 1.75 | 同上 |
| RSxLDMC_AGxSTMC | 1/n + 1 | 1.125 | 多播读：一条指令当 n 份读，摊到每个 owner 只有 1/n；多播写：一次写所有 peer，贡献 1 |

其中 AGxLL 的折算系数 **9（LL_BusFactor）** 要拆开看：9 = 2（线上冗余）× 4.5（处理折算）。

- **2** 是实打实的字节膨胀：LL 槽 16B 只装 8B 数据，另一半是 epoch 标签——每传 8B 用户数据，线上实际走 16B。
- **4.5** 是"等效"折算：LL kernel 没有 unroll、指令碎、还要轮询标签，同样的字节数比 SIMPLE 路径慢约 4.5 倍，所以按 4.5 倍流量计入。
- 因此 B 是**等效流量**，不是真实搬了多少字节——模型用它来对比 kernel 之间的传输时间量级。

- **影响因素**：
  1. **算法拓扑**：one-shot（AGxLL）α 大、two-shot（RS+AG）α 小、多播 α 趋近 1——这是大消息切换 kernel 的根本原因。
  2. **rank 数 n**：AGxLL 的 α 随 n 线性涨；two-shot 随 n 趋近 2；多播随 n 趋近 1。
  3. **LL 打包效率**：16B/8B 的浪费，已折算进 9。
- **对选型的影响**：消息越大，B 的差异越主导 → 大消息必然选 α 小的 two-shot/MC 系。

---

#### 4.3.4 成本第三项：有效带宽 W_k(c)

公式：W_k(c) = softmin( c · s_k · m_k , p_k , s_k )

参数（Hopper；Blackwell 括号内）：

| 参数 | 取值 | 含义 |
| --- | --- | --- |
| c | 1 ~ min(maxCTAs, 64)；MC 变体上限 ⌈16/n⌉ | CTA 数 |
| s_k（smBw） | AllReduce 65 GB/s（55）；其他 44 GB/s | 单个 CTA 的 SM 搬运带宽 |
| m_k（busMultiplier） | AGxLLMC_R=1.1；RSxLDMC=n（8）；其余=1 | 多播对单 CTA 搬运能力的放大 |
| p_k（peakBw） | 非 MC 320 GB/s（600）；MC 480 GB/s（1000） | 硬件聚合带宽上限 |

- **是什么**：通信数据经过 SM 的 load/store 指令搬运时，实际能用的带宽。每多一个 CTA，就多一份"线程发 load/store"的能力，所以带宽随 c **线性增长**；但硬件（NVLink / 多播聚合）有物理上限，必须封顶。
- **softmin 在干什么**：如果直接用 min(c·s·m, p)，带宽曲线在"刚好到峰值"那点有个硬折角——消息量扫过这个点时，选型可能先选 A、再跳 B、又跳回 A（抖动）。softmin 把折角磨圆，让切换渐进、可预测。
- **影响因素**：
  1. **CTA 数 c**：越多带宽越高，但受 4.3.6 的规则限制（够用就好）。
  2. **smBw s**：取决于"是不是 AllReduce"（65 vs 44）和架构代际（Blackwell 55）。注意它标定的是 **SM 的搬运能力**，不是 NVLink 带宽——模型把"数据进出 SM"当作瓶颈路径来建模。
  3. **busMultiplier m**：多播一条指令当 n 条用，等效放大单 CTA 搬运能力。RSxLDMC 的 m=n 是"物理真实"（一次多播读 = n 份）；AGxLLMC_R 的 m=1.1 是**刻意调参**——让 MC 版在带宽未饱和时刚好比非 MC 版便宜一点，否则没人会选它。
  4. **peakBw p**：多播走 NVSwitch 聚合，硬件上限更高，所以 p 更大。
- **对选型的影响**：CTA 不足时带宽是短板；CTA 够了之后被 p 封顶，此时比的就是 B 和 L。

---

#### 4.3.5 成本第四项：小消息修正 S(x)

公式：S(x) = ln(1 + e^x)，其中 x = B_k(N) / W_k(c_k) − 1（单位 µs）。

- x ≥ 0（大消息，裸传输时间 ≥ 1µs）：S(x) ≈ x，传输项 ≈ B/W − 1，**线性增长**；
- x < 0（小消息，裸传输时间 < 1µs）：S(x) ≈ e^x → 0，但**最小不会归零**：x = −1 时 S = ln(1+e⁻¹) ≈ 0.31µs。

- **是什么**：对"裸传输时间 B/W"的修正。直接写 B/W 的话，消息极小时传输项趋近 0，但实际最少也要一个"往返/轮询粒度"（数据要到对端、标签要被读到），不可能为 0。
- **为什么减 1**：让 B/W 在 1µs 附近才开始"计费"——可以把 1µs 理解为单次传输的最小粒度；小于它的传输时间被压成常数托底，大于它才线性涨。
- **为什么用 softplus 而不是 max(0, x)**：max 在 0 处有个硬折角，同样会引起选型抖动；softplus 是它的平滑近似（x 大时趋近 x，x 很负时趋近 e^x）。
- **影响因素**：只有 B/W 与 1µs 的相对大小。大消息时该项主导并线性增长；小消息时它退化为常数。

---

#### 4.3.6 成本第五项：CTA 数 c_k 的确定

规则（两步）：

1. 先取上限：c_max = min(maxCTAs, 64)；MC 变体再压到 c_max = ⌈16/n⌉（Hopper 上 8 rank 就是 2）。
2. 用 c_max 算出"峰值参考时间" T(c_max)，然后从 c = 1 往上找**最小的 c**，满足 T_k(c) ≤ 1.025 × T_k(c_max)（102.5% 容差）。

- **是什么**：先假设用满 CTA，再往回找"少用几个 CTA 也不损失性能"——损失不超过 2.5% 就接受。
- **为什么这样定**：带宽随 CTA 增加但边际收益递减；多占 SM 会挤掉同 GPU 上的计算 kernel，所以"够用就好"。
- **影响因素**：
  1. **maxCTAs**（用户配置）：上限越大，可选空间越大；
  2. **消息大小**：消息越大，需要的 CTA 越多（才能进入 102.5% 容差）；
  3. **MC 变体的 ⌈16/n⌉ 上限**：多播 kernel 的 CTA 被刻意限制，避免多播放大 + 过多 CTA 打爆资源。

---

#### 4.3.7 成本第六项：SM 占用惩罚与最终比价

公式：Score_k = T_k(N) × (1 + 0.025 × c_k)

- **是什么**：通信 kernel 每占一个 CTA，就给同 GPU 上的计算 kernel 少留一块 SM；每个 CTA 收 2.5% 的"占位税"。
- **影响因素**：c_k（该 kernel 实际 CTA 数）。两个 kernel 估计时间相近时，CTA 多的会被惩罚掉——这是"通信给计算让路"的显式表达。
- **最终选型**：k* = argmin_k Score_k（严格小于；同分时取候选集合中先枚举的 kernel，即 kernel id 更小的）。

---

#### 4.3.8 成本构成一图总结

```text
一次 AllReduce 的估计时间
= 启动延迟 L                       ← 协议族（LL/非 LL）× 架构代际
+ 传输时间 S(B/W − 1)              ← 总线流量 B = N × α(拓扑, rank数)
                                     ÷ 有效带宽 W = softmin(CTA×smBw×m, peakBw)
                                     （CTA 由 102.5% 容差规则决定）
比价时再加：SM 占用惩罚 = 2.5% × CTA
```

**候选集合（哪些 kernel 有资格）**：先按硬件能力过滤——多播 kernel 需要 NVLS + LSA 多播组（`hasLsaMultimem`）；LDMC 还受数据类型/归约操作限制（f32/f64 仅 Sum/SumPostDiv）；TMA 需要 sm_100 + `NCCL_SYM_TMA_ENABLE`；LL 系在数据量 ≥2GB 时被排除（32bit 计数）；单节点排除 GIN。再按任务约束过滤——`nWorks > 1` 排除 LL（不支持分组）；AllReduce 且 send/recv buffer 未全部注册时只留 LL 系。

> 结论性规律：小消息 → L 主导 → LL 系；大消息 → B/W 主导 → two-shot/MC 系；MC 系靠 α 小 + p 高 + 特殊 CTA 上限取胜；TMA 只在 Blackwell 且开启 `NCCL_SYM_TMA_ENABLE` 时进入候选。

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

#### 5.3.1 新增：AGxLL_R 实测与通信量修正

新增实测覆盖 4 B–64 MB，不区分 OOP/IP 时取两者算术平均。原模型在 16 KB 以后整体高估，根因不是单独的 `peakBw` 偏差，而是 `9 × nRanks × N` 把随数据量增长的工作量放大过多，并且没有显式表示实际 CTA 分片和有效数据 Warp。

对于 8 rank，按 LL 数据布局与实际发送方向，等效总线通信量改为：

$$
V_{AG}(N)=2(nRanks-1)N=14N
$$

这里 2 来自 8 B payload 对应 16 B LL record，`nRanks-1=7` 来自向其余 rank 广播；接收规约侧不能再重复计一次通信量。

单 CTA 受控测试中，数据量和有效 Warp 数同时增加，得到以下总线带宽：

| 数据量/rank | 有效数据 Warp | 总线带宽 |
| --- | ---: | ---: |
| 1 KB | 4 | 8.764 GB/s |
| 2 KB | 8 | 14.420 GB/s |
| 3 KB | 12 | 18.354 GB/s |
| 4 KB | 16 | 21.154 GB/s |

因此，21.154 GB/s 只能看作本组测试中“1 CTA、16 个有效数据 Warp”的测点，不能推广成恒定的单 CTA 带宽。基础模型可写成：

$$
\hat T_{AG}=L_{AG}+\frac{2(nRanks-1)N}{W_{AG,eff}(N,B_{launch},w)}
$$

交互图可调 `baseLat`、`peakBw` 和通信量系数，用于观察原模型与实测曲线的差异：

[单独打开 AGxLL_R 交互拟合](agxll-r-cost-model-fit.html)

<iframe src="./agxll-r-cost-model-fit.html" title="AGxLL_R Cost Model 交互拟合" width="100%" height="900" loading="lazy" style="border:1px solid #d0d7de;border-radius:8px"></iframe>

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

#### 6.4.1 新增：RSxLD_AGxST 路径、有效 Warp 与实测偏差

RS 原模型在 16 KB–8 MB 低估耗时。单独降低 `peakBw` 可以改变大消息斜率，却无法同时拟合 16 KB 以下和中间区间，因为实际执行并非一条统一带宽路径：

- `Deep16`：每 Warp 每轮覆盖 `32 × 4 × 16 = 2048 B` 逻辑数据；
- `Deep4`：每 Warp每轮覆盖 `32 × 4 × 4 = 512 B`；
- `Ends`：处理对齐前缀、尾部及不能进入 Deep 的剩余数据。

以 16 KB、8 rank、1 CTA 为例，Deep16 的最小完整处理量为 64 KB，因此实际进入 Deep4。全局需要 32 份 Warp 工作，均分到 8 rank 后，每 CTA 只有 4 个 Warp 真正承担数据。启动了 512 线程的 CTA，不代表 16 个 Warp 都能贡献数据带宽。

Ends-only 对照表明路径收益随消息量改变：16 KB、32 KB 全部走 Ends 时分别比正常 Deep4 路径低 17.5%、14.3%；而 1–8 MB 禁用 Deep 后明显变慢。Deep 路径同时存在小消息启动成本和大消息吞吐收益。

受控测试进一步显示带宽是 `(路径, CTA 数, 有效数据 Warp 数)` 的函数。以 1 CTA 为例：

| 有效数据 Warp/CTA | Ends | Deep4 | Deep16 |
| ---: | ---: | ---: | ---: |
| 4 | 4.92 GB/s | 6.82 GB/s | 10.11 GB/s |
| 8 | 9.78 GB/s | 13.55 GB/s | 19.82 GB/s |
| 16 | 19.19 GB/s | 26.56 GB/s | 37.62 GB/s |

因此基础模型按路径拆分：

$$
t_{data}=\sum_{p\in\{Deep16,Deep4,Ends\}}\frac{1.75S_p}{W_p(B,w_p)},\qquad
\hat T_{RS}=7.8+softplus(t_{data}-1,1)
$$

完整部署模型还会加入 Deep4/Deep16 启动项。交互图保留简单三参数形式，便于直观看到仅调整 `baseLat`、`peakBw` 和数据量系数时仍无法覆盖路径切换：

[单独打开 RSxLD_AGxST 交互拟合](rsxld-agxst-cost-model-fit.html)

<iframe src="./rsxld-agxst-cost-model-fit.html" title="RSxLD_AGxST Cost Model 交互拟合" width="100%" height="900" loading="lazy" style="border:1px solid #d0d7de;border-radius:8px"></iframe>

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

### 7.1 新增：全尺寸实测、建模与部署验证

下面的六曲线交互图统一展示自动选择、强制 AGxLL_R、强制 RSxLD_AGxST 三组实测与三组 NCCL 原始建模值。可点击图例任意组合，并切换数据范围和纵轴尺度。

[单独打开实测与理论六曲线图](nccl-allreduce-model-vs-measured.html)

<iframe src="./nccl-allreduce-model-vs-measured.html" title="NCCL AllReduce 实测与理论模型六曲线" width="100%" height="900" loading="lazy" style="border:1px solid #d0d7de;border-radius:8px"></iframe>

#### 7.1.1 从基础修正到部署模型

部署时不能只替换通信量，还要按 1 KB cell 划分得到实际 CTA、每 CTA 工作量和有效 Warp。AG 用最忙 CTA 的分片 `S_max`；RS 按三条路径计时并加入 Deep 启动项：

$$
T_{AG}=L_{AG}+softplus\left(\frac{14B S_{max}}{W(B)}-f,1\right)
$$

$$
T_{RS}=L_{RS}+a_4I_4+a_{16}I_{16}
+softplus\left(\sum_p\frac{1.75S_p}{W_p(B,w_p)}-1,1\right)
$$

参数由生产 Kernel 的多尺寸、多 CTA 校准数据联合拟合，冻结后在独立批次验证。这里的带宽、填充修正和启动成本是模型参数，并非独立硬件带宽测量。

#### 7.1.2 独立验证结果

| Kernel | 原模型/原配置 MAPE | 部署模型/相同原配置 | 部署模型/新配置 |
| --- | ---: | ---: | ---: |
| AGxLL_R | 45.41% | 3.65% | 6.68% |
| RSxLD_AGxST | 16.65% | 3.30% | 3.82% |

| 自动选择指标 | OOP | IP |
| --- | ---: | ---: |
| 24 个尺寸等权平均配对节省 | 7.40% | 7.24% |
| 32 KB 配对节省中位数 | 41.31% | 40.17% |
| 512 KB 配对节省中位数 | 33.09% | 33.38% |
| 最大配对中位数回退 | 128 B：2.78% | 128 B：2.98% |

- 32 KB：自动选择由 RS/2 CTA 改为 AG/11 CTA，OOP 中位数从 11.051 μs 降至 6.472 μs；收益同时来自 Kernel 和 CTA 选择。
- 512 KB：两版都选择 RS，但实际 CTA 从 6 增至 16，OOP 中位数从 20.050 μs 降至 13.460 μs；CTA 改变还自然改变了 Deep16/Deep4/Ends 的工作组成。
- 1 MB：新版 RS 将 CTA 从 7 降至 4，仍从 22.176 μs 降至 19.182 μs，说明 CTA 并非越多越快。

本轮只替换 host 侧时间模型与 CTA 搜索，设备端 Kernel 的 SASS 指令哈希保持一致。验证时间为 nccl-tests 外部摊销完成时间，包含 Kernel 执行及相邻间隔，不能直接等同于 CUPTI kernel duration 或设备内阶段打点。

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
  - [[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]]
- 新增专题材料：
  - [[raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new]]
  - [[wiki/summaries/摘要-AGxLL_R与RSxLD_AGxST专题分析-new]]
- 配套交互图表：
  - [NCCL AllReduce 实测与理论六曲线](nccl-allreduce-model-vs-measured.html)
  - [AGxLL_R Cost Model 交互拟合](agxll-r-cost-model-fit.html)
  - [RSxLD_AGxST Cost Model 交互拟合](rsxld-agxst-cost-model-fit.html)

---

## 附：待回填清单（实测数据）

- [ ] AGxLL_R：各阶段耗时 / polling round / 消息大小与 rank 数扫描
- [ ] RSxLD_AGxST：RS/AG 分阶段耗时 / barrier 开销 / 消息大小扫描
- [ ] 两 kernel 的延迟交叉点（选型切换点）实测
- [ ] 4.4 算例中模型估计值与实测的偏差（验证 baseLat/smBw/peakBw 标定）
- [ ] （可选）AGxLLMC_R / RSxTmaLD_AGxTmaST / RSxLDMC 对照
