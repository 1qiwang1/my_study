---
title: "AGxLL_R 与 RSxLD_AGxST 专题分析"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AGxLL_R%20%E4%B8%8E%20/#"
author:
  - "[[weicheng]]"
published:
created: 2026-09-02
description: "AGxLL_R 与 RSxLD_AGxST 专题分析"
tags:
  - "clippings"
ingested: true
---
本文面向 NCCL 2.30.7 symmetric AllReduce 路径，对 AGxLL\_R 与 RSxLD\_AGxST 两个 Kernel 的设备端执行流程和 cost model 进行拆解。本文中的“建模时间”均指 NCCL 在 Kernel 选择阶段计算的经验估计值，不等同于 CUDA Event、NCU 或 Kernel 内部打点得到的实测时间。

## 1\. 理论值

### 1.1 分析边界与基础时延参考

| 访问位置 | 周期范围 | 大致时间 |
| --- | --- | --- |
| Shared Memory | 25–35 cycles | **12.5~17.5 ns** |
| L1 Cache 命中 | 30–40 cycles | **15~20 ns** |
| near partition L2 命中 | 250–300 cycles | **125~150 ns** |
| far partition L2 命中 | 400–500 cycles | **200~250 ns** |
| GMEM 访问（L2 miss） | 600–750 cycles | **300~375 ns** |
| 访问对端 GMEM | 1600-2600 cycles | **800~1300 ns** |

## 1.2 AGxLL\_R 内部操作拆解

#### 1.2.1 AGxLL\_R 调用链

AGxLL\_R 的设备端入口为 ncclSymkRun\_AllReduce\_AGxLL\_R。主循环可以概括为：

ncclSymkRun\_AllReduce\_AGxLL\_R(...)  
\-> pre  
\-> loadPack() // input global memory -> register  
\-> lla2a.bcast(slot, inp) // register -> every rank's LLA2A slot  
\-> recvReduce() // poll local slots, load and reduce  
\-> storePack() // register -> output global memory  
\-> endEpoch() // CTA-local synchronization and slot reuse

这里的 pre 不是一次大块数据搬运，而是进入主数据路径之前的参数读取、地址与索引计算、session 构造以及 epoch/slot 状态准备。

#### 1.2.2 线程、CTA 与 epoch 映射

每个线程处理一个 8B 的 Pack。因此，一个 512-thread CTA 在完整 epoch 下最多处理：

512 threads x 8 B = 4096 B

这不等于 512 次彼此独立的 8B 内存事务。同一 warp 中连续线程的 global load/store 会由 GPU 合并成更少的内存请求。

#### 1.2.3 AGxLL\_R 数据流：软件与硬件视角

| 阶段 | 软件动作 | 数据位置变化 | 硬件含义 | 预估耗时（us） |
| --- | --- | --- | --- | --- |
| pre | 建立 LLA2ASession，计算索引、slot 和 epoch | 通常不搬运大块用户 payload | 参数读取、地址计算、寄存器操作和控制流 | **/** |
| load | loadPack\<Pack>((Pack\*)input, t, nPacks) | 本地用户 input → 线程寄存器 inp | 访问本地 global-memory 地址；可能命中 L2，也可能继续访问 HBM | **0.15~0.35** |
| bcast | lla2a.bcast(slot, inp) | 寄存器 → 每个 rank 对应的 LLA2A 接收 slot | 对 peer global-memory 映射执行 system-scope P2P stores，LL record 同时携带 payload 和 epoch | **0.8~1.3** |
| recvReduce | recvReduce(...) | 本 rank 的本地 LLA2A slots → 寄存器 out | 循环加载本地接收槽位，检查 epoch；数据齐备后进行寄存器规约 | **1** |
| store | storePack(...) | 规约结果寄存器 → 本地用户 output | 本地 global store，经 L2/显存系统推进 | **0.15~0.35** |
| endEpoch | 结束本 CTA 当前 epoch，推进状态并准备后续 slot | 通常不搬运用户 payload | CTA 内线程同步、epoch 推进和循环缓冲区复用控制 | **/** |

![1788146177118-253.svg+xml](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AGxLL_R%20%E4%B8%8E%20/WebHome/1788146177118-253.svg%2Bxml?width=286&height=274&rev=1.1)

#### 1.2.4 bcast、LL record 与 polling

LL record 把一个 8 B payload 编码到带双 epoch 字段的记录中，语义可概括为：

payloadLo | epoch | payloadHi | epoch

每个 rank 完成本地 Pack 加载后，把记录写入所有 rank 对应的接收 slot，然后进入 recvReduce。bcast() 返回表示当前线程已经执行完该段广播 store 指令路径，但不能单独证明所有对端 rank 已经读取到记录。

接收端轮询的是自己本地 LLA2A buffer 中、分别属于各发送 rank 的 slot。每轮加载记录并检查两个 epoch 字段；如果 epoch 不匹配，说明该 slot 仍不是本轮可消费的数据，于是继续 polling。第一次轮询看不到全部 rank 数据是正常情况。

因此 polling round 取决于 rank 间到达偏差、P2P store 的传播进度、warp 调度以及当时的互连和缓存状态。它是运行时观测量，不是 AGxLL\_R 的固定算法常数。若在循环内增加计数器，额外整数指令、寄存器占用和日志写回本身也会对被测循环产生扰动。

#### 1.2.5 endEpoch 与同步范围

endEpoch 主要负责：

1. 等待同一 CTA 内参与当前 epoch 的线程到达同步点；
2. 结束本轮 slot 的使用；
3. 推进 epoch 编号或循环 slot 状态；
4. 让该 CTA 继续处理它负责的下一个数据块。

这里的同步范围是单个 CTA，不是同一 rank 上所有 CTA 的同步，也不是 8 个 rank 之间的全局 barrier。不同 CTA 独立推进各自负责的 epoch；跨 rank 的数据就绪关系由 LL record 中的 epoch 检查建立。

## 1.3 RSxLD\_AGxST 内部操作拆解

#### 1.3.1 顶层调用链与数据路径分流

RSxLD\_AGxST 的设备端入口为 ncclSymkRun\_AllReduce\_RSxLD\_AGxST\_impl。allreduce() 不是单一的 RS→AG 数据循环，而是按照对齐、数据类型、消息量、rank 数和 CTA 数，把数据分给 allreduceDeep() 与 allreduceEnds()：

ncclSymkRun\_AllReduce\_RSxLD\_AGxST\_impl(...)  
\-> construct handler / ncclLsaBarrierSession  
\-> bar.arrive(relaxed) // arrive₁  
\-> allreduce(...)  
\-> 计算 16 B 对齐前缀 nPreBytes 和 cursor  
  
\-> \[可选\] allreduceDeep<16 B Pack>(...)  
\-> 本地数据预取  
\-> \[仅第一次有效数据路径\] bar.wait(acquire)  
\-> peer load + reduce  
\-> 向本地及所有 peer store  
\-> 预取下一轮本地数据并循环  
  
\-> \[可选\] allreduceDeep<4 B Pack>(...)  
\-> 处理未被 16 B 路径覆盖、但能组成完整 chunk 的数据  
\-> 若前面已经 wait，不重复 bar₁ wait  
  
\-> \[若尚未 wait\] bar.wait(acquire)  
  
\-> allreduceEnds(...)  
\-> 处理对齐前缀和剩余尾部  
\-> local/peer load + reduce + local/peer store  
  
\-> bar.sync(release) // arrive₂ + wait₂

因此，allreduceEnds 与 allreduceDeep 不是严格二选一。一次调用可能由 Ends 处理对齐前缀和尾部，同时由一个或两个 Deep 实例处理中间主体。只有当消息太小、无法组成任何完整 deep chunk 时，整个消息才会全部落入 allreduceEnds()。

#### 1.3.2 数据切分、线程映射与路径门槛

线程的全局线性编号由 lane、rank、block 和 warp 展平得到：

gt = flattenIx(lane, rank, block, warp)  
gtn = nRanks \* nBlocks \* blockDim

allreduce() 先计算：

nPreBytes = (16 - input.offset) % 16  
cursor = nPreBytes

数据随后分成三类：

1. 对齐前缀：最终由 allreduceEnds() 处理；
2. 中间主体：优先尝试 16 B allreduceDeep()，剩余完整 chunk 再尝试 4 B allreduceDeep()；
3. 剩余尾部：最终由 allreduceEnds() 处理。

H20 上 EnableTma=false，MinWarpPerBlock=4。因此：

16 B Deep 的 BytePerChunk = 4 warps × 4 packs × 32 lanes × 16 B = 8192 B  
4 B Deep 的 BytePerChunk = 4 warps × 4 packs × 32 lanes × 4 B = 2048 B

Deep 的 chunk 数还必须向下取整为 nRanks × nBlocks 的整数倍。8 rank 时的最小主体数据量为：

| 路径 | 最小主体数据量 |
| --- | --- |
| 4 B Deep | 16 KiB × nBlocks |
| 16 B Deep | 64 KiB × nBlocks |

这不是 Kernel picker 在 16/32 KiB 间选择 AGxLL\_R 或 RSxLD\_AGxST 的阈值，而是已经进入 RSxLD\_AGxST 后，Kernel 内部选择 Ends/Deep 的门槛。两者属于不同层次。

设每个 rank 的用户消息量为 S、rank 数为 N，忽略前缀、尾部和事务放大后，每个 rank 的跨卡算法有效数据量为：

- RSxLD 远端 load：S × (N-1) / N
- AGxST 远端 store：S × (N-1) / N
- 合计：2S × (N-1) / N

8 rank 时为 1.75S。该值是算法有效 payload，不等于 NVLink 链路层物理字节数。

#### 1.3.3 三个数据量如何走分支

以下示例假设 FP32、8 rank、input/output 相对地址满足 16 B 对齐且 nPreBytes=0；CTA/rank 使用当前 D0 路径审计结果。

| 消息量 | CTA/rank | 分支计算 | 最终路径 |
| --- | --- | --- | --- |
| 4 KiB | 1 | 16 B chunk=0；4 B chunk=2，小于 8×1，向下取整为 0 | 没有 Deep；先在 allreduce() 中执行 bar₁ wait，随后全部由 allreduceEnds() 处理 |
| 16 KiB | 1 | 16 B chunk=2，向下取整为 0；4 B chunk=8，恰好等于 8×1 | 全部进入 allreduceDeep<4 B>；本地 preload 在 bar₁ wait 之前；Ends 被调用但没有有效数据 |
| 1 MiB | 7 | 16 B chunk=128，向下取整到 112=2×(8×7)，处理 896 KiB；剩余 128 KiB 中，4 B chunk=64，向下取整到 56，处理 112 KiB；最后剩余 16 KiB | 896 KiB 走 16 B Deep，112 KiB 走 4 B Deep，最后 16 KiB 走 Ends；bar₁ 只在第一个 Deep 中等待一次 |

由此可见，看到 1 MiB 消息不能简单写成“走 16 B Deep”：在当前 7 CTA/rank 配置下，它实际上会连续经过 16 B Deep、4 B Deep 和 Ends 三段。若地址不满足对齐条件，前缀和各段数据量还会相应变化。

#### 1.3.4 allreduceEnds：小消息及首尾路径

allreduceEnds() 按元素处理前缀和尾部。以 8 rank FP32 为例，每个有效线程负责一个 4 B 元素，并执行：

- 1 次本地 4 B load；
- 从另外 7 个 rank 各执行 1 次 peer load；
- 7 次 FP32 reduce；
- 向 8 个 rank 各执行 1 次 store，其中 1 次本地、7 次 peer store。

7 个 peer load 之间没有逐项数据依赖，可以保持多个请求在途，因此不能估算成 7 × 单次 peer-load RTT。同一 warp 的连续标量访问也可能被合并成更少的内存事务。

Ends 路径本身不负责 bar₁ wait。如果没有任何 Deep 数据，allreduce() 会先执行 bar.wait(acquire)，再调用 Ends。因此 Ends-only 小消息的顺序是：

arrive₁ -> bar₁ wait -> Ends(local/peer load + reduce + store) -> bar₂

其一阶模型更接近固定延迟模型：

*T* <sub>Ends</sub> ≈ *T* <sub>peer-load</sub> + *T* <sub>reduce</sub> + *T* <sub>store-issue</sub> + *T* <sub>control</sub>

当前 H20 阶段数据表明，当各 rank 都有有效工作后，Ends 数据段约为 1.7～1.9 μs；其中旧版拆分结果给出的 RSxLD 约 1.3～1.4 μs、AGxST 指令发射约 0.2～0.3 μs。4～128 B 的关键 rank 可能没有实际数据，不能把约 0.124 μs 的记录解释成真实跨卡归约时间。

#### 1.3.5 allreduceDeep：Pack/chunk 主体路径

allreduceDeep() 面向能组成完整 chunk 的主体数据。第一次迭代先从本地 symmetric input 预取 Pack，然后才执行第一次 bar.wait(acquire)。bar₁ 返回后，每轮执行：

因此 Deep 不是先完成整个 RS 再完成整个 AG，而是按 chunk 交替执行 LD/reduce 与 ST，并在循环尾部为下一轮准备本地数据。H20 当前路径可依次出现：

- 16 B Deep：BytePerPack=16、UnrollPacks=4、UnrollPeers=2；
- 4 B Deep：BytePerPack=4、UnrollPacks=4、UnrollPeers=4。

大消息下，Deep 主要由吞吐项控制，可用以下一阶模型：

*T* <sub>Deep</sub> (*S* <sub>deep</sub>) ≈ *T* <sub>startup</sub> + 2 *S* <sub>deep</sub> (*N* −1) / (*N* × *BW* <sub>eff</sub>) + *T* <sub>tail</sub>

本节的 TEnds、TDeep 和组合模型用于从硬件执行路径解释实测时间，不参与 NCCL Kernel picker 评分；NCCL 实际采用的 queryModel() 见第二章。

这里的 BWeff 表示该执行路径的实测有效带宽，不等于 NCCL cost model 中的 peakBw；模型参数见 2.4，H20 实测结果见 3.2.1。

#### 1.3.6 Barrier、总时间模型与打点边界

bar₁ 由入口处的 arrive(relaxed) 与第一次有效数据路径中的 wait(acquire) 组成：

- 第一个有效路径是 Deep：本地 preload 位于 wait 之前，wait 在第一个 allreduceDeep() 内完成；
- 没有 Deep：wait 在 allreduce() 中完成，然后才进入 allreduceEnds()；
- 同一次调用后续的 4 B Deep 或 Ends 不重复 wait。

bar₂ 是末尾的 bar.sync(release)，语义上等价于 release arrive 加 wait。它发布此前的 AG store 并等待所有 rank/CTA 完成本轮，因此耗时包含到达偏差、在途写排空和轮询，不等于某一条 peer store 的 RTT。

由于 Deep 按 chunk 交替执行 load/reduce 和 store，不能只在 allreduce() 外层各夹一次时间戳就把数据段拆成完整 RSxLD 和 AGxST。正式打点需要在 allreduceDeep() 和 allreduceEnds() 内分别累计：

- local preload；
- peer load + reduce；
- AG store issue；
- bar₁ wait；
- bar₂ arrive 与 wait。

LD/reduce 与 ST 之间只允许读取 %globaltimer 并使用编译器 memory clobber；不得额外插入 fence、MEMBAR、acquire/release 或 barrier，否则会改变在途请求和被测执行图。

总时间应按实际覆盖的数据量组合：

*T* (*S*) = *T* <sub>setup</sub> + *T* <sub>bar1</sub> + *T* <sub>Deep16</sub> (*S* <sub>16</sub>) + *T* <sub>Deep4</sub> (*S* <sub>4</sub>) + *T* <sub>Ends</sub> (*S* <sub>ends</sub>) + *T* <sub>bar2</sub>

*S* = *S* <sub>16</sub> + *S* <sub>4</sub> + *S* <sub>ends</sub>

Ends-only 小消息主要是固定延迟模型；Deep 主导的大消息主要是带宽模型。把两者合并成同一条 2S(N-1)/(N×BW) 直线，会错误解释小消息平台和 16 KiB 附近的路径跳变。

2\. 建模值

### 2.1 “最优 Kernel”的选择流程

NCCL symmetric Kernel 的选择不是在源码中写死“32 KB 切换”。其流程为：

1. 根据 collective、规约操作、数据类型、direct NVLink、对称注册、NVLS/Multimem 等条件生成候选集合；
2. 对每个候选 Kernel 调用 queryModel(...)；
3. 为该候选选择模型 CTA 数量 kBlocks 并计算模型时间 kTime；
4. 对 kTime 增加每 CTA 2.5% 的资源占用惩罚；
5. 选择最终评分最低的 Kernel；
6. scheduler 再按 1 KB symmetric cell 切分 work，确定实际 launch 的 channel/CTA 数量。

对于本文关注的 NVLS=0、8 rank、float32、sum、send/recv 均完成 symmetric registration 的场景，主要比较对象是 AllReduce\_AGxLL\_R 与 AllReduce\_RSxLD\_AGxST。如果注册条件不满足，RS+AG 类 Kernel 会被过滤，不能参与评分。

### 2.2 模型输入消息

本次 scheduler 使用 1 KB symmetric cell；因此小于 1 KB 的用户消息在当前路径中以 1 KB 的 cell 工作量进入模型。

| 用户消息量 | 模型输入 N |
| --- | --- |
| 8 B～1 KB | 1 KB |
| 2 KB | 2 KB |
| 16 KB | 16 KB |
| 32 KB | 32 KB |

### 2.3 Kernel 模型时间

NCCL 2.30.7 的 LSA symmetric cost model 为：

effectiveBw(B) = softmin(B x smBw x busMultiplier, peakBw, smBw)  
  
kTime(B) = baseLat + softplus(busBytes / effectiveBw(B) - 1, 1)

其中：

- B：模型 CTA 数量；
- baseLat：固定基础延迟，单位 μs；
- busBytes：算法复杂度对应的等效处理量，不是硬件计数器实测的物理总流量；
- smBw：单 CTA 经验带宽；
- busMultiplier：特定路径的经验带宽倍率；
- peakBw：模型峰值上限；
- softmin：把线性增长带宽平滑限制在峰值附近；
- softplus：把吞吐项平滑限制为非负，并避免硬折点。

源码中的平滑函数为：

softmin(x, ceiling, softness)  
\= ceiling - softness x ln(1 + (exp(ceiling/softness)-1) x exp(-x/softness))  
  
softplus(x, softness)  
\= softness x ln(1 + exp(x/softness))

当 x/softness≥100 时，softplus 直接返回 x 以避免指数溢出。

### 2.4 H20 模型参数

H20 属于 Hopper（cudaArch<1000）。AllReduce 对应参数为：

| 参数 | AGxLL\_R | RSxLD\_AGxST | 含义 |
| --- | --- | --- | --- |
| baseLat | 4.5 us | 7.8 us | LL 小消息固定延迟比 RS+AG 低 3.3 μs |
| smBw | 65 GB/s | 65 GB/s | 源码中的单 CTA 经验带宽 |
| peakBw | 320 GB/s | 320 GB/s | 非 Multimem AllReduce 模型峰值 |
| busMultiplier | 1 | 1 | 本文两个非 Multimem Kernel 无额外倍率 |

### 2.5 等效处理量 busBytes

queryModel\_lsa 对本文两个 Kernel 的定义为：

AGxLL\_R:  
busBytes = nRanks \* nBytes \* LL\_BusFactor;  
LL\_BusFactor = 9;  
  
RSxLD\_AGxST:  
busBytes = 2 \* nBytes \* (nRanks - 1) / nRanks;

8 rank 时：

| Kernel | busBytes |
| --- | --- |
| AGxLL\_R | 72N |
| RSxLD\_AGxST | 1.75N |

需要特别说明：

1. 源码把 busBytes 注释为 max(bytes sent, bytes received)，它是单个 Kernel 模型使用的等效瓶颈处理量，不是 8 个 rank 的物理链路总字节数；
2. 对 AGxLL\_R，LL\_BusFactor=9 的源码注释是“ **2× bytes，加上处理开销，再加上没有展开造成的损失** ”；
3. 源码没有给出 9 的可验证逐项拆分，不能把它严谨地写成若干独立物理流量之和；
4. 因此 72N 不能解释为某个 rank 实际在 NVLink 上发送或接收了 72N 字节，它只是为了让 cost model 反映 LL record 膨胀、polling/epoch 检查、规约处理和未充分展开等综合成本。

### 2.6 模型 CTA 数量的选择

queryModel\_lsa 先在最大允许 CTA 数 nMaxBlocks 下计算参考时间，然后从 nMinBlocks 向上搜索，选择满足下式的最少 CTA 数：

kTime(B) <= 1.025 x kTime(nMaxBlocks)

这表示 NCCL 倾向于使用“已经达到最大 CTA 性能 97.5% 以内”的最少 CTA，以减少资源占用。

随后 Kernel picker 使用最终评分：

Score = kTime x (1 + 0.025 x kBlocks)

评分中的 2.5% 是每个模型 CTA 的 SM 资源惩罚。它与前面的 2.5% 搜索容差作用不同：前者用于不同 Kernel 的最终比较，后者用于为单个 Kernel 选择最少 CTA 数。

模型 kBlocks 与实际 launch 的 channel/CTA 数量不是同一个阶段的结果。scheduler 还会按 1 KB cell 重新切分消息。例如 16 KB 的 AGxLL\_R 模型选择 kBlocks=7，但 16 个 cell 在 7 个候选 channel 上按每 channel 3 个 cell 切分后，实际只需要 ceil(16/3)=6 个 channel。因此模型中出现 7、trace/NCU 中 launch 6 个 CTA 并不矛盾。

### 2.7 16 KB 与 32 KB 的逐步计算

以下计算使用 Hopper、8 rank、float32、NVLS=0 的源码参数。

汇总如下：

| 消息量 | Kernel | kBlocks | 模型 kTime / us | 最终评分 | 模型选择结果 |
| --- | --- | --- | --- | --- | --- |
| 16 KB | AGxLL\_R | 7 | 7.0946 | 8.3362 | **选中** |
| 16 KB | RSxLD\_AGxST | 1 | 8.2432 | 8.4493 | 未选中 |
| 32 KB | AGxLL\_R | 7 | 10.5364 | 12.3802 | 未选中 |
| 32 KB | RSxLD\_AGxST | 2 | 8.2448 | 8.6570 | **选中** |

## 3\. 实测结果

### 3.1 AGxLL\_R

#### 3.1.1 各数据量耗时

| 数据量 | 时间（us） | algbw（GB/s） | CTA |
| --- | --- | --- | --- |
| 4 B | 5.65 | 0.00 | 1 |
| 8 B | 5.65 | 0.00 | 1 |
| 16 B | 5.63 | 0.00 | 1 |
| 32 B | 5.66 | 0.01 | 1 |
| 64 B | 5.67 | 0.01 | 1 |
| 128 B | 5.62 | 0.02 | 1 |
| 256 B | 5.66 | 0.05 | 1 |
| 512 B | 5.67 | 0.09 | 1 |
| 1 KB | 5.69 | 0.18 | 1 |
| 2 KB | 5.70 | 0.36 | 2 |
| 4 KB | 5.88 | 0.70 | 4 |
| 8 KB | 6.00 | 1.37 | 6 |
| **16 KB** | **6.01** | 2.73 | 6 |
| **32 KB** | **8.07** | 4.06 | 7 |
| 64 KB | 11.41 | 5.74 | 7 |
| 128 KB | 17.83 | 7.35 | 7 |
| 256 KB | 31.97 | 8.20 | 7 |
| 512 KB | 58.99 | 8.89 | 7 |
| 1 MB | 112.43 | 9.33 | 7 |

#### 3.1.2 Kernel 内部阶段计时

| Size | pre（us） | load | bcast+recvReduce（us） | polling round | store（us） | endEpoch（us） |
| --- | --- | --- | --- | --- | --- | --- |
| 8B | 0.704 | / | 14.176 | 42 | / | 0.064 |
| 4KB | 0.736 | / | 17.344 | 50 | / | 0.400 |
| 8KB | 0.720 | / | 14.592 | 38 | / | 0.752 |
| 16KB | 0.752 | / | 17.728 | 44 | / | 1.376 |
| 32KB | 0.736 | / | 14.688 | 39 | / | 2.576 |

打点版本会增加计时读取、条件判断、计数器和结果写回，可能改变寄存器压力、指令调度和 polling 行为。

经估算：一次 polling round 耗时基本在 **0.3 us** 左右，如果 polling round 一次就能匹配到所有正确数据，bcast + recvReduce 整体耗时基本在 **2~3 us** 。

<table><tbody><tr><th>阶段</th><th>软件动作</th><th>预估耗时（us）</th><th>实测耗时（us）</th></tr><tr><td>pre</td><td>建立 LLA2ASession，计算索引、slot 和 epoch</td><td><strong>/</strong></td><td><strong>0.7</strong></td></tr><tr><td>load</td><td>loadPack<Pack>((Pack*)input, t, nPacks)</td><td><strong>0.15~0.35</strong></td><td><strong>/</strong></td></tr><tr><td>bcast</td><td>lla2a.bcast(slot, inp)</td><td><strong>0.8~1.3</strong></td><td colspan="1" rowspan="2"><strong>2~3 + 0.3 * polling_round_count</strong></td></tr><tr><td>recvReduce</td><td>recvReduce(...)</td><td><strong>1</strong></td></tr><tr><td>store</td><td>storePack(...)</td><td><strong>0.15~0.35</strong></td><td><strong>/</strong></td></tr><tr><td>endEpoch</td><td>结束本 CTA 当前 epoch，推进状态并准备后续 slot</td><td><strong>/</strong></td><td><strong>0.4</strong></td></tr><tr><td>total time</td><td>/</td><td><strong>4</strong></td><td><strong>5.6</strong></td></tr></tbody></table>

#### 3.1.3 AGxLL\_R 源码与 SASS 对应

| 阶段与数据流 | C++ / CUDA 源码 | PTX 对应 | H20 SASS 对应 |
| --- | --- | --- | --- |
| A：input gmem → 寄存器 | Pack inp = loadPack\<Pack>((Pack\*)input, t, nPacks); | 编译器生成的 64-bit global load，语义近似 ld.global.u64；原报告未导出精确 PTX | 活跃的 64-bit LDG.E.64.\*；因未启用 source import，不能唯一绑定具体 PC |
| B：寄存器 → 每个 peer LSA buffer | lla2a.bcast(slot, inp); → ncclGetResourceBufferPeerPointer(...) | st.relaxed.sys.v4.u32 \[buf\], {payloadLo, epoch, payloadHi, epoch}; | ST.E.128.STRONG.SYS desc\[UR10\]\[R104.64\], R80 |
| C1：local LSA slots → 寄存器 | recvUnrolled(...) → ncclGetResourceBufferLocalPointer(...) | ld.relaxed.sys.v4.u32 {x, y, z, w}, \[buf\]; | LD.E.128.STRONG.SYS... |
| C2：寄存器内 epoch check | tmp.y == epoch && tmp.w == epoch；失败则继续 while 轮询 | 编译器生成 setp.eq.u32、predicate 组合与 branch；原报告未导出精确 PTX | 整数比较/谓词与分支指令，通常为 ISETP / PLOP3 / BRA 组合；未做逐 PC source 绑定 |
| C3：8-rank FP32 reduction | recvReduce<8, Pack>(...) → applyReduce(red, a, b) | FP32 sum 语义对应 add.rn.f32；具体展开由编译器决定 | FP32 add 指令序列；NCU 统计到 512 条 non-fused FP32 指令 |
| D：规约寄存器 → output gmem | storePack((Pack\*)output, t, nPacks, applyCast<Acc, T>(out)); | 编译器生成的 64-bit global store，语义近似 st.global.u64；原报告未导出精确 PTX | 64-bit global store；因未启用 source import，不能唯一绑定具体 STG P |

3.2 RSxLD\_AGxST

#### 3.2.1 各数据量耗时

**测试参数：**

8 rank H20、FP32 Sum、OOP、NCCL\_NVLS\_ENABLE=0、NCCL\_SYM\_KERNEL=AllReduce\_RSxLD\_AGxST、config=sym\_rsag\_lsa、插桩关闭。

每个点取 5 次独立运行的中位数，27/27 个数据量均命中 AllReduce\_RSxLD\_AGxST，正确性检查通过。

**D0 路径实测结果：**

| 数据量 | OOP 时间（μs） | busbw（GB/s） | CTA/rank |
| --- | --- | --- | --- |
| 4 B | 8.07 | 0.00 | 1 |
| 8 B | 8.07 | 0.00 | 1 |
| 16 B | 8.10 | 0.00 | 1 |
| 32 B | 8.18 | 0.01 | 1 |
| 64 B | 8.16 | 0.01 | 1 |
| 128 B | 8.15 | 0.03 | 1 |
| 256 B | 8.44 | 0.05 | 1 |
| 512 B | 8.52 | 0.11 | 1 |
| 1 KiB | 8.67 | 0.21 | 1 |
| 2 KiB | 8.66 | 0.41 | 1 |
| 4 KiB | 8.65 | 0.83 | 1 |
| 8 KiB | 8.71 | 1.65 | 1 |
| **16 KiB（Ends → 4 B Deep）** | **10.93** | **2.62** | **1** |
| 32 KiB | 11.07 | 5.18 | 2 |
| 64 KiB | 11.66 | 9.83 | 2 |
| 128 KiB | 11.89 | 19.29 | 4 |
| 256 KiB | 14.00 | 32.76 | 5 |
| **512 KiB（首次包含 16 B Deep）** | **19.99** | **45.90** | **6** |
| 1 MiB | 22.15 | 82.83 | 7 |
| 2 MiB | 26.10 | 140.60 | 7 |
| 4 MiB | 39.04 | 188.04 | 7 |
| 8 MiB | 66.23 | 221.65 | 7 |
| 16 MiB | 115.08 | 255.12 | 7 |
| 32 MiB | 217.48 | 270.00 | 7 |
| 64 MiB | 420.38 | 279.37 | 7 |
| 128 MiB | 820.61 | 286.23 | 7 |
| 256 MiB | 1623.48 | 289.35 | 7 |

#### 3.2.2 Kernel 内部阶段计时

阶段时间来自 Boundary 版，单位均为 μs；数据段按 RSxLD + AGxST 合并统计（两段未稳定拆分）。生产端到端时间以 3.2.1 为准。

| Size | 数据路径 | CTA/rank | setup + arrive₁ | bar₁ wait | 数据段 | bar₂ arrive | bar₂ wait | trace total | Boundary OOP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 B | Ends | 1 | 0.363 | 1.464 | 0.124（关键 rank 未覆盖全部线程） | 1.835 | 2.258 | 6.038 | 8.680 |
| 4 KiB | Ends | 1 | 0.363 | 1.325 | 1.758 | 1.888 | 1.316 | 6.597 | 9.365 |
| 64 KiB | 4 B Deep | 2 | 0.367 | 1.625 | 4.219 | 2.060 | 1.221 | 9.494 | 12.325 |
| 1 MiB | 16 B Deep + 4 B Deep + Ends | 7 | 0.452 | 1.836 | 16.629 | 2.416 | 1.673 | 22.986 | 26.210 |
| 16 MiB | 16 B Deep + 4 B Deep + Ends | 7 | 0.375 | 1.802 | 111.920 | 5.191 | 5.237 | 124.635 | 128.830 |
| 256 MiB | 16 B Deep + Ends | 7 | 0.524 | 2.041 | 1693.881 | 10.525 | 25.892 | 1733.697 | 1739.815 |

Barrier polling（独立 poll-trace）：

| Size | CTA/rank | bar₁ 平均 polls | bar₂ 平均 polls |
| --- | --- | --- | --- |
| 4 B | 1 | 1.00 | 9.92 |
| 4 KiB | 1 | 1.00 | 2.90 |
| 64 KiB | 2 | 1.01 | 3.02 |
| 1 MiB | 7 | 1.13 | 3.17 |
| 16 MiB | 7 | 1.00 | 6.25 |
| 256 MiB | 7 | 1.00 | 30.09 |

#### 3.2.3 RSxLD\_AGxST 源码与 SASS 对应

| 阶段 | 源码语义 | H20 SASS 证据 |
| --- | --- | --- |
| A：session / arrive₁ | barrier inbox relaxed store | ST.E.STRONG.SYS（PC 未逐行绑定） |
| B：本地 preload | 加载本地 symmetric input | LD.E.128；Ends 同时存在标量 LD.E |
| C：bar₁ wait | system-scope acquire poll | LD.E.STRONG.SYS + CCTL.IVALL，随后比较/分支 |
| D：RSxLD | peer GMEM load + FP32 reduce | LD.E.128 / LD.E + FADD |
| E：AGxST | 向本地及 peer output 写回 shard | ST.E.128 / ST.E |
| F：bar₂ | release 发布并等待所有 rank | MEMBAR.ALL.SYS + BAR.SYNC.DEFER\_BLOCKING（arrive/wait PC 未逐行绑定） |

#### 3.2.4 Boundary 插桩扰动

Boundary 版使用 7 个 %globaltimer 边界点，只用于内部阶段分解。

| Size | Baseline OOP（μs） | Boundary OOP（μs） | 扰动 |
| --- | --- | --- | --- |
| 4 B | 8.340 | 8.680 | +4.1% |
| 1 MiB | 22.800 | 26.210 | +15.0% |
| 4 MiB | 39.985 | 48.785 | +22.0% |
| 256 MiB | 1596.530 | 1739.815 | +9.0% |
