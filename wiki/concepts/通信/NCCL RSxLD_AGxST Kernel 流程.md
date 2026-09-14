---
title: NCCL RSxLD_AGxST Kernel 流程
tags: [AI-Infra, 通信, NCCL, AllReduce, Symmetric Kernel, CUDA]
aliases: [RSxLD_AGxST, ncclSymkRun_AllReduce_RSxLD_AGxST]
status: active
last_reviewed: 2026-09-14
sources:
  - Codex 对话：2026-08-24 RSxLD_AGxST 与 AGxLL_R 对照复核
  - 172.31.128.219:weicheng_sccl_test:/workspace/nccl-2.30.7-1/src/device/symmetric/all_reduce.cuh
  - 172.31.128.219:weicheng_sccl_test:/workspace/nccl-2.30.7-1/src/include/nccl_device/impl/lsa_barrier__funcs.h
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
  - raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new.md
---

# NCCL RSxLD_AGxST Kernel 流程

一句话定义:`ncclSymkRun_AllReduce_RSxLD_AGxST` 是 NCCL Symmetric AllReduce 的两阶段数据流：每个 owner rank 通过远端 load 读取所有 rank 的同一分片并在寄存器规约，再通过远端 store 把结果分片写到所有 rank 的输出；两个逻辑阶段在每个分片上紧邻执行，而不是两个独立 kernel。

## 名称拆解

- `RSxLD`：ReduceScatter by Load。负责某个输出分片的 rank 主动读取所有 peer 的输入分片并规约。
- `AGxST`：AllGather by Store。owner 把已经规约完成的分片主动写入所有 rank 的 output。
- 正式设备函数：`ncclSymkRun_AllReduce_RSxLD_AGxST<Red, T>`。
- 它调用共享实现 `ncclSymkRun_AllReduce_RSxLD_AGxST_impl<Red, T, false>`；`false` 表示本 kernel 不启用 TMA。`RSxTmaLD_AGxTmaST` 是启用 TMA 的兄弟实现。

## 顶层调用链

```text
ncclSymkRun_AllReduce_RSxLD_AGxST
  → ncclSymkRun_AllReduce_RSxLD_AGxST_impl<Red,T,false>
    → ncclSymkArgsHandler
    → ncclLsaBarrierSession<ncclCoopCta>
    → bar.arrive(relaxed)
    → handler.forEachWork<T>
      → 计算 gt / gtn
      → allreduce<Red,T,false>
        → allreduceDeep(...)       # 对齐后的大块主路径
        → allreduceEnds(...)       # 前缀、后缀和剩余元素
    → bar.sync(release)
```

## 1. 建立参数与跨 rank CTA barrier

```cpp
ncclSymkArgsHandler handler{args};
ncclLsaBarrierSession<ncclCoopCta> bar{
  ncclCoopCta(), handler.comm, ncclTeamTagLsa(), blockIdx.x
};
Red<AccumType> red(handler.devWork->redOpArg);
bar.arrive(ncclCoopCta(), cuda::memory_order_relaxed);
```

- barrier 的 index 是 `blockIdx.x`，同步的是不同 rank 上对应编号的 CTA。
- `arrive(relaxed)` 先发出到达通知，但此处不等待；kernel 会把一部分本地输入预取与其他 rank 到达 barrier 的等待重叠。
- `ncclLsaBarrierSession::arrive()` 内部先做 CTA sync，再由线程协作向 peer inbox 写入新 epoch。

## 2. 把 warp 按 rank 和 block 交错映射

```cpp
int gt = flattenIx(
  lane, WARP_SIZE,
  rank, nRanks,
  block, nBlocks,
  warpId, warpsPerBlock
);
int gtn = nRanks * nBlocks * blockDim.x;
```

- `gt` 是跨 `rank × block × thread` 的全局线程编号。
- 注释中的目标是“按 rank、再按 block 轮转 warp”。所有 rank/CTA 合起来形成一个全局 worker 空间。
- 每个全局 warp 获得不同的数据 tile；这就是 ReduceScatter 的分片所有权。某个 owner 只负责规约并分发自己被分配的 tile。

## 3. `allreduce()` 把数据切为主区与边界区

### 16-byte 主路径

当 input/output 的相对 offset 允许 16-byte pack 时：

```text
BytePerPack   = 16 B
UnrollPacks   = 4（H20 SM90、非 TMA）
UnrollPeers   = 2
MinWarpPerBlock = 4
BytePerChunk  = 4 × 4 × 32 × 16 B = 8192 B
```

- 先跳过为了 16-byte 对齐产生的 prefix。
- chunk 数向下取整为 `nRanks × nBlocks` 的整数倍，保证跨 rank/CTA 均匀分片。
- 主区进入 `allreduceDeep<16,4,2,...>()`。

### 4-byte 补充主路径

剩余区域若类型和 input/output 相对 offset 允许 4-byte pack：

```text
BytePerPack  = 4 B
UnrollPacks  = 4
UnrollPeers  = 4
BytePerChunk = 4 × 4 × 32 × 4 B = 2048 B
```

- 同样把 chunk 数裁成 `nRanks × nBlocks` 的整数倍。
- 用较小 pack 吃掉不能进入 16-byte 路径、但仍可向量化的区域。

### 边界路径

- prefix、suffix 以及不能进入上述主路径的剩余元素交给 `allreduceEnds<8>()`。
- 该路径逐元素处理，peer 展开度为 8，算法语义与主路径相同。

## 4. `allreduceDeep()`：本地预取并等待所有 rank 就绪

每个全局 warp 根据 `w = gt / WARP_SIZE` 定位自己的 tile：

```cpp
inpPacks = input  + w * UnrollPacks * WARP_SIZE + lane;
outPacks = output + w * UnrollPacks * WARP_SIZE + lane;
```

随后先加载本 rank 的输入：

```cpp
acc0[u] = inpPacks.peerPtr(world, rank)[u * WARP_SIZE];
```

再执行第一次且仅必要的一次：

```cpp
bar.wait(ncclCoopCta(), cuda::memory_order_acquire);
```

- 本地 preload 位于 wait 之前，因此可以覆盖一部分 barrier 等待时间。
- acquire wait 保证所有 rank 已进入，并建立随后读取 peer 对称内存所需的进入边界。
- `waitNeeded` 在首个 deep 区间等待后置为 `false`；后续 4-byte 区间不会重复等待。
- 如果没有任何 deep 区间，则在进入 `allreduceEnds()` 前执行这次 wait。

## 5. RSxLD：owner 远端读取并规约自己的 tile

```text
owner 已有本 rank 的 acc0
  → 从 rank+1 开始循环 peer
  → 读取相同 tile 的 peer input
  → T 转为 Acc
  → applyReduce(red, accumulator, peer_value)
  → 直到覆盖全部 nRanks
```

- peer 顺序从当前 `rank` 的下一个 rank 开始并循环回绕。
- 第一个 peer 与本地值先生成 `acc1`，其余 peer 按 `UnrollPeers` 分批 load 和 reduce。
- 中间规约值保存在寄存器 `AccPack` 中，不写一个完整的 ReduceScatter 临时 buffer。
- 输入/输出类型是 `T`，累加类型由 `ncclSymkAccumType` 决定，最后再 cast 回 `T`。

## 6. AGxST：owner 把结果写给所有 rank

规约完成后，owner 从当前 rank 开始遍历 world：

```cpp
outPacks.peerPtr(world, r)[...] = reducedPack;
```

- 结果首先写本 rank output，随后写其他 rank 的对应 output tile。
- 每个 owner 把自己负责的 tile 写给所有 rank；所有 owner 合起来完成完整 AllGather。
- RS 与 AG 之间没有全局 barrier。某个 tile 的 reduce 结果形成真实数据依赖后，马上进入该 tile 的远端 store。
- 因此它是“按 tile 融合的两阶段数据流”，不是先全局完成 RS、再全局开始 AG。

## 7. 推进到下一个全局 tile

```cpp
inpPacks += globalWarpCount * tileWidth;
outPacks += globalWarpCount * tileWidth;
```

- 每个 warp 按全局 warp 总数跨步，继续处理下一块属于自己的 tile。
- 数据所有权保持不变，不同 rank/CTA/warp 的工作互不重叠。

## 8. `allreduceEnds()` 处理 prefix 和 suffix

对每个分配到的边界元素：

1. 读取本 rank 输入。
2. 远端读取其他 rank 的同一元素。
3. 在寄存器中完成规约。
4. 把结果远端写入所有 rank 的对应 output 元素。

该路径减少向量化要求，保证未对齐和尾部元素正确，但数据流仍是 `RSxLD → AGxST`。

## 路径、有效 Warp 与代价模型

- Deep4 每 Warp 每轮覆盖 `32×4×4=512 B` 逻辑数据，Deep16 为 `32×4×16=2048 B`；这里的展开参数不能直接当成 CTA 实际活跃 Warp 数。
- 16 KiB、8 rank、1 CTA 且对齐时达不到 Deep16 的最小完整处理量，实际走 Deep4；全局 32 份 Warp 工作均分到 8 rank 后，每 CTA 仅 4 个 Warp 承担数据。
- 16–128 KiB 的受控对照中，Deep4 有时慢于 Ends-only；但到 1–8 MiB，禁用 Deep 会显著变慢。这说明路径有启动成本，也有大数据吞吐收益，不能用单一固定带宽表示。
- 受控带宽矩阵表明有效带宽同时依赖 `(路径, CTA 数, 有效数据 Warp 数)`。基础模型可按路径拆分：`t_data=Σ_p 1.75S_p/W_p(B,w_p)`，再叠加固定延迟和平滑项。
- 部署模型还要加入 Deep4/Deep16 是否启动的固定项，并用实际 cell 分片得到的 CTA 和路径工作量评分；冻结参数是联合拟合量，不是独立硬件测量值。

## 9. 退出 barrier

所有 work 结束后执行：

```cpp
bar.sync(ncclCoopCta(), cuda::memory_order_release);
```

- `sync()` 等价于 `arrive()` 后 `wait()`。
- release order 使此前的 output stores 在发出 barrier 到达通知前被 release-publish。
- 对应 CTA 会等待所有 rank 的同 index CTA 到达，之后 kernel 才越过退出边界。
- 这证明 peer CTA 都已完成自身负责的规约和发布动作；它不等同于外部消费者已经读取 output。

## 数据流示意

```mermaid
flowchart LR
  A[各 rank 对称 input] --> B[全局 warp/tile 分片]
  B --> C[owner 预取本地 tile]
  C --> D[入口 acquire wait]
  D --> E[RSxLD: 读取所有 peer 的同一 tile]
  E --> F[寄存器内 reduce]
  F --> G[AGxST: 写入所有 rank output]
  G --> H{还有 owner tile?}
  H -- 是 --> C
  H -- 否 --> I[prefix/suffix 边界路径]
  I --> J[退出 release barrier]
```

## 与 AGxLL_R 的关键区别

| 维度 | RSxLD_AGxST | AGxLL_R |
|---|---|---|
| 数据所有权 | 每个 owner 负责部分 tile | 每个 rank 广播自己的输入包 |
| 归约数据来源 | owner 主动远端 load 所有 peer | 从 LL slot 轮询并接收 peer 广播 |
| 结果分发 | owner 远端 store 到所有 output | 每个 rank 本地 store 自己规约出的结果 |
| 同步协议 | 开头/结尾 LSA barrier | LL epoch/slot + `endEpoch()` |
| 典型定位 | 更适合较大消息 | 更偏向小消息低延迟 |

## 与其他概念的关系

- 上层算法:[[wiki/concepts/通信/AllReduce]]
- Symmetric Kernel 家族:[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
- 对照 kernel:[[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
- 跨卡内存语义:[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]
- 计时边界:[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
- 模型校准：[[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]]

## 待深挖(知识缺口)

- 分别测量入口 barrier、远端 load、reduce、远端 store 和退出 barrier 的线程级耗时。
- 多 CTA 下 tuner 分片与运行时实际 CTA 数如何影响 tile ownership 和负载均衡。
- 16-byte 与 4-byte 主路径、`allreduceEnds()` 在不同对齐条件下的占比。
- H20 上远端 load 与远端 store 的链路方向、cache 行为和实际带宽差异。
