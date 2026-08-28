# 211 AGxLL_R 动态 CTA 分阶段计时报告

## 配置与口径

```text
host/container: 172.31.128.211 / weicheng_sccl_test
GPU/ranks: 8 x NVIDIA H20 / 8 ranks / 1 GPU per rank
AllReduce: float32 sum; D0 -R 2; NVLS=0
kernel: NCCL_SYM_KERNEL=AllReduce_AGxLL_R
CTA: NCCL_SYM_CTAS unset; no -V; runtime nchannels is reported below
warmup=5; measured=10; min=max per size; validation enabled
instrumentation: %globaltimer timer-only; no __threadfence_system()
libnccl sha256: 4a09607a31a1fa3bff2ad348dbd9c2e4c9931062c07f6125ffa37835d09fd295
```

阶段统计口径：严格剔除 warmup、BenchTime pre-run 与 validation；每个 measured iteration 先在 8 rank 的 block0 采样 warp leader 中取最大值，再对 10 个最大值取 P50/P95。因此这是 `block0 sampled-critical`，不是所有 CTA 的全局阶段 barrier 时间。`bcast_issue`/`store_issue` 是函数或 store 发射路径返回时间，无 fence 时不代表远端可见或写入最终落地；未到达的数据等待主要转移到后续 `recvReduce` polling。

## 实际 CTA 与 block0 工作量

| Size | Runtime CTA/rank (`nchannels`) | Threads/CTA | block0 sampled warps | block0 active epochs | total epochs field |
|---|---:|---:|---:|---:|---:|
| 8B | 1 | 512 | 1 | 1 | 1 |
| 4KB | 4 | 512 | 4 | 1 | 1 |
| 8KB | 4 | 512 | 8 | 1 | 1 |
| 16KB | 6 | 512 | 12 | 1 | 1 |
| 32KB | 7 | 512 | 16 | 1–2 | 2 |
| 64MB | 7 | 512 | 16 | 2340–2341 | 2341 |

## 8B 各阶段耗时

| Stage | OOP P50 us | OOP P95 us | IP P50 us | IP P95 us |
|---|---:|---:|---:|---:|
| pre | 0.800 | 0.917 | 0.816 | 0.832 |
| load | 0.032 | 0.064 | 0.032 | 0.082 |
| bcast_issue | 0.448 | 0.448 | 0.448 | 0.448 |
| recvReduce | 1.824 | 6.010 | 1.936 | 6.022 |
| cast | 0.032 | 0.032 | 0.032 | 0.032 |
| store_issue | 0.032 | 0.032 | 0.032 | 0.032 |
| endEpoch | 0.096 | 0.096 | 0.096 | 0.096 |
| kernel_elapsed | 3.152 | 7.368 | 3.200 | 7.302 |

## 4KB 各阶段耗时

| Stage | OOP P50 us | OOP P95 us | IP P50 us | IP P95 us |
|---|---:|---:|---:|---:|
| pre | 0.832 | 0.864 | 0.832 | 0.850 |
| load | 0.032 | 0.032 | 0.032 | 0.032 |
| bcast_issue | 0.384 | 0.448 | 0.384 | 0.434 |
| recvReduce | 3.472 | 11.642 | 3.424 | 6.842 |
| cast | 0.032 | 0.032 | 0.032 | 0.032 |
| store_issue | 0.032 | 0.032 | 0.032 | 0.032 |
| endEpoch | 0.576 | 0.690 | 0.544 | 0.643 |
| kernel_elapsed | 5.040 | 13.070 | 4.768 | 8.286 |

## 8KB 各阶段耗时

| Stage | OOP P50 us | OOP P95 us | IP P50 us | IP P95 us |
|---|---:|---:|---:|---:|
| pre | 0.832 | 0.864 | 0.832 | 0.864 |
| load | 0.032 | 0.032 | 0.032 | 0.050 |
| bcast_issue | 0.640 | 0.690 | 0.640 | 0.672 |
| recvReduce | 4.432 | 7.832 | 4.288 | 8.795 |
| cast | 0.032 | 0.032 | 0.032 | 0.032 |
| store_issue | 0.032 | 0.032 | 0.032 | 0.032 |
| endEpoch | 0.688 | 1.074 | 0.640 | 0.704 |
| kernel_elapsed | 5.984 | 9.421 | 5.744 | 10.352 |

## 16KB 各阶段耗时

| Stage | OOP P50 us | OOP P95 us | IP P50 us | IP P95 us |
|---|---:|---:|---:|---:|
| pre | 0.832 | 0.864 | 0.832 | 0.850 |
| load | 0.032 | 0.050 | 0.032 | 0.032 |
| bcast_issue | 1.024 | 1.056 | 1.024 | 1.042 |
| recvReduce | 7.728 | 16.059 | 7.200 | 11.597 |
| cast | 0.032 | 0.032 | 0.032 | 0.032 |
| store_issue | 0.032 | 0.064 | 0.032 | 0.050 |
| endEpoch | 0.912 | 1.251 | 0.944 | 1.434 |
| kernel_elapsed | 9.520 | 17.858 | 8.608 | 13.528 |

## 32KB 各阶段耗时

| Stage | OOP P50 us | OOP P95 us | IP P50 us | IP P95 us |
|---|---:|---:|---:|---:|
| pre | 0.864 | 0.864 | 0.864 | 0.882 |
| load | 0.064 | 0.096 | 0.064 | 0.082 |
| bcast_issue | 1.632 | 1.664 | 1.664 | 1.728 |
| recvReduce | 6.512 | 60.931 | 7.056 | 14.941 |
| cast | 0.064 | 0.064 | 0.064 | 0.064 |
| store_issue | 0.064 | 0.064 | 0.064 | 0.082 |
| endEpoch | 3.360 | 3.683 | 3.440 | 3.768 |
| kernel_elapsed | 9.456 | 63.773 | 9.920 | 17.840 |

## 64MB 各阶段耗时

| Stage | OOP P50 us | OOP P95 us | IP P50 us | IP P95 us |
|---|---:|---:|---:|---:|
| pre | 0.864 | 0.882 | 0.832 | 0.934 |
| load | 57.968 | 59.101 | 58.560 | 58.866 |
| bcast_issue | 3095.952 | 3102.613 | 3095.728 | 3105.224 |
| recvReduce | 4036.272 | 4056.590 | 4052.576 | 4080.786 |
| cast | 22.816 | 23.078 | 23.008 | 23.486 |
| store_issue | 28.320 | 28.746 | 28.448 | 28.707 |
| endEpoch | 1163.968 | 1182.533 | 1153.360 | 1176.098 |
| kernel_elapsed | 8101.808 | 8114.872 | 8097.952 | 8102.651 |

## 跨数据量 P50 比较

### OOP

| Size | CTA | block0 epochs | pre | load | bcast issue | recvReduce | cast | store issue | endEpoch | kernel elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | 1 | 1 | 0.800 | 0.032 | 0.448 | 1.824 | 0.032 | 0.032 | 0.096 | 3.152 |
| 4KB | 4 | 1 | 0.832 | 0.032 | 0.384 | 3.472 | 0.032 | 0.032 | 0.576 | 5.040 |
| 8KB | 4 | 1 | 0.832 | 0.032 | 0.640 | 4.432 | 0.032 | 0.032 | 0.688 | 5.984 |
| 16KB | 6 | 1 | 0.832 | 0.032 | 1.024 | 7.728 | 0.032 | 0.032 | 0.912 | 9.520 |
| 32KB | 7 | 2 | 0.864 | 0.064 | 1.632 | 6.512 | 0.064 | 0.064 | 3.360 | 9.456 |
| 64MB | 7 | 2341 | 0.864 | 57.968 | 3095.952 | 4036.272 | 22.816 | 28.320 | 1163.968 | 8101.808 |

### IP

| Size | CTA | block0 epochs | pre | load | bcast issue | recvReduce | cast | store issue | endEpoch | kernel elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | 1 | 1 | 0.816 | 0.032 | 0.448 | 1.936 | 0.032 | 0.032 | 0.096 | 3.200 |
| 4KB | 4 | 1 | 0.832 | 0.032 | 0.384 | 3.424 | 0.032 | 0.032 | 0.544 | 4.768 |
| 8KB | 4 | 1 | 0.832 | 0.032 | 0.640 | 4.288 | 0.032 | 0.032 | 0.640 | 5.744 |
| 16KB | 6 | 1 | 0.832 | 0.032 | 1.024 | 7.200 | 0.032 | 0.032 | 0.944 | 8.608 |
| 32KB | 7 | 2 | 0.864 | 0.064 | 1.664 | 7.056 | 0.064 | 0.064 | 3.440 | 9.920 |
| 64MB | 7 | 2341 | 0.832 | 58.560 | 3095.728 | 4052.576 | 23.008 | 28.448 | 1153.360 | 8097.952 |

## 趋势结论（结合动态 CTA 与 GPU 执行）

- 基本不随消息量增长的是 `pre`：OOP P50 始终在 0.800–0.864 us。原因是它在 epoch 循环外，每次 kernel/block0 只做一次初始化。
- 4KB、8KB、16KB 的 block0 都只有 1 个 epoch，但活跃线程约从 128、256 增到约 342（采样 warp 数 4、8、12）。因此 `bcast_issue` 的 0.384→0.640→1.024 us、`endEpoch` 的 0.576→0.688→0.912 us 不是 epoch 数增加导致，而更符合更多并发线程对 peer store 路径、LSU/store queue、互连注入及 CTA 协作收尾造成的压力。
- 32KB 使用 7 CTA，block0 跨 1–2 个 epoch；`load/cast/store_issue` 相比 16KB 约翻倍，符合部分线程执行第二个 epoch。`endEpoch` 增到 3.360 us，说明第二轮协议推进与 CTA 内收尾的累计成本明显。
- `recvReduce` 不严格单调：OOP P50 从 8B/4KB/8KB/16KB 的 1.824/3.472/4.432/7.728 us 到 32KB 回落为 6.512 us，但 32KB P95 高达 60.931 us。它由对端 store 到达顺序、NVLink/NVSwitch 路径、L2 一致性可见性和 warp 调度共同决定，polling 使尾部抖动远大于纯算术阶段。
- 64MB 时 CTA 数不再增加（仍为 7），block0 变成约 2341 个 epoch，所以循环内阶段按累计工作显著增长：OOP `load` 57.968 us、`bcast_issue` 3095.952 us、`recvReduce` 4036.272 us、`endEpoch` 1163.968 us；`pre` 仍约 0.864 us。按数量级看，稳态主要花在 peer store 发射/背压、接收轮询等待和 epoch 协议推进，而非 load/cast/store 最终写。
- 各阶段 P50 是分别对阶段最大值统计的，最大值可能来自不同 rank/warp；不能把表内 P50 简单相加当 kernel 时间。`kernel_elapsed` 是同一条 trace 自 kernel 起点到 printf 前的整体区间。

## recvReduce polling

| Size | Mode | rounds/epoch P50 | rounds/epoch P95 | wrap | aborted |
|---|---|---:|---:|---:|---:|
| 8B | OOP | 3.000 | 10.550 | 0 | 0 |
| 8B | IP | 3.000 | 15.100 | 0 | 0 |
| 4KB | OOP | 6.000 | 39.050 | 0 | 0 |
| 4KB | IP | 6.000 | 13.050 | 0 | 0 |
| 8KB | OOP | 7.000 | 19.200 | 0 | 0 |
| 8KB | IP | 5.000 | 25.050 | 0 | 0 |
| 16KB | OOP | 10.000 | 26.900 | 0 | 0 |
| 16KB | IP | 8.000 | 29.000 | 0 | 0 |
| 32KB | OOP | 4.000 | 238.000 | 0 | 0 |
| 32KB | IP | 5.000 | 26.000 | 0 | 0 |
| 64MB | OOP | 1.649 | 1.756 | 0 | 0 |
| 64MB | IP | 1.641 | 1.779 | 0 | 0 |

## nccl-tests 外层结果（含 device printf 干扰）

| Size | OOP time us | OOP busbw GB/s | IP time us | IP busbw GB/s | wrong |
|---|---:|---:|---:|---:|---:|
| 8B | 59.490 | 0.000000 | 59.440 | 0.000000 | 0 |
| 4KB | 67.580 | 0.110000 | 66.860 | 0.110000 | 0 |
| 8KB | 75.140 | 0.190000 | 74.770 | 0.190000 | 0 |
| 16KB | 89.940 | 0.320000 | 88.700 | 0.320000 | 0 |
| 32KB | 105.550 | 0.540000 | 96.510 | 0.590000 | 0 |
| 64MB | 8197.530 | 14.330000 | 8190.400 | 14.340000 | 0 |

## 数据解释

- `pre` 每次 kernel 只执行一次，理论上不随 epoch 线性增长；它主要反映参数、rank/peer 指针、epoch 初值等前置准备。
- `load`、`bcast_issue`、`recvReduce`、`cast`、`store_issue`、`endEpoch` 都在 epoch 循环内累计，增长首先取决于 block0 实际承担的 epoch 数，而不是消息总字节单独决定。动态 CTA 把消息切给多个 CTA，所以不能再用 `ceil(bytes/4096)` 当作 block0 epoch 数。
- `load` 从全局地址空间读取；请求若命中 L2 就由 L2 返回，否则由 HBM/GMEM 补入 L2 后返回。本实验有 warmup，倾向热缓存，但没有 L2 hit counter，不能把计时直接断言为纯 L2 或纯 HBM。
- `bcast_issue` 是向 peers 对应对称地址发出 store 的路径；无 system fence 后很短且不证明对端已经可见。对端到达差异会体现为本地 `recvReduce` 对本地对称接收槽的轮询等待，因此它通常是最敏感、最易抖动的阶段。
- `endEpoch` 维护 LL epoch/flag 与槽位复用协议；它随 epoch 累计，但单 epoch 工作量较固定，通常比数据等待型 `recvReduce` 更稳定。
- 只打印 block0 是为了控制插桩扰动。其他 CTA 的时间没有被采样，所以这些阶段值不能声称是整个 grid 的 CTA 最大值；外层 nccl-tests 时间覆盖整个 kernel，但被 device printf 显著扰动，不能当无插桩 baseline。
- 完整性检查以每个 rank 的 stdout 为主：六个尺寸均达到预期调用数，无需从合并日志补样。64MB 合并日志因多 rank device printf 字节交错产生 20 条结构非法候选，已按 fence 字段、字段范围和 `poll_calls==active_epochs` 不变量拒绝；详情见 `trace_integrity.csv`。

## 证据文件

- `cta_runtime_evidence.csv`: 每个尺寸实际 kernel、nchannels/CTA。
- `trace_integrity.csv`: per-rank 原始记录与合并日志补齐审计。
- `measured_phase_records.csv`: 严格选出的 10 次 measured 原始记录。
- `block0_sampled_critical_phase_summary.csv`: 阶段 P50/P95。
- `block0_epoch_summary.csv`: block0 active/total epoch。
- `polling_summary.csv`: polling rounds/epoch。
- `benchmark_summary.csv`: nccl-tests 外层结果。
