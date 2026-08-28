# AGxLL_R 8-rank 分阶段计时分析报告

## 测试配置

```text
host/container: 172.31.128.219 / weicheng_sccl_test
GPU/ranks:      8 x NVIDIA H20 / 8 ranks, 1 GPU per rank
collective:     AllReduce float32 sum
mode:           D0 -R 2
kernel:         NCCL_SYM_KERNEL=AllReduce_AGxLL_R
CTAs:           NCCL_SYM_CTAS=1
NVLS:           NCCL_NVLS_ENABLE=0
sizes:          8B, 16KB, 32KB, 64MB
warmup/measured: 5 / 10
validation:     -c 1, all #wrong=0
libnccl sha256: 99480377fc23d0ceb260e7c5e0609521c2f020b33c05d1e4329c06294be343f9
```

计时值是插桩 kernel 中 `%globaltimer` 的名义 ns 差值。16KB/32KB/64MB 每次 invocation 采样每个 warp 的 lane 0；8B 只有 thread 0 活跃。下表的阶段时间是每次迭代中所有已采样 rank/thread 的最大值，再对 10 次 measured iteration 取 P50/P95，因此是保守的 sampled-critical-thread 估计，不是 CTA barrier 定义的精确阶段墙钟时间。

## 8B：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 1.152 | 1.170 | 1.152 | 1.184 |
| load | 0.032 | 0.032 | 0.032 | 0.032 |
| bcast_completed | 1.856 | 1.906 | 1.824 | 1.874 |
| recvReduce | 1.232 | 17.440 | 1.360 | 3.299 |
| cast | 0.032 | 0.032 | 0.032 | 0.032 |
| store_completed | 0.608 | 1.083 | 0.608 | 1.195 |
| endEpoch | 0.096 | 0.096 | 0.096 | 0.096 |
| kernel_elapsed_before_printf | 4.928 | 21.166 | 5.072 | 7.341 |

## 16KB：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 1.168 | 1.184 | 1.152 | 1.184 |
| load | 0.144 | 0.178 | 0.128 | 0.160 |
| bcast_completed | 12.784 | 13.211 | 12.688 | 13.344 |
| recvReduce | 10.624 | 81.762 | 9.888 | 12.190 |
| cast | 0.416 | 0.530 | 0.400 | 0.448 |
| store_completed | 4.064 | 5.000 | 4.112 | 5.682 |
| endEpoch | 4.064 | 4.872 | 4.208 | 4.790 |
| kernel_elapsed_before_printf | 27.968 | 100.274 | 27.440 | 30.338 |

## 32KB：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 1.184 | 1.184 | 1.152 | 1.184 |
| load | 0.256 | 0.288 | 0.256 | 0.288 |
| bcast_completed | 24.960 | 25.318 | 24.896 | 25.637 |
| recvReduce | 12.480 | 64.072 | 12.176 | 22.360 |
| cast | 0.736 | 0.867 | 0.720 | 0.850 |
| store_completed | 7.808 | 8.419 | 7.904 | 9.458 |
| endEpoch | 6.048 | 6.901 | 7.120 | 7.746 |
| kernel_elapsed_before_printf | 46.896 | 98.432 | 46.176 | 57.738 |

## 64MB：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 1.152 | 1.184 | 1.184 | 1.202 |
| load | 366.720 | 370.069 | 368.144 | 369.566 |
| bcast_completed | 52014.400 | 52030.702 | 51806.128 | 51822.398 |
| recvReduce | 18592.000 | 18605.149 | 18663.232 | 18782.355 |
| cast | 592.400 | 597.208 | 606.528 | 616.381 |
| store_completed | 13789.376 | 13801.747 | 13745.184 | 13804.499 |
| endEpoch | 6599.888 | 6649.733 | 6731.968 | 6785.107 |
| kernel_elapsed_before_printf | 89075.728 | 89105.240 | 88926.176 | 89086.437 |

## 不同数据量：累计阶段耗时比较

### OOP sampled-critical P50

| Size | pre | load | bcast completed | recvReduce | cast | store completed | endEpoch | kernel elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | 1.152 | 0.032 | 1.856 | 1.232 | 0.032 | 0.608 | 0.096 | 4.928 |
| 16KB | 1.168 | 0.144 | 12.784 | 10.624 | 0.416 | 4.064 | 4.064 | 27.968 |
| 32KB | 1.184 | 0.256 | 24.960 | 12.480 | 0.736 | 7.808 | 6.048 | 46.896 |
| 64MB | 1.152 | 366.720 | 52014.400 | 18592.000 | 592.400 | 13789.376 | 6599.888 | 89075.728 |

### IP sampled-critical P50

| Size | pre | load | bcast completed | recvReduce | cast | store completed | endEpoch | kernel elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | 1.152 | 0.032 | 1.824 | 1.360 | 0.032 | 0.608 | 0.096 | 5.072 |
| 16KB | 1.152 | 0.128 | 12.688 | 9.888 | 0.400 | 4.112 | 4.208 | 27.440 |
| 32KB | 1.152 | 0.256 | 24.896 | 12.176 | 0.720 | 7.904 | 7.120 | 46.176 |
| 64MB | 1.184 | 368.144 | 51806.128 | 18663.232 | 606.528 | 13745.184 | 6731.968 | 88926.176 |

## Bcast/Store：发出与 fence 尾部拆分

以下仍是 sampled-critical P50。`completed` 等于 `issue + fence tail`，但因为各列的 P50 可能来自不同迭代，表内分项四舍五入后不要求严格逐项相加。

| Size | Mode | bcast issue | bcast fence tail | bcast completed | store issue | store fence tail | store completed |
|---|---|---:|---:|---:|---:|---:|---:|
| 8B | OOP | 0.384 | 1.520 | 1.856 | 0.032 | 0.608 | 0.608 |
| 8B | IP | 0.368 | 1.504 | 1.824 | 0.032 | 0.608 | 0.608 |
| 16KB | OOP | 5.280 | 8.768 | 12.784 | 0.128 | 4.016 | 4.064 |
| 16KB | IP | 5.280 | 8.672 | 12.688 | 0.128 | 4.048 | 4.112 |
| 32KB | OOP | 10.352 | 17.008 | 24.960 | 0.192 | 7.696 | 7.808 |
| 32KB | IP | 10.320 | 16.752 | 24.896 | 0.192 | 7.824 | 7.904 |
| 64MB | OOP | 23056.928 | 31595.280 | 52014.400 | 167.904 | 13624.608 | 13789.376 |
| 64MB | IP | 22902.784 | 31630.176 | 51806.128 | 167.424 | 13582.240 | 13745.184 |

## 不同数据量：每 epoch 阶段耗时比较

这里使用所有 measured rank/warp 样本的 P50，并除以 `activeEpochs`。

### OOP per-epoch P50

| Size | load | bcast completed | recvReduce | cast | store completed | endEpoch |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 0.0000 | 1.7280 | 0.7200 | 0.0320 | 0.6080 | 0.0640 |
| 16KB | 0.0160 | 2.9920 | 1.4400 | 0.0320 | 0.8240 | 0.3840 |
| 32KB | 0.0160 | 3.0000 | 1.0760 | 0.0320 | 0.8200 | 0.3200 |
| 64MB | 0.0173 | 3.1401 | 0.9845 | 0.0327 | 0.8246 | 0.2716 |

### IP per-epoch P50

| Size | load | bcast completed | recvReduce | cast | store completed | endEpoch |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 0.0000 | 1.6960 | 0.9440 | 0.0320 | 0.6080 | 0.0640 |
| 16KB | 0.0160 | 2.9600 | 1.4480 | 0.0320 | 0.8320 | 0.4320 |
| 32KB | 0.0160 | 2.9760 | 1.0960 | 0.0320 | 0.8240 | 0.3120 |
| 64MB | 0.0174 | 3.1252 | 0.9936 | 0.0330 | 0.8227 | 0.2821 |

## recvReduce polling

| Size | Mode | rounds/epoch P50 | rounds/epoch P95 | 单次调用最大轮数 P50 | 单次调用最大轮数 P95 |
|---|---|---:|---:|---:|---:|
| 8B | OOP | 2.000 | 29.150 | 2.0 | 29.1 |
| 8B | IP | 2.500 | 5.000 | 2.5 | 5.0 |
| 16KB | OOP | 2.250 | 89.012 | 6.0 | 352.0 |
| 16KB | IP | 2.250 | 4.500 | 6.0 | 15.0 |
| 32KB | OOP | 1.250 | 25.781 | 3.0 | 198.2 |
| 32KB | IP | 1.375 | 3.812 | 4.0 | 23.5 |
| 64MB | OOP | 1.051 | 1.066 | 10.0 | 31.0 |
| 64MB | IP | 1.054 | 1.078 | 10.0 | 129.5 |

## nccl-tests 外层结果（插桩版本）

| Size | OOP time (us) | OOP busbw (GB/s) | IP time (us) | IP busbw (GB/s) | #wrong |
|---|---:|---:|---:|---:|---:|
| 8B | 55.210 | 0.000000 | 53.870 | 0.000000 | 0 |
| 16KB | 118.150 | 0.240000 | 105.120 | 0.270000 | 0 |
| 32KB | 144.530 | 0.400000 | 125.720 | 0.460000 | 0 |
| 64MB | 89141.000 | 1.320000 | 89030.000 | 1.320000 | 0 |

这些外层时间来自同时包含 globaltimer、system fence、poll counter 和 device printf 的诊断库，不是未插桩性能 baseline。printf 位于被记录的 `kernel_elapsed_before_printf` 之后，但仍进入 nccl-tests 的完整 kernel 时间。

## 主要观察

- 8B OOP：sampled-critical P50 中最大阶段是 `bcast_completed`（1.856 us）。
- 8B IP：sampled-critical P50 中最大阶段是 `bcast_completed`（1.824 us）。
- 16KB OOP：sampled-critical P50 中最大阶段是 `bcast_completed`（12.784 us）。
- 16KB IP：sampled-critical P50 中最大阶段是 `bcast_completed`（12.688 us）。
- 32KB OOP：sampled-critical P50 中最大阶段是 `bcast_completed`（24.960 us）。
- 32KB IP：sampled-critical P50 中最大阶段是 `bcast_completed`（24.896 us）。
- 64MB OOP：sampled-critical P50 中最大阶段是 `bcast_completed`（52014.400 us）。
- 64MB IP：sampled-critical P50 中最大阶段是 `bcast_completed`（51806.128 us）。
- `bcast_completed = bcast_issue + bcast_fence_tail`，`store_completed = store_issue + store_fence_tail`；不能再把子项与 completed 重复相加。
- 64MB OOP 的 bcast sampled-critical P50 拆成约 23.057 ms issue 与 31.595 ms fence tail；store 拆成约 0.168 ms issue 与 13.625 ms fence tail。completion-enforced 结果明显受每 epoch system fence 支配，不能解释为原生 kernel 的裸搬运时间。
- 16KB/32KB OOP 的第一个 measured iteration 出现 recvReduce/polling 长尾；例如 16KB 第 0 次 sampled max 为 137.504 us，其余多数约 6.368–13.632 us。报告保留该样本，所以 P95 明显高于 P50。
- 16KB、32KB、64MB 的 per-epoch P50 已趋于稳定：bcast completed 约 2.96–3.14 us，recvReduce 约 0.98–1.45 us，store completed 约 0.82–0.83 us。累计时间随 epoch 数近似增长。
- 8B 只有 thread 0 活跃，不能和后面三个 full-epoch size 按相同的 512-thread 并行度直接比较；它主要反映单 Pack 固定开销。
- 各阶段由不同线程/warp 流水执行，阶段 P50 或 sampled max 不能直接相加成 whole-kernel 时间；完整边界看 CUDA Event/nccl-tests，未插桩 baseline 需另跑。
- polling rounds 与阶段时间来自同一个计数插桩版本；额外 live state 可能改变寄存器分配，因此它们是诊断证据，不是原生 kernel 常数。

## 数据文件

- `measured_phase_records.csv`：严格筛选后的全部 measured trace。
- `phase_distribution_by_size_mode.csv`：per-thread-record 分布。
- `sampled_critical_phase_summary.csv`：每迭代 sampled-thread max 的 10 次分布。
- `phase_per_epoch_distribution.csv`：除以 activeEpochs 后的分布。
- `polling_summary.csv`：polling rounds 统计。
- `benchmark_summary.csv`：nccl-tests 表格结果。
