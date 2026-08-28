# AGxLL_R timer-only：8-rank 分阶段计时报告

## 测试配置

```text
host/container: 172.31.128.219 / weicheng_sccl_test
GPU/ranks:      8 x NVIDIA H20 / 8 ranks, 1 GPU per rank
collective:     AllReduce float32 sum
mode:           D0 -R 2
kernel:         NCCL_SYM_KERNEL=AllReduce_AGxLL_R
CTAs/rank:      NCCL_SYM_CTAS=1; runtime log nchannels=1
NVLS:           NCCL_NVLS_ENABLE=0
sizes:          8B, 4KB, 8KB, 16KB, 32KB, 64MB
warmup/measured: 5 / 10; agg_iters=1; cycles=1
validation:     -c 1, all OOP/IP #wrong=0
instrumentation: timer-only, no __threadfence_system()
libnccl sha256: 23ef893d76e33c2538967888b510f1644c6759eddbf423a660fef8b5e5d62355
```

阶段计时来自 `%globaltimer`。`load`、`recvReduce` 使用结果依赖定义完成；`bcast_issue` 和 `store_issue` 只表示对应函数/指令路径返回，不表示远端已经观察数据。每次 measured iteration 先取所有采样 rank/warp-lane0 的最大值，再对严格选出的 10 次迭代取 P50/P95。它是 sampled-critical-thread 估计，不是人为插入 CTA barrier 后的阶段墙钟。

## 8B：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 0.736 | 0.850 | 0.736 | 0.768 |
| load | 0.032 | 0.032 | 0.032 | 0.064 |
| bcast_issue | 0.416 | 0.434 | 0.384 | 0.416 |
| recvReduce | 1.712 | 36.590 | 1.824 | 10.805 |
| cast | 0.032 | 0.032 | 0.032 | 0.032 |
| store_issue | 0.032 | 0.032 | 0.032 | 0.032 |
| endEpoch | 0.096 | 0.096 | 0.096 | 0.096 |
| kernel_elapsed_before_printf | 2.944 | 37.795 | 3.040 | 11.986 |

## 4KB：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 0.768 | 0.821 | 0.768 | 0.786 |
| load | 0.032 | 0.064 | 0.032 | 0.064 |
| bcast_issue | 1.440 | 1.504 | 1.472 | 1.490 |
| recvReduce | 6.272 | 40.515 | 5.504 | 12.453 |
| cast | 0.032 | 0.050 | 0.032 | 0.032 |
| store_issue | 0.032 | 0.050 | 0.032 | 0.064 |
| endEpoch | 1.056 | 1.301 | 0.976 | 1.197 |
| kernel_elapsed_before_printf | 8.480 | 42.488 | 7.696 | 14.520 |

## 8KB：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 0.784 | 0.832 | 0.768 | 0.800 |
| load | 0.064 | 0.082 | 0.064 | 0.096 |
| bcast_issue | 2.720 | 2.784 | 2.704 | 2.752 |
| recvReduce | 7.632 | 28.578 | 8.672 | 13.091 |
| cast | 0.064 | 0.082 | 0.064 | 0.064 |
| store_issue | 0.064 | 0.096 | 0.064 | 0.096 |
| endEpoch | 1.552 | 1.792 | 1.648 | 1.920 |
| kernel_elapsed_before_printf | 11.264 | 32.054 | 12.224 | 16.707 |

## 16KB：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 0.784 | 0.896 | 0.784 | 0.914 |
| load | 0.128 | 0.128 | 0.128 | 0.160 |
| bcast_issue | 5.264 | 5.330 | 5.248 | 5.312 |
| recvReduce | 11.104 | 1259.208 | 10.320 | 1287.298 |
| cast | 0.096 | 0.128 | 0.096 | 0.128 |
| store_issue | 0.128 | 0.128 | 0.128 | 0.146 |
| endEpoch | 2.768 | 3.122 | 2.880 | 3.075 |
| kernel_elapsed_before_printf | 17.808 | 1265.693 | 17.248 | 1293.597 |

## 32KB：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 0.768 | 0.906 | 0.768 | 0.800 |
| load | 0.256 | 0.256 | 0.256 | 0.288 |
| bcast_issue | 10.368 | 10.450 | 10.192 | 10.371 |
| recvReduce | 14.784 | 34.438 | 17.040 | 21.842 |
| cast | 0.176 | 0.192 | 0.176 | 0.210 |
| store_issue | 0.192 | 0.224 | 0.192 | 0.192 |
| endEpoch | 5.184 | 5.554 | 5.200 | 5.794 |
| kernel_elapsed_before_printf | 28.368 | 47.837 | 29.680 | 35.062 |

## 64MB：各阶段耗时

| 阶段 | OOP P50 (us) | OOP P95 (us) | IP P50 (us) | IP P95 (us) |
|---|---:|---:|---:|---:|
| pre | 0.800 | 0.864 | 0.784 | 0.864 |
| load | 357.776 | 358.491 | 357.584 | 360.435 |
| bcast_issue | 22611.136 | 22632.171 | 22368.560 | 22386.787 |
| recvReduce | 24140.176 | 24174.390 | 24051.776 | 24103.530 |
| cast | 143.088 | 144.061 | 143.984 | 145.507 |
| store_issue | 180.480 | 181.542 | 181.248 | 182.794 |
| endEpoch | 7858.160 | 7938.888 | 7916.816 | 7956.197 |
| kernel_elapsed_before_printf | 53255.232 | 53276.333 | 52922.608 | 52937.050 |

## 不同数据量下各阶段比较

### OOP sampled-critical P50

| Size | epochs | pre | load | bcast issue | recvReduce | cast | store issue | endEpoch | kernel elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | 1 | 0.736 | 0.032 | 0.416 | 1.712 | 0.032 | 0.032 | 0.096 | 2.944 |
| 4KB | 1 | 0.768 | 0.032 | 1.440 | 6.272 | 0.032 | 0.032 | 1.056 | 8.480 |
| 8KB | 2 | 0.784 | 0.064 | 2.720 | 7.632 | 0.064 | 0.064 | 1.552 | 11.264 |
| 16KB | 4 | 0.784 | 0.128 | 5.264 | 11.104 | 0.096 | 0.128 | 2.768 | 17.808 |
| 32KB | 8 | 0.768 | 0.256 | 10.368 | 14.784 | 0.176 | 0.192 | 5.184 | 28.368 |
| 64MB | 16384 | 0.800 | 357.776 | 22611.136 | 24140.176 | 143.088 | 180.480 | 7858.160 | 53255.232 |

### IP sampled-critical P50

| Size | epochs | pre | load | bcast issue | recvReduce | cast | store issue | endEpoch | kernel elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | 1 | 0.736 | 0.032 | 0.384 | 1.824 | 0.032 | 0.032 | 0.096 | 3.040 |
| 4KB | 1 | 0.768 | 0.032 | 1.472 | 5.504 | 0.032 | 0.032 | 0.976 | 7.696 |
| 8KB | 2 | 0.768 | 0.064 | 2.704 | 8.672 | 0.064 | 0.064 | 1.648 | 12.224 |
| 16KB | 4 | 0.784 | 0.128 | 5.248 | 10.320 | 0.096 | 0.128 | 2.880 | 17.248 |
| 32KB | 8 | 0.768 | 0.256 | 10.192 | 17.040 | 0.176 | 0.192 | 5.200 | 29.680 |
| 64MB | 16384 | 0.784 | 357.584 | 22368.560 | 24051.776 | 143.984 | 181.248 | 7916.816 | 52922.608 |

## 每 epoch P50 比较

这里对每条 measured rank/warp-lane0 记录先除以 `activeEpochs`，再取总体 P50。单位为 us/epoch。

### OOP

| Size | load | bcast issue | recvReduce | cast | store issue | endEpoch |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 0.0000 | 0.2880 | 1.2640 | 0.0000 | 0.0000 | 0.0640 |
| 4KB | 0.0000 | 1.2480 | 3.4560 | 0.0000 | 0.0000 | 0.3840 |
| 8KB | 0.0160 | 1.1680 | 2.6560 | 0.0000 | 0.0160 | 0.3360 |
| 16KB | 0.0160 | 1.1360 | 2.0640 | 0.0080 | 0.0080 | 0.3520 |
| 32KB | 0.0160 | 1.1360 | 1.5640 | 0.0080 | 0.0080 | 0.3600 |
| 64MB | 0.0174 | 1.2920 | 1.4046 | 0.0083 | 0.0104 | 0.3724 |

### IP

| Size | load | bcast issue | recvReduce | cast | store issue | endEpoch |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 0.0000 | 0.2560 | 1.2640 | 0.0000 | 0.0000 | 0.0640 |
| 4KB | 0.0000 | 1.2160 | 2.9280 | 0.0000 | 0.0000 | 0.3520 |
| 8KB | 0.0160 | 1.1680 | 2.3040 | 0.0000 | 0.0160 | 0.3520 |
| 16KB | 0.0160 | 1.1360 | 1.9520 | 0.0080 | 0.0080 | 0.3760 |
| 32KB | 0.0160 | 1.1300 | 1.6760 | 0.0080 | 0.0120 | 0.3560 |
| 64MB | 0.0177 | 1.2758 | 1.4021 | 0.0083 | 0.0104 | 0.3692 |

## recvReduce polling

| Size | Mode | rounds/epoch P50 | rounds/epoch P95 | wrap | aborted |
|---|---|---:|---:|---:|---:|
| 8B | OOP | 3.000 | 45.400 | 0 | 0 |
| 8B | IP | 3.500 | 26.050 | 0 | 0 |
| 4KB | OOP | 7.000 | 94.000 | 0 | 0 |
| 4KB | IP | 6.000 | 39.000 | 0 | 0 |
| 8KB | OOP | 5.500 | 19.675 | 0 | 0 |
| 8KB | IP | 4.000 | 15.000 | 0 | 0 |
| 16KB | OOP | 3.500 | 1612.750 | 0 | 0 |
| 16KB | IP | 3.250 | 1671.300 | 0 | 0 |
| 32KB | OOP | 2.250 | 12.375 | 0 | 0 |
| 32KB | IP | 2.500 | 5.250 | 0 | 0 |
| 64MB | OOP | 1.672 | 1.805 | 0 | 0 |
| 64MB | IP | 1.668 | 1.807 | 0 | 0 |

## nccl-tests 外层结果

| Size | OOP time (us) | OOP busbw (GB/s) | IP time (us) | IP busbw (GB/s) | #wrong |
|---|---:|---:|---:|---:|---:|
| 8B | 57.480 | 0.000000 | 52.520 | 0.000000 | 0 |
| 4KB | 94.040 | 0.080000 | 88.170 | 0.080000 | 0 |
| 8KB | 94.910 | 0.150000 | 91.060 | 0.160000 | 0 |
| 16KB | 324.180 | 0.090000 | 327.630 | 0.090000 | 0 |
| 32KB | 112.960 | 0.510000 | 109.900 | 0.520000 | 0 |
| 64MB | 53341.800 | 2.200000 | 53009.600 | 2.220000 | 0 |

## 运行路径证据

- 8B: `AllReduce [Symmetric]: 8 Bytes -> Kernel AllReduce_AGxLL_R nchannels 1 nthreads 512`
- 4KB: `AllReduce [Symmetric]: 4096 Bytes -> Kernel AllReduce_AGxLL_R nchannels 1 nthreads 512`
- 8KB: `AllReduce [Symmetric]: 8192 Bytes -> Kernel AllReduce_AGxLL_R nchannels 1 nthreads 512`
- 16KB: `AllReduce [Symmetric]: 16384 Bytes -> Kernel AllReduce_AGxLL_R nchannels 1 nthreads 512`
- 32KB: `AllReduce [Symmetric]: 32768 Bytes -> Kernel AllReduce_AGxLL_R nchannels 1 nthreads 512`
- 64MB: `AllReduce [Symmetric]: 67108864 Bytes -> Kernel AllReduce_AGxLL_R nchannels 1 nthreads 512`

## 主要结论

- 8B OOP: sampled-critical P50 最大阶段为 `recvReduce`，1.712 us。
- 8B IP: sampled-critical P50 最大阶段为 `recvReduce`，1.824 us。
- 4KB OOP: sampled-critical P50 最大阶段为 `recvReduce`，6.272 us。
- 4KB IP: sampled-critical P50 最大阶段为 `recvReduce`，5.504 us。
- 8KB OOP: sampled-critical P50 最大阶段为 `recvReduce`，7.632 us。
- 8KB IP: sampled-critical P50 最大阶段为 `recvReduce`，8.672 us。
- 16KB OOP: sampled-critical P50 最大阶段为 `recvReduce`，11.104 us。
- 16KB IP: sampled-critical P50 最大阶段为 `recvReduce`，10.320 us。
- 32KB OOP: sampled-critical P50 最大阶段为 `recvReduce`，14.784 us。
- 32KB IP: sampled-critical P50 最大阶段为 `recvReduce`，17.040 us。
- 64MB OOP: sampled-critical P50 最大阶段为 `recvReduce`，24140.176 us。
- 64MB IP: sampled-critical P50 最大阶段为 `recvReduce`，24051.776 us。
- 去掉 fence 后，`bcast_issue`/`store_issue` 不再包含 system-scope fence 等待；尚未就绪造成的等待会体现在后续 `recvReduce` polling 中。
- 4KB 是一个完整 epoch；8KB/16KB/32KB 分别是 2/4/8 个 epoch，64MB 是 16384 个 epoch。累计阶段随 epoch 数增长，per-epoch 指标更适合比较稳态成本。
- 8B 只有 warp 0 的 lane 0 活跃，不能按与 4KB 以上相同的 16-warp 采样覆盖直接比较。
- `kernel_elapsed_before_printf` 的时间戳位于 device printf 之前；nccl-tests 外层时间仍包含 printf 开销，因此外层结果不是无插桩性能 baseline。

## 数据文件

- `measured_phase_records.csv`: 严格筛选的 10 次 measured trace。
- `iteration_sampled_thread_max.csv`: 每次 measured iteration 的 sampled-thread 最大值。
- `sampled_critical_phase_summary.csv`: 上述 10 个最大值的统计。
- `phase_per_epoch_distribution.csv`: per-epoch 分布。
- `polling_summary.csv`: recvReduce polling 统计。
- `benchmark_summary.csv`: nccl-tests 外层结果。
