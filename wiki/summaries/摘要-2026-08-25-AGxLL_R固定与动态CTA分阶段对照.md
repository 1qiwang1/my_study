---
title: 摘要 — AGxLL_R 固定 1 CTA 与动态 CTA 分阶段对照
tags: [AI-Infra, 通信, NCCL, CUDA, AGxLL_R, CTA, 性能分析, 摘要]
source: Codex 对话：2026-08-25（219 固定 1 CTA 与 211 动态 CTA 的 timer-only 对照分析）
ingested: 2026-08-25
---

# 摘要：AGxLL_R 固定 1 CTA 与动态 CTA 分阶段对照

## 一句话总结

固定 1 CTA 时，AGxLL_R 各循环阶段主要随该 CTA 承担的 epoch 数累计；NCCL 动态选择 4/6/7 CTA 后，block0 的 epoch 数显著下降，但更多 CTA 会并发竞争 L2、LSU、NVLink/NVSwitch 注入路径和 warp 调度资源，因此 `recvReduce` 与 barrier 长尾不能仅按 CTA 数线性预测。

## 实验与证据边界

- 共同配置：8 rank、8×H20、AllReduce float32 sum、D0 `-R 2`、`NCCL_NVLS_ENABLE=0`、`NCCL_SYM_KERNEL=AllReduce_AGxLL_R`、warmup 5、measured 10、正确性 `#wrong=0`。
- 219：`NCCL_SYM_CTAS=1`，所有数据量固定 1 CTA/rank。
- 211：`NCCL_SYM_CTAS` unset 且不传 `-V`，运行时 CTA/rank 为 1、4、4、6、7、7。
- 两组均为 timer-only，无 `__threadfence_system()`；`bcast_issue`/`store_issue` 只到函数或 store 发射路径返回，不表示远端观察完成或写回 HBM。
- 采样仅覆盖 block0 的活跃 warp leader；`kernel_elapsed` 是 block0 采样线程从 kernel 起点到 device printf 前的区间，不是整个 grid 的 CUDA Event 时间。
- 两组来自不同主机（219 与 211），因此不是严格同机 CTA A/B；数量级与 per-epoch 趋势可用于机制分析，不能把全部差异归因于 CTA 数。

## CTA、活跃线程与 epoch

一个线程每个 epoch 处理一个 8B `Pack`，完整 512-thread CTA 每 epoch 最多处理 4096B。

| Size | 219 CTA/rank | 219 block0 epochs | 211 CTA/rank | 211 block0 epochs | 211 block0 sampled warps |
|---|---:|---:|---:|---:|---:|
| 8B | 1 | 1 | 1 | 1 | 1 |
| 4KB | 1 | 1 | 4 | 1 | 4 |
| 8KB | 1 | 2 | 4 | 1 | 8 |
| 16KB | 1 | 4 | 6 | 1 | 12 |
| 32KB | 1 | 8 | 7 | 1–2 | 16 |
| 64MB | 1 | 16384 | 7 | 2340–2341 | 16 |

动态 CTA 按 1KiB cell 分片。4KB、8KB、16KB 的 block0 虽然都只有一个 epoch，但活跃线程数量依次增加；所以这些尺寸仍能观察到并发线程数带来的 LSU、store queue、互连注入和 CTA 收尾压力。

## OOP sampled-critical P50 对照

格式为“219 固定 1 CTA → 211 动态 CTA”，单位 μs。

| Size | pre | load | bcast issue | recvReduce | cast | store issue | endEpoch | block0 kernel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | .736→.800 | .032→.032 | .416→.448 | 1.712→1.824 | .032→.032 | .032→.032 | .096→.096 | 2.944→3.152 |
| 4KB | .768→.832 | .032→.032 | 1.440→.384 | 6.272→3.472 | .032→.032 | .032→.032 | 1.056→.576 | 8.480→5.040 |
| 8KB | .784→.832 | .064→.032 | 2.720→.640 | 7.632→4.432 | .064→.032 | .064→.032 | 1.552→.688 | 11.264→5.984 |
| 16KB | .784→.832 | .128→.032 | 5.264→1.024 | 11.104→7.728 | .096→.032 | .128→.032 | 2.768→.912 | 17.808→9.520 |
| 32KB | .768→.864 | .256→.064 | 10.368→1.632 | 14.784→6.512 | .176→.064 | .192→.064 | 5.184→3.360 | 28.368→9.456 |
| 64MB | .800→.864 | 357.776→57.968 | 22611.136→3095.952 | 24140.176→4036.272 | 143.088→22.816 | 180.480→28.320 | 7858.160→1163.968 | 53255.232→8101.808 |

各阶段分别取最大值后再统计 P50，最大值可能来自不同 rank/warp，因此不能把同一行的阶段 P50 相加当 kernel 时间。

## 分阶段软硬件解释

### pre：基本不随数据量变化

- 边界：`kernelBegin → 第一个活跃线程的 loadBegin`。
- 包含参数 handler、LL A2A session、rank/team/peer 指针、CTA 工作范围、Pack/epoch 初值等准备。
- 位于 epoch 循环外；两组 P50 都稳定在约 0.74–0.86μs。

### load：主要随每 CTA epoch 数增长

- `loadPack` 从 global address 读取，数据可能命中本地 L2，也可能由 HBM 回填 L2；结果经 `dependentConsume` 后才打结束点，表示 load-to-use 完成。
- 固定 1 CTA 的 4/8/16/32KB 分别为 1/2/4/8 epoch，对应 load .032/.064/.128/.256μs，近似严格线性。
- 动态 CTA 的 4/8/16KB block0 都只有一个 epoch，因此均约 .032μs；32KB出现第二个 partial epoch后为 .064μs。
- 64MB per-epoch：固定 1 CTA 约21.84ns，动态7 CTA约24.76ns，说明稳态单epoch load成本相近。
- `.032μs` 已接近当前时间戳观测粒度；没有 L2 hit counter，不能由该数值断言纯 L2 或纯 HBM。

### bcast issue：受 epoch 数和单 epoch 并发线程共同影响

- NVLS=0时，每个活跃线程遍历8个rank，向各rank LL slot发出一个16B `st.relaxed.sys.v4.u32`，其中同时携带8B Pack数据和epoch标记；约为每线程每epoch 8×16B。
- 打点结束于 `bcast()` 返回，无 system fence，不表示peer已经观察到数据。
- 动态 CTA 下 4/8/16KB 都是一个epoch，但活跃warp从4增至8、12，bcast P50由.384增至.640、1.024μs；增长来自更多并发store对LSU、store queue、L2/P2P路由和NVLink注入的压力。
- 64MB per-epoch：固定约1.380μs，动态约1.322μs，长消息稳态单epoch成本接近，总时间主要由epoch数决定。

### recvReduce：随累计工作增长，但尾部不严格单调

- 从 `bcastReturn` 开始，轮询本rank本地LL buffer，批量读取8个rank的slot并核对epoch；全部到齐后读取Pack、做本地reduce，并通过结果依赖确认寄存器结果就绪。
- 它包含对端P2P store到达时间、本地L2可见性、批量poll load、规约运算和warp调度等待，是最敏感的阶段。
- 211动态CTA中，16KB OOP P50为7.728μs，32KB反而为6.512μs，但32KB P95达到60.931μs；消息更大不保证某次数据更晚到齐，P50可下降而长尾上升。
- 64MB polling rounds/epoch P50：固定1 CTA为1.672，动态7 CTA为1.649，几乎相同；但recvReduce/epoch由1.473增至1.724μs。更可能是多CTA并发轮询带来的L2/load pipe/warp调度竞争，也可能包含211/219节点差异，而不是轮询轮数增加。

### cast 与 store issue：单epoch基本固定

- `cast` 是规约累加类型到输出Pack类型的寄存器运算。
- `store_issue` 是将8B Pack写回本rank output global address的store发射路径；无fence，不保证已经写回HBM。
- 64MB per-epoch：cast约8.73ns→9.75ns，store issue约11.02ns→12.10ns，单epoch稳定，总量随CTA承担的epoch数近似线性。

### endEpoch：固定协议成本加 CTA 到达偏斜

- 普通路径执行 `coop.sync()`、epoch递增和slot offset重算；仅32位epoch接近回绕时才清零本地LL slots，本实验不会触发该低概率分支。
- 打点从每线程调用 `endEpoch()` 前开始，因此先到的warp在CTA barrier中等待慢warp，测量值包含CTA内到达偏斜，不只是barrier指令自身延迟。
- 64MB per-epoch：固定1 CTA约.480μs，动态7 CTA约.497μs，稳态非常接近，说明总时间主要按epoch累计。
- 32KB动态CTA的第二个partial epoch和多CTA调度会放大到达不均，endEpoch P50达到3.360μs。

## 64MB 稳态对照

| Phase | 固定1 CTA μs/epoch | 动态7 CTA μs/epoch | 固定总时间/动态总时间 |
|---|---:|---:|---:|
| load | .02184 | .02476 | 6.17× |
| bcast issue | 1.38007 | 1.32249 | 7.30× |
| recvReduce | 1.47340 | 1.72417 | 5.98× |
| cast | .00873 | .00975 | 6.27× |
| store issue | .01102 | .01210 | 6.37× |
| endEpoch | .47962 | .49721 | 6.75× |
| block0 kernel | 3.25044 | 3.46083 | 6.57× |

固定1 CTA有16384个epoch，动态7 CTA的block0约2341个，epoch比约7.0；大多数阶段总时间下降约6–7倍，与工作分片一致。但这只是block0 sampled interval缩短，不能称为整个grid或未插桩kernel获得6.57倍加速。

## 结论分类

- 基本不随数据量变化：`pre`；长消息稳态下的load/cast/store/endEpoch/bcast单epoch成本。
- 主要随每CTA epoch数增长：load、bcast issue、cast、store issue、endEpoch累计时间及block0 kernel区间。
- 即使epoch不变也受活跃线程数影响：bcast issue、recvReduce、endEpoch barrier等待，以及LSU并发压力。
- 最不单调、最容易出现P95长尾：recvReduce，其次是包含CTA到达偏斜的endEpoch和整体kernel区间。

## 产出与双链

- [[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]
- [[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
- [[wiki/concepts/通信/NCCL LL recvReduce polling 计数]]
- [[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]
- 已移除：output/nccl-agxll-timer-only-8rank-20260825/analysis/REPORT.md（2026-09-17 按用户确认清理，提交 ef28733；回溯见其父提交 fd59c6d）
- 已移除：output/nccl-agxll-timer-only-8rank-211-20260825/analysis/REPORT.md（2026-09-03 从库中移除，提交 fb25167；回溯见其父提交 1e379e9）

> **证据状态(2026-09-17 更新)**:上述两份实测产物已不在工作区。20260825 目录经用户确认清理,删除记录见提交 `ef28733`(父提交 `fd59c6d`,含 125 个文件);211-20260825 目录随 2026-09-03 的库整理移除,删除提交 `fb25167`(父提交 `1e379e9`,含 123 个文件)。本摘要与相关概念卡的结论仍以当时的分析文本为准,但**无法在当前工作区复核原始数据**。
