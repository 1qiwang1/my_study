---
title: AGxLL_R CTA 分片与阶段扩展性
tags: [AI-Infra, 通信, NCCL, CUDA, AGxLL_R, CTA, 性能分析]
aliases: [AGxLL_R CTA scaling, AGxLL_R epoch partitioning]
status: active
last_reviewed: 2026-09-14
sources:
  - Codex 对话：2026-08-25 AGxLL_R 固定 1 CTA 与动态 CTA 对照
  - 已移除：output/nccl-agxll-timer-only-8rank-20260825/analysis/REPORT.md（2026-09-17 按用户确认清理，提交 ef28733；回溯见其父提交 fd59c6d）
  - 已移除：output/nccl-agxll-timer-only-8rank-211-20260825/analysis/REPORT.md（2026-09-03 从库中移除，提交 fb25167；回溯见其父提交 1e379e9）
  - raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new.md
---

# AGxLL_R CTA 分片与阶段扩展性

一句话定义：AGxLL_R 的阶段总时间首先由每CTA承担的epoch数决定，同时受单epoch活跃线程数和多CTA对GPU访存、互连与调度资源的并发竞争影响。

## 核心要点

- 每线程每epoch处理一个8B Pack；512-thread CTA的完整epoch最多处理4096B。
- NCCL按1KiB cell把工作分给CTA；增加CTA会减少block0的epoch数，但不会消除全grid的总数据量。
- `pre`位于epoch循环外，基本不随消息量或epoch数增长。
- load、cast、store issue的稳态单epoch成本较固定，累计时间近似随每CTA epoch数线性增长。
- bcast issue既受epoch数影响，也受单epoch活跃线程产生的P2P store并发和NVLink注入背压影响。
- recvReduce包含peer到达等待、本地LL slot polling和reduce，受L2可见性、互连到达顺序及warp调度影响，P50/P95不保证随消息量单调。
- endEpoch普通路径以CTA barrier、epoch递增和slot offset更新为主；计时包含warp到达barrier的偏斜。
- 64MB下，固定1 CTA与动态7 CTA的block0 epoch比约7.0，各阶段总时间大多相差6–7倍；但这只是block0采样区间，不是整个grid的加速比。
- 跨主机固定/动态CTA数据只能支持机制分析；严格CTA因果比较应在同一主机、同一二进制和相邻时间窗口内回测。
- 8-rank AGxLL_R 的等效总线通信量可按 `2(R-1)S=14S` 计：8 B 有效载荷对应 16 B LL record，并发送给其余 7 个 rank；接收规约侧不能再重复乘一次。
- 1 CTA 受控测试中，有效数据 Warp 为 4/8/12/16 时，总线带宽分别约为 8.764/14.420/18.354/21.154 GB/s。数据量与 Warp 数同时变化，因此这些点只能用于构造有效带宽曲线，不能解释成每 CTA 恒定 21.154 GB/s。
- 仅替换系数的原模型会高估 AG 的随数据量增长项；更合理的模型需按实际 launch CTA、最忙 CTA 分片 `S_max` 和有效 Warp 数计算工作量。

## 三类增长来源

| 来源 | 典型阶段 | 观测特征 |
|---|---|---|
| 每CTA epoch累计 | load、cast、store issue、endEpoch | 固定1 CTA时4/8/16/32KB近似按1/2/4/8 epoch增长 |
| 单epoch活跃线程增加 | bcast issue、recvReduce、endEpoch | 动态CTA下4/8/16KB均为1 epoch，但采样warp 4/8/12，阶段时间仍增长 |
| 多CTA并发竞争与到达偏斜 | recvReduce、endEpoch、尾部kernel | polling轮数相近时，单轮成本和P95仍可能增加 |

## 应用/示例

- 分析动态CTA结果时，先读取运行时 `nchannels`，再结合block0 `active_epochs`；不能直接用 `ceil(message_bytes/4096)` 作为block0 epoch数。
- 比较阶段扩展性时同时报告总时间和per-epoch时间；总时间反映分片，per-epoch时间反映稳态硬件成本与竞争。
- 评估CTA调优时需要增加未插桩CUDA Event基线，并采样所有CTA或至少记录每CTA整体区间，才能判断grid关键路径。

## 与其他概念的关系

- 计时边界：[[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
- 数据流：[[wiki/concepts/通信/AGxLL_R 内核数据流]]
- polling：[[wiki/concepts/通信/NCCL LL recvReduce polling 计数]]
- 模型校准：[[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]]
- 缓存与显存：[[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]
- P2P可见性：[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]

## 待深挖(知识缺口)

- 在同一主机回测固定1 CTA与动态CTA，消除211/219节点差异。
- 将trace扩展到所有CTA，确认block0是否等于grid最慢CTA。
- 用L2 hit rate、NVLink吞吐、LSU stall和warp scheduler指标解释动态CTA下recvReduce单epoch增量。
- 增加无device printf、CUDA Event计时的未插桩baseline，量化真实whole-kernel收益。
- 独立改变数据量与有效 Warp 数，分离二者对单 CTA 带宽的贡献。
