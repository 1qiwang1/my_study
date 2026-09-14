---
title: "AGxLL_R 与 RSxLD_AGxST 专题分析-new"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AGxLL_R%20%E4%B8%8E%20RSxLD_AGxST%20%E4%B8%93%E9%A2%98%E5%88%86%E6%9E%90-new/#H2.74068BBA63A87B97"
author:
  - "[[weicheng]]"
published:
created: 2026-09-14
description: "AGxLL_R 与 RSxLD_AGxST 专题分析-new"
tags:
  - "clippings"
ingested: true
---
本文面向 NCCL 2.30.7 symmetric AllReduce 路径，分析 AGxLL\_R 与 RSxLD\_AGxST 的原始代价模型、执行时间及选择行为。全文区分三类时间：

- **理论推测值** ：根据执行流程与时延、带宽假设推导。
- **NCCL 建模值** ：源码中用于 Kernel 选择的经验估计。
- **实测值** ：Kernel 内打点、CUPTI 或 nccl-tests；比较时需注明计时边界。

三者只有在工作量、配置与计时范围一致时才能直接比较。

## 1\. NCCL原始建模与kernel选择

### 1.1 分析范围与选择流程

本节按 NCCL 2.30.7 源码还原模型。参数以 H20 所在的 Hopper 架构分支、单节点 LSA、非 Multimem 的 symmetric AllReduce 为范围；场景限制为 8 rank、FP32 sum、已注册缓冲区、NVLS 关闭。其他架构、候选 Kernel 或配置可能会稍有差异。

选择过程分为三步：

1. **确定符合条件的候选 Kernel。**
2. **为每个候选选择 CTA 数并计算估时。**
3. **对估时施加资源惩罚，选择评分最低者。**

### 1.2 模型输入与数据量口径

| 符号 | 含义 |
| --- | --- |
| S | 每个 rank 的原始 AllReduce 消息字节数 |
| N | 传入模型的字节数；调度器按 1024 B 的 cell 对每个 work 向上取整后累加 |
| R | 参与通信的 rank 数 |
| B | 每个 rank 的候选 CTA 数；模型以它估计并行带宽 |
| V | 模型中的等效通信字节数，对应 busBytes |
| W | 模型中的有效带宽；计算时间时使用 B/μs |
| L | 固定时延参数，对应 baseLat，单位 μs |

### 1.3 估时公式：固定时延与平滑传输项

两个 Kernel 使用相同的函数形式，差别在固定时延与等效通信量：

$$
\begin{aligned}
W \left(B\right) = softmin \left(B b m , P , b\right) (\text{1}) \\ T_{k} \left(B , N\right) = L_{k} + softplus \left(\frac{V_{k} \left(N\right)}{W \left(B\right)} - \tau , \tau\right) (\text{2})
\end{aligned}
$$

**上式（1）计算模型有效带宽 W(B)：** 根据 CTA 数 B、单 CTA 带宽参数 b、带宽乘数 m 和带宽上限 P，估计当前 CTA 配置能提供的通信带宽。

**下式（2）计算 Kernel 建模时间 T\_k(B,N)：** 将该 Kernel 的等效通信量 V\_k(N) 除以上式得到的带宽 W(B)，经过平滑处理后，再加上固定时延 L\_k，得到当前消息量和 CTA 配置下的经验估时。

其中 b 对应 smBw，P 对应 peakBw，m 对应 busMultiplier，τ = 1 μs 为传输时间项的平滑参数。softmin 使带宽随 CTA 数增加逐渐接近上限，softplus 用于平滑传输时间项。 <sup><a href="#model-smoothing-reference">［1］</a></sup>

### 1.4 H20 分支的参数与等效通信量

| 项目 | AGxLL\_R | RSxLD\_AGxST |
| --- | --- | --- |
| 固定时延 L | 4.5 μs | 7.8 μs |
| 单 CTA 带宽参数 b | 65 GiB/s | 65 GiB/s |
| 带宽上限参数 P | 320 GiB/s | 320 GiB/s |
| 带宽乘数 m | 1 | 1 |
| 等效通信量 V | 9RN | 2N(R−1)/R |
| R=8 时的 V | 72N | 1.75N |

### 1.5 CTA 数如何确定

对每个候选 Kernel，先在最大允许 CTA 数处计算参考时间，再从小到大扫描，选择第一个满足下式的 B：

$$
\begin{aligned}
T_{k} \left(B , N\right) \leq 1.025 T_{k} \left(B_{max} , N\right) \\ B_{k}^{\star} = min \left\{B : T_{k} \left(B , N\right) \leq 1.025 T_{k} \left(B_{max} , N\right)\right\}
\end{aligned}
$$

这里 B 取允许区间内的整数。对于本节非 Multimem 路径：

- **搜索下限** ：config.minCTAs（配置中的最小 CTA 数）。
- **搜索上限** ：min(config.maxCTAs, 64)（配置中的最大 CTA 数与 64 取较小值）。
- **显式指定 CTA 数** ：若 NCCL\_SYM\_CTAS 为正值，搜索上下限均设为 min(NCCL\_SYM\_CTAS, 64)。

该规则的含义是： **在相对最大 CTA 配置的建模时间劣化不超过 2.5% 的范围内，尽量少用 CTA** 。它不是遍历所有 CTA 数并最小化下一节的 score。

此外，模型选出的 CTA 数仍要交给调度器进行 cell 划分，实际 launch 的 CTA 数可能更少。对于单个 work，令 C 为 cell 总数，则每个 CTA 分配的 cell 数与实际 CTA 数可写为：

$$
\begin{aligned}
C = \lceil \frac{S}{1024} \rceil , q = \lceil \frac{C}{B_{k}^{\star}} \rceil \\ B_{launch} = \lceil \frac{C}{q} \rceil
\end{aligned}
$$

例如，16 KiB 对应 16 个 cell，模型选择 7 个 CTA 时，每个 CTA 分配 3 个 cell，实际只需 6 个 CTA。分析实测跳变时，应同时记录模型选择值与实际 grid，而不能把二者默认视为相同。

### 1.6 资源惩罚与 Kernel 选择

各候选完成 CTA 搜索后，选择器计算：

$$
\begin{aligned}
score_{k} = T_{k} \left(B_{k}^{\star} , N\right) \left(1 + 0.025 B_{k}^{\star}\right) \\ k^{\star} = \underset{k \in \mathcal{K}_{eligible}}{argmin} score_{k}
\end{aligned}
$$

两个 2.5% 出现在不同阶段：

| 位置 | 作用 | 是否随 CTA 数累积 |
| --- | --- | --- |
| CTA 搜索的 1.025 | 允许相对最大 CTA 配置的估时有少量劣化，以减少 CTA | 否；这是时间容差 |
| Kernel 评分的 1+0.025B | 提高使用较多 CTA 的候选的选择代价 | 是；按 B 线性增加 |

因此，原始估时最低的 Kernel 不一定最终被选中。对比实测时要分别列出 **kTime、score、模型 CTA 数和实际 CTA 数** ，不能将 score 当成原始估时，也不能将评分惩罚解释为 Kernel 内实际增加的等待时间。

### 1.7 模型计算示例

以下按上述源码公式计算，取 R=8、单个 work、CTA 搜索范围 1–64；16/32 KiB 已满足 1024 B 对齐。kTime 和 score 为模型计算值；实际 launch CTA 数为各候选按 1.5 节调度规则推导的启动数量， **不是实测记录** 。

| 每 rank 消息量 | Kernel | 模型 CTA 数 | 实际 launch CTA 数 | kTime（μs） | score |
| --- | --- | --- | --- | --- | --- |
| 16 KiB | AGxLL\_R | 7 | 6 | 7.0946 | 8.3362 |
| 16 KiB | RSxLD\_AGxST | 1 | 1 | 8.2432 | **8.4493** |
| 32 KiB | AGxLL\_R | 7 | 7 | 10.5364 | **12.3802** |
| 32 KiB | RSxLD\_AGxST | 2 | 2 | 8.2448 | 8.6570 |

※ kTime 和 score 均按模型选出的 CTA 数计算；后续调度即使减少实际 launch CTA 数，也不会重新计算二者。例如，16 KiB 的 AGxLL\_R 按 7 个 CTA 计算 score，实际启动 6 个 CTA。

## 2\. 理论推算

### 2.1 H20 实测基线

以下基线作为本章访存与同步开销的数量级参考。各项测量条件不同，不能直接相加得到 Kernel 执行时间。 <sup><a href="#h20-baseline-reference">［2］</a></sup>

| 测试场景 | 结果 | 测量条件与统计口径 |
| --- | --- | --- |
| L1 缓存访问 | **34 cycles/access，约 17.30 ns** | 8 KiB 工作集，.ca 单线程依赖链，预热后计时；每轮 64 次访问，基线组 5000 轮 |
| L2 缓存访问，未区分近远分区 | **274 cycles/access，约 138.63 ns** | 4 MiB 工作集，.cg 单线程随机依赖链；每轮 131072 次访问，取 41 轮均值的中位数 |
| 大工作集访问，DRAM 压力场景 | **674 cycles/access，约 340.87 ns** | 256 MiB 工作集，.cg 单线程随机依赖链；每轮 2097152 次访问，取 9 轮均值的中位数 |
| 远端依赖读取 | **GPU0→GPU1：827.04 ns；反向：827.36 ns** | nvbandwidth v0.10.0，2 MiB 对端缓冲区，128 B 间隔，100 万次依赖访问，5 次采样 |
| 跨卡 release/acquire 可见时间 | **双向平均指标 p50：1.280 μs** | 两卡分别记录发出 store 前至观察到对端写入后的时间，再取双向平均；50000 个样本，包含内存序及轮询检测开销 |

本章分别分析 AGxLL\_R 和 RSxLD\_AGxST：先从设备端执行流程推导工作量与耗时组成，再用 Kernel 内打点验证，最后统一比较理论推算、NCCL 建模值和 nccl-tests 实测值。场景延续第一章的 8 rank、FP32 sum、非 Multimem 路径；外部性能对照采用 OOP、普通 launch。

理论推算针对 Kernel 内的执行过程；内部打点用于检查阶段耗时；nccl-tests 衡量连续操作的均摊完成时间。下文的建模值均指 kTime。

### 2.2 AGxLL\_R：理论推算与打点验证

#### 2.2.1 按 epoch 推导执行成本

AGxLL\_R 先读取本地输入，将带 epoch 标记的 LL 数据广播到各 rank，再轮询本地接收区、检查各 rank 的标记并规约，写回结果后执行 endEpoch。其主循环为：

AGxLL\_R · 执行流程

ncclSymkRun\_AllReduce\_AGxLL\_R\_impl(...)

01 初始化会话

构造 handler / ncclLLA2ASession\<ncclCoopCta>，准备规约操作

02 获取本 CTA 工作量

handler.singleWork(...) → 计算 Pack 数及对齐条件；每线程处理 8 B Pack

03 epoch 循环 · 有效线程执行 A–D，全 CTA 参与 E

A · loadPack(...)

读取本地输入到寄存器；不足一个 Pack 时按有效元素处理

B · lla2a.bcast(...)

向本地及各 peer 接收槽写入携带 epoch 标记的 LL 记录

C · lla2a.recvReduce(...)

轮询本地接收槽 → 检查各 rank 的 epoch  
未就绪则继续轮询；全部就绪后完成寄存器规约

D · storePack(...)

将规约结果写入本地用户 output

E · lla2a.endEpoch(cta)

CTA 内同步、推进 epoch 与槽位状态；不额外执行全 rank Barrier

↺ 推进输入 / 输出指针，扣除本轮工作量；还有数据则进入下一 epoch

04 完成本 CTA 工作

所有 epoch 处理完毕，退出当前工作与 Kernel

**本节配置下，每个 CTA 每个 epoch 最多处理 4 KiB 输入。** 分配给该 CTA 的数据超过 4 KiB 时，按 epoch 重复执行上述流程；例如 4 KiB 需要 1 轮，8 KiB 需要 2 轮。多 CTA 时分别按各 CTA 的工作量计算。 <sup><a href="#epoch-calculation-reference">［3］</a></sup>

总耗时由准备成本和各轮执行成本组成；endEpoch 负责 CTA 内同步与槽位复用，不是额外的全 rank Barrier。

**小消息的初步数量级估算。** 按以下阶段与耗时假设估计一轮数据路径：

<table><tbody><tr><th>阶段</th><th>软件动作</th><th>数据位置变化</th><th>硬件含义</th><th>预估耗时（μs）</th><th>实测耗时（us）</th></tr><tr><td>pre</td><td>建立 LLA2ASession，计算索引、slot 和 epoch</td><td>通常不搬运大块用户 payload</td><td>参数读取、地址计算、寄存器操作和控制流</td><td><strong>/</strong></td><td><strong>0.7</strong></td></tr><tr><td>load</td><td>loadPack<Pack>((Pack*)input, t, nPacks)</td><td>本地用户 input → 线程寄存器 inp</td><td>访问本地 global-memory 地址；可能命中 L2，也可能继续访问 HBM</td><td><strong>0.15–0.35</strong></td><td><strong>/</strong></td></tr><tr><td>bcast</td><td>lla2a.bcast(slot, inp)</td><td>寄存器 → 每个 rank 对应的 LLA2A 接收 slot</td><td>对 peer global-memory 映射执行 system-scope P2P stores，LL record 同时携带 payload 和 epoch</td><td><strong>0.8–1.3</strong></td><td colspan="1" rowspan="2"><strong>2~3 + 0.3 * polling_round_count</strong></td></tr><tr><td>recvReduce</td><td>recvReduce(...)</td><td>本 rank 的本地 LLA2A slots → 寄存器 out</td><td>循环加载本地接收槽位，检查 epoch；数据齐备后进行寄存器规约</td><td><strong>1</strong></td></tr><tr><td>store</td><td>storePack(...)</td><td>规约结果寄存器 → 本地用户 output</td><td>本地 global store，经 L2/显存系统推进</td><td><strong>0.15–0.35</strong></td><td><strong>/</strong></td></tr><tr><td>endEpoch</td><td>结束本 CTA 当前 epoch，推进状态并准备后续 slot</td><td>通常不搬运用户 payload</td><td>CTA 内线程同步、epoch 推进和循环缓冲区复用控制</td><td><strong>/</strong></td><td><strong>0.4</strong></td></tr><tr><td>total</td><td></td><td></td><td></td><td><strong>4.1</strong></td><td><strong>5.1~5.6</strong></td></tr></tbody></table>

#### 2.2.2 bcast+recvReduce内部耗时分析

以下将 bcast+recvReduce 的条件估算与 Kernel 内部阶段打点并列比较：

| 每 rank 消息量 | bcast+recvReduce 内部打点实测（μs） | 实测轮询轮数 | pre 实测（μs） | endEpoch 实测（μs） |
| --- | --- | --- | --- | --- |
| 8 B | 14.176 | 42 | 0.704 | 0.064 |
| 4 KiB | 17.344 | 50 | 0.736 | 0.400 |
| 16 KiB | 17.728 | 44 | 0.752 | 1.376 |

经估算：一次 polling round 耗时基本在 **0.3 us** 左右，如果 polling round 一次就能匹配到所有正确数据，bcast + recvReduce 整体耗时基本在 **2–3 us** 。

### 2.2.3 一轮 epoch 耗时实测

一轮 epoch 实测耗时在 3 us 左右。

| 每 rank 数据量 | CTA 数量 | time / us |
| --- | --- | --- |
| 4 KB | 1 | 16.62 |
| 8 KB | 1 | 19.49 |

### 2.3 RSxLD\_AGxST：理论推算与打点验证

#### 2.3.1 按 Deep / Ends 和同步依赖推算

RSxLD\_AGxST 通过远端 load 完成 Reduce-Scatter，再将规约结果 store 到本地和各 peer。整体顺序为：

RSxLD\_AGxST · 执行流程

ncclSymkRun\_AllReduce\_RSxLD\_AGxST\_impl(...)

01 初始化会话

构造 handler / ncclLsaBarrierSession

02 bar.arrive(relaxed) · arrive₁

03 allreduce(...) · 按顺序执行，可经过多个路径

A · 对齐边界：nPreBytes / cursor

计算 16 B 对齐前缀

B · allreduceDeep<16 B Pack>(...) \[可选\]

本地预取 → 首次有效路径 bar.wait(acquire)  
peer 读取与规约 → 本地 / peer 写回 → 预取下一轮并循环

C · allreduceDeep<4 B Pack>(...) \[可选\]

处理 16 B 路径剩余的完整 chunk；已 wait 则不重复等待

D · bar.wait(acquire) \[仅尚未 wait 时\]

E · allreduceEnds(...)

对齐前缀与尾部：本地 / peer 读取 → 规约 → 本地 / peer 写回

04 bar.sync(release) · arrive₂ + wait₂

发布写入并等待完成

第一次 acquire wait 在首次有效数据路径中执行；若 Deep 未执行，则在 Ends 前执行。本地预取可能先于 wait，推算时不能把预取重叠时间重复相加。

chunk 是 Deep 路径的数据划分单位，其字节数由以下公式确定：

$$
\begin{aligned}
BytePerChunk = MinWarpPerBlock \times UnrollPacks \times WARP _ SIZE \times BytePerPack \\ Deep 16 : 4 \times 4 \times 32 \times 16 = 8192 B = 8 KiB \\ Deep 4 : 4 \times 4 \times 32 \times 4 = 2048 B = 2 KiB
\end{aligned}
$$

本节 H20 路径中，MinWarpPerBlock=4 是划分 chunk 使用的最小 warp 数，UnrollPacks=4 表示每个线程每轮处理 4 个 Pack，WARP\_SIZE=32；两条路径的 BytePerPack 分别为 16 B 和 4 B。这里的 4 是源码定义的划分参数，不能直接替换为 CTA 实际活跃 warp 数。

完整轮次还需要覆盖全部 rank 和 CTA，因此路径划分可按下式计算；这里 S' 为扣除 16 B 对齐前缀后、可交给 Deep 的字节数，B 为实际参与该 work 的 CTA 数：

$$
\begin{aligned}
S_{16} = 8192 R B \lfloor \frac{S^{'}}{8192 R B} \rfloor \\ S_{4} = 2048 R B \lfloor \frac{S^{'} - S_{16}}{2048 R B} \rfloor \\ S_{Ends} = S - S_{16} - S_{4}
\end{aligned}
$$

以输入、输出对齐为前提：

| 每 rank 消息量 | CTA 数 | Deep16 | Deep4 | Ends |
| --- | --- | --- | --- | --- |
| 4 KiB | 1 | 0 | 0 | 4 KiB |
| 16 KiB | 1 | 0 | 16 KiB | 0 |
| 1 MiB | 7 | 896 KiB | 112 KiB | 16 KiB |
| 4 MiB | 7 | 4032 KiB | 0 | 64 KiB |

#### 2.3.2 逐阶段理论预估与内部打点对照

**4 B 小消息的理论预估。** 该尺寸走 Ends 路径。按一次本地读取、一次并发 peer 读取与规约、一轮结果写回和两次同步估算；下表假设 peer 访问能够并发，各 rank 到达接近，不额外加入长时间等待。

| 阶段 | 软件动作 | 数据位置变化 | 估算依据与假设 | 预估耗时（μs） |
| --- | --- | --- | --- | --- |
| setup | 构造 handler / Barrier 会话，计算地址与边界 | 参数与索引进入寄存器 | 控制及地址计算暂取 0.10–0.30，作为待校准假设 | 0.10–0.30 |
| arrive₁ + wait₁ | 发布到达状态并执行 acquire 等待 | 跨 rank 同步状态可见 | 以 2.1 的跨卡可见时间 1.280 μs 作量级代理；假设各 rank 到达接近 | 约 1.28 |
| local load | 读取本地输入 | 本地 input → 寄存器 | 沿用 2.2.1 的本地访问假设 | 0.15–0.35 |
| peer load + reduce | 读取其他 rank 输入并规约 | peer input → 本地寄存器 | 远端依赖读取基线约 0.827 μs；假设 peer 读取并发，规约成本相对较小 | 约 0.83 |
| AG store | 向本地和各 peer 写回结果 | 结果寄存器 → 各 rank output | 写回推进暂取 0.80–1.30，作为待校准假设；不再另计相同写入的完成等待 | 0.80–1.30 |
| arrive₂ + wait₂ | release 同步并等待其他 rank | 结果写入有序发布，同步状态可见 | 额外同步成本暂以 1.280 μs 作量级代理，假设写回成本已在上一项覆盖 | 约 1.28 |
| **total** | 以上非重叠成本相加 | — | **0.10–0.30 + 1.28 + 0.15–0.35 + 0.83 + 0.80–1.30 + 1.28** | **4.44–5.34（中点约 4.9）** |

※ 这是基于访问时延与并发假设的条件估算，不使用下面的内部 total 反推。1.280 μs 来自双卡可见时间测试，并非八卡 Barrier 的独立实测；setup、写回成本及同步代理仍需校准。范围表示假设取值范围，不是置信区间。

**Kernel 内部打点实测（μs）。** 4 B 的内部 total 为 5.724 μs，略高于上述估算范围；完整阶段数据如下：

| 消息量 | setup | arrive₁ | wait₁ | data | arrive₂ | wait₂ | 内部 total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 B | 0.087 | 0.243 | 1.224 | 0.117 | 1.730 | 2.306 | 5.724 |
| 1 MiB | 0.086 | 0.332 | 1.730 | 16.229 | 2.368 | 1.635 | 22.344 |
| 4 MiB | 0.092 | 0.356 | 1.649 | 35.798 | 3.212 | 2.431 | 43.632 |
| 256 MiB | 0.091 | 0.443 | 2.030 | 1658.093 | 8.728 | 52.336 | 1710.143 |

### 2.4 4 B 下的理论值、实测值与建模值

| Kernel | 理论值（μs） | nccl-tests 实测值（μs/op） | NCCL 建模值 kTime（μs） |
| --- | --- | --- | --- |
| AGxLL\_R | 4.1 | 5.0816 | 4.9895 |
| RSxLD\_AGxST | 4.44–5.34（约 4.9） | 8.0677 | 8.1203 |

※ AGxLL\_R 采用阶段预估值 4.1 μs；RSxLD\_AGxST 采用 2.3.2 的条件预估 total 4.44–5.34 μs，中点约 4.9 μs。两者均包含尚待校准的假设。

可以看到， **两个 Kernel 在理论值一栏中的时间均低于 nccl-tests 实测值和 NCCL 建模值** 。AGxLL\_R 的 4.1 μs 对应外部实测 5.0816 μs；RSxLD\_AGxST 的条件预估 total 4.44–5.34 μs 对应外部实测 8.0677 μs。

## 3\. Kernel 间隙与整体时间构成

第二章的内部打点与 nccl-tests 采用不同的时间边界。内部打点通常覆盖主体或其中的阶段，而连续调用的完成时间还包括测点外的执行，以及相邻 Kernel 活动之间的间隔。本章引入 CUPTI，把这些边界分开核对。

连续调用中，CUPTI 与 nccl-tests 分别测量什么？

同一 rank / GPU / stream · 普通 launch · 示意图，长度不代表实际比例

Host 提交

12345678… 共 M 次调用

提交与 GPU 执行可以重叠 ↓

Device 执行

Kernel 1

gap

Kernel 2

gap

…

gap

Kernel M

s₁ ← duration → e₁

← g₁ →

s₂ ← duration → e₂

sₘ → eₘ

GPU span

第一条 start 至最后一条 end：M 个 duration + M−1 个 gap

nccl-tests

本次实验口径：批次提交与完成等待的总时间 ÷ M → 每次操作的平均完成时间

蓝色：Host 提交　橙色：Kernel 活动　空白：相邻活动间隔。CPU 批次时间与 GPU span 来自各自时钟的持续时间，图中不将绝对时间戳对齐。

图中的每个橙色块是一条 Kernel activity。 **CUPTI 直接记录每条活动的 start 和 end，二者之差就是该 Kernel 的活动时长 duration** ，包含活动边界内的数据处理和同步。两个橙色块之间的 **gap 由下一条 start 减去上一条 end 得到** ，不是另一项单独采集的“空泡事件”，也不能仅凭它判断具体等待原因。

绿色条表示本次 nccl-tests 对照采用的整批完成时间，除以调用次数 M 后得到每次操作的平均耗时。因此，nccl-tests 时间与单个橙色块的 duration 不同；第三章将分别核算活动总时长、相邻间隔以及批次边界差。

本次使用 CUPTI 的 Kernel activity 记录，获得每次活动的 start 和 end。按同一 rank 的活动顺序，定义单次活动时长 d 和相邻活动间隔 g：

$$
\begin{aligned}
d_{i} = e_{i} - s_{i} \\ g_{i} = s_{i + 1} - e_{i} \\ T_{span} = e_{M} - s_{1} = \sum_{i = 1}^{M} d_{i} + \sum_{i = 1}^{M - 1} g_{i}
\end{aligned}
$$

**AGxLL\_R：CUPTI 测试结果**

| 每 rank 消息量 | Kernel 均值（μs） | gap 均值（μs） | nccl-tests 实测值（μs/次） |
| --- | --- | --- | --- |
| 4 B | 4.082 | 2.034 | 6.127 |
| 1 MiB | 110.849 | 1.842 | 112.701 |
| 4 MiB | 435.305 | 1.809 | 437.124 |
| 256 MiB | 29259.065 | 2.926 | 29262.015 |

**RSxLD\_AGxST：CUPTI 测试结果**

| 每 rank 消息量 | Kernel 均值（μs） | gap 均值（μs） | nccl-tests 实测值（μs/次） |
| --- | --- | --- | --- |
| 4 B | 6.485 | 1.787 | 8.282 |
| 1 MiB | 17.656 | 1.795 | 19.465 |
| 4 MiB | 34.222 | 1.720 | 35.954 |
| 256 MiB | 1594.013 | 2.871 | 1596.895 |

※ 两表为启用 CUPTI 的测量值，第二章为未采集基线。AGxLL\_R 的 4 B 采集使外部耗时增加约 20.56%，且缺少 A2 对照，该行仅作采集记录，不用于验证 4.1 μs 的理论预估。其余所列配置具有完整前后对照。

**结论：**

1. 通过 cupti 实测 kernel 的执行时间与理论分析时间基本一致；
2. nccl 内部建模值依赖于 nccl-tests 实测值：其中，baseLat 约等于 kernel 执行时间 + gap 时间。
3. 随着数据量的增大，kernel 间 gap 时间控制在较小的范围内。

## 4\. 两个 Kernel Cost Model 拟合分析

### AGxLL\_R Cost Model 交互拟合

[单独打开 AGxLL\_R 交互图 ↗](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AGxLL_R%20%E4%B8%8E%20RSxLD_AGxST%20%E4%B8%93%E9%A2%98%E5%88%86%E6%9E%90-new/WebHome/agxll-r-latest-interactive.html?rev=1.1)

### RSxLD\_AGxST Cost Model 交互拟合

[单独打开 RSxLD\_AGxST 交互图 ↗](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AGxLL_R%20%E4%B8%8E%20RSxLD_AGxST%20%E4%B8%93%E9%A2%98%E5%88%86%E6%9E%90-new/WebHome/rsxld-agxst-latest-interactive.html?rev=1.1)

## 5\. 从有效带宽偏差到基础模型

本章通过路径、活跃 warp 与带宽测试建立基础模型：RS 按路径计算传输成本，AG 修正通信量并引入实测带宽。第六章在此框架下加入调度与启动开销，给出部署模型及验证结果。

### 5.1 原建模公式与曲线偏差

两个 Kernel 的原始建模公式为：

$$
\begin{aligned}
T_{AG} \left(B , N\right) = 4.5 + softplus \left(\frac{9 R N}{W \left(B\right)} - \tau , \tau\right) \\ T_{RS} \left(B , N\right) = 7.8 + softplus \left(\frac{2 \left(R - 1\right) N}{R W \left(B\right)} - \tau , \tau\right) \\ W \left(B\right) = softmin \left(B b m , P , b\right)
\end{aligned}
$$

这里时间单位为 μs，τ=1 μs；H20 分支取 b=65 GiB/s、P=320 GiB/s、m=1，代入前将带宽换算为 B/μs。N 为调度器对齐后的模型输入字节数，S 为每 rank 的实际消息字节数。

**小数据量下，原模型的固定成本部分与实测基本匹配。** 4 B 时，AGxLL\_R 的建模值与实测值分别为 4.9895 μs、5.0816 μs；RSxLD\_AGxST 分别为 8.1203 μs、8.0677 μs。基础模型保留固定时延，重点修正随数据量增长的传输项。

随着数据量增大，AGxLL\_R 的原模型倾向于高估，RSxLD\_AGxST 倾向于低估。以下分别检查传输项 V/W 中的通信量与有效带宽。

### 5.2 RS：从路径选择到活跃 warp

首先怀疑 Deep16 → Deep4 → Ends 的路径选择影响了延迟。正常路径优先用 Deep16 处理完整的 16 B chunk，再用 Deep4 处理剩余完整的 4 B chunk，最后由 Ends 处理对齐前缀和尾部。为检查这一影响，禁用两个 Deep 路径，让数据全部由 Ends 处理，并与正常路径进行对照。

下表时间单位为 μs；变化比例为 Ends-only 相对正常路径的耗时变化，负值表示延迟降低。

| 每 rank 数据量 | CTA/rank | 16B Deep | 4B Deep | Ends | 正常 kernel | Ends-only | 耗时变化 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **16 KB** | 1 | 0 | 16 KB | 0 | 10.56 | 8.71 | **−17.5%** |
| 32 KB | 2 | 0 | 32 KB | 0 | 10.80 | 9.26 | **−14.3%** |
| 64 KB | 2 | 0 | 64 KB | 0 | 11.53 | 11.05 | **−4.2%** |
| 128 KB | 4 | 0 | 128 KB | 0 | 11.71 | 11.34 | **−3.2%** |
| 256 KB | 5 | 0 | 240 KB | 16 KB | 13.78 | 14.08 | +2.2% |
| **512 KB** | 6 | 384 KB | 96 KB | 32 KB | 19.76 | 17.62 | **−10.8%** |
| 1 MB | 7 | 896 KB | 112 KB | 16 KB | 21.95 | 24.69 | +12.5% |
| 2 MB | 7 | 1792 KB | 224 KB | 32 KB | 25.93 | 39.50 | +52.4% |
| 4 MB | 7 | 4032 KB | 0 | 64 KB | 38.70 | 68.30 | +76.5% |
| 8 MB | 7 | 8064 KB | 112 KB | 16 KB | 65.52 | 125.49 | +91.5% |

**16–128 KiB 下，正常策略选择 Deep4，反而比只走 Ends 更慢。** 其中 16、32 KiB 的差异最明显，Ends-only 分别降低延迟 17.5% 和 14.3%。但数据量继续增大后，Deep 路径逐渐体现吞吐优势；例如 1–8 MiB 下，禁用 Deep 会明显增加延迟。因此，需要进一步解释 Deep 在小数据量下为何没有带来收益。

关键在于： **启动的 warp 数，不等于实际参与数据处理的 warp 数。** 本文将当前阶段实际分到数据、参与 load / reduce / store 的 warp 称为“活跃数据 warp”。一个 CTA 即使启动 512 个线程，即 16 个 warp，也不意味着这 16 个 warp 都在处理数据；其余线程仍可能参与同步。这个口径不同于性能分析器中的驻留 warp 或 eligible warp 指标。

**活跃数据 warp 数如何计算。** Deep4 路径中，一个 warp 有 32 个线程，UnrollPacks=4 表示每个线程每轮处理 4 个 Pack，BytePerPack=4 表示每个 Pack 为 4 B。因此每个线程每轮处理 16 B，一个 warp 每轮负责的逻辑数据范围为：

$$
Q_{warp} = 32 \times UnrollPacks \times BytePerPack = 32 \times 4 \times 4 = 512 B
$$

这里两个 4 分别是“每线程的 Pack 数”和“每 Pack 的字节数”，不是 4 个 warp。512 B 表示该 warp 负责规约的数据范围；它还需要访问各 rank 的输入并写回结果，实际访存与通信量不止 512 B。Deep16 的每 warp 工作量同理为 32 × 4 × 16 = 2048 B。

以 16 KiB、8 rank、每 rank 1 CTA、输入输出对齐为例，Deep16 的最小完整处理量为 64 KiB，因此该配置使用 Deep4。16 KiB 共需要 16384 / 512 = 32 份 warp 单轮工作，均分到 8 个 rank 后，每个 CTA 只有 4 个 warp 分到数据：

$$
w_{data} = \frac{16384}{8 \times 1 \times 512} = 4
$$

对于按完整 chunk 在 rank 和 CTA 间均匀分配的 Deep 阶段，可写为：

$$
w_{data} = min \left(w_{launch} , \frac{S_{Deep}}{R B Q_{warp}}\right)
$$

其中 S\_Deep 为当前 Deep 阶段覆盖的逻辑消息字节数，R 为 rank 数，B 为实际参与该 work 的每 rank CTA 数，w\_launch 为每 CTA 启动的 warp 数。超过一轮容量后，已分到数据的 warp 会继续循环处理；该式统计参与数据处理的 warp 数，不表示每个时刻都能同时发射访存指令。

**为什么会有不处理数据的 warp。** CTA 启动 512 个线程，即 16 个 warp，但数据分片未必能覆盖全部 warp。源码按 rank、CTA、CTA 内 warp 编号分配任务，Deep 通过 nIters − w > 0 判断是否有数据；上述例子中，其余 12 个 warp 不进入该阶段的数据处理分支，但仍可能执行控制逻辑并参与 CTA 同步。后续阶段或更大的消息也可能用到这些线程。

Ends 不使用 Deep 的每线程 4 Pack 规则，应按线程索引是否满足 i < nPreElts + nSufElts 逐 CTA 统计；尾部可能只有部分 lane 有效，不能直接套用上面的 Deep 公式。

上述小数据量配置对应的活跃数据 warp 数为：

| 每 rank 数据量 | CTA / rank | 正常路径 | 每 CTA 活跃数据 warp 数 |
| --- | --- | --- | --- |
| 16 KiB | 1 | Deep4 | 4 |
| 32 KiB | 2 | Deep4 | 4 |
| 64 KiB | 2 | Deep4 | 8 |
| 128 KiB | 4 | Deep4 | 8 |

活跃数据 warp 决定 CTA 内承担访存的并行度。因此，带宽模型需要同时考虑 CTA 数、活跃 warp 数和执行路径。下一节通过固定路径、改变 warp 与 CTA 数的受控测试验证。

路径替换同时改变指令组织和每线程工作量；下面的受控测试进一步区分这些因素。

### 5.3 不同 warp 与 CTA 的有效带宽

用受控测试区分并行度和路径的影响：固定 8 rank、FP32、512 个启动线程，限制每 CTA 参与数据处理的 warp 数，再扫描 CTA 数。测试消息量为每 rank 256 MiB，使用有效总线带宽口径 2(R−1)S/(RT)，单位 GB/s。

**固定 1 CTA，改变活跃数据 warp 数：**

| 活跃数据 warp / CTA | Ends（GB/s） | Deep4（GB/s） | Deep16（GB/s） |
| --- | --- | --- | --- |
| 4 | 4.92 | 6.82 | 10.11 |
| 8 | 9.78 | 13.55 | 19.82 |
| 16 | 19.19 | 26.56 | 37.62 |

从 4 warp 增至 16 warp，三条路径的带宽均明显增加；同样 warp 数下，Deep16 的带宽又高于另外两条路径。 **有效带宽同时依赖活跃 warp 数和数据路径，不能只用一个固定的单 CTA 带宽概括。**

**固定每 CTA 16 个活跃数据 warp，改变 CTA 数：**

| CTA / rank | Ends（GB/s） | Deep4（GB/s） | Deep16（GB/s） |
| --- | --- | --- | --- |
| 1 | 19.2 | 19.7 | 37.6 |
| 2 | 38.1 | 39.4 | 74.2 |
| 4 | 75.7 | 77.6 | 144.2 |
| 8 | 147.6 | 150.6 | 250.4 |
| 16 | 265.9 | 257.6 | 293.4 |

增加 CTA 可以提高总吞吐，但曲线会逐渐接近平台，且三条路径到达平台所需的 CTA 数不同。原模型只根据 B 计算共同的 W(B)，没有显式表示路径及活跃 warp 的差异。

另一个固定 16 warp、4 B Pack 的多尺寸斜率测试，在 1、2、4、8 CTA 下分别得到 **28.4998、56.3406、110.6356、209.3574 GB/s** 。该测试使用 3.75 / 7.5 / 15 MiB 和另一移植二进制；它说明尺寸范围与测试实现也会改变有效带宽，不与上表合并拟合。

有效带宽的主要影响因素如下：

| 因素 | 对模型的影响 |
| --- | --- |
| 活跃数据 warp 数、每线程独立请求数 | 决定可并发的访存请求数量及隐藏延迟的能力 |
| CTA 数、每 CTA 工作量与分配均衡 | 决定总并行度；小分片可能让部分线程或 CTA 没有数据工作 |
| Deep16 / Deep4 / Ends、Pack 宽度与展开方式 | 改变指令数量、读写粒度和每线程工作量 |
| 消息量、对齐与尾部比例 | 改变实际经过的路径及各路径处理的数据量 |
| 缓存状态、本地显存与远端链路 | 改变数据来源、服务延迟及吞吐上限 |
| rank 到达偏差、同步、计时范围 | 影响时间分母；整段有效带宽会包含相应等待成本 |

※ 两张矩阵表使用受控移植路径，尚不能直接作为未经修改的生产 Kernel 参数。GB/s 与 GiB/s 换算后再代入模型。

### 5.4 RS：按路径与活跃 warp 建立基础模型

**建模思想：将统一带宽拆为 Deep16、Deep4、Ends 三条路径的有效带宽，并纳入 CTA 数和活跃 warp 数。** 各路径的通信量除以对应带宽后求和，保留 L = 7.8 μs 和 softplus。带宽校准系数用于拟合整条耗时曲线：

$$
\begin{aligned}
W_{p , fit} \left(B , w\right) = \alpha_{p} W_{p , matrix} \left(B , w\right) \\ t_{data} = \underset{p}{\sum} \frac{1.75 S_{p}}{W_{p , fit} \left(B , w_{p}\right)} \\ \hat{T}_{RS} = 7.8 + softplus \left(t_{data} - 1 , 1\right)
\end{aligned}
$$

其中 p 为 Deep16、Deep4 或 Ends。路径工作量按第二章的 chunk 划分计算，带宽使用 5.3 的 CTA/warp 矩阵并在相邻测点之间线性插值。以下系数使用 4 B–64 MiB 的全部 25 个实测点，以对数耗时误差平方和为目标联合拟合，固定时延不参与调整。

※ 带宽校准系数 α（拟合值）：Deep16 为 1.252606，Deep4 为 1.294989，Ends 为 0.889894。将实测带宽乘以一个拟合系数，得到模型使用的有效带宽。α > 1 时预测传输时间缩短，α < 1 时延长。系数根据整体耗时曲线拟合，用于补偿带宽测试与完整 Kernel 的差异及模型遗漏的开销；校准后的带宽是模型参数，并非独立实测值。

**RS 基础模型与实测曲线对比。**

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 480" role="img" aria-label="RSxLD_AGxST 原模型、拟合模型与实测曲线" style="width:100%;height:auto;display:block;background:white;font-family:Arial,Microsoft YaHei,sans-serif"><text x="80" y="25" font-size="18" fill="#172b46">RSxLD_AGxST：拟合模型与实测耗时</text> <text x="80" y="47" font-size="12" fill="#667085">8 rank · 对数坐标 · 按三条路径校准带宽系数 · 保留 softplus</text> <line x1="80" y1="394.79993832210874" x2="930" y2="394.79993832210874" stroke="#e5e7eb"></line><text x="70" y="398.79993832210874" text-anchor="end" font-size="12">8</text> <line x1="80" y1="377.7546732223224" x2="930" y2="377.7546732223224" stroke="#e5e7eb"></line><text x="70" y="381.7546732223224" text-anchor="end" font-size="12">10</text> <line x1="80" y1="324.8072437482028" x2="930" y2="324.8072437482028" stroke="#e5e7eb"></line><text x="70" y="328.8072437482028" text-anchor="end" font-size="12">20</text> <line x1="80" y1="254.81454917429687" x2="930" y2="254.81454917429687" stroke="#e5e7eb"></line><text x="70" y="258.81454917429687" text-anchor="end" font-size="12">50</text> <line x1="80" y1="201.86711970017728" x2="930" y2="201.86711970017728" stroke="#e5e7eb"></line><text x="70" y="205.86711970017728" text-anchor="end" font-size="12">100</text> <line x1="80" y1="148.91969022605764" x2="930" y2="148.91969022605764" stroke="#e5e7eb"></line><text x="70" y="152.91969022605764" text-anchor="end" font-size="12">200</text> <line x1="80" y1="78.92699565215173" x2="930" y2="78.92699565215173" stroke="#e5e7eb"></line><text x="70" y="82.92699565215173" text-anchor="end" font-size="12">500</text> <text x="80" y="428" text-anchor="middle" font-size="12">4 B</text> <text x="221.66666666666666" y="428" text-anchor="middle" font-size="12">64 B</text> <text x="363.3333333333333" y="428" text-anchor="middle" font-size="12">1 KiB</text> <text x="505" y="428" text-anchor="middle" font-size="12">16 KiB</text> <text x="646.6666666666666" y="428" text-anchor="middle" font-size="12">256 KiB</text> <text x="788.3333333333334" y="428" text-anchor="middle" font-size="12">4 MiB</text> <text x="930" y="428" text-anchor="middle" font-size="12">64 MiB</text> <text x="460" y="25" font-size="12" fill="#d97706">原模型</text> <polyline fill="none" stroke="#d97706" stroke-width="2.2" points="80,393.6596261992597 115.41666666666666,393.6596261992597 150.83333333333331,393.6596261992597 186.25,393.6596261992597 221.66666666666666,393.6596261992597 257.08333333333337,393.6596261992597 292.5,393.6596261992597 327.9166666666667,393.6596261992597 363.3333333333333,393.6596261992597 398.75,393.5919887615208 434.1666666666667,393.453049413106 469.5833333333333,393.16020968671364 505,392.5125517082422 540.4166666666666,392.4979939618055 575.8333333333334,390.9214758964419 611.25,390.69034149594694 646.6666666666666,387.53260838755943 682.0833333333334,379.4081220107511 717.5,362.05180876277507 752.9166666666666,333.9590838395992 788.3333333333334,297.2628691113873 823.75,253.95318856929754 859.1666666666666,206.32265195092583 894.5833333333334,156.179213629626 930,104.6733468162264"></polyline><circle cx="80" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 4 B / 8.120 μs</title></circle> <circle cx="115.41666666666666" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 8 B / 8.120 μs</title></circle> <circle cx="150.83333333333331" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 16 B / 8.120 μs</title></circle> <circle cx="186.25" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 32 B / 8.120 μs</title></circle> <circle cx="221.66666666666666" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 64 B / 8.120 μs</title></circle> <circle cx="257.08333333333337" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 128 B / 8.120 μs</title></circle> <circle cx="292.5" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 256 B / 8.120 μs</title></circle> <circle cx="327.9166666666667" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 512 B / 8.120 μs</title></circle> <circle cx="363.3333333333333" cy="393.6596261992597" r="2.7" fill="#d97706"><title>原模型: 1024 B / 8.120 μs</title></circle> <circle cx="398.75" cy="393.5919887615208" r="2.7" fill="#d97706"><title>原模型: 2048 B / 8.128 μs</title></circle> <circle cx="434.1666666666667" cy="393.453049413106" r="2.7" fill="#d97706"><title>原模型: 4096 B / 8.142 μs</title></circle> <circle cx="469.5833333333333" cy="393.16020968671364" r="2.7" fill="#d97706"><title>原模型: 8192 B / 8.174 μs</title></circle> <circle cx="505" cy="392.5125517082422" r="2.7" fill="#d97706"><title>原模型: 16384 B / 8.243 μs</title></circle> <circle cx="540.4166666666666" cy="392.4979939618055" r="2.7" fill="#d97706"><title>原模型: 32768 B / 8.245 μs</title></circle> <circle cx="575.8333333333334" cy="390.9214758964419" r="2.7" fill="#d97706"><title>原模型: 65536 B / 8.417 μs</title></circle> <circle cx="611.25" cy="390.69034149594694" r="2.7" fill="#d97706"><title>原模型: 131072 B / 8.442 μs</title></circle> <circle cx="646.6666666666666" cy="387.53260838755943" r="2.7" fill="#d97706"><title>原模型: 262144 B / 8.798 μs</title></circle> <circle cx="682.0833333333334" cy="379.4081220107511" r="2.7" fill="#d97706"><title>原模型: 524288 B / 9.786 μs</title></circle> <circle cx="717.5" cy="362.05180876277507" r="2.7" fill="#d97706"><title>原模型: 1048576 B / 12.282 μs</title></circle> <circle cx="752.9166666666666" cy="333.9590838395992" r="2.7" fill="#d97706"><title>原模型: 2097152 B / 17.742 μs</title></circle> <circle cx="788.3333333333334" cy="297.2628691113873" r="2.7" fill="#d97706"><title>原模型: 4194304 B / 28.684 μs</title></circle> <circle cx="823.75" cy="253.95318856929754" r="2.7" fill="#d97706"><title>原模型: 8388608 B / 50.567 μs</title></circle> <circle cx="859.1666666666666" cy="206.32265195092583" r="2.7" fill="#d97706"><title>原模型: 16777216 B / 94.334 μs</title></circle> <circle cx="894.5833333333334" cy="156.179213629626" r="2.7" fill="#d97706"><title>原模型: 33554432 B / 181.868 μs</title></circle> <circle cx="930" cy="104.6733468162264" r="2.7" fill="#d97706"><title>原模型: 67108864 B / 356.936 μs</title></circle> <text x="585" y="25" font-size="12" fill="#08916c">拟合模型</text> <polyline fill="none" stroke="#08916c" stroke-width="2.2" points="80,393.7220087088996 115.41666666666666,393.71795552324664 150.83333333333331,393.7098355938532 186.25,393.69354142575116 221.66666666666666,393.66073523968225 257.08333333333337,393.5942466182347 292.5,393.45772642995155 327.9166666666667,393.17022541337946 363.3333333333333,392.5353407193343 398.75,391.0150803353144 434.1666666666667,386.9906117275797 469.5833333333333,386.9290495717358 505,368.6553932488432 540.4166666666666,368.6544475188019 575.8333333333334,368.50666449296335 611.25,368.360626348706 646.6666666666666,359.4694374387371 682.0833333333334,317.5110328899108 717.5,317.7044349797262 752.9166666666666,309.9131684417208 788.3333333333334,283.99234820056756 823.75,236.23462882865215 859.1666666666666,190.56994403179183 894.5833333333334,142.55014138102683 930,90.39441010318905"></polyline><circle cx="80" cy="393.7220087088996" r="2.7" fill="#08916c"><title>拟合模型: 4 B / 8.114 μs</title></circle> <circle cx="115.41666666666666" cy="393.71795552324664" r="2.7" fill="#08916c"><title>拟合模型: 8 B / 8.114 μs</title></circle> <circle cx="150.83333333333331" cy="393.7098355938532" r="2.7" fill="#08916c"><title>拟合模型: 16 B / 8.115 μs</title></circle> <circle cx="186.25" cy="393.69354142575116" r="2.7" fill="#08916c"><title>拟合模型: 32 B / 8.117 μs</title></circle> <circle cx="221.66666666666666" cy="393.66073523968225" r="2.7" fill="#08916c"><title>拟合模型: 64 B / 8.120 μs</title></circle> <circle cx="257.08333333333337" cy="393.5942466182347" r="2.7" fill="#08916c"><title>拟合模型: 128 B / 8.127 μs</title></circle> <circle cx="292.5" cy="393.45772642995155" r="2.7" fill="#08916c"><title>拟合模型: 256 B / 8.142 μs</title></circle> <circle cx="327.9166666666667" cy="393.17022541337946" r="2.7" fill="#08916c"><title>拟合模型: 512 B / 8.173 μs</title></circle> <circle cx="363.3333333333333" cy="392.5353407193343" r="2.7" fill="#08916c"><title>拟合模型: 1024 B / 8.241 μs</title></circle> <circle cx="398.75" cy="391.0150803353144" r="2.7" fill="#08916c"><title>拟合模型: 2048 B / 8.406 μs</title></circle> <circle cx="434.1666666666667" cy="386.9906117275797" r="2.7" fill="#08916c"><title>拟合模型: 4096 B / 8.861 μs</title></circle> <circle cx="469.5833333333333" cy="386.9290495717358" r="2.7" fill="#08916c"><title>拟合模型: 8192 B / 8.868 μs</title></circle> <circle cx="505" cy="368.6553932488432" r="2.7" fill="#08916c"><title>拟合模型: 16384 B / 11.265 μs</title></circle> <circle cx="540.4166666666666" cy="368.6544475188019" r="2.7" fill="#08916c"><title>拟合模型: 32768 B / 11.265 μs</title></circle> <circle cx="575.8333333333334" cy="368.50666449296335" r="2.7" fill="#08916c"><title>拟合模型: 65536 B / 11.287 μs</title></circle> <circle cx="611.25" cy="368.360626348706" r="2.7" fill="#08916c"><title>拟合模型: 131072 B / 11.309 μs</title></circle> <circle cx="646.6666666666666" cy="359.4694374387371" r="2.7" fill="#08916c"><title>拟合模型: 262144 B / 12.705 μs</title></circle> <circle cx="682.0833333333334" cy="317.5110328899108" r="2.7" fill="#08916c"><title>拟合模型: 524288 B / 22.005 μs</title></circle> <circle cx="717.5" cy="317.7044349797262" r="2.7" fill="#08916c"><title>拟合模型: 1048576 B / 21.949 μs</title></circle> <circle cx="752.9166666666666" cy="309.9131684417208" r="2.7" fill="#08916c"><title>拟合模型: 2097152 B / 24.306 μs</title></circle> <circle cx="788.3333333333334" cy="283.99234820056756" r="2.7" fill="#08916c"><title>拟合模型: 4194304 B / 34.126 μs</title></circle> <circle cx="823.75" cy="236.23462882865215" r="2.7" fill="#08916c"><title>拟合模型: 8388608 B / 63.768 μs</title></circle> <circle cx="859.1666666666666" cy="190.56994403179183" r="2.7" fill="#08916c"><title>拟合模型: 16777216 B / 115.939 μs</title></circle> <circle cx="894.5833333333334" cy="142.55014138102683" r="2.7" fill="#08916c"><title>拟合模型: 33554432 B / 217.392 μs</title></circle> <circle cx="930" cy="90.39441010318905" r="2.7" fill="#08916c"><title>拟合模型: 67108864 B / 430.301 μs</title></circle> <text x="820" y="25" font-size="12" fill="#2563eb">实测</text> <polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="80,395.18283132395834 115.41666666666666,395.3269124617966 150.83333333333331,395.2788552133225 186.25,394.8476951188691 221.66666666666666,394.8476951188691 257.08333333333337,394.79993832210874 292.5,393.3340952529788 327.9166666666667,391.57480187243067 363.3333333333333,390.7101200837628 398.75,390.8459997411699 434.1666666666667,390.8459997411699 469.5833333333333,390.12408538812156 505,373.6286611932353 540.4166666666666,371.87585064020044 575.8333333333334,366.8796676262889 611.25,365.69636867097006 646.6666666666666,353.29019065949484 682.0833333333334,325.7487630763064 717.5,317.70059000627657 752.9166666666666,304.98669178952616 788.3333333333334,274.39349916526487 823.75,234.16466717030957 859.1666666666666,192.6429021744313 894.5833333333334,144.60755127297824 930,94.47083178838938"></polyline><circle cx="80" cy="395.18283132395834" r="2.7" fill="#2563eb"><title>实测: 4 B / 7.960 μs</title></circle> <circle cx="115.41666666666666" cy="395.3269124617966" r="2.7" fill="#2563eb"><title>实测: 8 B / 7.945 μs</title></circle> <circle cx="150.83333333333331" cy="395.2788552133225" r="2.7" fill="#2563eb"><title>实测: 16 B / 7.950 μs</title></circle> <circle cx="186.25" cy="394.8476951188691" r="2.7" fill="#2563eb"><title>实测: 32 B / 7.995 μs</title></circle> <circle cx="221.66666666666666" cy="394.8476951188691" r="2.7" fill="#2563eb"><title>实测: 64 B / 7.995 μs</title></circle> <circle cx="257.08333333333337" cy="394.79993832210874" r="2.7" fill="#2563eb"><title>实测: 128 B / 8.000 μs</title></circle> <circle cx="292.5" cy="393.3340952529788" r="2.7" fill="#2563eb"><title>实测: 256 B / 8.155 μs</title></circle> <circle cx="327.9166666666667" cy="391.57480187243067" r="2.7" fill="#2563eb"><title>实测: 512 B / 8.345 μs</title></circle> <circle cx="363.3333333333333" cy="390.7101200837628" r="2.7" fill="#2563eb"><title>实测: 1024 B / 8.440 μs</title></circle> <circle cx="398.75" cy="390.8459997411699" r="2.7" fill="#2563eb"><title>实测: 2048 B / 8.425 μs</title></circle> <circle cx="434.1666666666667" cy="390.8459997411699" r="2.7" fill="#2563eb"><title>实测: 4096 B / 8.425 μs</title></circle> <circle cx="469.5833333333333" cy="390.12408538812156" r="2.7" fill="#2563eb"><title>实测: 8192 B / 8.505 μs</title></circle> <circle cx="505" cy="373.6286611932353" r="2.7" fill="#2563eb"><title>实测: 16384 B / 10.555 μs</title></circle> <circle cx="540.4166666666666" cy="371.87585064020044" r="2.7" fill="#2563eb"><title>实测: 32768 B / 10.800 μs</title></circle> <circle cx="575.8333333333334" cy="366.8796676262889" r="2.7" fill="#2563eb"><title>实测: 65536 B / 11.530 μs</title></circle> <circle cx="611.25" cy="365.69636867097006" r="2.7" fill="#2563eb"><title>实测: 131072 B / 11.710 μs</title></circle> <circle cx="646.6666666666666" cy="353.29019065949484" r="2.7" fill="#2563eb"><title>实测: 262144 B / 13.775 μs</title></circle> <circle cx="682.0833333333334" cy="325.7487630763064" r="2.7" fill="#2563eb"><title>实测: 524288 B / 19.755 μs</title></circle> <circle cx="717.5" cy="317.70059000627657" r="2.7" fill="#2563eb"><title>实测: 1048576 B / 21.950 μs</title></circle> <circle cx="752.9166666666666" cy="304.98669178952616" r="2.7" fill="#2563eb"><title>实测: 2097152 B / 25.925 μs</title></circle> <circle cx="788.3333333333334" cy="274.39349916526487" r="2.7" fill="#2563eb"><title>实测: 4194304 B / 38.695 μs</title></circle> <circle cx="823.75" cy="234.16466717030957" r="2.7" fill="#2563eb"><title>实测: 8388608 B / 65.520 μs</title></circle> <circle cx="859.1666666666666" cy="192.6429021744313" r="2.7" fill="#2563eb"><title>实测: 16777216 B / 112.835 μs</title></circle> <circle cx="894.5833333333334" cy="144.60755127297824" r="2.7" fill="#2563eb"><title>实测: 33554432 B / 211.615 μs</title></circle> <circle cx="930" cy="94.47083178838938" r="2.7" fill="#2563eb"><title>实测: 67108864 B / 407.940 μs</title></circle> <text x="25" y="240" transform="rotate(-90 25 240)" text-anchor="middle" font-size="13">耗时（μs）</text> <text x="505" y="465" text-anchor="middle" font-size="13">每 rank 数据量</text></svg>

| 对比项 | 原模型 | 基础模型 | 实测 |
| --- | --- | --- | --- |
| 平均绝对百分比误差 | 15.32% | 3.70% | — |
| 16 KiB 耗时（μs） | 8.243 | 11.265 | 10.555 |
| 512 KiB 耗时（μs） | 9.786 | 22.005 | 19.755 |
| 1 MiB 耗时（μs） | 12.282 | 21.949 | 21.950 |
| 4 MiB 耗时（μs） | 28.684 | 34.126 | 38.695 |
| 64 MiB 耗时（μs） | 356.936 | 430.301 | 407.940 |

引入路径相关的带宽校准后，拟合曲线整体更接近实测，平均绝对百分比误差由 15.32% 降至 3.70%。小消息的固定成本及中大消息的增长趋势得到统一描述，16 KiB、512 KiB 等路径切换位置仍存在局部偏差。

### 5.5 AGxLL\_R：修正通信量与带宽的基础模型

RS 的结果提示，AGxLL\_R 也需要重新测量匹配自身访问模式的有效带宽，不能直接沿用相同的 W(B)。AG 通过携带标记的 LL 记录广播数据，再从本地接收区轮询并规约；它与 RS 的远端 load / store 模式不同。

本节采用 **2(R−1)S** 作为 AG 的通信量口径：每 rank 的 S 字节 payload 被发送给其余 R−1 个 rank，LL 将 8 B payload 编码为 16 B 记录，得到两倍编码开销。R=8 时该口径为 **14S** 。这里表示编码后的远端广播发送量，不再额外累加接收端同一份流量；它与 RS 的 1.75S 有效总线口径不同，测量带宽的分子必须同步采用 14S。

**AGxLL\_R 有效带宽测试结果：**

| 数据量 / rank | 有效 warp 数 | 总线带宽（GB/s） |
| --- | --- | --- |
| 1 KB | 4 | 8.764 |
| 2 KB | 8 | 14.420 |
| 3 KB | 12 | 18.354 |
| 4 KB | 16 | 21.154 |

表中数据量单位沿用测试记录。按本节通信量口径，8 rank 聚合总线带宽为 **2(R−1) × algbw = 14 × algbw** 。有效 warp 数从 4 增至 16 时，对应带宽由 8.764 GB/s 增至 21.154 GB/s，约提升至原来的 **2.41 倍** ；在本组测试中，16 个有效 warp 对应约 **21.15 GB/s** 。

本组测试中，数据量和有效 warp 数同时增加，带宽增长并非线性关系。

**建模思想：将通信量修正为编码后的远端广播发送量 14S，带宽参数采用 AG 自身的测试结果。** 基础模型将固定时延与传输时间直接相加，不使用 softplus：

$$
\hat{T}_{AG} \left(S\right) = L_{AG} + \frac{2 \left(R - 1\right) S}{W_{AG , eff} \left(S , B_{launch} , w\right)}
$$

**AG 基础模型与实测曲线对比。**

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 485" role="img" aria-label="AGxLL_R 原模型、参数替换模型与实测耗时对比" style="width:100%;height:auto;display:block;font-family:Arial,Microsoft YaHei,sans-serif;background:white"><text x="80" y="25" font-size="18" fill="#172b46">AGxLL_R：模型与实测耗时</text> <text x="80" y="47" font-size="12" fill="#667085">8 rank · 横纵轴均为对数坐标 · 新模型采用 L + 14S/W</text> <line x1="80" y1="400.83028396741264" x2="930" y2="400.83028396741264" stroke="#e5e7eb"></line><text x="70" y="404.83028396741264" text-anchor="end" font-size="12" fill="#475467">5</text> <line x1="80" y1="372.34654434289894" x2="930" y2="372.34654434289894" stroke="#e5e7eb"></line><text x="70" y="376.34654434289894" text-anchor="end" font-size="12" fill="#475467">10</text> <line x1="80" y1="277.7256094367706" x2="930" y2="277.7256094367706" stroke="#e5e7eb"></line><text x="70" y="281.7256094367706" text-anchor="end" font-size="12" fill="#475467">100</text> <line x1="80" y1="183.10467453064211" x2="930" y2="183.10467453064211" stroke="#e5e7eb"></line><text x="70" y="187.10467453064211" text-anchor="end" font-size="12" fill="#475467">1000</text> <line x1="80" y1="88.4837396245137" x2="930" y2="88.4837396245137" stroke="#e5e7eb"></line><text x="70" y="92.4837396245137" text-anchor="end" font-size="12" fill="#475467">10000</text> <text x="80" y="432" text-anchor="middle" font-size="12" fill="#475467">4 B</text> <text x="221.66666666666666" y="432" text-anchor="middle" font-size="12" fill="#475467">64 B</text> <text x="363.3333333333333" y="432" text-anchor="middle" font-size="12" fill="#475467">1 KiB</text> <text x="505" y="432" text-anchor="middle" font-size="12" fill="#475467">16 KiB</text> <text x="646.6666666666666" y="432" text-anchor="middle" font-size="12" fill="#475467">256 KiB</text> <text x="788.3333333333334" y="432" text-anchor="middle" font-size="12" fill="#475467">4 MiB</text> <text x="930" y="432" text-anchor="middle" font-size="12" fill="#475467">64 MiB</text> <text x="25" y="240" transform="rotate(-90 25 240)" text-anchor="middle" font-size="13">耗时（μs）</text> <text x="505" y="465" text-anchor="middle" font-size="13">每 rank 数据量</text> <line x1="390" y1="22" x2="415" y2="22" stroke="#d97706" stroke-width="2.5"></line><text x="422" y="26" font-size="12" fill="#344054">原模型</text> <polyline fill="none" stroke="#d97706" stroke-width="2.2" points="80.00,402.38 115.42,402.38 150.83,402.36 186.25,402.32 221.67,402.24 257.08,402.07 292.50,401.72 327.92,401.71 363.33,400.91 398.75,400.25 434.17,399.31 469.58,395.53 505.00,386.45 540.42,370.19 575.83,349.19 611.25,325.01 646.67,298.87 682.08,271.60 717.50,243.74 752.92,215.58 788.33,187.25 823.75,158.85 859.17,130.40 894.58,101.94 930.00,73.47"></polyline><circle cx="80" cy="402.38474039118256" r="2.8" fill="#d97706"><title>原模型: 4 B / 4.814 μs</title></circle> <circle cx="115.41666666666666" cy="402.37503508384674" r="2.8" fill="#d97706"><title>原模型: 8 B / 4.816 μs</title></circle> <circle cx="150.83333333333331" cy="402.35554181563543" r="2.8" fill="#d97706"><title>原模型: 16 B / 4.818 μs</title></circle> <circle cx="186.25" cy="402.316223623875" r="2.8" fill="#d97706"><title>原模型: 32 B / 4.822 μs</title></circle> <circle cx="221.66666666666666" cy="402.2362524608802" r="2.8" fill="#d97706"><title>原模型: 64 B / 4.832 μs</title></circle> <circle cx="257.08333333333337" cy="402.0709086173358" r="2.8" fill="#d97706"><title>原模型: 128 B / 4.851 μs</title></circle> <circle cx="292.5" cy="401.7181654173111" r="2.8" fill="#d97706"><title>原模型: 256 B / 4.893 μs</title></circle> <circle cx="327.9166666666667" cy="401.7131795106533" r="2.8" fill="#d97706"><title>原模型: 512 B / 4.894 μs</title></circle> <circle cx="363.3333333333333" cy="400.91013543605544" r="2.8" fill="#d97706"><title>原模型: 1024 B / 4.990 μs</title></circle> <circle cx="398.75" cy="400.25397000368076" r="2.8" fill="#d97706"><title>原模型: 2048 B / 5.071 μs</title></circle> <circle cx="434.1666666666667" cy="399.311754611532" r="2.8" fill="#d97706"><title>原模型: 4096 B / 5.188 μs</title></circle> <circle cx="469.5833333333333" cy="395.5279655690548" r="2.8" fill="#d97706"><title>原模型: 8192 B / 5.689 μs</title></circle> <circle cx="505" cy="386.4486909690345" r="2.8" fill="#d97706"><title>原模型: 16384 B / 7.095 μs</title></circle> <circle cx="540.4166666666666" cy="370.19485928571817" r="2.8" fill="#d97706"><title>原模型: 32768 B / 10.538 μs</title></circle> <circle cx="575.8333333333334" cy="349.1852132614286" r="2.8" fill="#d97706"><title>原模型: 65536 B / 17.570 μs</title></circle> <circle cx="611.25" cy="325.0128204307915" r="2.8" fill="#d97706"><title>原模型: 131072 B / 31.641 μs</title></circle> <circle cx="646.6666666666666" cy="298.86716549569593" r="2.8" fill="#d97706"><title>原模型: 262144 B / 59.781 μs</title></circle> <circle cx="682.0833333333334" cy="271.6043238555208" r="2.8" fill="#d97706"><title>原模型: 524288 B / 116.063 μs</title></circle> <circle cx="717.5" cy="243.74491076314104" r="2.8" fill="#d97706"><title>原模型: 1048576 B / 228.625 μs</title></circle> <circle cx="752.9166666666666" cy="215.57692780796896" r="2.8" fill="#d97706"><title>原模型: 2097152 B / 453.751 μs</title></circle> <circle cx="788.3333333333334" cy="187.25198104311949" r="2.8" fill="#d97706"><title>原模型: 4194304 B / 904.002 μs</title></circle> <circle cx="823.75" cy="158.84786854546388" r="2.8" fill="#d97706"><title>原模型: 8388608 B / 1804.503 μs</title></circle> <circle cx="859.1666666666666" cy="130.40400041967433" r="2.8" fill="#d97706"><title>原模型: 16777216 B / 3605.507 μs</title></circle> <circle cx="894.5833333333334" cy="101.94021106115451" r="2.8" fill="#d97706"><title>原模型: 33554432 B / 7207.514 μs</title></circle> <circle cx="930" cy="73.46645020290788" r="2.8" fill="#d97706"><title>原模型: 67108864 B / 14411.527 μs</title></circle> <line x1="555" y1="22" x2="580" y2="22" stroke="#08916c" stroke-width="2.5"></line><text x="587" y="26" font-size="12" fill="#344054">新模型（无 softplus）</text> <polyline fill="none" stroke="#08916c" stroke-width="2.2" points="80.00,405.14 115.42,405.11 150.83,405.06 186.25,404.97 221.67,404.77 257.08,404.39 292.50,403.64 327.92,403.64 363.33,402.18 398.75,401.23 434.17,400.49 469.58,397.64 505.00,393.00 540.42,383.63 575.83,369.58 611.25,350.80 646.67,328.19 682.08,302.99 717.50,276.26 752.92,248.68 788.33,220.65 823.75,192.40 859.17,164.03 894.58,135.60 930.00,107.15"></polyline><circle cx="80" cy="405.1357332689674" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 4 B / 4.503 μs</title></circle> <circle cx="115.41666666666666" cy="405.11158023924816" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 8 B / 4.505 μs</title></circle> <circle cx="150.83333333333331" cy="405.06331672669364" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 16 B / 4.511 μs</title></circle> <circle cx="186.25" cy="404.96695942370695" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 32 B / 4.521 μs</title></circle> <circle cx="221.66666666666666" cy="404.77492000735964" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 64 B / 4.542 μs</title></circle> <circle cx="257.08333333333337" cy="404.3935127277947" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 128 B / 4.585 μs</title></circle> <circle cx="292.5" cy="403.6411567323482" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 256 B / 4.669 μs</title></circle> <circle cx="327.9166666666667" cy="403.64115660383663" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 512 B / 4.669 μs</title></circle> <circle cx="363.3333333333333" cy="402.17654820928783" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 1024 B / 4.839 μs</title></circle> <circle cx="398.75" cy="401.22836060778195" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 2048 B / 4.952 μs</title></circle> <circle cx="434.1666666666667" cy="400.48524622230434" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 4096 B / 5.042 μs</title></circle> <circle cx="469.5833333333333" cy="397.6403012845285" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 8192 B / 5.404 μs</title></circle> <circle cx="505" cy="393.0035563417431" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 16384 B / 6.049 μs</title></circle> <circle cx="540.4166666666666" cy="383.634425242933" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 32768 B / 7.598 μs</title></circle> <circle cx="575.8333333333334" cy="369.5809296453501" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 65536 B / 10.696 μs</title></circle> <circle cx="611.25" cy="350.8023137555365" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 131072 B / 16.892 μs</title></circle> <circle cx="646.6666666666666" cy="328.1925769353386" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 262144 B / 29.285 μs</title></circle> <circle cx="682.0833333333334" cy="302.99400442815516" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 524288 B / 54.069 μs</title></circle> <circle cx="717.5" cy="276.25688965594316" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 1048576 B / 103.639 μs</title></circle> <circle cx="752.9166666666666" cy="248.6751144414603" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 2097152 B / 202.777 μs</title></circle> <circle cx="788.3333333333334" cy="220.64989133129248" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 4194304 B / 401.055 μs</title></circle> <circle cx="823.75" cy="192.39734288039014" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 8388608 B / 797.610 μs</title></circle> <circle cx="859.1666666666666" cy="164.02968843474673" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 16777216 B / 1590.720 μs</title></circle> <circle cx="894.5833333333334" cy="135.60411460570486" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 33554432 B / 3176.940 μs</title></circle> <circle cx="930" cy="107.1494887822434" r="2.8" fill="#08916c"><title>新模型（无 softplus）: 67108864 B / 6349.380 μs</title></circle> <line x1="810" y1="22" x2="835" y2="22" stroke="#2563eb" stroke-width="2.5"></line><text x="842" y="26" font-size="12" fill="#344054">实测</text> <polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="80.00,399.38 115.42,399.78 150.83,399.82 186.25,399.74 221.67,399.70 257.08,399.74 292.50,399.62 327.92,399.70 363.33,399.58 398.75,398.86 434.17,397.97 469.58,395.48 505.00,393.10 540.42,378.64 575.83,363.61 611.25,345.58 646.67,321.56 682.08,296.33 717.50,270.00 752.92,242.45 788.33,214.41 823.75,186.36 859.17,157.97 894.58,129.49 930.00,101.18"></polyline><circle cx="80" cy="399.3769295506633" r="2.8" fill="#2563eb"><title>实测: 4 B / 5.180 μs</title></circle> <circle cx="115.41666666666666" cy="399.77551026907076" r="2.8" fill="#2563eb"><title>实测: 8 B / 5.130 μs</title></circle> <circle cx="150.83333333333331" cy="399.8155817982356" r="2.8" fill="#2563eb"><title>实测: 16 B / 5.125 μs</title></circle> <circle cx="186.25" cy="399.73547777695956" r="2.8" fill="#2563eb"><title>实测: 32 B / 5.135 μs</title></circle> <circle cx="221.66666666666666" cy="399.6954842459174" r="2.8" fill="#2563eb"><title>实测: 64 B / 5.140 μs</title></circle> <circle cx="257.08333333333337" cy="399.73547777695956" r="2.8" fill="#2563eb"><title>实测: 128 B / 5.135 μs</title></circle> <circle cx="292.5" cy="399.6156137642092" r="2.8" fill="#2563eb"><title>实测: 256 B / 5.150 μs</title></circle> <circle cx="327.9166666666667" cy="399.6954842459174" r="2.8" fill="#2563eb"><title>实测: 512 B / 5.140 μs</title></circle> <circle cx="363.3333333333333" cy="399.5757366626789" r="2.8" fill="#2563eb"><title>实测: 1024 B / 5.155 μs</title></circle> <circle cx="398.75" cy="398.864487851407" r="2.8" fill="#2563eb"><title>实测: 2048 B / 5.245 μs</title></circle> <circle cx="434.1666666666667" cy="397.97322514766694" r="2.8" fill="#2563eb"><title>实测: 4096 B / 5.360 μs</title></circle> <circle cx="469.5833333333333" cy="395.48195635067214" r="2.8" fill="#2563eb"><title>实测: 8192 B / 5.695 μs</title></circle> <circle cx="505" cy="393.0990656821739" r="2.8" fill="#2563eb"><title>实测: 16384 B / 6.035 μs</title></circle> <circle cx="540.4166666666666" cy="378.64003934979667" r="2.8" fill="#2563eb"><title>实测: 32768 B / 8.580 μs</title></circle> <circle cx="575.8333333333334" cy="363.6064370069933" r="2.8" fill="#2563eb"><title>实测: 65536 B / 12.370 μs</title></circle> <circle cx="611.25" cy="345.58314510579265" r="2.8" fill="#2563eb"><title>实测: 131072 B / 19.180 μs</title></circle> <circle cx="646.6666666666666" cy="321.5589681686674" r="2.8" fill="#2563eb"><title>实测: 262144 B / 34.415 μs</title></circle> <circle cx="682.0833333333334" cy="296.3323738741558" r="2.8" fill="#2563eb"><title>实测: 524288 B / 63.585 μs</title></circle> <circle cx="717.5" cy="269.99609347966236" r="2.8" fill="#2563eb"><title>实测: 1048576 B / 120.695 μs</title></circle> <circle cx="752.9166666666666" cy="242.4490342186209" r="2.8" fill="#2563eb"><title>实测: 2097152 B / 235.950 μs</title></circle> <circle cx="788.3333333333334" cy="214.40742171817405" r="2.8" fill="#2563eb"><title>实测: 4194304 B / 466.850 μs</title></circle> <circle cx="823.75" cy="186.3599410550167" r="2.8" fill="#2563eb"><title>实测: 8388608 B / 923.840 μs</title></circle> <circle cx="859.1666666666666" cy="157.96570569286533" r="2.8" fill="#2563eb"><title>实测: 16777216 B / 1843.660 μs</title></circle> <circle cx="894.5833333333334" cy="129.49483998605137" r="2.8" fill="#2563eb"><title>实测: 33554432 B / 3686.165 μs</title></circle> <circle cx="930" cy="101.18271930791582" r="2.8" fill="#2563eb"><title>实测: 67108864 B / 7341.605 μs</title></circle></svg>

基础模型直接采用 T = L + 14S/W，不使用 softplus，也不保留传输项中的 −1 μs。baseLat = 4.5 μs、peakBw = 320 GiB/s 及附件 CTA 序列保持不变；带宽 W 仍采用 softmin 曲线，单 CTA 带宽参数及带宽平滑尺度均为 21.154 GB/s。带宽统一换算为 B/μs，图中的原模型保持原公式。

※ 带宽以 16 个有效 warp 的 21.154 GB/s 测点建立 softmin 曲线。

| 对比项 | 原模型 | 基础模型（无 softplus） | 实测 |
| --- | --- | --- | --- |
| 平均绝对百分比误差 | 40.72% | 11.07% | — |
| 64 MiB 耗时（μs） | 14411.53 | 6349.38 | 7341.61 |

采用 14S 和实测带宽参数后，平均绝对百分比误差由 40.72% 降至 11.07%；64 MiB 下仍低估约 13.52%。

### 5.6 从基础模型到部署模型

两个 Kernel 均采用“固定开销 + 路径开销 + 传输成本”的框架。基础模型用于检查通信量和有效带宽的修正效果；部署模型进一步考虑实际调度。

| 新增考虑 | 部署模型的处理 |
| --- | --- |
| 实际 CTA 数与分片 | 先按 cell 划分，再计算实际 CTA 数、每 CTA 工作量及活跃 warp |
| AG 分片不均衡 | 以最忙 CTA 的工作量 S\_max 折算传输成本；加入 softplus 与填充修正 f |
| RS 路径启动成本 | 在分路径传输项之外，加入 Deep4、Deep16 启动项 |
| 生产 Kernel 参数 | 使用生产 Kernel 的多尺寸、多 CTA 校准数据联合拟合，并冻结参数 |
| CTA 与候选选择 | 枚举 CTA 配置，以预测时间和资源评分选择配置 |

本章曲线对应基础模型，第六章实测对应部署模型。

## 6\. Tuning 替换与实测验证

本轮实验将校准后的时间模型接入 NCCL 的候选选择与 CTA 搜索，在同一测试环境中比较原版和新版。 **OOP 自动选择的全尺寸等权平均配对节省为 7.40%；32 KiB、512 KiB 分别节省 41.31%、33.09%，最大配对中位数回退为 128 B 的 2.78%。**

### 6.1 测试配置与版本改动

| 项目 | 配置 |
| --- | --- |
| 硬件与软件 | h20node11，8 rank H20，NCCL 2.30.7，FP32 Sum |
| 调用方式 | D0 host API 驱动 symmetric Kernel，NVLS=0，普通 launch，注册且对齐的输入输出 |
| 消息量 | 每 rank 8 B–64 MiB，共 24 个二次幂尺寸 |
| 版本与候选 | 原版 / 新版，各测强制 AGxLL\_R、强制 RSxLD\_AGxST、自动选择 |
| 重复方式 | 五轮交错，共 30 次正式扫描；每次 100 次预热、1000 次计时、两个周期 |
| 计时口径 | 第二周期八 rank 的 CPU 批完成时间平均，再取五轮中位数；OOP 为主结果，IP 单独回归 |

本轮 **只替换 host 侧时间模型与 CTA 搜索，没有修改设备端 Deep / Ends 策略** 。新旧两个目标 Kernel 的 SASS 指令哈希一致；CTA 数变化带来的路径和工作量变化属于调度效果。测量未启用 CUPTI 或设备打点，表中时间为 nccl-tests 外部摊销完成时间，包含 Kernel 执行及相邻间隔。

### 6.2 实际部署的模型与搜索规则

部署模型沿用第五章的通信量与有效带宽框架，新增最忙 CTA 工作量、Deep 启动成本及实际 CTA 搜索。参数由生产 Kernel 校准数据联合拟合，随后固定用于验证。

**AG 模型。** 按实际 CTA 数 B 和最忙 CTA 的分片 S\_max 计算：

$$
T_{AG} = L_{AG} + softplus \left(\frac{14 B S_{max}}{W \left(B\right)} - f , 1\right)
$$

AG 在基础模型上加入 **最忙 CTA 工作量修正与 softplus** 。14BS\_max 为最忙分片折算的等效工作量，f 为拟合的填充修正。

**RS 模型。** 按实际 Deep16、Deep4、Ends 分段计算传输时间，并加入 Deep 启动项：

$$
T_{RS} = L_{RS} + a_{4} I_{4} + a_{16} I_{16} + softplus \left(\underset{p}{\sum} \frac{1.75 S_{p}}{W_{p} \left(B , w_{p}\right)} - 1 , 1\right)
$$

I\_4、I\_16 分别表示是否执行对应 Deep 路径。冻结的校准参数如下，时间单位为 μs，带宽单位为十进制 GB/s：

| 模型 | 参数 | 冻结值 |
| --- | --- | --- |
| AG | 基础延迟 L | 5.381341 |
| AG | 完整 epoch 单 CTA 带宽参数 / 带宽上限 | 19.082208 / 210.224385 |
| AG | 填充修正 f | 2.206815 |
| RS | 基础延迟 L | 7.894727 |
| RS | Deep4 / Deep16 启动成本 | 2.389417 / 0.391756 |
| RS | Ends / Deep4 / Deep16 单 CTA 带宽参数 | 18.357811 / 114.945529 / 60.526317 |
| RS | 带宽上限 | 289.983407 |

表中带宽和启动项为联合拟合参数，非独立硬件带宽测量值。

**CTA 搜索。** 对每个候选上限，先按 cell 分配计算实际 CTA 数和工作量。由于路径切换会让时间随 CTA 数非单调，先在校准覆盖的 1–16 CTA 中找最低预测时间，再选择不超过该时间 102.5% 的最少 CTA。保留每 CTA 2.5% 的资源惩罚，但按实际 CTA 数计算评分。原版搜索上限为 64 CTA。新版仅在本轮限定配置下启用，不满足条件时回退原版。

### 6.3 自动选择的全尺寸结果

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 410" role="img" aria-label="部署前后自动选择耗时对比" style="width:100%;height:auto;font-family:Arial,'Microsoft YaHei',sans-serif;background:#fff"><rect x="1" y="1" width="958" height="408" rx="8" fill="white" stroke="#e2e8f0"></rect><text x="28" y="34" font-size="21" fill="#0f172a" text-anchor="start">自动选择：原版与部署模型</text> <text x="28" y="58" font-size="13" fill="#475569" text-anchor="start">OOP · 五轮耗时中位数 · 横轴、纵轴均为对数尺度</text> <line x1="78" y1="319.3704055712536" x2="924" y2="319.3704055712536" stroke="#e2e8f0"></line><text x="65" y="323.3704055712536" font-size="12" fill="#64748b" text-anchor="end">5</text> <line x1="78" y1="286.3518694522935" x2="924" y2="286.3518694522935" stroke="#e2e8f0"></line><text x="65" y="290.3518694522935" font-size="12" fill="#64748b" text-anchor="end">10</text> <line x1="78" y1="253.33333333333334" x2="924" y2="253.33333333333334" stroke="#e2e8f0"></line><text x="65" y="257.33333333333337" font-size="12" fill="#64748b" text-anchor="end">20</text> <line x1="78" y1="209.6852027856268" x2="924" y2="209.6852027856268" stroke="#e2e8f0"></line><text x="65" y="213.6852027856268" font-size="12" fill="#64748b" text-anchor="end">50</text> <line x1="78" y1="176.66666666666669" x2="924" y2="176.66666666666669" stroke="#e2e8f0"></line><text x="65" y="180.66666666666669" font-size="12" fill="#64748b" text-anchor="end">100</text> <line x1="78" y1="143.64813054770656" x2="924" y2="143.64813054770656" stroke="#e2e8f0"></line><text x="65" y="147.64813054770656" font-size="12" fill="#64748b" text-anchor="end">200</text> <line x1="78" y1="100" x2="924" y2="100" stroke="#e2e8f0"></line><text x="65" y="104" font-size="12" fill="#64748b" text-anchor="end">500</text> <text x="30" y="88" font-size="13" fill="#475569" text-anchor="start">μs</text> <text x="78" y="358" font-size="12" fill="#64748b" text-anchor="middle">8 B</text> <text x="188.3478260869565" y="358" font-size="12" fill="#64748b" text-anchor="middle">64 B</text> <text x="298.695652173913" y="358" font-size="12" fill="#64748b" text-anchor="middle">512 B</text> <text x="409.04347826086956" y="358" font-size="12" fill="#64748b" text-anchor="middle">4 KiB</text> <text x="519.391304347826" y="358" font-size="12" fill="#64748b" text-anchor="middle">32 KiB</text> <text x="629.7391304347826" y="358" font-size="12" fill="#64748b" text-anchor="middle">256 KiB</text> <text x="740.0869565217391" y="358" font-size="12" fill="#64748b" text-anchor="middle">2 MiB</text> <text x="850.4347826086956" y="358" font-size="12" fill="#64748b" text-anchor="middle">16 MiB</text> <text x="924" y="358" font-size="12" fill="#64748b" text-anchor="middle">64 MiB</text> <polyline points="78,313.66666752379115 114.78260869565217,312.3496217460204 151.56521739130434,313.3465680388278 188.3478260869565,313.38856370258657 225.1304347826087,313.52319916636156 261.9130434782609,313.57378573215937 298.695652173913,313.59909917442513 335.4782608695652,313.5484857342293 372.2608695652174,313.17058943343864 409.04347826086956,312.0300554913095 445.82608695652175,309.882394335786 482.60869565217394,310.4636118010621 519.391304347826,281.5913584682371 556.1739130434783,279.01151937234937 592.9565217391304,277.9455468467316 629.7391304347826,270.2999743395782 666.5217391304348,253.21439275139926 703.304347826087,248.41359910173443 740.0869565217391,240.718320655151 776.8695652173913,221.79153140056863 813.6521739130435,196.4780739264499 850.4347826086956,170.32361536517732 887.2173913043479,140.20308677708206 924,108.91451915062459" fill="none" stroke="#d97706" stroke-width="2.5"></polyline><circle cx="78" cy="313.66666752379115" r="3" fill="#d97706"><title>8 B 原版：5.636 μs</title></circle> <circle cx="114.78260869565217" cy="312.3496217460204" r="3" fill="#d97706"><title>16 B 原版：5.794 μs</title></circle> <circle cx="151.56521739130434" cy="313.3465680388278" r="3" fill="#d97706"><title>32 B 原版：5.674 μs</title></circle> <circle cx="188.3478260869565" cy="313.38856370258657" r="3" fill="#d97706"><title>64 B 原版：5.669 μs</title></circle> <circle cx="225.1304347826087" cy="313.52319916636156" r="3" fill="#d97706"><title>128 B 原版：5.653 μs</title></circle> <circle cx="261.9130434782609" cy="313.57378573215937" r="3" fill="#d97706"><title>256 B 原版：5.647 μs</title></circle> <circle cx="298.695652173913" cy="313.59909917442513" r="3" fill="#d97706"><title>512 B 原版：5.644 μs</title></circle> <circle cx="335.4782608695652" cy="313.5484857342293" r="3" fill="#d97706"><title>1 KiB 原版：5.650 μs</title></circle> <circle cx="372.2608695652174" cy="313.17058943343864" r="3" fill="#d97706"><title>2 KiB 原版：5.695 μs</title></circle> <circle cx="409.04347826086956" cy="312.0300554913095" r="3" fill="#d97706"><title>4 KiB 原版：5.833 μs</title></circle> <circle cx="445.82608695652175" cy="309.882394335786" r="3" fill="#d97706"><title>8 KiB 原版：6.102 μs</title></circle> <circle cx="482.60869565217394" cy="310.4636118010621" r="3" fill="#d97706"><title>16 KiB 原版：6.028 μs</title></circle> <circle cx="519.391304347826" cy="281.5913584682371" r="3" fill="#d97706"><title>32 KiB 原版：11.051 μs</title></circle> <circle cx="556.1739130434783" cy="279.01151937234937" r="3" fill="#d97706"><title>64 KiB 原版：11.666 μs</title></circle> <circle cx="592.9565217391304" cy="277.9455468467316" r="3" fill="#d97706"><title>128 KiB 原版：11.930 μs</title></circle> <circle cx="629.7391304347826" cy="270.2999743395782" r="3" fill="#d97706"><title>256 KiB 原版：14.007 μs</title></circle> <circle cx="666.5217391304348" cy="253.21439275139926" r="3" fill="#d97706"><title>512 KiB 原版：20.050 μs</title></circle> <circle cx="703.304347826087" cy="248.41359910173443" r="3" fill="#d97706"><title>1 MiB 原版：22.176 μs</title></circle> <circle cx="740.0869565217391" cy="240.718320655151" r="3" fill="#d97706"><title>2 MiB 原版：26.064 μs</title></circle> <circle cx="776.8695652173913" cy="221.79153140056863" r="3" fill="#d97706"><title>4 MiB 原版：38.779 μs</title></circle> <circle cx="813.6521739130435" cy="196.4780739264499" r="3" fill="#d97706"><title>8 MiB 原版：65.975 μs</title></circle> <circle cx="850.4347826086956" cy="170.32361536517732" r="3" fill="#d97706"><title>16 MiB 原版：114.243 μs</title></circle> <circle cx="887.2173913043479" cy="140.20308677708206" r="3" fill="#d97706"><title>32 MiB 原版：215.000 μs</title></circle> <circle cx="924" cy="108.91451915062459" r="3" fill="#d97706"><title>64 MiB 原版：414.664 μs</title></circle> <line x1="680" y1="30" x2="704" y2="30" stroke="#d97706"></line><text x="713" y="35" font-size="13" fill="#d97706" text-anchor="start">原版</text> <polyline points="78,313.5484857342293 114.78260869565217,313.9974427252699 151.56521739130434,313.9974427252699 188.3478260869565,312.2346588396046 225.1304347826087,312.21825819275085 261.9130434782609,312.21825819275085 298.695652173913,312.49784005223705 335.4782608695652,313.58222205172734 372.2608695652174,311.8263271920837 409.04347826086956,312.22645781034856 445.82608695652175,311.3006756328389 482.60869565217394,311.13208200532546 519.391304347826,307.0781489547145 556.1739130434783,286.84987464597236 592.9565217391304,285.5067324207061 629.7391304347826,276.30893344516653 666.5217391304348,272.1975358899995 703.304347826087,255.3225961276893 740.0869565217391,250.575633490268 776.8695652173913,229.1563100723411 813.6521739130435,202.0582528809207 850.4347826086956,173.12733116836498 887.2173913043479,142.2463208731486 924,110.77928632160962" fill="none" stroke="#059669" stroke-width="2.5"></polyline><circle cx="78" cy="313.5484857342293" r="3" fill="#059669"><title>8 B 部署版：5.650 μs</title></circle> <circle cx="114.78260869565217" cy="313.9974427252699" r="3" fill="#059669"><title>16 B 部署版：5.597 μs</title></circle> <circle cx="151.56521739130434" cy="313.9974427252699" r="3" fill="#059669"><title>32 B 部署版：5.597 μs</title></circle> <circle cx="188.3478260869565" cy="312.2346588396046" r="3" fill="#059669"><title>64 B 部署版：5.808 μs</title></circle> <circle cx="225.1304347826087" cy="312.21825819275085" r="3" fill="#059669"><title>128 B 部署版：5.810 μs</title></circle> <circle cx="261.9130434782609" cy="312.21825819275085" r="3" fill="#059669"><title>256 B 部署版：5.810 μs</title></circle> <circle cx="298.695652173913" cy="312.49784005223705" r="3" fill="#059669"><title>512 B 部署版：5.776 μs</title></circle> <circle cx="335.4782608695652" cy="313.58222205172734" r="3" fill="#059669"><title>1 KiB 部署版：5.646 μs</title></circle> <circle cx="372.2608695652174" cy="311.8263271920837" r="3" fill="#059669"><title>2 KiB 部署版：5.858 μs</title></circle> <circle cx="409.04347826086956" cy="312.22645781034856" r="3" fill="#059669"><title>4 KiB 部署版：5.809 μs</title></circle> <circle cx="445.82608695652175" cy="311.3006756328389" r="3" fill="#059669"><title>8 KiB 部署版：5.923 μs</title></circle> <circle cx="482.60869565217394" cy="311.13208200532546" r="3" fill="#059669"><title>16 KiB 部署版：5.944 μs</title></circle> <circle cx="519.391304347826" cy="307.0781489547145" r="3" fill="#059669"><title>32 KiB 部署版：6.472 μs</title></circle> <circle cx="556.1739130434783" cy="286.84987464597236" r="3" fill="#059669"><title>64 KiB 部署版：9.896 μs</title></circle> <circle cx="592.9565217391304" cy="285.5067324207061" r="3" fill="#059669"><title>128 KiB 部署版：10.179 μs</title></circle> <circle cx="629.7391304347826" cy="276.30893344516653" r="3" fill="#059669"><title>256 KiB 部署版：12.347 μs</title></circle> <circle cx="666.5217391304348" cy="272.1975358899995" r="3" fill="#059669"><title>512 KiB 部署版：13.460 μs</title></circle> <circle cx="703.304347826087" cy="255.3225961276893" r="3" fill="#059669"><title>1 MiB 部署版：19.182 μs</title></circle> <circle cx="740.0869565217391" cy="250.575633490268" r="3" fill="#059669"><title>2 MiB 部署版：21.192 μs</title></circle> <circle cx="776.8695652173913" cy="229.1563100723411" r="3" fill="#059669"><title>4 MiB 部署版：33.224 μs</title></circle> <circle cx="813.6521739130435" cy="202.0582528809207" r="3" fill="#059669"><title>8 MiB 部署版：58.682 μs</title></circle> <circle cx="850.4347826086956" cy="173.12733116836498" r="3" fill="#059669"><title>16 MiB 部署版：107.713 μs</title></circle> <circle cx="887.2173913043479" cy="142.2463208731486" r="3" fill="#059669"><title>32 MiB 部署版：205.973 μs</title></circle> <circle cx="924" cy="110.77928632160962" r="3" fill="#059669"><title>64 MiB 部署版：398.745 μs</title></circle> <line x1="805" y1="30" x2="829" y2="30" stroke="#059669"></line><text x="838" y="35" font-size="13" fill="#059669" text-anchor="start">部署版</text> <text x="480" y="389" font-size="13" fill="#64748b" text-anchor="middle">每 rank 数据量</text></svg> <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 410" role="img" aria-label="部署模型全尺寸配对节省" style="width:100%;height:auto;font-family:Arial,'Microsoft YaHei',sans-serif;background:#fff"><rect x="1" y="1" width="958" height="408" rx="8" fill="white" stroke="#e2e8f0"></rect><text x="28" y="34" font-size="21" fill="#0f172a" text-anchor="start">自动选择：各尺寸配对节省</text> <text x="28" y="58" font-size="13" fill="#475569" text-anchor="start">OOP · 五轮配对节省中位数 · 正值表示耗时降低</text> <line x1="78" y1="323" x2="924" y2="323" stroke="#e2e8f0"></line><text x="65" y="327" font-size="12" fill="#64748b" text-anchor="end">-5%</text> <line x1="78" y1="300" x2="924" y2="300" stroke="#94a3b8"></line><text x="65" y="304" font-size="12" fill="#64748b" text-anchor="end">0%</text> <line x1="78" y1="254" x2="924" y2="254" stroke="#e2e8f0"></line><text x="65" y="258" font-size="12" fill="#64748b" text-anchor="end">10%</text> <line x1="78" y1="208" x2="924" y2="208" stroke="#e2e8f0"></line><text x="65" y="212" font-size="12" fill="#64748b" text-anchor="end">20%</text> <line x1="78" y1="162" x2="924" y2="162" stroke="#e2e8f0"></line><text x="65" y="166" font-size="12" fill="#64748b" text-anchor="end">30%</text> <line x1="78" y1="116" x2="924" y2="116" stroke="#e2e8f0"></line><text x="65" y="120" font-size="12" fill="#64748b" text-anchor="end">40%</text> <rect x="68" y="300" width="20" height="2.162" rx="2" fill="#dc6666"><title>8 B：−0.47%</title></rect> <rect x="104.78260869565217" y="280.634" width="20" height="19.366" rx="2" fill="#059669"><title>16 B：+4.21%</title></rect> <rect x="141.56521739130434" y="297.884" width="20" height="2.116" rx="2" fill="#059669"><title>32 B：+0.46%</title></rect> <rect x="178.3478260869565" y="300" width="20" height="11.27" rx="2" fill="#dc6666"><title>64 B：−2.45%</title></rect> <rect x="215.1304347826087" y="300" width="20" height="12.787999999999998" rx="2" fill="#dc6666"><title>128 B：−2.78%</title></rect> <rect x="251.91304347826087" y="300" width="20" height="11.684" rx="2" fill="#dc6666"><title>256 B：−2.54%</title></rect> <rect x="288.695652173913" y="300" width="20" height="9.429999999999998" rx="2" fill="#dc6666"><title>512 B：−2.05%</title></rect> <rect x="325.4782608695652" y="300" width="20" height="2.9899999999999998" rx="2" fill="#dc6666"><title>1 KiB：−0.65%</title></rect> <rect x="362.2608695652174" y="300" width="20" height="11.867999999999999" rx="2" fill="#dc6666"><title>2 KiB：−2.58%</title></rect> <rect x="399.04347826086956" y="299.31" width="20" height="0.69" rx="2" fill="#059669"><title>4 KiB：+0.15%</title></rect> <rect x="435.82608695652175" y="299.954" width="20" height="0.6" rx="2" fill="#059669"><title>8 KiB：+0.01%</title></rect> <rect x="472.60869565217394" y="299.678" width="20" height="0.6" rx="2" fill="#059669"><title>16 KiB：+0.07%</title></rect> <rect x="509.391304347826" y="109.97400000000002" width="20" height="190.02599999999998" rx="2" fill="#059669"><title>32 KiB：+41.31%</title></rect> <text x="519.391304347826" y="99.97400000000002" font-size="13" fill="#047857" text-anchor="middle">+41.31%</text> <rect x="546.1739130434783" y="228.83800000000002" width="20" height="71.16199999999999" rx="2" fill="#059669"><title>64 KiB：+15.47%</title></rect> <rect x="582.9565217391304" y="233.20800000000003" width="20" height="66.79199999999999" rx="2" fill="#059669"><title>128 KiB：+14.52%</title></rect> <rect x="619.7391304347826" y="246.594" width="20" height="53.40599999999999" rx="2" fill="#059669"><title>256 KiB：+11.61%</title></rect> <rect x="656.5217391304348" y="147.786" width="20" height="152.214" rx="2" fill="#059669"><title>512 KiB：+33.09%</title></rect> <text x="666.5217391304348" y="137.786" font-size="13" fill="#047857" text-anchor="middle">+33.09%</text> <rect x="693.304347826087" y="237.532" width="20" height="62.467999999999996" rx="2" fill="#059669"><title>1 MiB：+13.58%</title></rect> <rect x="730.0869565217391" y="213.98000000000002" width="20" height="86.02" rx="2" fill="#059669"><title>2 MiB：+18.70%</title></rect> <rect x="766.8695652173913" y="233.714" width="20" height="66.286" rx="2" fill="#059669"><title>4 MiB：+14.41%</title></rect> <rect x="803.6521739130435" y="249.952" width="20" height="50.048" rx="2" fill="#059669"><title>8 MiB：+10.88%</title></rect> <rect x="840.4347826086956" y="275.252" width="20" height="24.747999999999998" rx="2" fill="#059669"><title>16 MiB：+5.38%</title></rect> <rect x="877.2173913043479" y="282.52" width="20" height="17.479999999999997" rx="2" fill="#059669"><title>32 MiB：+3.80%</title></rect> <rect x="914" y="284.26800000000003" width="20" height="15.732" rx="2" fill="#059669"><title>64 MiB：+3.42%</title></rect> <text x="78" y="358" font-size="12" fill="#64748b" text-anchor="middle">8 B</text> <text x="188.3478260869565" y="358" font-size="12" fill="#64748b" text-anchor="middle">64 B</text> <text x="298.695652173913" y="358" font-size="12" fill="#64748b" text-anchor="middle">512 B</text> <text x="409.04347826086956" y="358" font-size="12" fill="#64748b" text-anchor="middle">4 KiB</text> <text x="519.391304347826" y="358" font-size="12" fill="#64748b" text-anchor="middle">32 KiB</text> <text x="629.7391304347826" y="358" font-size="12" fill="#64748b" text-anchor="middle">256 KiB</text> <text x="740.0869565217391" y="358" font-size="12" fill="#64748b" text-anchor="middle">2 MiB</text> <text x="850.4347826086956" y="358" font-size="12" fill="#64748b" text-anchor="middle">16 MiB</text> <text x="924" y="358" font-size="12" fill="#64748b" text-anchor="middle">64 MiB</text> <text x="480" y="389" font-size="13" fill="#64748b" text-anchor="middle">每 rank 数据量</text></svg>

以下为 OOP 结果，时间单位 μs。耗时取五轮中位数；配对节省取每轮 1−新时间/原时间的五轮中位数，正值表示改善。配置为实际 Kernel / CTA 数。

| 每 rank 数据量 | 原自动 | 新自动 | 配对节省 | 原配置 → 新配置 |
| --- | --- | --- | --- | --- |
| 8 B | 5.636 | 5.650 | −0.47% | AG/1 → AG/1 |
| 16 B | 5.794 | 5.597 | +4.21% | AG/1 → AG/1 |
| 32 B | 5.674 | 5.597 | +0.46% | AG/1 → AG/1 |
| 64 B | 5.669 | 5.808 | −2.45% | AG/1 → AG/1 |
| 128 B | 5.653 | 5.810 | −2.78% | AG/1 → AG/1 |
| 256 B | 5.647 | 5.810 | −2.54% | AG/1 → AG/1 |
| 512 B | 5.644 | 5.776 | −2.05% | AG/1 → AG/1 |
| 1 KiB | 5.650 | 5.646 | −0.65% | AG/1 → AG/1 |
| 2 KiB | 5.695 | 5.858 | −2.58% | AG/2 → AG/2 |
| 4 KiB | 5.833 | 5.809 | +0.15% | AG/4 → AG/4 |
| 8 KiB | 6.102 | 5.923 | +0.01% | AG/4 → AG/8 |
| 16 KiB | 6.028 | 5.944 | +0.07% | AG/6 → AG/8 |
| 32 KiB | 11.051 | 6.472 | **+41.31%** | RS/2 → AG/11 |
| 64 KiB | 11.666 | 9.896 | +15.47% | RS/2 → RS/5 |
| 128 KiB | 11.930 | 10.179 | +14.52% | RS/4 → RS/9 |
| 256 KiB | 14.007 | 12.347 | +11.61% | RS/5 → RS/8 |
| 512 KiB | 20.050 | 13.460 | **+33.09%** | RS/6 → RS/16 |
| 1 MiB | 22.176 | 19.182 | +13.58% | RS/7 → RS/4 |
| 2 MiB | 26.064 | 21.192 | +18.70% | RS/7 → RS/8 |
| 4 MiB | 38.779 | 33.224 | +14.41% | RS/7 → RS/8 |
| 8 MiB | 65.975 | 58.682 | +10.88% | RS/7 → RS/8 |
| 16 MiB | 114.243 | 107.713 | +5.38% | RS/7 → RS/8 |
| 32 MiB | 215.000 | 205.973 | +3.80% | RS/7 → RS/8 |
| 64 MiB | 414.664 | 398.745 | +3.42% | RS/7 → RS/8 |

### 6.4 收益来自候选选择与 CTA 分配

**32 KiB：候选选择改变。** 原版自动选择 RS / 2 CTA，耗时 11.051 μs；新版选择 AG / 11 CTA，耗时 6.472 μs。该尺寸强制 AG 时，原版为 8.310 μs，新版为 6.546 μs，说明收益同时包含更合适的候选选择和 AG 的 CTA 调整。

**512 KiB：同一 Kernel 的 CTA 配置改变。** 两版均选择 RS，但实际 CTA 从 6 增至 16，耗时从 20.050 μs 降至 13.460 μs。输入输出对齐时，6 CTA 的工作量为 Deep16 384 KiB、Deep4 96 KiB、Ends 32 KiB；16 CTA 时 Deep16 不执行，512 KiB 全部由 Deep4 处理。因此，本例收益包含 CTA 增加及其自然引起的路径变化，并非修改了 Kernel 的分支代码。

**CTA 并非越多越好。** 1 MiB 下，新版 RS 将 CTA 从 7 减至 4，自动时间仍从 22.176 μs 降至 19.182 μs。应结合路径组成、每 CTA 工作量与资源代价选取配置，而不是统一增加 CTA。

强制候选的部分对照如下，均为 OOP 五轮耗时中位数：

| 数据量 | 原 AG | 新 AG | 原 RS | 新 RS |
| --- | --- | --- | --- | --- |
| 16 KiB | 5.994 | 6.003 | 10.902 | 8.949 |
| 32 KiB | 8.310 | 6.546 | 11.024 | 9.444 |
| 512 KiB | 62.795 | 42.870 | 20.046 | 13.460 |
| 1 MiB | 119.314 | 80.783 | 22.284 | 19.212 |
| 64 MiB | 7309.989 | 4980.340 | 410.158 | 400.012 |

大消息强制 AG 的实际 CTA 从 7 增至 13，强制 RS 从 7 增至 8，收益对应调度与资源分配的变化。

### 6.5 模型精度、IP 回归与波动

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 350" role="img" aria-label="原模型与部署模型预测误差对比" style="width:100%;height:auto;font-family:Arial,'Microsoft YaHei',sans-serif;background:#fff"><rect x="1" y="1" width="958" height="348" rx="8" fill="white" stroke="#e2e8f0"></rect><text x="28" y="34" font-size="21" fill="#0f172a" text-anchor="start">预测误差：原模型与部署模型</text> <text x="28" y="58" font-size="13" fill="#475569" text-anchor="start">OOP · 独立验证批次 · MAPE 越低越好</text> <line x1="90" y1="275" x2="920" y2="275" stroke="#e2e8f0"></line><text x="75" y="279" font-size="12" fill="#64748b" text-anchor="end">0%</text> <line x1="90" y1="241" x2="920" y2="241" stroke="#e2e8f0"></line><text x="75" y="245" font-size="12" fill="#64748b" text-anchor="end">10%</text> <line x1="90" y1="207" x2="920" y2="207" stroke="#e2e8f0"></line><text x="75" y="211" font-size="12" fill="#64748b" text-anchor="end">20%</text> <line x1="90" y1="173" x2="920" y2="173" stroke="#e2e8f0"></line><text x="75" y="177" font-size="12" fill="#64748b" text-anchor="end">30%</text> <line x1="90" y1="139" x2="920" y2="139" stroke="#e2e8f0"></line><text x="75" y="143" font-size="12" fill="#64748b" text-anchor="end">40%</text> <line x1="90" y1="105" x2="920" y2="105" stroke="#e2e8f0"></line><text x="75" y="109" font-size="12" fill="#64748b" text-anchor="end">50%</text> <rect x="270" y="120.60600000000002" width="44" height="154.39399999999998" rx="3" fill="#d97706"></rect><text x="292" y="112.60600000000002" font-size="13" fill="#d97706" text-anchor="middle">45.41%</text> <rect x="335" y="262.59" width="44" height="12.41" rx="3" fill="#059669"></rect><text x="357" y="254.59" font-size="13" fill="#059669" text-anchor="middle">3.65%</text> <rect x="400" y="252.288" width="44" height="22.712" rx="3" fill="#2563eb"></rect><text x="422" y="244.288" font-size="13" fill="#2563eb" text-anchor="middle">6.68%</text> <text x="357" y="301" font-size="15" fill="#0f172a" text-anchor="middle">AGxLL_R</text> <rect x="670" y="218.39000000000001" width="44" height="56.60999999999999" rx="3" fill="#d97706"></rect><text x="692" y="210.39000000000001" font-size="13" fill="#d97706" text-anchor="middle">16.65%</text> <rect x="735" y="263.78" width="44" height="11.219999999999999" rx="3" fill="#059669"></rect><text x="757" y="255.78" font-size="13" fill="#059669" text-anchor="middle">3.30%</text> <rect x="800" y="262.012" width="44" height="12.988" rx="3" fill="#2563eb"></rect><text x="822" y="254.012" font-size="13" fill="#2563eb" text-anchor="middle">3.82%</text> <text x="757" y="301" font-size="15" fill="#0f172a" text-anchor="middle">RSxLD_AGxST</text> <rect x="150" y="324" width="12" height="12" fill="#d97706"></rect><text x="170" y="335" font-size="13" fill="#475569" text-anchor="start">原模型 / 原配置</text> <rect x="395" y="324" width="12" height="12" fill="#059669"></rect><text x="415" y="335" font-size="13" fill="#475569" text-anchor="start">部署模型 / 原配置</text> <rect x="640" y="324" width="12" height="12" fill="#2563eb"></rect><text x="660" y="335" font-size="13" fill="#475569" text-anchor="start">部署模型 / 新配置</text></svg>

| Kernel | 原模型对原配置 MAPE | 新模型对相同原配置 MAPE | 新模型对新配置 MAPE |
| --- | --- | --- | --- |
| AG | 45.41% | 3.65% | 6.68% |
| RS | 16.65% | 3.30% | 3.82% |

“相同原配置”固定消息量和旧 CTA，用于观察单纯的预测精度变化；“新配置”包含重新选择 CTA 后的结果。参数由校准批次拟合并冻结，以上误差和收益来自独立运行的验证批次，尺寸范围相同。

| 自动选择指标 | OOP | IP |
| --- | --- | --- |
| 24 个尺寸等权平均配对节省 | 7.40% | 7.24% |
| 32 KiB 配对节省中位数 | 41.31% | 40.17% |
| 512 KiB 配对节省中位数 | 33.09% | 33.38% |
| 最大配对中位数回退 | 128 B：2.78% | 128 B：2.98% |

32 KiB 的 OOP 五轮节省范围为 5.84%–42.46%，512 KiB 为 32.21%–33.36%。全部 288 个配置组合中，47 个组合的五轮耗时跨度超过 5%，统计保留全部运行结果。

## 参考说明

［1］softplus 与 softmin 平滑函数

以下两个平滑函数的定义与 NCCL 2.30.7 src/sym\_kernels.cc 中的实现一致：

$$
softplus \left(x , s\right) = s ln \left(1 + e^{x / s}\right)
$$
 
$$
softmin \left(x , p , s\right) = p - s ln \left[1 + \left(e^{p / s} - 1\right) e^{- x / s}\right]
$$

softmin 描述带宽随 CTA 数增加、逐渐接近上限的过程，并非直接取 min(Bbm,P)。softplus 则平滑传输时间项；源码中的减 1 和平滑参数 1，均以 μs 为单位。因而不能将原公式直接简化成 L+V/W，也不能把 L 视作公式在零通信量处的精确值。 [↩](#model-time-formula)

［2］H20 实测基线的测量方法

依赖链中，每次 load 的返回值决定下一次访问地址，以限制并发访问隐藏延迟。本地单卡测试按以下方式计算：

$$
\begin{aligned}
C_{access} = \frac{\Delta clock 64}{N_{access}} \\ t_{ns} = \frac{C_{access}}{f_{SM , GHz}}
\end{aligned}
$$

其中 N\_access 为访问次数，f\_SM\_GHz 为以 GHz 表示的实测 SM 频率。频率由同轮 clock64 与 %globaltimer 校准。结果包含循环控制和计时边界的影响，应理解为该测试条件下的摊销访问成本。 [↩](#h20-baseline)

［3］AGxLL\_R 的 epoch 数与耗时分解

每个线程一次处理 8 B Pack，512 个线程构成一轮最多 4096 B 的有效输入。令 S\_c 为调度后分配给某个 CTA 的输入字节数，则该 CTA 的 epoch 数为：

$$
E_{c} = \lceil \frac{\lceil S_{c} / 8 \rceil}{512} \rceil
$$

例如，单 CTA 处理 4 KiB 时执行 1 个 epoch，处理 8 KiB 时执行 2 个。多 CTA 场景应先按第一章的 cell 规则计算各 CTA 的工作量，再计算 epoch 数，不能直接将整条消息除以 4096 B。

LL 将 8 B payload 编码成含标记的 16 B 记录。bcast 发出写请求后，recvReduce 等待各 rank 的记录就绪；远端传播、rank 到达偏差和本地轮询在这里共同影响等待时间。因此，将 bcast 与 recvReduce 合并分析更容易避免重复计算传播时延。

$$
T_{AG , c} \approx T_{pre , c} + \sum_{e = 1}^{E_{c}} \left(T_{load , e} + T_{bcast + recv , e} + T_{store , e} + T_{endEpoch , e}\right)
$$

这里 endEpoch 是 CTA 内同步及 LL 槽位复用管理，不能视为一次额外的全 rank Barrier。整个 Kernel 的时间还受最晚完成的 CTA、rank 及测点之外的入口、退出代码影响。 [↩](#epoch-summary)
