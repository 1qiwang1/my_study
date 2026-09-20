---
title: Roofline 性能分析使用指南
tags: [AI-Infra, 算子, 性能, CUDA, output]
created: 2026-09-20
status: active
sources:
  - wiki/concepts/算子/Roofline 模型.md
  - wiki/concepts/训练/计算访存比.md
  - wiki/concepts/推理/Prefill 与 Decode.md
  - wiki/summaries/摘要-Roofline与Prefill-Decode瓶颈.md
  - wiki/summaries/摘要-Roofline-CSDN完整介绍与使用指南.md
  - raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md
  - raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md
  - raw/clippings/Roofline 性能分析模型：完整介绍与使用指南-CSDN博客.md
---

# Roofline 性能分析使用指南

> 一句话定位：Roofline 是回答"这个 kernel 在这台硬件上最高能跑多快、瓶颈在算力还是带宽"的一张图。它把硬件的物理极限（峰值算力、峰值带宽）和算法的计算特征（算术强度）放进同一个坐标系，让性能优化的方向选择从"凭感觉"变成"可测量、可反驳、可执行"。

## 一、模型是什么：一个公式、两条线

Roofline 由 Williams、Waterman、Patterson 于 2008 年提出（UC Berkeley / LBNL 一脉）。一个 kernel 的可达性能受限于两个瓶颈中较慢的那个：

- **算力瓶颈**：硬件峰值算力 Π（FLOP/s），如 T4 FP32 = 8100 GFLOPS —— 图上是一条**水平线**（屋顶）。
- **访存瓶颈**：硬件峰值带宽 β（Byte/s）乘以算术强度 —— 图上是一条**斜率为 1 的斜线**（屋顶的坡）。

合成一个公式：

```
P(I) = min(Π, β × I)
```

![[Assets/roofline-csdn-02-formula.png]]

*（原文公式图，与上文一致：可达性能取下取小）*

其中 **I 是算术强度**（Arithmetic Intensity），GPU/AI 文献常缩写为 AI，CPU/HPC 文献常叫 Operational Intensity（OI），是同一个概念。两条线相交形成"屋顶"（roof）形状，交点对应的 I 叫**脊点（ridge point）**：

```
I* = Π / β
```

**判定规则只有一行**：

- `I < I*` → **memory-bound**（带宽受限）：性能上限 = β × I，算力大量闲置。
- `I ≥ I*` → **compute-bound**（算力受限）：性能上限 = Π，带宽绰绰有余。

![[Assets/roofline-csdn-03-roof-chart.png]]

*（原文屋顶图：粉色水平线 = 峰值算力，蓝色斜线 = 带宽上限，绿虚线 = 脊点；A 在左侧带宽受限区、B 在右侧算力受限区）*

两类瓶颈的优化策略**完全相反**，方向选错就是白费力气——这是 Roofline 最大的价值：先定大方向，再谈手段。

> OS 类比：Roofline 就像系统监控里同时看 CPU 利用率和磁盘 I/O。CPU 跑满但 I/O 闲着是 compute-bound；CPU 闲着但 I/O 跑满是 I/O-bound。Roofline 把这同一个判断统一成一张以算术强度为横轴的图，让任何 kernel 都能直接落点。

## 二、两个关键量：一个属算法，一个属硬件

### 2.1 算术强度 I：算法的固有属性

```
I = kernel 总 FLOPs / kernel 从主存读写的总字节数
```

![[Assets/roofline-csdn-01-oi-concept.png]]

*（原文 OI 概念图：每字节访存换到的浮点运算数）*

分子是计算量，分母是访存量。I 越大，说明"算得勤、搬得少"，越偏 compute-bound；I 越小，说明"搬得多、算得少"，越偏 memory-bound。**I 与硬件无关**，同一个 kernel 换任何机器都一样（除非实现方式改变访存模式）。

四个经典 kernel 的 I（建立直觉用）：

| Kernel | 计算 | 访存 | I | 结论 |
| --- | --- | --- | --- | --- |
| vector add `c=a+b` | 2N | 12N 字节（读 a,b 写 c） | ≈0.17 | 远在脊点左侧 |
| reduction `sum(a)` | N | 4N 字节 | 0.25 | 远在脊点左侧 |
| 朴素 matmul `C=A·B` | 2N³ | 实际 ≈8N³（缺复用） | ≈0.25 | **memory-bound（反直觉！）** |
| tiled matmul（T=32） | 2N³ | ≈2N³/T（shared memory 复用） | ≈32 | 跨过脊点 |

**最反直觉的一点**：朴素 matmul 不是天生 compute-bound。缺少数据复用时实际访存接近 O(N³)，I 只有 0.25，趴在带宽斜线上；tiling 把 I 推过脊点，同一数学运算性能差约 100 倍。这就是 cuBLAS/cuDNN/FlashAttention 花极大工程写 tiled kernel 的理由（参见 [[共享内存分块 Tiling 优化]]、[[计算访存比]]）。

![[Assets/d41ec1db1f691e26e3685afc1e24a1c8_MD5.jpg]]

*（原书图 7.3：四个 kernel 在 T4 Roofline 上的落点——vector add、reduction、朴素 matmul 都趴在脊点左侧的带宽斜线上，tiled matmul 跨过脊点顶到算力线。图源：`raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md`）*

### 2.2 脊点 I*：硬件的固有属性

```
I* = 峰值算力 / 峰值带宽
```

**I 要大于这个临界值，才能把算力水平线撞上。** 不同硬件的脊点（FP32 口径）：

| GPU | 峰值算力 | 带宽 | 脊点 I* | 含义 |
| --- | --- | --- | --- | --- |
| T4 | 8100 GFLOPS | 320 GB/s | 25.3 | AI > 25 才能跑满算力 |
| V100 | 15700 GFLOPS | 900 GB/s | 17.4 | 带宽相对宽裕 |
| A100 40GB | 19500 GFLOPS | 1555 GB/s | 12.5 | HBM2e 带宽极高 |
| H100 SXM | 51000 GFLOPS | 3350 GB/s | 15.2 | 算力带宽双涨，脊点反而回升 |

两点解读：

- **脊点越低，硬件越容易跑满算力**。A100 脊点 12.5 比 T4 的 25.3 低一半，同样的 kernel 在 A100 上更容易进入 compute-bound。
- **换精度要重算脊点**。FP16 + Tensor Core 把算力顶得更高，脊点显著更低——这解释了为什么 LLM 推理几乎一律走 FP16/INT8 路径：低精度既减访存又拉低脊点，双重收益。

CPU 上同样适用，且峰值可以**手算验证**（这也是检验"理论上限是否可信"的手段）：峰值 FLOPS = 核心数 ×（SIMD 位宽/32）× FMA × 频率。以 i5-8259U 为例：8 核 × AVX2 8 路 × 2 FMA × 3.8 GHz ≈ 486 GFLOPS；带宽按 DDR 通道规格推导。公式与 GPU 完全一致。在 roofline 图上还可以同时画出标量单核、SIMD 单核、SIMD 多核三条理论上限线，分别评估向量化与多线程的优化空间：

![[Assets/roofline-csdn-05-scalar-simd-roofline.png]]

*（原文插图：同一 roofline 图上叠加标量/SIMD、单核/多核的理论上限）*

## 三、读懂这张图：三个进阶细节

### 3.1 点在屋顶之下 = 还有第三类瓶颈

kernel 的实际点**低于** roof 曲线，说明它连对应瓶颈的上限都没达到，存在 roofline 模型没有覆盖的额外瓶颈：调度、访存模式不优、分支、同步、pipeline stall 等。两区的应对不同：

- **memory-bound 区的低点**（点 A 型）：先优化数据访问模式、提高复用率，把点"推到斜线上"，再考虑减少内存碎片等微调。
- **compute-bound 区的低点**（点 B 型）：计算强度已不是问题，问题在于没填满计算单元——循环展开、向量化、更高效的指令集、编译器优化级，把点"垂直抬升"到水平线。

### 3.2 点的移动方向：垂直 vs 水平

优化动作在图上只有两种轨迹：

- **垂直移动**（不改算法榨算力）：向量化、多线程、提频、Tensor Core、低精度。适用 compute-bound 区。
- **水平移动**（提高算术强度）：loop tiling、数据复用、kernel 融合、减少冗余访存。适用 memory-bound 区；点右移后甚至可能跨过脊点、进入 compute-bound 区，性能上限跳档。

**最终目标都是让点向右上角移动。** 如果一轮优化后点在图上纹丝不动，说明优化没有打到真正的瓶颈上。

![[Assets/7a7793a31f43c3b366c0c10a229e8da3_MD5.jpg]]

*（原书图 7.B：matmul 在 Roofline 上的优化路径——朴素实现 I=0.25 趴在带宽斜线（≈80 GFLOPS）→ tiling 复用把 I 抬到 4（≈1280 GFLOPS）→ Tensor Core 把 I 抬到 50 撞上算力线（8100 GFLOPS）。图源同上）*

### 3.3 多层 Roofline：真实的"屋顶"不止一层

单层高斯模型假设所有访存都打到主存（HBM/DRAM），但真实硬件有 L1/L2/L3 缓存层级，每一层都有自己的带宽斜线，形成**多级天花板**。一个 kernel 可能"卡住"在中间某一级——比如 L2 带宽线上。Intel Advisor 能自动构建 DRAM/L3/L2 多层 roofline 并给出 loop 级建议；GPU 侧可用 Nsight Compute（ncu）的 roofline  section 看 SM/DRAM 两条线（speed-of-light 分析）对照。

![[Assets/roofline-csdn-06-intel-advisor-multi-level.png]]

*（原文插图：Intel Advisor 生成的多层 roofline——对数坐标下每个内存层次一条斜率线，kernel 点卡在哪个天花板下一目了然）*

## 四、实战四步流程

适用于任何硬件与任何 kernel：

**Step 1：测你的 kernel 的算术强度**

- FLOPs：按算法数学运算量推导。如 GEMM `C=A@B`（M×K 乘 K×N）= 2MNK。
- 访存量：统计读写字节数（输入 + 输出 + 中间结果）。GEMM 理论最小 = 2(MK+KN+MN)（FP16/FP32 按 2/4 字节计），于是：

```
AI(GEMM) = 2MNK / 2(MK+KN+MN) = MNK / (MK+KN+MN)
```

矩阵越大，复用越高、AI 越大，越容易跨过脊点。

**Step 2：查硬件参数**

从规格书或 profiling 工具拿两个数：该精度下的峰值算力 Π、可持续峰值带宽 β。**注意按实际用的精度查**（FP32/FP16/INT8 的 Π 差一个数量级以上）。

**Step 3：画 roofline**

斜线 `y = β·I` + 水平线 `y = Π`，对数坐标，交点即脊点。Matplotlib 三十行即可（见 CSDN 原文第 4 节），或用现成工具。原文给出的完整绘图结果：

![[Assets/roofline-csdn-04-matplotlib-result.png]]

*（原文 Matplotlib 复现图：100 GFLOPS / 20 GB/s 平台上，Kernel A 落在脊点左侧的 memory-bound 区，Kernel B 落在脊点右侧的 compute-bound 区）*

**Step 4：落点判定**

把 kernel 的 (I, 实测性能) 画上去：

- 贴着斜线 → memory-bound → 减少访存、提高复用（水平移动）。
- 贴着水平线 → compute-bound → 提升并行度、高效指令、算子实现（垂直移动）。
- 远低于屋顶 → 先找第三类瓶颈（profile 调度/同步/访存模式），别急着换算法。

判定后实施优化，再画一次图验证点是否向右上方移动——**迭代闭环**。

## 五、完整演示：两个 kernel 从测量到落点

沿用 CSDN 原文的合成平台（数字刻意取整，方便手算验证）：**峰值算力 Π = 100 GFLOPS，峰值带宽 β = 20 GB/s**。

**第 0 步：先算脊点。**

```
I* = Π / β = 100 / 20 = 5.0 FLOP/Byte
```

脊点 5.0 是这台机器的分水岭：kernel 的 I 小于 5 一律带宽受限，大于 5 一律算力受限。

**第 1 步：Kernel A = 向量加法 `c = a + b`（FP32，N 元素）。**

- FLOPs = N（N 次加法）
- 访存 = 读 a + 读 b + 写 c = 3 × 4N = 12N 字节
- `I_A = N / 12N ≈ 0.083 FLOP/Byte`
- `0.083 << 5.0` → **memory-bound**，性能上限 = β × I = 20 × 0.083 ≈ **1.67 GFLOPS**

解读：这台机器有 100 GFLOPS 的算力，但向量加法最多只能用掉 1.7%。不是算力不够，是每算一次要搬 12 字节，内存根本供不上。**优化方向是减少访存 / 提高复用（水平右移），任何减少计算量的努力都无效。**

**第 2 步：Kernel B = 优化过的矩阵乘 GEMM（分块复用后）。**

- 假设实测/推导得 `I_B = 15 FLOP/Byte`（分块让数据在缓存里被多次复用）
- `15 > 5.0` → **compute-bound**，性能上限 = Π = **100 GFLOPS**

解读：此时带宽已经绰绰有余（20 GB/s × 15 = 300 GFLOPS 的供给 > 100 GFLOPS 的算力），瓶颈是计算单元。**优化方向是填满计算单元（垂直上移）：向量化、多线程、FMA，而不是继续减少访存。**

**第 3 步：把两个点画上 roofline。**

![[Assets/roofline-demo-2-csdn-example.svg]]

*（自绘矢量图：实心点 = 撞线点，A 趴在带宽斜线上（memory-bound），B 顶到算力水平线（compute-bound），脊点 5.0 以灰虚线标出）*

**第 4 步（进阶）：实测点低于屋顶怎么办。** 假设实测发现 A 只跑出 0.55 GFLOPS、B 只跑出 38 GFLOPS（图中空心点 A′、B′）——都**低于**各自区域的上限，说明存在 roofline 没覆盖的第三类瓶颈：

- A′（memory-bound 区的低点）：访存模式不优（非合并访存、缓存行浪费）或调度开销。先把点"推到斜线上"（修访存模式），上限立刻从 0.55 → 1.67。
- B′（compute-bound 区的低点）：计算单元没填满（没向量化、线程不足、pipeline stall）。把点"垂直抬升"到 100 GFLOPS 的水平线。

两类低点**看起来都是"慢"，病根完全不同**——这正是先落点、再判区、最后选手段的意义。

**换一台机器，结论可能反转。** 同一对 kernel 放到 T4（FP32 脊点 25.3）上：A 仍是 memory-bound（上限 320 × 0.083 ≈ 26 GFLOPS），而 I=15 的 B 反而掉到脊点左侧、也变成 memory-bound（上限 320 × 15 = 4800 GFLOPS，撞不到 8100 的算力线）。**kernel 的 I 不变，硬件脊点变了，瓶颈归属就变了**——这就是"脊点是硬件属性、I 是算法属性"的实战含义。

![[Assets/roofline-demo-1-t4-four-kernels.svg]]

*（自绘矢量图：T4 上四个 kernel 的落点，脊点 25.3——vector add / reduction / 朴素 matmul 全在左侧 memory-bound 区，tiled matmul（I=32）跨过脊点进入 compute-bound 区，与上文表格、原书图 7.3 同一组数据）*

## 六、LLM 推理实战：Prefill 与 Decode 落点

Roofline 在 LLM 推理中最锋利的应用，是把"Prefill 吃算力、Decode 吃带宽"这句经验变成可计算的落点。以 LLaMA-7B @ A100（FP16 峰值 312 TFLOPS、带宽 2.039 TB/s）为例：

- **脊点**：312T / 2.039T ≈ **153 FLOP/Byte**（FP16+TC 口径）。
- **Prefill**：输入 N 个 token 一次算完，大 GEMM。N=100 时 AI ≈ 100，接近脊点、随 N 线性增长，长序列偏 compute-bound。
- **Decode**：每步只推进 1 个 token，却要读一遍整套权重 + 全部历史 KV。S=100 时 AI ≈ 1，严重 memory-bound，且 S 增大后 AI 趋近常数 1（权重读取主导，KV 只是增量）。

![[Assets/roofline-demo-3-a100-prefill-decode.svg]]

*（自绘矢量图：A100（FP16+TC，脊点 ≈153）上 Decode 点（I≈1，上限 ≈2 TFLOPS）深陷左侧 memory-bound 区，Prefill 点（I≈100）接近脊点、偏 compute-bound——同一模型两个阶段落在屋顶两侧，优化手段必须分开选）*

推论与对策：

1. **量化对 Decode 更对症**：weight 减半直接减半每步搬运量，memory-bound kernel 的天花板立刻抬高；对 compute-bound 的 Prefill，收益取决于低精度算力是否真被利用。
2. **FlashAttention 优化 Prefill**（compute-bound 区内做 fused kernel，减少中间结果显存往返）；**PagedAttention/Continuous Batching 优化 Decode**（memory-bound 区内减少访存浪费、提升带宽利用）。两阶段要用完全不同的优化，混在一个 roofline 点上看会互相掩盖。
3. **PD 分离 / AF 分离的工程合理性**：Prefill 与 Decode 的瓶颈本质不同，拆成独立的算力池与带宽池（再靠 KV 传输衔接）是对 roofline 结论的物理固化（详见 [[PD 分离]]、[[AF 分离]]）。

## 七、工具链

**CPU / HPC 侧**（源自 LBNL 生态）：

| 工具 | 作用 | 特点 |
| --- | --- | --- |
| ERT（Empirical Roofline Tool） | 微基准实测"真实天花板" | 理论值 vs 实测值对照，先跑它 |
| LIKWID | 硬件采样收集 OI/FLOPS | 低开销，适合生产环境 |
| Intel SDE | 二进制插桩 | 指令级精确，但运行慢 |
| Intel Advisor | 多层 roofline 可视化 + loop 级建议 | 功能最全，商用 |

**GPU / AI 侧**：Nsight Compute（ncu）的 Speed-of-Light/Roofline section 给 SM 算力与 DRAM 带宽两条线对照；kernel 理论 AI 手算后用微基准（如内存 stream 测试）实测可达带宽校准斜线；端到端验证再交给在线负载测试（TTFT/TPOT/Goodput）。

推荐工作流：**ERT/微基准定机器真实 roofline → 手算 + profiler 提取 kernel 的 AI 与实测性能 → 落点判边界 → 优化 → 复测画点**。三层结论若不一致，通常意味着瓶颈已迁移或测量口径不同。

## 八、边界与三个常见误判

Roofline 是**第一轮诊断工具，不是精确预测器**：它忽略 kernel 启动开销、缓存层级（单层模型）、通信、不规则访问。用它定方向，用 kernel profiler 定细节，用在线负载定收益。三个最常见的误判：

1. **把参数字节当成每步实际 HBM 流量**。缓存命中、权重分片、kernel 融合、重复读取都会让两者不同，KV 与中间张量也会增加流量。
2. **用整机峰值 TFLOPS 除以理论 FLOPs 直接预测延迟**。不检查数据类型和矩阵形状能否触发该峰值——小矩阵、非对齐形状、未命中 Tensor Core 的访存模式都到不了峰值。
3. **把端到端服务放在单 GPU roofline 图上**。排队、CPU 调度、网络与 NCCL 通信都不在单卡模型的射程内，结论会系统性偏乐观。

## 九、一页速查

```
① 算 I = FLOPs / 主存读写字节数        （算法属性，换机器不变）
② 查 Π（按精度）、β，算脊点 I* = Π/β  （硬件属性）
③ I < I* → memory-bound：tiling/融合/复用/量化 → 水平右移
   I ≥ I* → compute-bound：向量化/TC/低精度/并行 → 垂直上移
④ 点远低于屋顶 → 先 profile 第三类瓶颈（调度/同步/访存模式）
⑤ 优化后重新落点，验证向右上移动；三层结论不一致 = 瓶颈迁移或口径不同
```

## 来源追溯

**知识库**：[[Roofline 模型]]、[[计算访存比]]、[[Prefill 与 Decode]]、[[PD 分离]]、[[AF 分离]]、[[共享内存分块 Tiling 优化]]、[[摘要-Roofline与Prefill-Decode瓶颈]]、[[摘要-Roofline-CSDN完整介绍与使用指南]]。

**原始资料**：`raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md`（GPU 视角：四 kernel 落点、T4/A100/H100 脊点表）、`raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md`（推理场景：算术强度、三误判、分层验证）、`raw/clippings/Roofline 性能分析模型：完整介绍与使用指南-CSDN博客.md`（CPU/HPC 视角：四步用法、A/B 点、垂直/水平移动、多层 roofline、工具链）。

**网络来源**：Williams, Waterman & Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*（ACM TACO 2008, https://dl.acm.org/doi/10.1145/1498765.1498785）；LBNL Roofline Model Research（https://crd.lbl.gov/departments/computer-science/par/research/roofline/）；NERSC Performance Debugging Tools: Roofline（https://docs.nersc.gov/development/performance-debugging-tools/roofline/）；Datawhale zero-to-sglang 第 2 章（https://github.com/datawhalechina/zero-to-sglang）。

**配图来源**：`roofline-csdn-01~06` 六张 PNG 下载自 CSDN 原文插图；`d41ec1db…`、`7a7793a3…` 两张 JPG 为原书（小红书笔记同步）插图；`roofline-demo-1~3` 三张 SVG 为按上文数据自绘的演示图（生成脚本保留在会话 /tmp/gen_roofline_svgs.py，数据与本文表格一致）。
