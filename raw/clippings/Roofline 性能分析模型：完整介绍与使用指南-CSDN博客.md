---
title: "Roofline 性能分析模型：完整介绍与使用指南-CSDN博客"
source: "https://blog.csdn.net/Qnesp/article/details/157977055"
author:
  - "70asunflower"
published: 2026-02-11
created: 2026-09-20
description: "文章浏览阅读2.6k次，点赞21次，收藏31次。Roofline模型是一种性能分析工具，用于评估程序性能受限于计算能力还是内存带宽。该模型通过算力峰值（GFLOPS）和访存带宽（GB/s）构建坐标系，结合算术强度（FLOPs/Byte）分析程序瓶颈。应用时需测量算法特征、获取硬件参数并绘制Roofline图，根据点的位置判断优化方向：带宽受限程序应减少访存，计算受限程序需提升并行度。文中还提供了Matplotlib实现代码、优化策略及自动化工具推荐（如Intel Advisor）。该模型为程序性能优化提供了系统化方法，最终目标是使程序点向右上角移动以获得_roofline"
tags:
  - "clippings"
ingested: "true"
---
# Roofline 性能分析模型：完整介绍与使用指南-CSDN博客

## 1\. Roofline 介绍

#### 什么是 Roofline 性能分析模型？

Roofline 模型是由加州大学伯克利分校（UC Berkeley）提出的一个直观的可视化模型。它用来回答一个核心问题： **给定一个特定的硬件平台和一段特定的代码（Kernel），这段代码能达到的最高性能是多少？它的瓶颈究竟在计算能力还是内存带宽？**

Roofline 模型是一个直观的性能上限分析模型。它通过将硬件平台的“物理极限”与软件算法的“计算特征”放在同一个 坐标系 中，揭示程序性能受限的根本原因。

#### Roofline 模型的核心思想

程序的性能主要受限于两个因素：

- **算力峰值（Peak Performance）：** CPU/GPU 每秒能完成的最大浮点运算次数（单位：GFLOPS）。这是模型的“天花板”。
- **访存带宽（Peak Bandwidth）：** 内存系统每秒能提供的最大数据传输量（单位：GB/s）。这是模型的“斜率”。

它引入了 **算术强度（Operational Intensity, OI）** 的概念：

![](https://i-blog.csdnimg.cn/direct/7fe95754991d4b4faa8521a887d77a9b.png)

模型公式：

![](https://i-blog.csdnimg.cn/direct/ee4af195ac5141c1bfb35b4f2c218594.png)

#### Roofline 图长什么样？

在一个 对数坐标系（Log-Log Scale） 中：

##### 1\. 坐标轴的含义

- 横轴 (X轴)：计算强度 (Arithmetic Intensity)
	- 单位是 FLOP: Byte。意思是每从内存中读取 1 个字节的数据，程序能进行多少次浮点运算。
		- 横轴越往右，代表程序的计算密度越高（比如矩阵乘法）；越往左，代表程序主要在搬运数据，计算很少（比如简单的数组求和）。
- 纵轴 (Y轴)：可达到的算力 (Attainable Flop/s)
	- 代表程序在这个硬件上每秒能进行多少次浮点运算（性能）。

##### 2\. “屋顶” (两条边界线)

这栋“房子”的屋顶由两条线构成，代表了该硬件物理上的极限：

- 水平粉色线 (Peak FLOP/s)：计算上限。这是GPU/CPU理论上每秒最多能做的浮点运算次数。这受限于芯片上的计算单元数量。
- 倾斜蓝色线 (Bandwidth GB/s)：内存带宽上限。这是内存系统一秒钟最多能供给芯片的数据量。限制因素是内存的速度和通道

![](https://i-blog.csdnimg.cn/direct/43076cd476ce4079adf3207c83a4854e.png)

##### 3\. 两个性能瓶颈区域 (分水岭)

两条线相交的顶点，引出了一条垂直的虚线，把图分成了左右两部分：

- 左侧 (带宽受限区 / Bandwidth-bound)：
	- 特征：程序的计算强度低于临界值。
		- 瓶颈：内存传输速度跟不上计算速度。这时候就算芯片算力再强，也只能饿着肚子等数据从内存搬过来。
		- 优化思路：提高计算强度（比如使用分块/缓存优化，让数据多复用几次）。
- 右侧 (计算受限区 / Compute-bound)：
	- 特征：程序的计算强度高于临界值。
		- 瓶颈：计算单元被塞满，算力不够了。此时内存搬运数据的速度绰绰有余。
		- 优化思路：最大化利用计算单元（比如使用指令级并行、SIMD向量化、增加线程数等）。

##### 4\. 图中的 A 点和 B 点 (实战案例)

- 点 A (红色圈)： 位于带宽受限区，且在屋顶之下。
	- 解读： 这个程序计算强度很低（瓶颈在内存），而且它的实际性能连带宽上限都没达到（说明代码写得不够好，比如存在小的内存带宽浪费）。
		- 优化策略： 先优化数据访问模式，提高数据复用率（把它往右推，推到蓝色线上），然后再考虑减少内存碎片。
- 点 B (绿色圈)： 位于计算受限区，且在屋顶之下。
	- 解读： 它的计算强度已经很高了（不需要再考虑内存问题），但性能没达到硬件的峰值算力。
		- 优化策略： 它的问题在于代码实现没有填满计算单元。应该去修改循环展开、使用更强大的指令集、或者开启编译器的最高优化等级，让它垂直向上提升，直到撞到粉色屋顶。

---

## 2.如何实际使用 Roofline 模型？

下面是一个 **完全一般化、适用于任何硬件与任何 kernel** 的 Roofline 使用流程。

### Step 1：测量你的 kernel 的算术强度（Operational Intensity, OI）

计算方式保持不变：

- **FLOPs** ：根据算法本身的数学运算量推导
- **访存量（Bytes）** ：统计 kernel 需要读写的数据字节数（包括输入、输出、中间结果）

OI=Total FLOPsTotal Bytes Transferred

示例形式（不带具体数值）：

- FLOPs：例如矩阵乘法GEMM C = A @ B A has shape M × K and B has shape K × N，可表示为 2 \* M \* N \* K。
- 访存量：根据读写矩阵 A/B/C 的字节数推算

### Step 2：查硬件参数

从硬件文档或 profiling 工具中获取：

- **峰值算力（Peak Compute）** ：例如某种精度下的理论 FLOP/s
- **峰值带宽（Peak Memory Bandwidth）** ：例如 DRAM/HBM 的最大可持续带宽

这些值由硬件决定，与具体 kernel 无关。

### Step 3：画出 Roofline

Roofline 由两条线构成：

#### 带宽上限线（斜线）

y=OI×Bandwidth

表示在给定算术强度下，带宽能支持的最高性能。

#### 算力上限线（水平线）

y=Peak Compute

表示硬件的理论最大计算能力。

两条线的交点是 **脊点（Ridge Point）** ，用于区分算力受限与带宽受限区域。

### Step 4：把 kernel 点放上去并分析

将 kernel 的 OI 作为横坐标，将其实际性能作为纵坐标，标在 Roofline 图上。

- **如果点落在斜线附近 → 带宽受限（Memory-bound）** 优化方向：减少访存、提高数据复用、改善缓存命中率
- **如果点落在水平线附近 → 计算受限（Compute-bound）** 优化方向：提升并行度、使用更高效的指令、优化算子实现
- **如果点远低于屋顶 → 存在额外瓶颈** 可能来自调度、访存模式、分支、同步、pipeline stall 等

---

## 3\. Roofline 简单分析例子

### 题目背景设定

硬件平台规格：

- 峰值算力 (Pmax): **100.0 GFLOPS**
- 峰值带宽 (Bmax): **20.0 GB/s**
- 脊点 (OIridge):100/20=5.0 FLOPs/Byte

### 示例 A：带宽受限点（Memory-bound）

**Kernel**: 向量加法 C=A+B

**特征** ： 每次计算只需 1 次加法，但需要从内存读取 2 个数字并写入 1 个数字（共 3×4 字节，单精度）。

**OI**:1/12≈0.083 FLOPs /B

**分析** ： 由于 0.083<5.0，该算法处于左侧斜坡区。

**优化方向** ： 减少内存访问，提高缓存复用率。

### 示例 B：计算受限点（Compute-bound）

**Kernel**: 高度优化的矩阵乘法 (GEMM)

**特征** ： 通过分块技术，数据在 Cache 中被多次复用。

**OI**: 假设为15.0 FLOPs/B

**分析** ： 由于 15.0>5.0，该算法处于右侧水平区。

## 4\. 优化后的 Matplotlib 代码实现

```python
import matplotlib.pyplot as plt

import numpy as np

 

# 1. 硬件参数定义

peak_perf = 100.0  # GFLOPS

peak_bw = 20.0     # GB/s

ridge_point = peak_perf / peak_bw

 

# 2. 准备绘图数据

oi_values = np.logspace(-2, 3, 100)

attainable_perf = np.minimum(peak_perf, peak_bw * oi_values)

 

# 3. 绘图配置 (遵循不使用 .figure() 规范)

7

 

# 绘制 Roofline 主线 (红色实线)

ax.plot(oi_values, attainable_perf, 'r-', linewidth=3, label='Roofline')

 

# 标识 Peak Performance 线 (橙色虚线)

ax.axhline(y=peak_perf, color='orange', linestyle='--', linewidth=1.5)

ax.text(0.02, peak_perf * 1.1, f'Peak Performance: {peak_perf} GFLOPS', color='orange', fontweight='bold')

 

# 标识 Peak Bandwidth 线 (紫色虚线，展示斜率)

10

        color='purple', linestyle='--', linewidth=1.5, alpha=0.6)

ax.text(0.02, 0.02 * peak_bw * 1.5, f'Peak Bandwidth: {peak_bw} GB/s', color='purple', rotation=35, fontweight='bold')

 

# 4. 填充背景区域 (标识 Bound 类型)

ax.fill_between(oi_values, 0.1, attainable_perf, 

                 where=(oi_values <= ridge_point), 

                 color='skyblue', alpha=0.2, label='Memory-bound Area')

ax.fill_between(oi_values, 0.1, attainable_perf, 

                 where=(oi_values > ridge_point), 

                 color='lightgreen', alpha=0.2, label='Compute-bound Area')

 

# 5. 标注示例点

# Kernel A: Vector Add

oi_a, perf_a = 0.083, peak_bw * 0.083

ax.scatter([oi_a], [perf_a], color='blue', s=100, zorder=5)

ax.annotate('Kernel A (Vector Add)\nMemory-bound', (oi_a, perf_a), xytext=(oi_a*2, perf_a/3),

             arrowprops=dict(arrowstyle='->', color='blue'), color='blue')

 

# Kernel B: Optimized GEMM

oi_b, perf_b = 15, peak_perf

ax.scatter([oi_b], [perf_b], color='darkgreen', s=100, zorder=5)

ax.annotate('Kernel B (Optimized GEMM)\nCompute-bound', (oi_b, perf_b), xytext=(oi_b/5, perf_b*0.5),

             arrowprops=dict(arrowstyle='->', color='darkgreen'), color='darkgreen')

 

# 6. 图表修饰

ax.set_xscale('log')

ax.set_yscale('log')

ax.set_xlabel('Operational Intensity ($FLOPs/Byte$)', fontsize=12)

ax.set_ylabel('Performance ($GFLOPS$)', fontsize=12)

ax.set_title('Roofline Model Analysis (Detailed)', fontsize=14)

ax.grid(True, which="both", ls="-", alpha=0.3)

ax.legend(loc='lower right')

 

# 设置范围与脊点标注

ax.set_xlim(0.01, 1000)

ax.set_ylim(0.1, 500)

ax.axvline(x=ridge_point, color='gray', linestyle=':', alpha=0.7)

ax.text(ridge_point*1.1, 0.15, f'Ridge Point: {ridge_point:.1f} FLOPs/B', color='gray', fontstyle='italic')

 

plt.tight_layout()

plt.savefig('roofline_analysis.png')
python运行
```

![](https://i-blog.csdnimg.cn/direct/d7e5029a65334552b284aa8c0d40e79b.png)

通常情况下，我们需要优化多个方面：向量化、内存、线程。Roofline 方法可以帮助评估应用程序的这些特性。在 roofline 图表上，我们可以绘制标量单核、SIMD 单核和 SIMD 多核性能的理论最大值。

![](https://i-blog.csdnimg.cn/direct/f05f2d087c954d82879bf84c53d7954e.png)

## 5\. 如何计算硬件的理论极限？

理论最大值（Roofline 的天花板）通常可以从设备规格书中查到，但为了深入理解架构，我们需要学会根据硬件参数手动推导。

#### 示例 1：计算峰值算力 (Peak FLOPS)

以 **Intel Core i5-8259U** 处理器为例。计算公式如下：

![](https://i-blog.csdnimg.cn/direct/c3f72011e42f4ad9b591a994d6e60078.png)

对于该 CPU（单精度浮点运算）：

- **逻辑核心数:** 8
- **向量化能力:** 256位 (AVX2)，单精度 float 为 32位，即单指令可处理 $256/32 = 8$ 个数。
- **FMA (Fused Multiply Add):** 每个时钟周期可完成 2 次乘加运算。
- **频率:** 3.8 GHz

![](https://i-blog.csdnimg.cn/direct/ad236e111a5641d5bea75d97d76ed090.png)

#### 示例 2：计算峰值内存带宽 (Peak Bandwidth)

以 **Intel NUC Kit NUC8i5BEH** 为例，使用 DDR4 内存。每次访问传输 64位（8 字节）：

![](https://i-blog.csdnimg.cn/direct/17ab2a7df7034bb4ad6600a61fc6a706.png)

---

## 6\. 性能优化 策略：点如何移动？

了解 Roofline 的最终目标是知道 **如何改进应用程序** 。在图中，性能点的移动轨迹代表了不同的优化方向：

- **向上移动（垂直优化）：**
	- **适用场景：** 当应用低于峰值线（尤其是处于计算受限区）时。
		- **手段：** 强制向量化（Vectorization）、开启多线程并行（Threading）、提升处理器频率。
		- **目标：** 在不改变算法逻辑的情况下，榨取更多硬件算力。
- **向右移动（水平优化）：**
	- **适用场景：** 当应用处于左侧斜坡（带宽受限区）时。
		- **手段：** 提高 **算术强度 (OI)** 。通过循环分块（Loop Tiling）、数据重用、减少冗余内存访问来改善。
		- **结果：** 随着点向右移动，它可能会脱离“带宽受限区”进入“计算受限区”，从而获得更高的性能上限。

> **核心结论：** 最终目标是让你的应用点尽可能地向右上角移动。

---

## 7\. 自动化工具与经验 Roofline

手动计算虽然严谨，但现代计算机具有复杂的缓存层次（L1/L2/L3），真实的 Roofline 往往包含多层天花板。

#### 常用工具链

1. **经验确定（Benchmarking）：**
	- [Empirical Roofline Tool (ERT)](https://bitbucket.org/berkeleylab/cs-roofline-toolkit/src/master/ "Empirical Roofline Tool (ERT)"): 通过运行一系列微基准测试，实际测量机器的“真实天花板”而非理论值。
2. **数据收集（Profiling）：**
	- **采样法 (Sampling):** 如 [LIKWID](https://github.com/RRZE-HPC/likwid "LIKWID") 。开销极低，适合生产环境大规模分析。
		- **二进制插桩 (Binary Instrumentation):** 如 [Intel SDE](https://software.intel.com/content/www/us/en/develop/articles/intel-software-development-emulator.html "Intel SDE") 。结果极度精确，但运行开销较大。
3. **可视化分析：**
	- [Intel Advisor](https://www.google.com/search?q=https://software.intel.com/content/www/us/en/develop/tools/advisor.html "Intel Advisor"): 这是目前最强大的商用工具。它能自动构建多层 Roofline 图（包含 DRAM, L3, L2 等不同层级的带宽线），并针对特定的循环（Loop）给出向量化或内存优化的具体建议。

![](https://i-blog.csdnimg.cn/direct/d359b51b98f14631b6fde0cdfddb6977.png)

*上图展示了 Intel Advisor 生成的典型图表。请注意，它使用对数刻度，并为每一个内存层次引入了专门的斜率线。*

---

## 8\. 总结：Roofline 分析工作流

1. **确定环境：** 使用工具（如 ERT）或公式计算出机器的 Roofline 基准。
2. **特征提取：** 使用 Intel Advisor 或 LIKWID 测量应用程序的 $OI$ 和 $G F L O P S$ 。
3. **瓶颈判定：**
	- 离斜坡近？去优化数据排布和缓存利用。
		- 离顶棚近？去检查编译器向量化报告。
4. **迭代优化：** 实施优化方案，再次绘图观察点是否向右上方移动。

## 9\. 参考文献

[现代CPU性能分析与优化-性能分析方法- Roofline 性能模型-腾讯云开发者社区-腾讯云](https://cloud.tencent.com/developer/article/2446108 "现代CPU性能分析与优化-性能分析方法- Roofline 性能模型-腾讯云开发者社区-腾讯云")

## 10\. 延伸阅读与资源链接

如果你希望在实际项目中应用 Roofline 模型，或者想深入研究其背后的架构理论，以下资源将提供极大的帮助：

#### 核心理论与权威文档

- **劳伦斯伯克利国家实验室 (LBNL) 研究主页:** [Roofline Model Research](https://crd.lbl.gov/departments/computer-science/par/research/roofline/ "Roofline Model Research")
	- *推荐理由：* Roofline 模型的诞生地，包含最原始的论文和演进过程。
- **NERSC 官方文档:** [Performance Debugging Tools: Roofline](https://docs.nersc.gov/development/performance-debugging-tools/roofline/ "Performance Debugging Tools: Roofline")
	- *推荐理由：* 提供了在高性能计算（HPC）环境下应用 Roofline 的实战指南。
- **腾讯云开发者社区:** [现代 CPU 性能分析与优化 - Roofline 性能模型](https://cloud.tencent.com/developer/article/1815127 "现代 CPU 性能分析与优化 - Roofline 性能模型")
	- *推荐理由：* 优秀的中文深度综述，涵盖了从理论到 Intel 架构下的具体应用。

#### 自动化分析与可视化工具

- **Intel® Advisor:** [官方主页](https://software.intel.com/content/www/us/en/develop/tools/advisor.html "官方主页")
	- *功能：* 业界最易用的图形化工具，支持自动构建多层缓存 Roofline，并提供向量化优化建议。
- **Empirical Roofline Tool (ERT):** [Bitbucket 仓库](https://bitbucket.org/berkeleylab/cs-roofline-toolkit/src/master/ "Bitbucket 仓库")
	- *功能：* 用于在特定机器上运行基准测试，生成该机器真实的（非理论的）峰值带宽和算力数据。
- **Perfplot:** [GitHub 仓库](https://github.com/GeorgOfenbeck/perfplot "GitHub 仓库")
	- *功能：* 针对 Intel 平台的脚本集合，利用性能计数器自动生成 Roofline 和性能对比图。

#### 数据收集与 Profiling 工具

- **Likwid:** [GitHub 仓库](https://github.com/RRZE-HPC/likwid "GitHub 仓库")
	- *特点：* 基于 **命令行** 的开源工具，使用\*\*硬件采样（Sampling）\*\*技术，对程序运行性能影响极小。
- **Intel® Software Development Emulator (SDE):** [官方主页](https://software.intel.com/content/www/us/en/develop/articles/intel-software-development-emulator.html "官方主页")
	- *特点：* 使用\*\*二进制插桩（Instrumentation）\*\*技术，能够获取极其精确的指令计数，适用于精细化分析。
- **方法论对比:** [Roofline Data Collection Methods (PDF)](https://crd.lbl.gov/assets/Uploads/ECP20-Roofline-4-cpu.pdf "Roofline Data Collection Methods (PDF)")
	- *价值：* 详细对比了采样法与插桩法在收集 Roofline 数据时的优缺点及适用场景。

#### 视频演示与教程

- **Intel Tech Decoded:** [Roofline 视频系列](https://techdecoded.intel.io/ "Roofline 视频系列") (搜索关键词 "Roofline")
	- *内容：* 包含大量关于如何阅读 Advisor 图表以及如何根据图表进行代码重构的视频演示。
