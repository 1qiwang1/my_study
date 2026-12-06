---
title: "摘要 — GPU 性能分析方法：从计时到 Roofline（AI Infra GPU 篇 5）"
doc_type: summary
directions: [算子]
tags: [AI-Infra, CUDA, 性能分析, Nsight, Roofline, 摘要]
status: active
source_version: "小红书「AI Infra之GPU篇（5）」· 作者 Zack. · 笔记同步助手存档 2026-10-20 13:00"
last_verified: 2026-12-06
sources:
  - raw/笔记同步助手/2026-10-20/AI Infra之GPU篇（5）｜性能分析方法介绍.md
---

# 摘要:GPU 性能分析方法（AI Infra 之 GPU 篇 5）

## 1. 资料身份与实际处理范围

- **作者与载体**：小红书作者 Zack.，标题《AI Infra之GPU篇（5）｜性能分析方法介绍》，由「笔记同步助手」AI 整理保存；本地存档 `raw/笔记同步助手/2026-10-20/`，341 行，原文链接见 raw frontmatter（小红书 item `6aca522...`）。
- **系列位置**：作者自述这是 GPU 体系结构系列第 5 篇。上一篇讲异步执行与流水线（双缓冲、`cp.async`、Hopper TMA、`mbarrier`、Warp Specialization），下一篇讲多 GPU 与拓扑（PCIe/NVLink/NVSwitch）。本篇只讲「一个 kernel 慢时怎样判断它在等数据、等依赖，还是根本没有足够工作」。
- **实际处理范围**：通读第十一至十三章正文、§二至§十二的全部小节与文末导语；未读的是评论区（1 条催更）与平台页脚；文末 14 张配图为平台转存图（`Assets/` 内 MD5 命名），未逐张核验其信息量，本文不引用其中的数字。
- **处理深度**：**摘要 + 算例复核**。原文是科普整理，公式与命令转述自 NVIDIA 文档（GPU Timers、Nsight Systems/Compute、Roofline Analysis、Occupancy Calculator、Compute Triage Guide、Matrix Multiplication Background）与 CUDA 手册，本身不是一手规范；本摘要把原文的数值算例重新算了一遍，但不代表本库在这些工具上做过实测。
- **证据口径**：原文所有数字分两类——① 教学/构造算例（100 TFLOP/s、2 TB/s、40 GFLOPs 等，作者明说「不对应具体产品」）；② 工具语义约束（`--launch-skip` 的含义等）。本库补充的推理另标。

## 2. 核心问题与结论

**问题**：Kernel 跑得慢，第一反应往往是「优化 kernel 内部」（改 Shared Memory 布局、调 Tile），但原文主张先分清三类原因：**在等数据（供给/带宽）、在等依赖（同步/长链）、根本没有足够工作（并行度/启动开销）**。三类原因对应完全不同的工具，也对应完全不同的改法。

**主张链**（作者立场，本库转述）：

1. 先定优化目标（哪个请求、哪段时间），再看硬件指标；否则计数器再全也没有落点。
2. 计时必须用 CUDA Event 包住**设备执行区间**，不能用 CPU 墙钟包住异步 launch。
3. Nsight Systems 用来看**整条时间线**，回答「哪段值得深入」；Nsight Compute 只回答**单个 kernel 内部**为什么慢。顺序不能反。
4. Roofline 给的是**上界**，不是预测；点落在拐点左侧不等于带宽已经跑满。
5. 算术强度的分母必须说明是哪一层字节（算法/线程请求/L2/DRAM），并和同层带宽比较。
6. Occupancy 是「驻留比例」，不是「有没有活干」；Active、Eligible、Issued 三态分开看。
7. Stall 是症状不是原因，要追到依赖和源码，并且每条解释都要配一个能推翻它的实验。
8. 比较计算峰值前先对齐精度、累加类型、Dense/Sparse、是否 Tensor Core 与 FLOPs 计数方式。
9. 优化必须落成「现象→假设→改动→预期→结果」的可复现记录，同一条件回测。

**为什么值得进本库**：它把 [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]、[[wiki/concepts/算子/Roofline 模型]]、[[wiki/concepts/推理/LLM 推理延迟指标]] 三张分散的卡串成了一条可操作的排查链，并给出了两个本库此前没有明确记录的边界——**算术强度的字节层级必须与带宽层级对齐**、**DRAM 流量减半不保证变快**。

## 3. 核心机制链路

原文的顺序本身就是一个诊断漏斗，从「粗」到「细」，每层只回答一个问题：

```text
① 定义目标（哪个请求 / 哪段时间）
   ↓
② CUDA Event 量设备区间（同 stream、预热、N 次、取中位数与波动）
   ↓
③ Nsight Systems 看时间线：CPU 准备提交 / H2D / kernel 执行 / 同步回传 四段
   ↓  （空洞 → 是不是关键路径上的等待？）
④ 锁定热点 kernel
   ↓
⑤ Nsight Compute 采单 kernel 指标（launch / occupancy / memory / scheduler / roofline）
   ↓  （replay 与时钟扰动 → 耗时不能当线上延迟）
⑥ Roofline 给上界：I = F/B，P ≤ min(P_peak, BW·I)，I_ridge = P_peak/BW
   ↓  （点远低于两条屋顶 → 第三类瓶颈）
⑦ Occupancy + Active/Eligible/Issued 判断「有没有就绪工作」
   ↓
⑧ Stall 追到依赖与 SASS，配可推翻实验
   ↓
⑨ 对齐峰值口径（精度/稠密/是否 TC）后判 compute-bound
   ↓
⑩ 回同一基线复测，用「现象-假设-改动-预期-结果」记录
```

几个关键判据的原文表述，转述如下：

- **计时**：`cudaEventRecord(begin)` → 循环 `run_kernel` → `cudaEventRecord(end)` → `cudaEventSynchronize(end)` → `cudaEventElapsedTime`，再除以 `repeats`。作者强调 `repeats` 必须大于 0、示例省略了事件创建销毁与错误检查，且区间内若主机供给不及时或混入其他 GPU 工作，测到的时间会包含这些影响。
- **重复运行不能消除全部误差**：预热避开初始化、JIT、首次分配，但复用同一批数据会让缓存状态偏离真实请求；所以报告必须先声明测的是冷启动、稳态还是端到端。循环总时间除以次数是平均值，**不能当 P99**；多 stream 的区间计时还要把依赖正确汇合。
- **时间线的四段**：CPU 准备与提交、H2D 搬运、GPU kernel 执行、同步与回传。时间线出现空洞时，作者要求先确认它是否在目标请求的关键路径上，再查 CPU 线程、同步调用和数据依赖；「GPU 没活干」可能是供给不足，也可能是应用本来就在执行必须完成的阶段。
- **重叠 ≠ 收益**：不同 stream 的时间条重叠只说明时间范围重叠，还要验证对目标延迟或吞吐是否有帮助，资源争用可能让每个任务都变慢。
- **Profiler 不是无扰动的现场录像**：计数器有限，完整采集需多次 Replay，缓存控制、执行序列与时钟策略都会影响观测，所以 profile 出来的耗时不能直接当线上端到端延迟；正确顺序是**先建正常执行的时间基线，再用 profile 解释原因，改完回同一基线复测**。
- **Roofline 的位置含义**：`P ≤ min(P_peak, BW×I)`，双对数图上 `BW×I` 是斜线、`P_peak` 是水平线，交点为 `I_ridge = P_peak/BW`。原文明确：点落在拐点左侧只说明「模型认为搬运可能先成为限制」，不等于程序已经把带宽跑满；线程不足、长依赖链、启动开销、同步或管线限制都能让实测点远低于两条上界，此时要读其他指标才知道为什么没接近上界。
- **Occupancy 的构成**：理论值受每 block 线程数、寄存器、Shared Memory、架构的 block/warp 上限共同限制。教学配置是「SM 最多 64 活跃 warp、每 block 256 线程（8 warp）、资源只允许驻留 4 个 block」→ `4×8/64 = 50%`。作者提醒 64 不是所有型号的固定值，应用目标架构属性与 Occupancy Calculator。
- **追求 100% 的代价**：减寄存器可能提高驻留 warp，但引发 Spill 就转为 Local Memory 访问；缩 Tile 提高驻留却降低复用。达到足够延迟隐藏后，继续堆 Occupancy 未必更快——低 Occupancy 是「需要解释的现象」，不是必须消灭的缺陷。
- **三态模型**：Active（驻留）→ 依赖与资源满足后 Eligible（可发射）→ 调度器选中才 Issued（已发射）。Active 很多但都在等加载，就没有 Eligible，高 Occupancy 也救不了发射空档；ILP（多个独立累加器）和 TLP、预取一样，都是在给未来创造就绪条件，且都要付资源成本。
- **Stall 的读法**：Stall 指标说明 warp 为什么暂时不能发射，**不是可直接相加的 kernel 时间分解**，也不代表这段时间硬件全闲。常见线索：Long Scoreboard（L1TEX 路径数据依赖）、Barrier 等待（线程到达不均衡/同步频率）、执行依赖等待（累加链）、管线节流（指令单元发射压力）。原文特别指出 Long Scoreboard 常涉及 Global/Local/Texture 访问依赖，**不能直接翻译成「HBM 带宽满了」**；降低某个 Stall 百分比也不保证总时间下降。
- **峰值对齐**：GPU 最高 TFLOPs 往往对应特定精度、矩阵路径和稀疏条件，不能拿普通 FP32 标量 kernel 的吞吐去除以某个低精度稀疏 Tensor Core 峰值；比较前对齐输入类型、累加类型、Dense/Sparse、是否用 TC、FLOPs 计数（GEMM 主体约 `2MNK`，且「2 FLOPs」不等于两条机器指令）。
- **有效吞吐的分子分母**：`有效 FLOPs / 整个 kernel 耗时`；边界 Tile 的填充与 Epilogue 也花时间，按有效问题规模算的吞吐与硬件实际执行量要分开解释。形状分布同样重要：相同 FLOPs 的两个矩阵，Tile 覆盖率与并行度可能差很远，基准不能只挑大方阵。

## 4. 关键原图、公式与数据解读

原文没有可供追溯的作者原图（文末 14 张是平台转存的配图，未标注图号与出处），所以本节只记录**可复算的算例**，全部属于「教学/构造示例」，不是实测：

| 结论 | 计算过程 | 公式/出处 | 条件与边界 |
| --- | --- | --- | --- |
| 拐点由峰值与带宽共同决定 | `100 TFLOP/s ÷ 2 TB/s = 50 FLOPs/Byte` | `I_ridge = P_peak / BW` | 作者假设的教学 GPU，明示「不对应具体产品」，十进制单位 |
| 低强度点上界远低于峰值 | 40 GFLOPs / 4 GB → `I = 10`；带宽上界 `2 TB/s × 10 = 20 TFLOP/s`；实测 `40 GFLOPs / 4 ms = 10 TFLOP/s`；实际 DRAM `4 GB / 4 ms = 1 TB/s` | `I = F/B`、`P = F/t` | 同一教学设定；实测只跑出上界的一半 |
| 流量减半 ≠ 加速 2× | 4 GB → 2 GB 使 `I` 升到 20，模型上界升到 40 TFLOP/s | 同上 | 原文强调这只改变上界；若同时增加寄存器/同步/索引开销，实际可能更慢 |
| 算术强度必须先说分母 | 三层字节口径：算法必要字节 / 线程请求字节 / L2·DRAM 实际流量 | 分层 Roofline | 用 DRAM 字节算的强度只能比 DRAM 带宽，用 L2 字节算的要配 L2 上界 |
| 向量加的算法强度 | `C[i]=A[i]+B[i]`：读 A、B 共 8 B，写 C 4 B，1 次加法 → `1 FLOP / 12 B ≈ 0.083 FLOPs/Byte` | 有效带宽惯例 | 算法字节不等于实际 DRAM 流量；缓存、事务粒度、访问条件都会改实测值 |
| Occupancy 教学计算 | 64 warp 上限、256 线程/block=8 warp、资源允许 4 block → `4×8/64 = 50%` | Occupancy Calculator | 64 不是通用值，须查目标架构 |
| 吞吐与延迟是两回事 | 管线每周期接受 1 次操作、单次结果延迟 8 周期 | 简化管线模型 | 有依赖链时无法每周期提交；模型只说明为何需要并行性，不是某条指令的固定延迟 |
| 诊断走查：流量减半反而变慢 | 基线 4 GB/4 ms=10；A 2 GB/3 ms≈13.33；B 2 GB/5 ms=8 | 作者人为构造的诊断练习 | 原文明确「不是实测结果」；假设 B 增加 Shared Memory→驻留 block 减少→发射空档变多 |
| kernel 加速不等于请求加速 | 请求 20 ms，目标 kernel 4 ms；A 使 kernel 3 ms → 请求 19 ms，约 1.053× | Amdahl 式算术 | kernel 自身 1.33×，不会原样传递到请求层 |

**读表要点**：这组算例的价值不在数字本身，而在三个反向直觉——① 强度低不代表带宽饱和；② 流量减半可能因并行度损失而变慢；③ kernel 的局部加速会被串行其余部分稀释。任何一条被当成「实测结论」引用都会失真，本库只把它们当作推理练习。

## 5. 与已有知识的关系及提炼产物

| 关系 | 对象 | 处理 |
| --- | --- | --- |
| 补充 | [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]] | 新增 NSYS/NCU 的分工与「四段时间线」、`--launch-skip` 语义、profile 扰动与回基线复测；该卡原有 event boundary / warmup / 反面教材不变 |
| 补充 | [[wiki/concepts/算子/Roofline 模型]] | 新增「字节层级必须与带宽层级对齐」与「流量减半≠加速」两条判据及算例；原有脊点手算与 GEMM AI 推导不变，不混用不同层级 |
| 关联 | [[wiki/concepts/推理/LLM 推理延迟指标]] | 端到端 20→19 ms 的稀释效应，与 TTFT/ITL 口径互补：kernel 层收益要换算到请求层 |
| 关联 | [[output/教程指南/LLM推理Benchmark实战指南]] | 本文补的是「GPU 侧怎么定位」，该教程是「负载侧怎么测」，两者合起来才构成完整证据链 |
| 未提炼 | Occupancy / Active-Eligible-Issued / Stall 三块 | 原文只到科普深度，未给出可核对的指标定义、版本与架构差异，暂不单独建卡；如需建卡应先读 Nsight Compute 官方指标文档 |
| 仅登记 | 14 张平台配图 | 存于 `Assets/`，内容未逐张核验，不作为证据 |

没有新建概念卡。原因是本文的机制颗粒度低于现有卡（例如 Stall 一节没有给指标单位、归一化方式与架构差异），单独建卡会把科普转述抬成机制结论；本轮选择回补两张已有卡。

## 6. 限制、未解问题与回溯

- **作者未披露**：具体 GPU 型号、CUDA 版本、Nsight 版本；所有算例的硬件参数是教学假设。
- **原文无数据**：没有一组真实 kernel 的 ncu 报告、没有时间线截图可核对；14 张配图未标图号与来源。
- **本次未做**：没有在本机跑 `nsys` / `ncu`（本机为 Darwin/arm64，无 CUDA 工具链），没有验证命令参数在目标版本上的可用性；`--set basic` 与 section 名称随版本变化。
- **目标环境未验证**：文中 H20/H100 类推断不涉及；本库现有 H20 数据仍以 [[wiki/concepts/CUDA与GPU/H20 与远端 GPU GMEM 延迟]] 的实测为准。
- **待深挖归属**：Occupancy 与 Stall 的精确指标口径、ncu 多层 Roofline 的用法可并入 [[任务管理]] 的 K04（Roofline/NCU 计数实验），本文不另立任务。原文系列下一篇（多 GPU 与拓扑）不在本次摄入口径内，暂不登记。

## 7. 摄入登记边界

- 台账 `wiki/.ingested.json` 登记 2026-12-06 第 1 次摄入，产物为本摘要 + 两张概念卡的增量回补。
- 区分：**材料登记**（已完成）≠ **摘要完成**（本文件）≠ **机制建卡**（未做 Occupancy/Stall 卡）≠ **实验验证**（未做，本机无 CUDA）≠ **用户掌握**（未知）。
- 不修改 raw 文件与其 frontmatter；原文以存档为准，本摘要不改写其数字。
