---
title: Roofline 模型
tags: [AI-Infra, 算子, CUDA, 性能]
aliases: [Roofline Model, 屋顶线模型, 脊点, ridge point]
status: active
last_reviewed: 2026-09-20
last_verified: 2026-10-17
sources:
  - https://docs.nvidia.com/nsight-compute/ProfilingGuide/
  - https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/a100-80gb-datasheet-update-nvidia-us-1521051-r2-web.pdf
  - raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md
  - raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md
  - raw/clippings/Roofline 性能分析模型：完整介绍与使用指南-CSDN博客.md
  - raw/笔记同步助手/2026-10-20/AI Infra之GPU篇（5）｜性能分析方法介绍.md
  - "Datawhale zero-to-sglang 第2章 推理入门 — https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.md （原剪藏文件已丢失）"
---

# Roofline 模型

一句话定义:用"算力上限 Π"与"带宽×算术强度 β·AI"两条线画出性能上界,判断一个 kernel 是 compute-bound 还是 memory-bound 的统一坐标系。

## 核心要点

- **公式**:`P(I) = min(Π, β·I)`,Π=峰值算力(FLOP/s),β=峰值显存带宽(B/s),I=算术强度(FLOPs/Byte)
- **算术强度** `I = FLOPs / 搬运字节数`:取决于算法实现、数据精度与所选内存层级，实际 HBM 流量还受缓存影响。FP32 向量加 `c=a+b` 每元素 1 次加法、读写 12B，AI=1/12≈0.083 FLOP/B；大规模求和忽略输出时约 0.25 FLOP/B。FMA 按 2 FLOPs 计，普通加法按 1 FLOP 计
- **脊点** `I* = Π / β`:是指定硬件配置、精度/计算单元和带宽层级下的比值。带宽不变而峰值算力提高时，脊点提高，需要更高 AI 才能达到算力屋顶。低精度减少字节数可使实际点右移，但启用 Tensor Core 同时抬高算力屋顶；两者要分别重算
- **可复算的规格示例**（十进制单位，稠密峰值，HBM 带宽）：A100 40GB SXM，FP32 CUDA Core 19.5TFLOP/s÷1.555TB/s≈12.54 FLOP/B；A100 80GB SXM，FP32 CUDA Core 19.5÷2.039≈9.56 FLOP/B；同一张 80GB SXM 的 FP16/BF16 Tensor Core 312÷2.039≈153.02 FLOP/B。不可把 FP32 与 Tensor Core 脊点混用，也不可用稀疏峰值解释稠密算子
- **GEMM 的理想 AI 推导**:`AI = 2MKN / ((MK+KN+MN)×b)`，b 为每元素字节数；FP16/BF16 的 b=2，FP32 的 b=4。假设 A/B 各读一次、C 写一次且不读取旧 C（β=0）；实际流量需测量
- **原资料LLaMA-7B示例**:A100 80GB SXM的稠密FP16/BF16 Tensor Core拐点=312/2.039≈153 FLOP/B；在其单请求、理想流量模型下，Prefill AI(N=100)≈100、Decode AI(S=100)≈1，说明该模型中的带宽上界较低。不是任意batch/缓存/模型的固定AI或实测瓶颈
- **判定**:I < I* 表示 Roofline 的带宽上界更低；I ≥ I* 表示算力上界更低。只有实测点接近对应屋顶、并有计数器佐证时，才能把它认作主瓶颈；远低于两条屋顶时还要排查延迟、同步、调度和通信
- **朴素与分块 GEMM**:FP32 方阵在忽略缓存复用和输出流量的模型下，朴素实现读约 8N³B，AI≈0.25；T×T shared-memory 分块约读 8N³/T B，AI≈T/4，T=32 时约 8 FLOP/B。能否跨过脊点取决于精度、tile、寄存器复用和实际 HBM 流量，不能断言分块后必为 compute-bound
- **Prefill vs Decode**:足够多有效 token 的 Prefill GEMM 往往复用高；小 batch Dense Decode 常受权重/KV 搬运限制。短 prompt、长上下文 Attention、大 batch、稀疏/MoE、量化及通信可能改变瓶颈，见 [[Prefill 与 Decode]]
- **不是精确预测器**:忽略 kernel 启动/缓存/通信/不规则访问,只做第一轮诊断;需配合 kernel profiler 与在线负载验证
- **三个常见误判**:把参数字节当实际 HBM 流量;用整机峰值直接预测延迟而不查数据类型/形状;把端到端服务放单 GPU Roofline 上(忽略排队/CPU/网络/NCCL)
- **术语对照**:算术强度在 CPU/HPC 文献常叫 Operational Intensity(OI),与 AI 同义;`OI = FLOPs/Bytes` 跨 CPU/GPU 通用
- **CPU 侧峰值手算**:FP32 Peak FLOP/s = 物理核心数 × 每条向量的元素数 × 每核心每周期可发射的 FMA 指令数 × 2 × 持续频率；不能把逻辑线程数当物理核心数，也不能把单核最高睿频当全核持续频率。理论 DDR 带宽与实测可持续带宽分别标注
- **点在屋顶之下**:实际点低于 roof = 未达上限,存在第三类瓶颈(调度、访存模式、分支、同步、pipeline stall);memory-bound 区先优化访存模式"推到斜线上"再减浪费,compute-bound 区靠循环展开/向量化/编译器优化级"垂直抬升"填满计算单元
- **点的移动方向**:垂直优化=不改算法榨算力(向量化、多线程、提频);水平优化=提高 OI(loop tiling、数据复用、减少冗余访存);目标都是向右上移动
- **多层 Roofline**:真实硬件 L1/L2/L3/DRAM 各有一条带宽斜线,形成多级天花板,点可能卡在中间某级(此即为"缓存层级"假设的细化)
- **字节口径必须与带宽层级对齐**:同一 kernel 在 Global 请求、L2、DRAM 三层看到的字节数不同,分成算法必要字节、线程请求字节、L2/DRAM 实际流量三种口径;用 DRAM 字节算的强度只能配 DRAM 带宽,用 L2 字节算的要配 L2 上界,混用会得到"漂亮但没有意义"的效率
- **流量减半不等于加速**:教学算例 40 GFLOPs、4 GB/4 ms → I=10、带宽上界 20 TFLOP/s、实测 10 TFLOP/s;若流量降到 2 GB,I 升到 20、上界升到 40,但改变的只是上界——若同时增加寄存器/同步/索引开销,实际可能更慢。上界同样不解释线程不足、长依赖链、启动与同步开销导致的低性能;见 [[wiki/summaries/摘要-GPU性能分析方法-从计时到Roofline]]（构造算例,非实测）
- **工具链**:ERT(Empirical Roofline Tool,微基准实测真实天花板)、LIKWID(硬件采样、低开销)、Intel SDE(二进制插桩、精确但慢)、Intel Advisor(自动多层 roofline + loop 级优化建议)

## 与其他概念的关系

- 同源:[[计算访存比]](算术强度)
- 应用:[[Prefill 与 Decode]]、[[AF 分离]]、[[合并访存 Coalescing]](访存优化)
- 硬件:[[GPGPU 编程模型与架构]]

## 待深挖(知识缺口)

- H20 FP16/Tensor Core 脊点的精确计算与实测带宽
- 混合算子(同一次迭代内 GEMM+Norm)的平均 AI 掩盖关键路径问题
- GPU 侧 Roofline 自动化工具(Nsight Compute/ncu)对应 Intel Advisor 的多层 roofline 用法
- 用 ERT/LIKWID 在本机跑一次经验 roofline,拿真实脊点对照理论值
