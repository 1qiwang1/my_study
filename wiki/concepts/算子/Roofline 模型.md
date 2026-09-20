---
title: Roofline 模型
tags: [AI-Infra, 算子, CUDA, 性能]
aliases: [Roofline Model, 屋顶线模型, 脊点, ridge point]
status: active
last_reviewed: 2026-09-20
sources:
  - raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md
  - raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md
  - raw/clippings/Roofline 性能分析模型：完整介绍与使用指南-CSDN博客.md
  - "Datawhale zero-to-sglang 第2章 推理入门 — https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.md （原剪藏文件已丢失）"
---

# Roofline 模型

一句话定义:用"算力上限 Π"与"带宽×算术强度 β·AI"两条线画出性能上界,判断一个 kernel 是 compute-bound 还是 memory-bound 的统一坐标系。

## 核心要点

- **公式**:`P(I) = min(Π, β·I)`,Π=峰值算力(FLOP/s),β=峰值显存带宽(B/s),I=算术强度(FLOPs/Byte)
- **算术强度** `I = FLOPs / 搬运字节数`:算法的固有属性,越大越偏 compute-bound;典型值 vector add≈0.17、reduction≈0.25、朴素 matmul≈0.25、tiled matmul(T=32)≈32
- **脊点** `I* = Π / β`:硬件固有属性;T4=25.3、A100=12.5、H100=15.2;脊点越低越容易跑满算力;FP16+Tensor Core 因算力更高而脊点更低
- **GEMM 的 AI 推导**:`AI = 2MKN / ((MK+KN+MN)×2) = MKN/(MK+KN+MN)`,矩阵越大复用越高、AI 越大,越容易跨过脊点变 compute-bound
- **LLaMA-7B@A100 实例**:拐点 = 312T/2.039T ≈ 153 FLOP/Byte;Prefill AI(N=100)≈100(仍 memory-bound 但接近),Decode AI(S=100)≈1(严重 memory-bound);Prefill AI 随输入长度 N 线性增长,Decode AI 在 S 增大后趋近常数 1
- **判定**:I < I* → memory-bound(优化减少访存:tiling/融合/压缩/复用);I ≥ I* → compute-bound(优化减少计算:算法/低精度/Tensor Core)
- **反直觉**:朴素 matmul 因缺复用、访存 O(N³),AI 仅 0.25,是 **memory-bound**;tiling 把 AI 推到 ≈T 才跨过脊点变 compute-bound,同一运算朴素 vs tiled 差 100 倍
- **Prefill vs Decode**:Prefill 大矩阵、权重复用高→高 AI、偏 compute-bound;Decode 每步 1 token、读全部权重+历史 KV→低 AI、偏 memory-bound
- **不是精确预测器**:忽略 kernel 启动/缓存/通信/不规则访问,只做第一轮诊断;需配合 kernel profiler 与在线负载验证
- **三个常见误判**:把参数字节当实际 HBM 流量;用整机峰值直接预测延迟而不查数据类型/形状;把端到端服务放单 GPU Roofline 上(忽略排队/CPU/网络/NCCL)
- **术语对照**:算术强度在 CPU/HPC 文献常叫 Operational Intensity(OI),与 AI 同义;`OI = FLOPs/Bytes` 跨 CPU/GPU 通用
- **CPU 侧峰值手算**:Peak FLOPS = 核心数 ×(SIMD 位宽/32)× FMA × 频率(如 i5-8259U:8 × 8 × 2 × 3.8G ≈ 486 GFLOPS),带宽由 DDR 通道规格推导;脊点公式与 GPU 完全一致
- **点在屋顶之下**:实际点低于 roof = 未达上限,存在第三类瓶颈(调度、访存模式、分支、同步、pipeline stall);memory-bound 区先优化访存模式"推到斜线上"再减浪费,compute-bound 区靠循环展开/向量化/编译器优化级"垂直抬升"填满计算单元
- **点的移动方向**:垂直优化=不改算法榨算力(向量化、多线程、提频);水平优化=提高 OI(loop tiling、数据复用、减少冗余访存);目标都是向右上移动
- **多层 Roofline**:真实硬件 L1/L2/L3/DRAM 各有一条带宽斜线,形成多级天花板,点可能卡在中间某级(此即为"缓存层级"假设的细化)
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
