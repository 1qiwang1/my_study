---
title: Roofline 模型
tags: [AI-Infra, 算子, CUDA, 性能]
aliases: [Roofline Model, 屋顶线模型, 脊点, ridge point]
status: active
last_reviewed: 2026-09-07
sources:
  - raw/笔记同步助手/2026-09-02/Roofline：一张图看懂算力与带宽瓶颈.md
  - raw/笔记同步助手/2026-09-06/为什么Prefill吃算力，Decode吃带宽？.md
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

## 与其他概念的关系

- 同源:[[计算访存比]](算术强度)
- 应用:[[Prefill 与 Decode]]、[[AF 分离]]、[[合并访存 Coalescing]](访存优化)
- 硬件:[[GPGPU 编程模型与架构]]

## 待深挖(知识缺口)

- H20 FP16/Tensor Core 脊点的精确计算与实测带宽
- 混合算子(同一次迭代内 GEMM+Norm)的平均 AI 掩盖关键路径问题
