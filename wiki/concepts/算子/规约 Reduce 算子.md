---
title: 规约（Reduce）算子
tags: [AI-Infra, 算子, CUDA]
aliases: [Reduction, Reduce, 归约, 三层规约]
status: active
last_reviewed: 2026-09-07
sources:
  - raw/笔记同步助手/2026-09-02/CUDA编程：规约（Reduce）算子.md
---

# 规约（Reduce）算子

一句话定义:把高维输入按某种规则合并成低维输出(many in, one out),是 GPU 编程里第一个需要"线程协作 + 同步"的经典算子。

## 核心要点

- **特征**:输入高维、输出低维、信息压缩;线程之间必须交换数据、同步、考虑合并顺序(区别于逐元素算子的互不打交道)
- **常见规约**:Sum/Max/Min/ArgMax/Mean/Variance/DotProduct/All/Any/Norm;骨架相同,只需换合并规则
- **三层框架**:Thread-level(线程寄存器内串行累加)→ Block-level(shared memory/warp shuffle 树形合并)→ Grid-level(原子加或两段式 kernel)
- **五条硬件常识**:跨 Block 不能通信、内存分级、Warp Divergence、Bank Conflict、原子加序列化
- **优化路径 v0→v7**:
  - v0 共享内存树形折半 + 取模 → 取模慢 + 严重 divergence
  - v1 乘加代替取模 → divergence 缓解,但 stride 达 32 时 32 路 bank conflict
  - v2 **反转循环方向**(步长从大到小)→ 活跃线程连续 + 访存连续,divergence 与 bank conflict 同时归零(最巧妙一步)
  - v3 每线程多读几元素(读 `i` 与 `i+blockDim.x`,不是 `2i`/`2i+1`,保合并)→ 收益最大一步
  - v4 展开最后一个 warp(volatile 必写,否则编译器缓存旧值)→ 省 __syncthreads
  - v5 模板化 blockSize → 编译期剪分支零开销
  - v6 Grid Loop(固定 block 数,大步长循环)→ 鲁棒,数据规模与配置解耦
  - v7 float4 向量化 + `__restrict__`(16B 对齐,尾部单独处理)
- **Grid 级合并两条路线**:原子加(简单但不确定,浮点顺序不同)vs 两段式 kernel(确定可复现);工程折中 Decoupled Look-back
- **数值精度**:串行累加最差(大数吃小数);树形规约天然更准(量级相近);fp16/bf16 输入必须 fp32 累加;Softmax 先减 max 防溢出、方差用 Welford 不用"平方和减均值平方"
- **行规约映射**:一行一 Block(长行)、一行一 Warp(几十~几百元素)、一行一线程(极短行);按列规约需调整线程映射或转置,判据永远是"warp 32 线程地址是否连续"
- **判断优化到头**:规约是 memory-bound,总字节数 ÷ 实测带宽得理论最短时间,实测达 9 成即饱和(参考 RTX4090 十亿 float 求和 v3 后 ≈956 GB/s 贴上限)

## 与其他概念的关系

- 硬件基础:[[GPGPU 编程模型与架构]]、[[共享内存与 Bank 冲突]]、[[合并访存 Coalescing]]、[[SIMT 与 SIMD]]
- 性能判据:[[Roofline 模型]]、[[计算访存比]]
- 应用:LayerNorm/Softmax/BatchNorm/注意力打分(见 [[CUDA 编程要点]])

## 待深挖(知识缺口)

- warp shuffle(现代替代 shared memory 规约)在 H20 上的实测收益
- Decoupled Look-back 单 kernel 收尾的原子计数实现细节
