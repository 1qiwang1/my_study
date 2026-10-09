---
title: 摘要 — CUDA Stream 与 Event：异步计算、传输与计时（AI Infra 第 32 章）
tags: [AI-Infra, CUDA, 摘要]
source: raw/笔记同步助手/2026-09-28/CUDA Stream 和 Event：怎样组织异步计算、数据传输与计时.md
ingested: 2026-10-09
---

# 摘要:CUDA Stream 与 Event 异步组织

## 一句话总结

Stream 是提交给 GPU 的任务队列(流内有序、流间无序),Event 是插在流里的标记(GPU 时间戳用于计时、完成标志用于跨流依赖);二者把三套硬件引擎(SM 计算 + H2D/D2H 两个 DMA)的并发能力交给程序员,但收益受锁页内存、切块数与三段时长比例的硬约束。

## 核心要点

- 三套引擎:82 SM 计算 + 两个独立拷贝引擎(asyncEngineCount=2、deviceOverlap=1);串行代码让它们轮流空转——"串行不是 GPU 的限制,是代码只用了一条队列"
- cudaMemcpy vs cudaMemcpyAsync:前者返回即完成、固定走默认流;后者提交即返回、可指定流,但在 pageable 内存退化为同步(0.004ms vs 39.192ms)→ **锁页是重叠的前提不是优化项**
- 三种等待语义:cudaStreamSynchronize / cudaDeviceSynchronize 是 CPU 等 GPU(范围不同);cudaStreamWaitEvent 是流等流(CPU 立刻返回、只挡等待流);cudaEventSynchronize 是 CPU 等时间戳写好
- 默认流:句柄 0、不可销毁(Destroy(0) 报 invalid resource handle)、与普通流隐式同步——4 流并发 0.471ms 中插 1 个默认流 kernel 退化到 1.386ms;`cudaStreamNonBlocking` 创建可消除栅栏;准则:自定义流统一 NonBlocking 且不往默认流提交任何东西
- Event 不绑定流(重记录覆盖)、未记录的 Event 不能计时(elapsed 报 invalid resource handle)、只做依赖用 cudaEventDisableTiming;跨多流计时要求两个计时 Event 同流(做法二用第三个 Event 把另一流完成引入)
- 实测(PCIe Gen4 x16,H2D 19.2 GB/s):锁页 256MiB 串行 29.4ms → 4 块流水线 24.6ms(1.20×);**加速比由切块数决定而非流数**(8 块饱和:只有三套引擎);计算加重(fmaf 6400)后到 2.09×;上限 ≈ 三段之和 / 最长段
- 多 kernel 并发:4 个单 block kernel 分 4 流 3.91×;GPU 已占满则无空间
- 计时证据:不同步就用 CPU 时钟会低估 93 倍(量到的是 launch 开销);做法一的前提是 ev_beg 记录时默认流为空,否则被测区间混入无关工作(23.98 → 37.93ms)
- Stream 帮不上忙:传输量极小、未锁页、单 kernel 已占满、一段压倒性长、算子极多极短(launch 瓶颈)

## 产出概念卡

- 新建 [[wiki/concepts/CUDA与GPU/CUDA Stream 与 Event 异步组织]]
- 更新 [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]](计时陷阱补例)

## 待深挖

- `--default-stream per-thread` 语义差异实测
- NVLink/C2C 场景下传输重叠收益是否仍受"切块数饱和"约束
