---
title: CUDA Stream 与 Event 异步组织
tags: [AI-Infra, CUDA]
aliases: [CUDA stream, cudaEvent, 流与事件]
status: active
last_reviewed: 2026-10-09
sources:
  - raw/笔记同步助手/2026-09-28/CUDA Stream 和 Event：怎样组织异步计算、数据传输与计时.md
---

# CUDA Stream 与 Event 异步组织

一句话定义:Stream 是提交给 GPU 的任务队列(流内有序、流间无序),Event 是插进某条流的标记(GPU 时间戳用于可信计时、完成标志用于跨流依赖);二者把三套硬件引擎(SM 计算 + H2D/D2H 两个 DMA)的并发能力显式交给程序员。

## 核心要点

- 硬件基础:计算引擎(SM)+ 两个独立拷贝引擎(asyncEngineCount=2、deviceOverlap=1);串行写法让三套引擎轮流空转——串行不是 GPU 的限制,是代码只用了一条队列(默认流)
- 两条规则:流内严格按提交序;流间无顺序保证、允许同时执行。"哪些必须排队"进同一流,"哪些可以同时做"进不同流
- cudaMemcpy vs cudaMemcpyAsync:前者返回即这笔拷贝完成、固定走默认流、不能参与重叠;后者提交即返回、流可指定,但在普通(pageable)主机内存退化为同步(256MiB:0.004ms vs 39.192ms)——**锁页是重叠的前提,不是优化项**
- 三种等待:cudaStreamSynchronize(CPU 等一条流)、cudaDeviceSynchronize(CPU 等所有流)、cudaStreamWaitEvent(一条流等一个 Event,CPU 立刻返回、其他流不受影响);cudaEventSynchronize 是 CPU 等时间戳写好,读 elapsed 前必须调用
- 默认流三性质:句柄 0(不可销毁,Destroy(0) 报 invalid resource handle);与普通流隐式同步会破坏并发(4 流 0.471ms 中插 1 个默认流 kernel → 1.386ms);`cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)` 消除栅栏。准则:用了自定义流就统一 NonBlocking 创建,且不往默认流提交任何东西(含无流参数的 memcpy/memset)
- Event 语义:不绑定流(重记录覆盖上一次);未记录过的 Event 不能计时(elapsed 报 invalid resource handle,query 却返回 no error);只做依赖不计时用 cudaEventDisableTiming;默认流上的 Event 也能被他流等待(但叠加隐式同步后顺序难判)
- 多流计时:两个计时 Event 必须同流。做法一都记默认流 + cudaDeviceSynchronize 挡一道(前提:ev_beg 记录时默认流为空,否则区间混入无关工作,23.98→37.93ms);做法二都记工作流 + 第三个 Event 把另一流完成 wait 进来
- 传输重叠实测(PCIe Gen4 x16,H2D 19.2 GB/s,256MiB 锁页):串行 29.4ms → 切 4 块流水线 24.6ms(1.20×);**加速比由切块数决定而非流数**(2/4/8 条流无差别,8 块饱和——只有三套引擎);计算加重(fmaf 200→6400)后 1.20×→2.09×;上限 ≈ (H2D+Kernel+D2H)/max(三者)
- kernel 间并发:4 个单 block kernel 分 4 流 3.91×(≈kernel 数);单 kernel 已占满 GPU 则多流无空间
- 计时证据:不同步就用 CPU 时钟量异步 kernel 会低估 93 倍(量到的是 launch 开销);cudaEventQuery 非阻塞轮询可让 CPU 边等边干
- Stream 帮不上忙的情形:传输量极小、未锁页、单 kernel 占满、一段压倒性长、算子极多极短(launch 瓶颈)

## 与其他概念的关系

- 设备归属:[[CUDA Stream 的设备归属与 NCCL Rank 映射]](stream 与 device/rank 的对应)
- 计时规范:[[GPU 性能计时与证据边界]](event boundary、warmup、口径声明)
- 应用:[[异步 H2D 预取与双缓冲]](拷贝流+事件衔接的训练数据路径)、[[合并访存 Coalescing]]/[[共享内存分块 Tiling 优化]](kernel 内部优化,与流正交)

## 待深挖(知识缺口)

- `--default-stream per-thread` 编译选项的语义差异实测
- NVLink/C2C 场景传输重叠是否仍受"切块数饱和、流数无关"约束
