---
title: CUDA 同步参与者与原子作用域
doc_type: concept
directions: [CUDA算子开发]
tags: [AI-Infra, CUDA, 内存序, 同步]
status: active
aliases: [CUDA synchronization scope]
last_reviewed: null
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-10-27
sources:
  - https://docs.nvidia.com/cuda/parallel-thread-execution/
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
  - https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html
---

# CUDA 同步参与者与原子作用域

一句话定义：同步参与者规定哪些线程必须按约定会合，原子作用域规定一次原子访问在哪个线程集合内具有相应保证；二者都必须覆盖实际通信双方，但原子操作本身不等于 barrier。

## 1. 为什么要分开

“都在一个 GPU 上”并不足以判断同步是否成立。同一 warp 通过 shared memory 交换数据，跨 block 用 flag 发布全局内存，跨 GPU 通过 P2P 消费数据，是三种不同的参与关系。先修是 [[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]、[[wiki/concepts/CUDA与GPU/SIMT 与 SIMD]]。

## 2. 核心机制与图解

![[Assets/K01-synchronization-scopes-original.svg]]

图：本库原创语义示意，依据 CUDA Programming Guide 的 C++ Memory Model §5.7.1–5.7.3 和 Language Extensions §5.4.4。由上到下看参与者如何扩大，再看每层的机制与限制。支持“先定范围、再选同步”的判断，不表示各层具有相同延迟或调度保证。

| 情景 | 会合/协调 | 原子作用域的选择 | 关键限制 |
| --- | --- | --- | --- |
| 同 warp 指定 lanes 通过 shared memory 交换 | `__syncwarp(mask)` | 需要原子时另选；没有 `thread_scope_warp` 可由 mask 自动替代 | mask 指定未退出参与者，调用者自身也在其中；各参与者须满足相同 mask 的调用约定 |
| 同 block 的线程交换 shared/global 数据 | `__syncthreads()` | block scope 只覆盖同 block | 条件调用必须对整个 block 一致；不能同步另一个 block |
| 同 GPU 不同 blocks 用标志通信 | 明确的发布/消费协议，或合法的 grid 协作机制 | 本卡同域假设下至少 device scope | 当前 CUDA device scope 还受 memory synchronization domain 边界限制；自旋不保证进展 |
| 不同 GPU 线程访问 GPU 分配的内存 | 跨卡发布/消费协议 | 通常需 system scope，并核验内存和平台前提 | 能 P2P load/store 不代表该分配支持所需的 system-scope 原子 |

这里不展开 thread-block cluster、mbarrier、TMA/`cp.async` 等专用同步；异步操作不能只靠普通线程 barrier 的名字推断完成。

## 3. 关键性质与设计理由

- `__syncwarp(mask)` 提供参与 lanes 间的内存顺序。mask 是集合，不是“执行到这里恰好活跃的线程都安全”。在分支里临时取 `__activemask()`，不能自动恢复原本要合作的完整集合。
- `__syncthreads()` 同时解决 block 会合和相关内存依赖。若 tile 被循环复用，通常要分别保护“写完才能读”和“读完才能覆盖”。两条边的作用不同。
- 原子 scope 与 memory order 正交：正确的 device scope 加 `relaxed`，仍不自动发布普通 payload；release/acquire 加错误的 block scope，也不能跨 block 建立所需关系。
- fence 主要约束内存顺序，不代替其他线程到达，也不证明等待方有机会运行。完整顺序链见 [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]]。

## 4. 一个可检查例子

下列为本库构造的 CUDA 片段，未编译/实测。假设 `blockDim=(32,1,1)`，现代独立线程调度架构，32 个 lanes 都执行同一段代码，`s[32]` 是该 block 的 shared memory。

```cpp
unsigned lane = threadIdx.x;
s[lane] = int(lane);
__syncwarp(0xffffffffu);
out[lane] = s[(lane + 1) & 31];
```

期望 `out[0]=1`、`out[30]=31`、`out[31]=0`。删除同步，不能再从“同 warp”推导 shared-memory 写读之间的保证；把 launch 改为多 warp，也不能把这个 mask 当作 block barrier。

对于 block 级循环分块，结构是 `写tile → __syncthreads → 读tile → __syncthreads → 下一轮写tile`。最后一个 barrier 只有在能证明再无跨线程读写冲突时才能省；不是“一个循环有一次 barrier 就够”。完整正反例见 [[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]。

## 5. 适用条件、常见误解与证据

| 误解 | 正确解释 | 原始依据/证据身份 |
| --- | --- | --- |
| warp 总是锁步，不需要同步 | 独立线程调度下，依赖旧式隐含锁步的共享内存通信不安全 | Advanced Kernel Programming：Independent Thread Scheduling；官方语义 |
| `__shfl_sync` 名字里有 sync，就能发布任意 shared 数据 | shuffle 用于寄存器数据交换，不替代需要的 shared-memory 顺序屏障 | Language Extensions：warp shuffle 与 synchronization functions；API 保证不能混用 |
| `atomicAdd` 一定相当于 release | 不应从旧式原子函数的名称推导 memory order；明确使用有内存序的接口或完成等价协议证明 | C++ Memory Model §5.7；本卡不分析具体汇编原子 |
| system scope 可以不看平台直接跨卡 | scope 覆盖范围与内存类型/原子能力都要成立 | C++ Memory Model §5.7.3；见 [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]] |

本次 `last_verified` 仅表示核对上述官方语义和构造片段的前提；未编译代码、未测 GPU、未证明某个通信库实现。

## PTX scope 与地址空间的补充边界

PTX的`.cta/.cluster/.gpu/.sys`规定相关操作可与哪些线程建立内存模型关系；`.cluster`指同一thread-block cluster，相关指令要求sm_90+，不是多GPU或多机集群。地址是否指向peer是映射问题，不能从`.gpu`或`.sys`推导。双方scope都要覆盖对方；一侧cta、另一侧gpu不能同步不同CTA。warp不是这组PTX scope之一；CUDA C++ device scope还受同同步域约束。

依据：PTX ISA 9.4 §8.5–8.7、CUDA C++ Memory Model §5.7.1。本次2026-10-27仅核验此补充段及规范，不重验本卡所有历史代码；完整图解与条件例子见 [[output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议]] §3.2，理解题与GPU验证分开。

## 6. 关联与自检

- 下游：[[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]] → [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]]。
- 应用：[[wiki/concepts/算子/规约 Reduce 算子]]、[[wiki/concepts/CUDA与GPU/共享内存分块 Tiling 优化]]。
- 自检：同一 block 中，只有 lane 0 做 release，为什么不一定发布了其他线程的写入？
- 变更条件：若只让低 16 lanes 交换数据，应该如何在分歧之前确定参与 mask，并保证所有被点名的 lanes 到达？不要简单沿用 FULL_MASK。

## 7. 待深挖与来源

精确的 mask 负例、block 循环复用、跨 block 进展检查归 [[任务管理]] K01-1；专用异步传输同步归 K03。此卡不扩展成所有 CUDA 同步 API 手册。

一手依据为 frontmatter 中的 NVIDIA 官方章节；串联解释和 GPU 验证设计见 [[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]。
