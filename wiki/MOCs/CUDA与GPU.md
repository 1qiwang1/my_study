# CUDA 与 GPU MOC

> CUDA 编程、GPU 架构、P2P 与内存同步

所属方向：[[wiki/MOCs/CUDA算子开发]]。先修顺序：执行模型 → 内存层次/合并访存 → 共享内存与同步 → Stream/Event → 测量与归因。

出现竞态先按 [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]] → [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]] → [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]] 阅读，跨卡再查 [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]；性能计时异常先看 [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]；通信kernel案例见 [[wiki/MOCs/通信]]。

串联图解、正反例与验证方法：[[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]。

NCCL 指令与协议对照：[[output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议]]。从PTX的space/order/scope/cache拆解入手，再检查跨GPU发布/回收与异步proxy；实验入口见 [[任务管理]] K01-1/K12。

## 概念卡

- [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]]
- [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]]
- [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]]
- [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]
- [[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]
- [[wiki/concepts/CUDA与GPU/CUDA 编程要点]]
- [[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]
- [[wiki/concepts/CUDA与GPU/CUDA Stream 与 Event 异步组织]]
- [[wiki/concepts/通信/PCIe 拓扑与通信性能]](多卡拓扑)
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
- [[wiki/concepts/CUDA与GPU/H20 与远端 GPU GMEM 延迟]]
- [[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]
- [[wiki/concepts/CUDA与GPU/共享内存与 Bank 冲突]]
- [[wiki/concepts/CUDA与GPU/SIMT 与 SIMD]]
- [[wiki/concepts/CUDA与GPU/合并访存 Coalescing]]
- [[wiki/concepts/CUDA与GPU/NUMA 与 NUMA 亲和性]]
- [[wiki/concepts/CUDA与GPU/共享内存分块 Tiling 优化]]

## 原始资料

- [[raw/ai-infra/CUDA编程与GPU架构/CUDA 编程]]
- [[raw/ai-infra/CUDA编程与GPU架构/GPGPU 编程模型与架构原理]]
- [[raw/clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化]](PCIe 拓扑实测)
- [[raw/clippings/本机 Codex 工作内容摘录-2026-08-21]](H20、P2P 与计时工作)
- [[raw/clippings/CUDA Stream 与 NCCL 每 GPU Rank 映射]](device、rank 与 stream 的对应关系)
- [[raw/clippings/【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置]](分块矩阵乘与 bank 冲突)
- [[raw/clippings/【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置]]（[[wiki/summaries/摘要-LeetGPU-SharedMemory矩阵乘与转置]]）
- [[raw/clippings/GPU 算子优化之 Bank Conflict详解]]、[[raw/clippings/【CUDA编程概念】一、什么是bank conflict？]]、[[raw/clippings/大模型面试题87：CUDA出现bank conflict，应该怎么解决？_如何解决bank conflict-CSDN博]](bank conflict 三篇,注意 CSDN 篇有错误)
- [[raw/笔记同步助手/2026-09-07/写在理解 Mooncake 拓扑感知路由之前：彻底理解 NUMA 和 NUMA 亲和性（每一名AI Infra都应该了解的底层原理）]]
- [[raw/笔记同步助手/2026-09-28/CUDA Stream 和 Event：怎样组织异步计算、数据传输与计时]]（[[wiki/summaries/摘要-2026-10-09-CUDA-Stream与Event异步组织]]）
- [[raw/笔记同步助手/2026-10-20/AI Infra之GPU篇（5）｜性能分析方法介绍]]（[[wiki/summaries/摘要-GPU性能分析方法-从计时到Roofline]]；计时→NSYS/NCU→Roofline→Occupancy/Stall 的排查链，科普转述、含构造算例，无实测）

## 待深挖

本页任务统一由 [[任务管理]] 的K01/K01-1、K05、K06管理；同步基础的语义说明与特定通信协议的源码/GPU验证分开，不从文章存在推断已掌握或实测通过。
