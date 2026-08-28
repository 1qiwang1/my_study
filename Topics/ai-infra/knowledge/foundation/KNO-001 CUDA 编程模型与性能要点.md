---
type: knowledge
topic: ai-infra
owner: topic:ai-infra
status: active
sub_area: foundation
confidence: medium
source_ids: [SRC-ai-infra-001, SRC-ai-infra-002, SRC-ai-infra-004, SRC-ai-infra-005]
research_ids: []
created: 2026-08-29
updated: 2026-08-29
---

# CUDA 编程模型与性能要点

## 定义

CUDA 以 host/device 主从方式 + SIMT 硬件多线程执行：线程网格 → 线程块（SM 上执行）→ 线程束（32 线程同指令）。性能的关键是让存储系统（合并访存、共享内存、寄存器）与线程并行度匹配。

## 当前理解

- **合并访存**：线程束访问连续全局内存地址是高性能内核最重要的考量之一；L1 会合并同束请求为一次访问。
- **共享内存与 Bank 冲突**：共享内存按 bank 组织，同一束访问同一 bank 会产生冲突；`__shared__` 用于块内数据复用。
- **寄存器与并行度**：寄存器/共享内存占用决定 SM 活跃线程数；资源过多会削弱延迟隐藏，需在并行度与溢出间平衡。
- **固定内存与异步复制**：`cudaMemcpyAsync` 需要 host 端 pinned 内存（`cudaMallocHost`）才能真正异步。
- **同步**：`__syncthreads`（块内 barrier）、`__threadfence`（内存顺序）、流事件（stream/cudaStreamSynchronize）；块之间无硬件同步。
- **SM 调度**：顺序发射、乱序完成；记分牌跟踪寄存器写状态，warp 就绪才发射，实现零开销 warp 切换。

## 证据

- [[SRC-001 CUDA 编程]]：合并访存、Bank 冲突、pinned memory 四条准则。
- [[SRC-002 GPGPU 编程模型与架构原理]]：线程/存储/同步/协作组/记分牌。
- [[SRC-004 Matrix Multiplication]]、[[SRC-005 Vector Addition]]：朴素 kernel 的映射与循环写法。

## 反例 / 争议

- 朴素 kernel（无 tiling）性能远低于 cuBLAS；"线程越多越快"不成立，受寄存器与共享内存共同约束。

## 不确定性

- 具体架构（Hopper/Blackwell）的 SM 容量、L1/SMEM 划分、TMA 等新特性未纳入。

## 开放问题

- 如何把 CUDA 性能要点系统化沉淀为可复用的内核编写/审查清单？

## 来源

[[SRC-001 CUDA 编程]]、[[SRC-002 GPGPU 编程模型与架构原理]]、[[SRC-004 Matrix Multiplication]]、[[SRC-005 Vector Addition]]
