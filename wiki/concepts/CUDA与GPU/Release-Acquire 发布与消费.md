---
title: Release-Acquire 发布与消费
doc_type: concept
directions: [CUDA算子开发]
tags: [AI-Infra, CUDA, 内存序, 通信]
status: active
aliases: [acquire-release, release-acquire, 发布消费内存序]
last_reviewed: null
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-10-27
sources:
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/prims_ll.h
  - https://docs.nvidia.com/cuda/parallel-thread-execution/
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html
  - raw/PDFs/2609.36954v1.pdf
---

# Release-Acquire 发布与消费

一句话定义：生产者通过 release 原子操作发布此前完成的写入，消费者通过覆盖双方作用域的匹配 acquire 观察该发布，建立先前写入到随后读取的 happens-before 关系。

## 1. 为什么需要

生产者写完 `payload` 再写 `ready`，消费者看到 `ready` 再读 `payload`，仅有源代码行的先后，不足以建立跨线程顺序。即使 `ready` 是原子的，若只有 relaxed 访问，普通 payload 的冲突访问也可能构成数据竞争；不能把这种程序的结果仅描述为“偶尔读到旧缓存”。先修见 [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]]。

## 2. 核心机制与图解

![[Assets/K01-publication-original.svg]]

图：本库原创 SPSC 单槽示意，依据 CUDA C++ Memory Model §5.7.3–5.7.5。先沿蓝色箭头读：写 payload、release 写 ready、acquire 读到这一代 ready、读 payload；再看绿色回收链。图支持两条不同的顺序关系，不表示一次 release 能强迫对方执行，或自动保护下一代覆盖。

设 `W_e` 是第 e 代 payload 写，`S_e` 是 ready 的 release store，`L_e` 是读到该 store 值的 acquire load，`R_e` 是消费读取，则本卡直接消息传递形式为：

```text
W_e --sequenced-before--> S_e
S_e --synchronizes-with--> L_e
L_e --sequenced-before--> R_e
因此 W_e --happens-before--> R_e
```

前提包括：同一个原子对象、读到正确的发布值、双方原子作用域覆盖对方、分配/访问满足平台要求，且 payload 在消费完成前不再被覆盖。本卡不展开 release sequence 的其他合法变体。

## 3. 关键性质与设计理由

release 是“把这条线程中位于它之前的操作纳入发布关系”，不是“刷新全世界的所有写入”。多线程协作产生 payload 时，发布线程必须先汇聚其他写线程的完成：同 block 可用一致到达的 barrier；跨 CTA 需要另外建立正确的同步链。

Purlin §3.2、PDF 第 7 页给出一个具体思路：每个 staging CTA 完成自己的切片后，对同一计数器做 `acq_rel` RMW，最后完成者再发布 chunk。其用途不仅是数“到了几个”，还包括承接其他生产者的写入顺序。跨 CTA 的前提和计数器复位仍需独立检查，不能把“最后一个线程”当魔法。

release/acquire 不是全局 barrier；没有收到本代通知的消费者仍应等待。异步复制也须先等到协议要求的完成点，不能在仅发起复制后发布“完成”。

## 4. 一个可检查例子

构造模型，初始 `payload=0, ready=0`，只有一次传递，不复用槽位：

```text
P: payload = 42
P: ready.store(1, release)
C: while ready.load(acquire) != 1: wait
C: result = payload
```

条件全部满足时，`result=42`。若 P 把 release 改为 relaxed，或 C 把 acquire 改为 relaxed，此推理链断开，不能宣称 payload 已安全发布。若 C acquire 后 P 又覆盖 `payload=99`，即使 ready 的顺序完全正确，也仍可能有并发读写：这是 [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]] 要解决的问题。

## 5. 适用条件、常见误解与证据

| 判断 | 条件/边界 | 原始依据/证据身份 |
| --- | --- | --- |
| release/acquire 可以发布普通 payload | acquire 观察相关发布且双方 scope 覆盖；payload 无其他未排序写入 | CUDA C++ Memory Model §5.7.3、§5.7.5，官方消息传递语义 |
| fence 不等于通知已送达或对方已完成 | fence 方案仍需通过正确的原子观察关系接通；不是 fence 单独让所有线程会合 | 同上 §5.7.4 |
| volatile 不能代替同步 | 不提供所需原子/内存序保证；不能由缓存绕行推导 happens-before | [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]] 所列官方依据 |
| 一名 leader 的 release 不自动发布其他线程的结果 | 先建立 worker→leader 依赖，再对外发布 | 官方语义的组合推导；Purlin §3.2 为论文实例，不是其全实现证明 |

2026-10-18 核验范围：官方语义、Purlin 相关原文与本卡的条件化推导；无 CUDA 编译或 GPU 实测。自旋的进展和多 stream 并发不由本例证明。

## PTX volatile、fence模式与NCCL协议的边界

PTX 9.4将`ld/st.volatile`操作描述为system-scope relaxed加额外实现约束；这不是acquire/release，也不能把CUDA C++普通volatile对象视为atomic。`asm volatile`和`"memory"` clobber主要约束编译器，不能代替GPU fence。合法的release fence + relaxed原子store可以参与发布模式，但仍要通过实际的通知观察和匹配acquire/fence接通；fence单独不会通知或会合对方。

NCCL传统LL与Device API LLA2A把data/flag或epoch放在协议line中，不能等同于“relaxed独立flag发布任意普通payload”。Simple还存在volatile polling与volatile数据加载配套的特殊实现，需核对完整路径和平台假设。

2026-10-27核验范围：PTX §8.4.2、release/acquire patterns及NCCL v2.30.7-1相关实现；不是全协议证明或GPU实测。例子、限制与源码见 [[output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议]] §3.4、§4、§5；原论文结论仍保留其2026-10-18范围。

## 6. 关联与自检

- 前置范围：[[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]]。
- 后续生命周期：[[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]]。
- 跨卡能力：[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]。
- 自检：读到了上一代 `ready`，能否用这次 acquire 证明下一代 payload 已完成？为什么？
- 手算：给 worker 写、worker release、leader acquire、leader release、consumer acquire 排序，指出每一条跨线程边来自哪个原子对象。

## 7. 待深挖与来源

GPU litmus、编译与作用域负例归 [[任务管理]] K01-1；memory synchronization domains 的高级组合边界不在本卡展开。完整代码片段、反例表和验证矩阵见 [[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]。

一手资料：CUDA C++ Memory Model §5.7；[[raw/PDFs/2609.36954v1.pdf]] §3.2，PDF 第 7–8 页。论文背景见 [[output/论文精读/Purlin-论文精读-2026-10-05]]。
