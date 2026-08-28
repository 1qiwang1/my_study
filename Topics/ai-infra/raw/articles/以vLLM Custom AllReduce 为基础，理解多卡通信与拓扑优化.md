---
title: "以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化"
source: "https://zhuanlan.zhihu.com/p/2036554187035644932"
author:
  - "[[上班吃热干面]]"
published:
created: 2026-08-20
description: "摘要： 本文以 vLLM Custom AllReduce 的代码实现为切入点，系统梳理 1-Stage / 2-Stage AllReduce 的设计原理与必要性、PCIe 拓扑对通信性能的影响机制，以及对应的通信代码实现细节。 Custom AllReduce 代码量不…"
tags:
  - "clippings"
type: raw
topic: ai-infra
source_type: article
sub_area: foundation
compile_status: compiled
routing_confidence: 1.0
routing_reason: my_study/raw/clippings 迁移
migrated_from: clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md
owner: topic:ai-infra
---
106 人赞同了该文章

目录

收起

1 背景

1.1 推理场景下 AllReduce 的特点

1.2 Custom AllReduce 的由来

2 基础原理

2.1 1-Stage AllReduce

2.2 2-Stage AllReduce（ReduceScatter + AllGather）

3 理论对比与实测结果

3.1 关键指标定义

3.2 各算法理论比较

3.3 实测结果（4×RTX 4090，PCIe 拓扑）

4 深挖 PCIe 拓扑对性能的影响

4.1 硬件拓扑全景图

4.2 PCIe Switch 拓扑与 P2P 带宽

4.3 跨 Switch 的带宽竞争分析

5 实现细节

5.1 Custom AllReduce 开启条件

5.2 跨卡 P2P 数据传输

5.3 GPU 间同步机制 ⭐

5.4 1-Stage 同步实现逻辑

5.4 2-Stage 同步实现逻辑

6 一些有趣的优化巧思

6.1 求和顺序

6.2 为何 1-Stage 需要两次 barrier？

7 结尾

8 参考资料

> **摘要：** 本文以 vLLM Custom AllReduce 的代码实现为切入点，系统梳理 1-Stage / 2-Stage AllReduce 的设计原理与必要性、PCIe 拓扑对通信性能的影响机制，以及对应的通信代码实现细节。  
> Custom AllReduce 代码量不大，相较于 NCCL 更易上手，但网上的分享却不多， **笔者认为对于想了解 [多卡通信](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%A4%9A%E5%8D%A1%E9%80%9A%E4%BF%A1&zhida_source=entity) 的小伙伴，从 vLLM 入手是一条很好的路径，以此为基础再学习NCCL源码，能极大提升初学的效率。** 此外虽然代码量不大，但里面也有挺多值得学习的技巧，作为通信学习的入门砖是个不错的选择。  
> 笔者尽量把原理性的内容放在前面，代码细节放在后面，力求把” **为什么** ”讲清楚，而不只是堆代码。希望能让大家有所收获～

## 1 背景

首先来简单回顾下为什么会需要AllReduce通信，本质上是因为大模型在做 **Tensor Parallel** 时， [矩阵](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E7%9F%A9%E9%98%B5&zhida_source=entity) 沿 K 维切分后 [分散存储](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%88%86%E6%95%A3%E5%AD%98%E5%82%A8&zhida_source=entity) 在多个 GPU 上，每次 [矩阵乘](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E7%9F%A9%E9%98%B5%E4%B9%98&zhida_source=entity) 计算结束后，都需要通过 AllReduce 将各卡的局部结果求和，并让每张卡都拿到完整的输出。 **这一步通信开销，在 [推理链路](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E6%8E%A8%E7%90%86%E9%93%BE%E8%B7%AF&zhida_source=entity) 中往往被低估。**

![](https://pic1.zhimg.com/v2-369d3ff21df9c326dde89ddcd41b230e_1440w.jpg)

AllReduce 在 Tensor Parallel 中的基本原理

### 1.1 推理场景下 AllReduce 的特点

在 [大模型推理](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86&zhida_source=entity) 中（尤其是 decode 阶段， `seq_len=1` ），每次 AllReduce 的数据量由以下公式决定：

```
数据量 = batch_size × seq_len × hidden_dim × sizeof(dtype)
```

以 70B 模型、 `batch=16` 、 `fp16` 为例，decode 阶段单次 AllReduce 的数据量 **仅约 256 KB** 。

这种 **中小数据量场景天然是偏向 latency-bound 的** ——NCCL 作为通用通信库，针对 [大数据](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%A4%A7%E6%95%B0%E6%8D%AE&zhida_source=entity) 量吞吐以及通用性做了大量优化，反而在小数据量场景引入了较多不必要的固定开销。

### 1.2 Custom AllReduce 的由来

vLLM 的 Custom AllReduce 最初由社区用户 [hanzhi713](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/pull/2192) 于 2023 年 12 月提交 PR，核心目标是 **绕开 NCCL 的通用路径，用更轻量的内核直接完成中小数据量 AllReduce** 。

值得一提的是，NVIDIA 的 TensorRT-LLM 随后也发布了类似实现（ [3x Faster AllReduce with NVSwitch](https://link.zhihu.com/?target=https%3A//developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/) ）。据 hanzhi713 表示，vLLM 版本的研究时间早于 NVIDIA 的公开发布，两者思路相近，但笔者粗略看了下TRT-LLM的实现，差异还是不少的，简单列举几点：

- TRT-LLM 额外实现了” **[P2P 写远端](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=P2P+%E5%86%99%E8%BF%9C%E7%AB%AF&zhida_source=entity) 、Copy Engine** ”等方式
- TRT-LLM 采用PING-PONG buffer机制，使得部分策略下能够使用更少的同步次数。
- vLLM 目前只实现了” **读远端** ”策略

后续有机会， [TRT-LLM](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=4&q=TRT-LLM&zhida_source=entity) 的实现也值得深入探索学习。

## 2 基础原理

Custom AllReduce 的实现分为两种： **1-Stage** 和 **2-Stage** 。理解这两种实现之前，先明确一个前提：

> **Custom AllReduce 要求系统拓扑是全互联（Full-Mesh）的** ，即任意两个 GPU 之间都能直接进行 P2P [数据传输](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E6%95%B0%E6%8D%AE%E4%BC%A0%E8%BE%93&zhida_source=entity) ， **本质上是这种场景下才有可能较大程度发挥出其优势** 。后续章节会进一步讨论 vLLM 开启 Custom AllReduce 的具体条件。

### 2.1 1-Stage AllReduce

**核心思想：每个 GPU 并行拉取所有其他 GPU 的完整数据，在本地完成 Reduce，写入自身的 dst buffer。**

![](https://pic1.zhimg.com/v2-7fe96d619db3a01f139fdc9968604500_1440w.jpg)

1-Stage Custom AllReduce TP4 实现原理

以 4 卡 Full-Mesh（ [NVLink](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=NVLink&zhida_source=entity) 双向互联）为例，流程如下：

1. **\[读远端\]** 每个 GPU 通过 P2P 读取其余 3 个 GPU 的 src buffer（共读 `(N-1)×P` 数据）
2. **\[本地 Reduce\]** 对本地数据 + 读取到的 3 份数据逐元素求和
3. **\[写本地\]** 将结果写入本 GPU 的 dst buffer，无需广播，4 个 GPU **完全并行独立完成**

由于各 GPU 同时启动，所有 NVLink 链路几乎 **并行传输** ，理论上只需一步即可完成（1-Stage 名称的由来），整体 AllReduce 延迟等于单次 P2P 传输的时延 `L` 。

**每个 GPU 实际 [单向通信](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%8D%95%E5%90%91%E9%80%9A%E4%BF%A1&zhida_source=entity) 数据量（记为 V）= (N-1) × P**

![](https://pic2.zhimg.com/v2-d260fe64295515414774902774de7c55_1440w.jpg)

Full-Mesh 1-Stage TP4通信原理

### 2.2 2-Stage AllReduce（ReduceScatter + AllGather）

**核心思想：将数据分片，每个 GPU 只负责自己那一段的 Reduce，再广播回去。**

类比 Ring AllReduce 的拆分思路，2-Stage 分为两个阶段：

![](https://pic4.zhimg.com/v2-fa0b070d50accf239a65cf624a947f8b_1440w.jpg)

2-Stage Custom AllReduce TP4 实现原理

**Stage 1 — ReduceScatter（每卡读取量 = (N-1)×(P/N)）**

- 将每个GPU的数据均分成N段
- GPU i 负责第 i 段数据的 Reduce
- 每个 GPU 读取其余所有 GPU 的第 i 段数据，在本地求和，写入中转 buffer

**Stage 2 — AllGather（每卡读取量 = (N-1)×(P/N)）**

- 每个 GPU 从其余 GPU 读取中转 [buffer](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=6&q=buffer&zhida_source=entity) 中的 Reduce 结果
- 写入本地 dst buffer，最终每个 GPU 都拥有完整的 Reduce 结果

**每个 GPU 实际单向通信数据量 V = 2 × (N-1) × (P/N)**

由于有两个阶段，理论延迟为 `2L` ，是 1-Stage 的两倍。但每阶段的读取量只有 1-Stage 的 `1/N` ， **总通信量在 N>2 时明显更小** ，带宽利用率更高。

## 3 理论对比与实测结果

### 3.1 关键指标定义

分析通信算法性能时，常用以下两个带宽指标（设 AllReduce 总耗时为 `S` ，每 GPU 原始参与求和的数据量为 `P` ，每 GPU 实际单向传输数据量为 `V` ）：

| 指标 | 公式 | 含义 |
| --- | --- | --- |
| algbw（ [算法](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=2&q=%E7%AE%97%E6%B3%95&zhida_source=entity) 带宽） | P / S | [应用层](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%BA%94%E7%94%A8%E5%B1%82&zhida_source=entity) 视角的 [有效带宽](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E6%9C%89%E6%95%88%E5%B8%A6%E5%AE%BD&zhida_source=entity) ，与算法实现无关 |
| busbw（总线带宽） | V / S | 每 GPU 实际占用的 [链路带宽](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E9%93%BE%E8%B7%AF%E5%B8%A6%E5%AE%BD&zhida_source=entity) ，反映硬件利用率 |

### 3.2 各算法理论比较

| 算法 | Latency（不含同步开销） | V（每 GPU 单向通信数据量） |
| --- | --- | --- |
| Ring AllReduce | 2(N-1)L | (2/N)(N-1)P |
| 1-Stage Custom AllReduce | L | (N-1)P |
| 2-Stage Custom AllReduce | 2L | (2/N)(N-1)P |
| Half Butterfly | log₂(N)·L | log₂(N)·P |
| Butterfly | (2log₂(N)-1)L | (2/N)(N-1)P |
| NVLink SHARP | / | (1+1/N)P |

**选型指南：**

- **数据量小、追求低延迟** → 无脑选 **1-Stage** （延迟只有 `L` ，不随 GPU 数量增长）
- **数据量大、N=2** → 仍选 **1-Stage** （通信量与 2-Stage 相同，实现更简单，固定开销更少）
- **数据量大、N>2** → 选 **2-Stage** （总通信量仅为 1-Stage 的 `2/N` ，带宽利用率更高）
- **无法全互联、或需跨 [CPU](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=CPU&zhida_source=entity) 节点** → 切换 NCCL Ring / Butterfly / …

### 3.3 实测结果（4×RTX 4090，PCIe 拓扑）

![](https://pic3.zhimg.com/v2-6003842e93e4547267beab6b6af39e84_1440w.jpg)

vLLM Custom AllReduce 性能对比

实测结果与理论基本吻合：

- **小数据量（< ~48KB @ TP4）** ：1-Stage 延迟优势明显，Custom AllReduce 全面碾压 NCCL
- **TP2 大数据量** ：1-Stage 与 2-Stage 带宽接近（N=2 时两者通信量相同）
- **TP4 大数据量** ：2-Stage 带宽明显优于 1-Stage

然而，有一个 [异常值](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%BC%82%E5%B8%B8%E5%80%BC&zhida_source=entity) 值得深究——

> **TP4 下 2-Stage 的算法带宽竟然比 NCCL 差了一大截** ，最大也只有约 21~22 GB/s，达不到实测的最大P2P带宽26GB/s。

这促使笔者进一步分析 PCIe 拓扑对通信性能的影响—— **这也能帮助我们理解为什么Vllm中不建议在非NVLINK场景下开启Custom AR。**

## 4 深挖 PCIe 拓扑对性能的影响

> 理解 PCIe 拓扑，是理解多卡通信 [性能瓶颈](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E6%80%A7%E8%83%BD%E7%93%B6%E9%A2%88&zhida_source=entity) 的关键。本节以 4×RTX 4090 的实际环境为例展开分析。

### 4.1 硬件拓扑全景图

通过 `lstopo --output-format png > topo.png` 可以导出系统拓扑图：

![](https://pic3.zhimg.com/v2-2093360d18db0cbde5f9481d2e958f22_1440w.jpg)

系统拓扑图（lstopo 输出）

关键信息解读：

- `Package L#0` / `L#1` ：两颗物理 CPU，分属两个 [NUMA 节点](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=NUMA+%E8%8A%82%E7%82%B9&zhida_source=entity) ，各管 504 GB 内存
- 4 块 GPU（PCI 09、0e、1c、20） **均挂在 NUMA 0 下** ，GPU 间通信无需跨 NUMA，减少了一层延迟

### 4.2 PCIe Switch 拓扑与 P2P 带宽

4 块 GPU 通过两级 PCIe Switch 串联：

![](https://pic3.zhimg.com/v2-e69dc663ff86a07b511dfa9340a37514_1440w.jpg)

PCIe Switch 拓扑示意（含 switch1/switch2 标注）

运行 NVIDIA 官方的 [P2P 带宽测试工具](https://link.zhihu.com/?target=https%3A//github.com/NVIDIA/cuda-samples/tree/master/Samples/5_Domain_Specific/p2pBandwidthLatencyTest) 可以验证：

```
Unidirectional P2P=Enabled Bandwidth (P2P Writes) Matrix (GB/s)
   D\D     0      1      2      3
     0  940.96  26.33  26.33  26.33
     1   26.33 968.69  26.33  26.33
     2   26.33  26.33 967.66  26.33
     3   26.33  26.33  26.33 967.92
```

任意两卡间 P2P [单向带宽](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%8D%95%E5%90%91%E5%B8%A6%E5%AE%BD&zhida_source=entity) 均达到 **~26.33 GB/s** ，符合 PCIe 4.0 x16 的理论预期，那为什么实测TP4 2-Stage Allreduce带宽却达不到这个值呢？

先给出结论： **本质就是两个Switch之间的互联 [带宽限制](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%B8%A6%E5%AE%BD%E9%99%90%E5%88%B6&zhida_source=entity) 了，** 下面对其做些实验展开分析下。

### 4.3 跨 Switch 的带宽竞争分析

我们用一个更加能体现带宽链路分布的图，来进一步理解一下4×RTX 4090 的 [物理拓扑](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E7%89%A9%E7%90%86%E6%8B%93%E6%89%91&zhida_source=entity) ：

![](https://pic2.zhimg.com/v2-8a4e96ad34f8d5ec0ff67785929899e3_1440w.jpg)

4×RTX 4090 PCIe 拓扑带宽分析

**[关键约束](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%85%B3%E9%94%AE%E7%BA%A6%E6%9D%9F&zhida_source=entity) ：GPU 0/1 挂在 Switch L1，GPU 2⁄3 挂在 Switch L2，两个 Switch 之间通过一条 PCIe 5.0 x16 链路（单向 ~64 GB/s）互联。**

由于 Switch 内部 [XBAR](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=XBAR&zhida_source=entity) 是非阻塞的（full crossbar）， **同一 Switch 下的 GPU 间通信不存在竞争** 。但跨 Switch 的流量共享这条 64 GB/s 的 [物理链路](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E7%89%A9%E7%90%86%E9%93%BE%E8%B7%AF&zhida_source=entity) ——在全并发场景下，每条流分到约 **16 GB/s** 。可以看到图中每个GPU都有2条链路理论能分到共32GB/s带宽，是足够的。 **问题关键就是：这个理论64GB/s的带宽链路，实际是否真的有这么高？**

通过分组实验（单向/双向、组内/跨组等多种场景）：

![](https://pic1.zhimg.com/v2-d01efdc0b53b4284b49ef51326a15c18_1440w.jpg)

不同传输场景下的带宽实测数据

关键发现：

- **单对单、多对多单向** ：均能较好利用 Switch 间 64 GB/s 带宽
- **多对多双向** ：每个 GPU [出口带宽](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E5%87%BA%E5%8F%A3%E5%B8%A6%E5%AE%BD&zhida_source=entity) 骤降至 **~22.21 GB/s** ，与 2-Stage AllReduce 实测带宽 **高度吻合**

**结论：TP4 下 2-Stage AllReduce 性能不佳的根本原因，是跨 Switch 的双向多对多传输导致 PCIe 5.0 x16 链路带宽严重下降，并非算法本身的缺陷。**

> **推论：如果 4 块 GPU 都挂在同一个 PCIe Switch 下，由于 XBAR 非阻塞，带宽竞争消失，P2P 带宽理论上应该能恢复到 ~26 GB/s，** 实测也是如此！至此终于搞清楚了。（还是挺坑的，看来光有理论数据还不行，还是得回归实际）

## 5 实现细节

了解了 [算法原理](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86&zhida_source=entity) 和拓扑影响后，我们来看 vLLM 中 Custom AllReduce 的具体实现。主要关注三个方面：

1. **Custom AllReduce 使用条件**
2. **跨卡 P2P 数据 [传输机制](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E4%BC%A0%E8%BE%93%E6%9C%BA%E5%88%B6&zhida_source=entity)**
3. **GPU 间同步机制** ⭐（最为关键）

### 5.1 Custom AllReduce 开启条件

在深入代码之前，先看看 vLLM 开启 Custom AllReduce 的判断逻辑：

```
# https://github.com/vllm-project/vllm/blob/ddbb0d230a3592106ac9f5f7f4e9a861863fcbee/vllm/distributed/device_communicators/custom_all_reduce.py#L242-L246
def should_custom_ar(self, inp: torch.Tensor):
    if self.disabled:
        return False
    inp_size = inp.numel() * inp.element_size()
    # custom allreduce requires input byte size to be multiples of 16
    if inp_size % 16 != 0:
        return False
    if not is_weak_contiguous(inp):
        return False
    # for 4 or more non NVLink-capable GPUs, custom allreduce provides
    # little performance improvement over NCCL.
    if self.world_size == 2 or self.fully_connected:
        return inp_size < self.max_size
    return False
```

代码中要求各 GPU 之间能通过 **NVLink 走 [P2P 连接](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=P2P+%E8%BF%9E%E6%8E%A5&zhida_source=entity)** ，并没有提到 PCIe。这意味着 GPU 数量大于 2 时，PCIe 场景默认不开启 Custom AllReduce。

**为什么？** PR 作者也有解释：PCIe 拓扑不像 NVLink 那样有清晰可参考的文档，且 PCIe 还可能出现跨 CPU 节点的连接方式。Custom AllReduce 的实现本质上是让所有 GPU 同时向其余所有 GPU 读数据——一旦物理链路存在竞争，带宽就会被多流瓜分，每个 GPU 无法跑满 P2P 带宽。

**那 PCIe 场景一定没有收益吗？** 也不尽然。 **核心还是看链路是否存在竞争/瓶颈** 。前文第四节对此已做了充分讨论，若 4 卡都挂在同一 Switch 下，Custom AllReduce 仍然可以取得不错的收益。

### 5.2 跨卡 P2P 数据传输

在 CUDA 中，开启 GPU 间 P2P 访问有三种方式：

**方式一：同进程直接使能（ `cudaDeviceEnablePeerAccess` ）**

```
cudaSetDevice(0);
float* p0;
cudaMalloc(&p0, 1024 * sizeof(float));

cudaSetDevice(1);
cudaDeviceEnablePeerAccess(0, 0);  // GPU 1 可直接访问 GPU 0 的内存
MyKernel<<<1000, 128>>>(p0);       // 传入 GPU 0 上分配的指针
```

**方式二：多进程 [IPC](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=IPC&zhida_source=entity) （ `cudaIpcMemLazyEnablePeerAccess` ）**

多进程天然无法直接传递指针，需要通过句柄中转。流程如下：进程 A 通过 `cudaIpcGetMemHandle` 获取句柄，经 `MPI_Allgather` 广播给所有进程，其他进程用 `cudaIpcOpenMemHandle` 打开句柄，配合 `cudaIpcMemLazyEnablePeerAccess` 标志，即可直接访问对端 GPU 内存：

```
cudaMalloc(&buffer, 2 * data_size * sizeof(T) + sizeof(vllm::Signal));
cudaIpcGetMemHandle(&self_data_handle, buffer);
MPI_Allgather(&self_data_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
              data_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);
cudaIpcOpenMemHandle((void**)&ipc_ptrs[i], data_handles[i], cudaIpcMemLazyEnablePeerAccess);
```

vLLM 的 Custom AllReduce 采用的正是这种方式。

**方式三：虚拟内存管理（ [VMM](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=VMM&zhida_source=entity) ）**

VMM 将物理地址与 [虚拟地址](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E8%99%9A%E6%8B%9F%E5%9C%B0%E5%9D%80&zhida_source=entity) 分离，NCCL 内部主要采用该方案。本文不展开，感兴趣可参考 [CUDA 编程指南：虚拟内存管理](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html%23virtual-memory-management) 。

### 5.3 GPU 间同步机制 ⭐

**这是 Custom AllReduce 实现中最精妙、也最容易出错的部分。**

**核心思路：** 每个 GPU 向对端写一个 flag，对端 GPU 自旋轮询该 flag 的地址，等到预期值后解锁。双向互写 + 双向轮询，确保所有 GPU 步调一致。

在分析具体 [kernel](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=kernel&zhida_source=entity) 前，先了解几条必要指令。

- **1、 [volatile](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=volatile&zhida_source=entity) 语义**

根据 PTX 手册和 NV 官方说明， `volatile` 修饰符主要有两个作用—— **bypass L1 Cache** 以及 **防止编译器重排** ：

> On GPUs, volatile doesn’t mean that the L2 is bypassed. It means that the L1 is bypassed, and it also prevents the kind of compiler optimizations/hazards indicated above. （ [来源](https://link.zhihu.com/?target=https%3A//forums.developer.nvidia.com/t/gpu-cache-coherence-problem/81793/7) ）

回顾 [同步机制](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=3&q=%E5%90%8C%E6%AD%A5%E6%9C%BA%E5%88%B6&zhida_source=entity) 的核心思路：我们需要”保证对端 GPU 更新 flag 时，本 GPU 能及时获取新值，而不是从 L1 中读到旧数据”—— `volatile` 正是为此而生。

```
static DINLINE void st_flag_volatile(FlagType* flag_addr, FlagType flag) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(flag), "l"(flag_addr));
}
static DINLINE FlagType ld_flag_volatile(FlagType* flag_addr) {
  FlagType flag;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(flag) : "l"(flag_addr));
  return flag;
}
```

**但需要注意：** NVIDIA 内部员工在 [vLLM PR 讨论](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/pull/8558) 中指出，CUDA 文档并没有明确说明 `volatile` 具备跨 GPU 的内存顺序保证，仅声明其能防止 [编译器](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=2&q=%E7%BC%96%E8%AF%91%E5%99%A8&zhida_source=entity) 重排。换句话说， **用 `st.volatile` 向对方 GPU 写了一个 flag，并不能保证此前写入对方 GPU 的数据已经到达** 。在需要严格保证数据可见性的场景，需要使用语义更清晰的 [acquire-release](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=acquire-release&zhida_source=entity) 模式。

- **2、acquire-release 语义**
```
// 写 flag：携带 release 语义，确保写 flag 之前的内存写操作不会晚于写 flag 完成。
// 换句话说：当对方 GPU 看到 flag 更新时，我方之前写入中转缓冲区的数据一定已对外可见。
static DINLINE void st_flag_release(FlagType* flag_addr, FlagType flag) {
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(flag), "l"(flag_addr));
}

// 读 flag：携带 acquire 语义，确保读到 flag 之后的操作不会被重排到该指令之前。
// 换句话说：只有确认读到 flag 后，才会真正开始读取数据。
static DINLINE FlagType ld_flag_acquire(FlagType* flag_addr) {
  FlagType flag;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flag) : "l"(flag_addr));
  return flag;
}
```

### 5.4 1-Stage 同步实现逻辑

![](https://pic4.zhimg.com/v2-65aed51c8c415ccd196dec0393d21c7b_1440w.jpg)

cross\_device\_reduce\_1stage 双 GPU 同步流程

**Phase 1（barrier\_at\_start）** ：入口同步，确认所有 GPU 都已进入 kernel

- **Phase 2（packed\_reduce）** ：每个 GPU P2P 直读对端数据并完成 Reduce
- **Phase 3（barrier\_at\_end）** ：出口同步，确保所有 GPU 完成写本地，释放 input buffer

**为何两次同步都不用 acquire-release 语义？**

Phase 1 只是入口屏障，不需要保证 Phase 1 之前的任何数据对其他 GPU 可见（此时 Reduce 还没开始）。Phase 3 已经完成了跨卡数据传输和求和，结果已写到本地，同样无需跨卡数据可见性保证。

### 5.4 2-Stage 同步实现逻辑

![](https://pic2.zhimg.com/v2-cf08cd44651aafa562cb31d4341c5abb_1440w.jpg)

cross\_device\_reduce\_2stage 双 GPU 同步流程

**Phase 1（barrier\_at\_start）** ：入口同步，确认所有 GPU 都已进入 kernel

- **Phase 2（Stage 1: ReduceScatter）** ：每个 GPU P2P 直读对端分片数据并完成 Reduce
- **Phase 3（barrier\_at\_end, final\_sync=false）** ：中间同步，确保 ReduceScatter 的求和结果跨卡可见，让后续 AllGather 能读到正确数据
- **Phase 4（Stage 2: AllGather）** ：每个 GPU P2P 直读对端求和后的分片数据，将结果写到本地

**为何第二次同步需要 acquire-release 语义？**

有两层原因：

1. **需要保证写 flag 通知对方之前，ReduceScatter 求和后的分片数据已经发给对方且对方已拿到；**
2. **需要确保读到对方写过来的 flag 之后，才真正开始读取对方的数据。**

这正是 release-acquire 配对的经典使用场景。

## 6 一些有趣的优化巧思

Custom AllReduce 的 Kernel 实现暗含了一些有意思的细节，对性能有实质提升，这里简单讨论两点：

### 6.1 求和顺序

```
DINLINE P packed_reduce(const P* ptrs[], int idx) {
  A tmp = upcast(ptrs[0][idx]);
#pragma unroll
  for (int i = 1; i < ngpus; i++) {
    packed_assign_add(tmp, upcast(ptrs[i][idx]));
  }
  return downcast<P>(tmp);
}
```

可以看到，每个 GPU 的求和顺序都是 **从自身 GPU 开始，然后递增** 。这样做避免了同一时间所有 GPU 都去读同一块数据（比如都先读 GPU 0 的数据），从而消除带宽竞争，更有效地利用 P2P 链路。

有意思的对比：TensorRT-LLM 的实现让所有 GPU 统一从 GPU 0 开始求和。这样性能稍低，但好处是 **保证了浮点求和的精度** ——浮点加法不满足 [结合律](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E7%BB%93%E5%90%88%E5%BE%8B&zhida_source=entity) ，求和顺序是会影响最终结果的精度的。

### 6.2 为何 1-Stage 需要两次 barrier？

初看代码时可能会疑惑：结尾的 barrier 从单算子逻辑来看似乎冗余。

笔者的理解是，这里 **不能只站在单算子角度看，需要站在框架层考虑** ：

若结尾没有同步保证所有卡同时结束 AllReduce kernel，连续的两次 AllReduce 中，某些卡可能提前进入下一次 AllReduce，从而更新 flag/内存，导致前一次 AllReduce 读到被污染的数据。

**有没有更优的方案？** TensorRT-LLM 用了一个简洁的 **Ping-Pong [Buffer](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=Buffer&zhida_source=entity) 机制** ： **对于需要 GPU 间共享的内存（如中转 buffer 和 flag buffer），提前定义两块，让连续的前后两次 AllReduce 操作不同的 buffer，** 从而去除第二次同步，进一步减少同步开销。思路优雅，还挺值得借鉴的。

## 7 结尾

至此便梳理完了Vllm-Custom AR的实现原理，笔者最开始接触、学习多卡通信是从NCCL看起的，但奈何代码过于冗杂，加上笔者个人能力和这方面基础也有所欠缺，花了很长时间才敢说对通信略懂一二。

**但后面接触到Custom AR的实现以后，不禁感慨如果最开始从该代码开始学起，那入门的速度会快很多，对于后续学习NCCL也有不小帮助，所以总结了这篇文章，希望能够给大家带来些许收获。**

此外，自从NV引入了Symmetric Memory的优化以后，大大减小了NCCL在中小数据量场景下的性能劣势，简单来说其实现是在1/2-Stage的基础上，加入了Low latency协议以及引入Sharp的特性，实测性能已然优于Vllm Custom alllreduce了，具体原理和 [性能分析](https://zhida.zhihu.com/search?content_id=274549999&content_type=Article&match_order=1&q=%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90&zhida_source=entity) 可以看下我发布的这篇： [NCCL Symmetric Kernel 拆解："9 倍延迟"，收益到底来自哪里](https://zhuanlan.zhihu.com/p/2062623313650771532) 。

*如有错误或遗漏，欢迎大家指正交流～*

## 8 参考资料

- [vLLM Custom AllReduce 原始 PR（hanzhi713）](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/pull/2192)
- [vLLM Custom AllReduce 优化 PR（含 PTX cache 策略讨论）](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/pull/8558)
- [vLLM 社区讨论：Custom AllReduce Stage 2](https://link.zhihu.com/?target=https%3A//discuss.vllm.ai/t/custom-all-reduce-stage2/1345/6)
- [NVIDIA Blog：3x Faster AllReduce with NVSwitch and TensorRT-LLM](https://link.zhihu.com/?target=https%3A//developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/)
- [CUDA 编程指南：P2P 内存访问](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html%23peer-to-peer-memory-access)
- [CUDA 编程指南：内存同步域](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-c-programming-guide/%23memory-synchronization-domains)
- [PTX ISA：内存一致性模型](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html%23memory-consistency-model)
- [知乎：NV Cache 一致性分析](https://zhuanlan.zhihu.com/p/691104610)
- [vLLM Issue #8457：降低 fence 强度的尝试](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/issues/8457)
- [NV 官方 GPU Cache Coherence 讨论](https://link.zhihu.com/?target=https%3A//forums.developer.nvidia.com/t/gpu-cache-coherence-problem/81793/7)

还没有人送礼物，鼓励一下作者吧

编辑于 2026-07-31 14:10・湖北

赞同 106