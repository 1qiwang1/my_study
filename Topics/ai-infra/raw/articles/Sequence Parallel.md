---
title: Sequence Parallel
source: https://zcno7tebsuja.feishu.cn/wiki/PiwvwFoY0i35EJkWiRvcROv5n8f
tags:
  - AI-Infra
type: raw
topic: ai-infra
source_type: article
sub_area: training
compile_status: compiled
routing_confidence: 1.0
routing_reason: my_study/raw 迁移
migrated_from: ai-infra/Megatron 训练框架/Sequence Parallel.md
owner: topic:ai-infra
---
# Sequence Parallel

## 一、SP 产生的背景与动机

### 1.1 张量并行的局限性

在 SP 出现之前，Megatron-LM 主要依靠张量并行 (TP) 来解决单卡显存不足的问题。TP 将 Transformer 层内的权重矩阵按隐藏维度切分到多个 GPU 上：

- MLP 层：第一个线性层按列切分，第二个线性层按行切分
- Attention 层：Q/K/V 投影按注意力头切分，输出投影按行切分

然而，TP 存在一个明显的局限性：**对于 LayerNorm、Dropout 等 element-wise 操作，无法按隐藏维度切分**。这些操作在每个 TP GPU 上都需要处理完整的序列长度数据，导致激活值在所有 TP GPU 上重复存储。

### 1.2 激活重计算的代价

为了缓解激活内存压力，传统方法是使用激活重计算 (Activation Recomputation)：在前向传播时不保存激活值，在反向传播时重新计算。这种方法虽然节省了内存，但增加了 30-40% 的计算时间，成为大模型训练的性能瓶颈。

### 1.3 SP 的核心思想

SP 的核心思想非常简单：**既然无法按隐藏维度切分 element-wise 操作，那就按序列维度切分**。将一个长序列的 token 划分为多段，分别由不同的 TP GPU 处理对应部分的 LayerNorm、Dropout 等操作，从而并行分摊这部分计算和内存。

## 二、SP 的基本原理

### 2.1 数据划分方式

SP 与 TP 使用相同的进程组，将序列长度维度 (sequence dimension) 均匀切分到所有 TP GPU 上。例如：

- 序列长度：1024 tokens
- TP 并行度：4
- 每个 GPU 负责：1024/4 = 256 tokens

这种划分方式使得每个 GPU 只需要存储和处理自己负责的子序列激活值，而不是完整的序列。

### 2.2 通信操作的变化

SP 最巧妙的地方在于：**它将原来的 All-Reduce 通信操作拆分为 Reduce-Scatter + All-Gather，总通信量不变，但激活内存减少了 t 倍**（t 为 TP 并行度）。

我们知道，All-Reduce 操作可以分解为两个步骤：

1. Reduce-Scatter：每个 GPU 只规约自己负责的分片
2. All-Gather：每个 GPU 收集所有规约后的分片

在传统 TP 中：

- 前向传播：每个 GPU 计算部分结果，然后通过 All-Reduce 得到完整结果
- 问题：All-Reduce 后，所有 GPU 都持有完整的激活值，造成内存浪费

在 SP 中：

- 前向传播：每个 GPU 计算部分结果，然后通过 Reduce-Scatter 只得到自己负责的序列分片
- 反向传播：每个 GPU 计算自己分片的梯度，然后通过 All-Gather 得到完整梯度

这样一来，**前向传播后每个 GPU 只保存自己负责的序列分片激活值**，而不是完整的序列，内存占用显著减少。

### 2.3 SP 与 TP 的协同工作

SP 与 TP 完美互补，形成了 "二维张量并行"：

- TP：切分隐藏维度 (hidden dimension)
- SP：切分序列维度 (sequence dimension)

两者结合可以将 Transformer 层中几乎所有的激活值都进行分片存储，彻底消除了激活值的重复存储问题。

![[Sequence Parallel-1.png]]

*图 1：序列并行 (SP) 与张量并行 (TP) 的协同工作示意图*
