---
title: TP/SP/DP
source: https://zcno7tebsuja.feishu.cn/wiki/VlW3wN80gi3yzMkdS0icnDOgnah
tags:
  - AI-Infra
type: raw
topic: ai-infra
source_type: article
sub_area: training
compile_status: compiled
routing_confidence: 1.0
routing_reason: my_study/raw 迁移
migrated_from: ai-infra/Megatron 训练框架/TP-SP-DP.md
owner: topic:ai-infra
---
# TP/SP/DP

<table><colgroup><col/><col/></colgroup><thead><tr><th>核心技术点</th><th>介绍</th></tr></thead><tbody><tr><td vertical-align="middle">张量并行 (Tensor Parallelism, TP)</td><td><ol><li seq="1">这是 Megatron 最核心、最具影响力的技术。它不像流水线并行那样按“层”切分，而是将单一层内部的运算（如Linear层、Attention层）进行横向切分到多个GPU上。</li><li>核心思想： 将一个大的矩阵乘法运算拆分成多个小的矩阵乘法，在不同的GPU上并行计算，最后通过通信操作（如 <code>all-reduce</code>）合并结果。</li><li>如何实现：<ol><li seq="1">MLP 层切分： 一个标准的MLP包含 <code>A -&gt; GeLU -&gt; B</code> 两个线性层。Megatron 将权重矩阵 <code>A</code> 按列切分，<code>B</code> 按行切分。输入 <code>X</code> 同时广播给所有GPU，每张卡计算自己那部分，最后对 <code>GeLU</code> 的输出使用 <code>all-reduce</code> 求和即可得到最终结果。</li><li>Self-Attention 层切分： 将注意力头的计算分散到不同的GPU上。每个GPU只计算分配给它的那几个注意力头，最后将结果（<code>O</code> 矩阵）通过 <code>all-reduce</code> 进行合并。</li></ol></li><li>优点：<ol><li seq="1">内存效率高： 每个GPU只存储它那部分参数，显著降低了模型状态的内存占用。</li><li>计算与通信重叠： 通信操作（<code>all-reduce</code>）可以被巧妙地安排在与计算重叠的时间进行，从而降低额外开销。</li></ol></li><li>缺点：<ol><li seq="1">通信开销大： 需要频繁的 <code>all-reduce</code> 操作，对GPU间互联带宽（NVLink, NVSwitch）要求极高。通常只在单个服务器节点内（如8卡A100服务器）使用张量并行。</li></ol></li></ol></td></tr><tr><td vertical-align="middle">流水线并行 (Pipeline Parallelism, PP)</td><td><ol><li seq="1">当模型层数非常多时，张量并行受限于单节点GPU数量。流水线并行提供了另一种维度的切分。</li><li>核心思想： 将模型按层深度（纵向）切分。每一组层被放置在不同的GPU/服务器上。一个批次（batch）的数据被分成多个微批次（micro-batch），在这些GPU上像流水线一样依次执行。</li><li>解决的问题： 传统的“朴素流水线”会导致大部分GPU处于空闲等待状态（称为流水线气泡，Bubble）。Megatron 采用了 GPipe 等方案来调度微批次，尽可能填满气泡，提高硬件利用率。</li><li>优点：<ol><li seq="1">可以跨节点扩展，用于训练极深的模型。</li><li>通信模式简单（只有相邻阶段间需要传递激活值和梯度），对跨节点带宽要求相对较低。</li></ol></li><li>缺点：<ol><li seq="1">存在固有的流水线气泡，降低了效率。</li><li>需要仔细平衡每个阶段的计算负载，否则最慢的阶段会成为瓶颈。</li></ol></li></ol></td></tr><tr><td vertical-align="middle">数据并行 (Data Parallelism, DP) </td><td><ol><li seq="1">在张量和流水线并行解决了“模型放不下”的问题后，为了引入更多数据来加速训练，仍然需要数据并行。</li><li>核心思想： 每个并行组（由应用了TP和PP后的“模型副本”）处理不同的数据子集。</li><li>工作方式： 在反向传播后，需要 across 所有数据并行组进行梯度同步（<code>all-reduce</code>），以确保模型一致性。</li></ol></td></tr></tbody></table>
