---
title: "DeepEP 背景调研"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/"
author:
  - "[[zhaoruocong]]"
published:
created: 2026-08-24
description: "DeepEP 背景调研"
tags:
  - "clippings"
ingested: true
---
## 一、项目背景与预研目的

## 1.1 项目背景

MoE 架构的通信痛点： 随着大模型参数规模扩大，MoE（混合专家模型）因其“激活部分参数、计算效率高”的特点成为主流。但在训练和推理时，不同 token 需要发送给不同的专家（Expert），这要求集群内频繁进行高强度的 分发（Dispatch）和组合（Combine/Gather） 通信。传统通信原语的局限： 传统框架多依赖通用的 NCCL All-to-All，存在通信延迟高、GPU 资源占用大（SMs 占用多）、无法充分利用异构链路（如 NVLink 和 RDMA 协同）等痛点，限制了超大规模专家并行的扩展性。

## 1.2 预研目的

打破通信瓶颈： 提供端到端的优化，将 MoE 的 Dispatch/Combine 两阶段通信视为一等公民，极大提升大集群下的通信吞吐量和并发扩展能力（支持从少量 GPU 扩展至大规模 EP）。

实现极低延迟： 针对推理解码阶段（单次处理 Token 极少、对延迟敏感）进行专门优化，在微秒级内完成通信，并显著降低通信核对 GPU 计算单元（SM）的占用率。

软硬件深度协同： 深度挖掘英伟达 Hopper 及以上架构的硬件特性，结合 TMA（Tensor Memory Accelerator）与 Warp Specialization 技术，实现通信与计算的完全重叠，从而大幅降低通信开销。

## 二、 MoE 架构演进

## 2.1 Dense Transformer（稠密模型）

**Dense Transformer（稠密 Transformer）** 是传统 Transformer 模型的计算方式，也称为 Dense Model（稠密模型）。它的特点是：对于输入的每一个 Token，模型中的所有参数都会参与计算。

## 2.2 MoE 为什么成为趋势

稀疏激活（Sparse Activation）：模型总参数量可高达数千亿（如 DeepSeek-V3 的 671B），但每个 Token 处理时仅激活极少一部分（如 37B），实现“高容量、低计算”。

更强的表达上限：在相同的计算预算（FLOPs）下，MoE 模型的表现显著优于 Dense 模型

高效推理经济学：大大降低了单 Token 的生成成本，使千亿级甚至万亿级 API 服务的普及成为可能。

## 2.3 Expert Parallel(专家并行) 原理

**结构拆分** ： 在 MoE 架构中，模型由注意力机制（Attention）和前馈神经网络（FFN，即“专家”）交替组成。EP 将这数百甚至数千个专家分布在集群中，每个 GPU 或节点通常只完整保存其中几个专家的参数。

**路由机制** （Router/Gate）： 输入数据在经过注意力层后，路由模块（Router）会评估这些令牌（Tokens）的重要性，决定将其发送给哪个专家进行处理。数据重排（All-to-All）： 由于各个专家散布在不同设备上，系统需要通过 All-to-All 通信，将令牌汇集到持有目标专家的 GPU 上进行计算。

**计算与聚合** ： 每个 GPU 只处理分配给它名下专家的 Token。计算完成后，再次通过 All-to-All 通信将处理好的 Token 结果按照原始顺序发回给对应的节点，进入下一网络层。

**核心优势与挑战优势** ： 突破了显存限制，能以低显存消耗扩展极大规模的模型。由于激活的参数只是总参数的一部分，能实现高吞吐量的高效训练与推理。

**挑战** ：

**通信瓶颈** ： All-to-All 频繁的数据交换对设备间网络带宽（如 NVLink 或 RDMA）提出了极高要求。

**负载不均** （Load Imbalance）： 如果某些热门专家被大量 Token 选中，会导致局部算力堵塞。目前通常需要结合动态负载均衡算法（如 EPLB）来解决。

![Expert Parallel 原理图.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/Expert%20Parallel%20%E5%8E%9F%E7%90%86%E5%9B%BE.png?rev=1.1)

## 三、DeepEP 产生背景

DeepEP 的产生主要是为了解决 混合专家模型 (MoE, Mixture of Experts) 在大规模训练与推理时，因复杂的 GPU 间数据分发而产生的通信瓶颈。专门为MoE模型应运而生。 其核心背景与痛点主要包含以下几个方面：

MoE 架构的通信痛点： MoE 模型的核心在于将数据分发给不同的“专家”进行处理 (Dispatch)，再将结果合并 (Combine)。这需要大量的 全对全 (all-to-all) 数据传输，极易导致 GPU 显存带宽受限。

传统通信库的局限性： 诸如 NCCL 等通用通信库在处理 MoE 的 Dispatch/Combine 时，不仅资源占用高 (SM 使用率大)，且未针对大模型特有的稀疏数据流进行深度定制。

DeepSeek-V3/R1 架构的刚需： 随着 DeepSeek 等顶尖模型采用超大规模的 MoE 架构，对通信效率提出了极端要求。为了降低成本、提升多卡集群的吞吐量，DeepSeek 团队开发并开源了 DeepEP。它相当于为多 GPU 集群装上了“智能交通系统”，通过将 SM（流式多处理器）用量大幅降低并进行软硬件协同优化，实现了微秒级的低延迟通信

## 3.1 AllReduce 到 All2All

| **特性** | **AllReduce (全规约)** | **All2All (全对全 / 全交换)** |
| --- | --- | --- |
| **通信模式** | 聚合型通信 (Aggregation) | 重排型通信 (Permutation / Exchange) |
| **数据流向** | 每个节点的数据经计算（如求和）后同步给所有节点。 | 每个节点向集群内的其他 *所有* 节点发送 *不同* 的特定数据块，并接收不同的数据块。 |
| **数据量变化** | 输入输出数据尺寸相同（单节点数据不变，内容聚合）。 | 数据尺寸发生重组，整体数据量成倍交互。 |
| **典型应用场景** | **数据并行 (DP)** 中的梯度同步。 | **专家并行 (MoE / Megatron-LM)** 中的 Token 路由与分配。 |

## 3.2 从 AllReduce 到 All2All 的演进逻辑

在大规模深度学习中，从单机多卡发展到万卡集群，通信模式的升级反映了模型架构的复杂度变化：

### 3.2.1 从“同构广播”到“异构分发”

**AllReduce 阶段** ：各节点计算任务相同，处理完后汇总各节点的梯度，大家拿到同样的数据。

**All2All 阶段** ：各节点（或进程）处理不同的数据块，需要将特定数据精确发给特定的接收端（例如 MoE 中将特定的 Token 分发给指定的 Expert 处理），无法用简单的规约代替。

### 3.2.2 多维并行的交织

在高级并行策略中，往往需要多维通信组合。例如在 MoE 架构中，先通过 **All2All** 完成跨节点的数据重分布（分发 Token 给专家），再在每个专家节点内进行 **AllReduce** 进行参数同步。

### 3.2.3 实现与优化挑战

All2All 的通信复杂度更高，极易造成网络热点（Hotspot）和带宽拥塞。因此，底层通常依赖如 [**NCCL**](https://developer.nvidia.com/nccl) （NVIDIA 集合通信库）或 MSCCL 等工具进行硬件拓扑感知与算法级优化（如切片通信或点对点原语叠加）

## 3.3 MoE 通信瓶颈分析

MoE (Mixture of Experts) 通信瓶颈的核心在于其“稀疏激活引发稠密通信”的机制。当专家分布在不同计算节点时，每个 token 会根据路由结果发送给特定专家，导致网络需求从计算密集型瞬间转为通信密集型，产生严重的拥塞与延迟。

### 3.3.1 核心瓶颈成因All-to-All 模式

MoE 层要求各 GPU 将部分 token 发送给其他节点上的专家，并接收分配给本地专家的 token。这种多对多的全互联通信极易触发网络带宽上限。通信-计算不匹配 (Arithmetic Intensity)： 跨节点通信（如采用 IB 400G 网络）带宽受限，通信量往往是计算量的 5-8 倍。当算术强度低于硬件平衡点时，MoE 层会陷入严重通信受限 (Comm-bound)，导致 GPU 在空等网络数据。局部访存开销： Token 重排 (Permute/Unpermute) 过程中，Gather/Scatter 操作具有随机性，会频繁导致 L2 Cache 命中率下降，大量内存访问拖慢整体效率。

负载不均衡： 某些专家（热门专家）被分配的 token 数量远超平均值，不仅增加通信传输量，还会导致计算排队，产生“木桶效应”。

### 3.3.2. 主要通信模式机内通信 (Intra-Node)

使用 NVLink，带宽极高（如 ~ 900 GB/s），基本属于免通信优化区间。跨节点通信 (Inter-Node)： 使用 RDMA / IB (InfiniBand)，带宽较低（单方向仅 ~ 40 GB/s），是真正的性能杀手。

### 3.3.3. 主流优化策略与方向算子与通信融合 (Permute/Comm Overlap)

将 token 重排、打包与 All-to-All 通信在 Kernel 层面进行融合，减少 HBM (高带宽内存) 读写次数，并尽可能让通信隐藏在 Grouped GEMM 的计算阴影中。

专用通信库： 传统 NCCL 难以应对 MoE 动态特性，目前业界大量采用专为 MoE 打造的通信库，如 DeepEP 或 Hybrid-EP，以实现接近硬件极限的传输效率并实现资源复用。

胖专家策略 (“少而肥”)： 增加单张卡上的专家容量，增加单次计算量，从而提升算术强度，更容易跨越带宽瓶颈点。

专家张量并行 (ETP)： 在专家维度切分权重，由于每个 Rank 上的 token 数天然均衡，可有效避免因部分热门专家引起的通信拥塞与负载不均。

## 四、DeepEP 整体架构

## 4.1 软件架构图

![deepep整体架构图.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepep%E6%95%B4%E4%BD%93%E6%9E%B6%E6%9E%84%E5%9B%BE.png?rev=1.1)

## 4.2 Dispatch 流程

![dispatch流程图.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/dispatch%E6%B5%81%E7%A8%8B%E5%9B%BE.png?rev=1.1)

**hidden\_size** ：token的向量维度的长度。例hidden\_size = 4096，Chat\[0.21,1.32,-0.45,......（共4096个数字）\]。模型越大，hidden\_size 通常越大。hidden\_size决定了 **每个 Token 的数据大小** ，Dispatch Kernel 必须根据它计算内存地址和通信数据量。

**路由（router）** ：Token 应该交给哪个 Expert 来计算，Token会对所有 Expert 的 Score 排序，选出得分最高的 Top-K 个 Expert。Score可以理解为 Expert 对当前 Token 的"适合程度"。Score=hidden\_state x 权重矩阵, 权重矩阵=hidden\_size x Expert。

| 概念 | 含义 | 举例 |
| --- | --- | --- |
| **Hidden State** | 一个 Token 的隐藏表示（一个向量） | \[0.2, -0.5,..., 1.3\] |
| **Hidden Size** | Hidden State 的维度（向量长度） | 4096、7168 |

注：Hidden State 是具体的数据；Hidden Size 是描述这个数据有多少维。

**按 Expert ID 对 Token 分组** ：就是把要发送给同一个 Expert 的 Token 放在一起，方便一次性发送给对应 GPU。这样可以把随机的数据访问变成连续的数据访问，把零散的通信变成批量通信，从而提高 GPU 的计算效率和通信效率。

## 4.3 Combine 流程

![deepep-combine流程图.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepep-combine%E6%B5%81%E7%A8%8B%E5%9B%BE.png?rev=1.1)

**Combine 索引** ：告诉 Combine Kernel每个 Expert 输出应该放回哪个 Token 的哪个位置。可以把Combine Index理解为 Dispatch Index 的逆映射。

## 4.4 Buffer 管理

![deepep-buffer管理.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepep-buffer%E7%AE%A1%E7%90%86.png?rev=1.1)

## 五、DeepEP 核心实现分析

## 5.1 Token Routing

![deepeptoken routing实现原理图.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepeptoken%20routing%E5%AE%9E%E7%8E%B0%E5%8E%9F%E7%90%86%E5%9B%BE.png?rev=1.1)

## 5.2 Dispatch Kernel

![dispatch kernel实现原理图.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/dispatch%20kernel%E5%AE%9E%E7%8E%B0%E5%8E%9F%E7%90%86%E5%9B%BE.png?rev=1.1)

## 5.3 Combine Kernel

![combine kernel实现原理图.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/combine%20kernel%E5%AE%9E%E7%8E%B0%E5%8E%9F%E7%90%86%E5%9B%BE.png?rev=1.1)

## 5.4 RDMA 通信流程

![deepepRDMA通信流程.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepepRDMA%E9%80%9A%E4%BF%A1%E6%B5%81%E7%A8%8B.png?rev=1.1)

## 5.5 NVLink 通信流程

![deepepNVLink通信流程.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepepNVLink%E9%80%9A%E4%BF%A1%E6%B5%81%E7%A8%8B.png?rev=1.1)

## 5.6 SM 调度机制

![deepepSM调度机制.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepepSM%E8%B0%83%E5%BA%A6%E6%9C%BA%E5%88%B6.png?rev=1.1)

## 5.7 Event Pipeline

![deepeppipline机制.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepeppipline%E6%9C%BA%E5%88%B6.png?rev=1.1)

## 六、DeepEP V2 技术解析

## 6.1 Elastic Buffer

![deepep elastic buffer.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepep%20elastic%20buffer.png?rev=1.1)

DeepEP 的 Elastic Buffer 并不是像 std::vector 一样真正去修改一块已经分配好的 GPU 内存大小。GPU 显存本身不能原地扩容，因此所谓的"扩容"实际上是重新申请一块更大的 Buffer，并更新引用；"缩容"通常不是立即释放，而是逻辑上减少使用量，物理内存继续保留以便复用。

## 6.2 JIT Runtime

![JIT runtime架构和流程.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/JIT%20runtime%E6%9E%B6%E6%9E%84%E5%92%8C%E6%B5%81%E7%A8%8B.png?rev=1.1)

## 6.3 新 Backend

![deepep-backend.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepep-backend.png?rev=1.1)

## 6.4 Analytical SM/QP

![Analytical SM-QP.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/Analytical%20SM-QP.png?rev=1.1)

## 七、 DeepEP 源码分析

- 目录结构
- 核心类
- 通信接口
- Kernel 调用链

## 八、 DeepEP 与 NCCL/MSCCL/UCCL 对比

- 功能
- 通信模式
- 支持原语
- 性能
- 适用场景

![DeepEP 与 NCCL MSCCL UCCL 对比.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/DeepEP%20%E4%B8%8E%20NCCL%20MSCCL%20UCCL%20%E5%AF%B9%E6%AF%94.png?rev=1.1)

## 九、 社区生态

## 9.1 开源社区活跃度

DeepEP 于 2025 年由 DeepSeek 开源，目前已经成为 MoE（Mixture of Experts）领域最受关注的专家并行通信库之一。GitHub 社区保持较高活跃度，截至 2026 年已有约 9.7k Stars、1.3k Forks、180+ Issues、70+ Pull Requests，持续有新版本发布和社区贡献。

社区讨论主要集中在以下几个方向：

新硬件支持（H100/H200、B200、GB200 等）

新网络支持（NVLink、InfiniBand、RoCE）

性能优化（Dispatch/Combine Kernel）

Bug 修复与性能调优

新的 Routing 策略支持（如 Expert Choice）

说明 DeepEP 已逐步从一个研究项目发展为具有工程实践价值的通信基础库。

![deepep版本发布和路线图.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%E5%8C%97%E4%BA%AC%E8%B0%83%E7%A0%94/WebHome/deepep%E7%89%88%E6%9C%AC%E5%8F%91%E5%B8%83%E5%92%8C%E8%B7%AF%E7%BA%BF%E5%9B%BE.png?rev=1.1)