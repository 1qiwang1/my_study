---
title: "MoE推理的真正瓶颈：不是计算，而是All-to-All通信"
source: "https://mp.weixin.qq.com/s/jI3LTDvmewQEEksOA2Jcxw"
author:
  - "[[AI拆解师]]"
published:
created: 2026-08-22
description: "MoE通过每个Token只激活少量专家降低计算量，却把Token在GPU之间重新分发。模型越大、专家越多、节点越多，All-to-All通信和专家负载不均衡越可能成为Token产能的决定因素。"
tags:
  - "clippings"
ingested: true
---
AI拆解师 博士AI拆解师 *2026年8月16日 11:38*

AI INFERENCE DEEP DIVE · 05

MoE推理的真正瓶颈：不是计算，而是All-to-All通信

从专家路由、Expert Parallel到DeepEP与负载均衡

| 模型结构  稀疏专家 | 并行策略  Expert Parallel | 关键瓶颈  Dispatch与Combine |
| --- | --- | --- |

核心观点 MoE通过每个Token只激活少量专家降低计算量，却把Token在GPU之间重新分发。模型越大、专家越多、节点越多，All-to-All通信和专家负载不均衡越可能成为Token产能的决定因素。

DeepSeek、GLM、Kimi等大型开源模型大量采用MoE架构。一个MoE模型可以拥有数千亿甚至万亿级总参数，但每个Token只经过其中一小部分专家，因此单Token计算量远低于同规模Dense模型。然而，专家权重分散在不同GPU后，Token必须被发送到专家所在设备，再把结果送回原来的序列位置。

## 一、MoE到底节省了什么？

MoE层通常包含一个Router和多个Feed-Forward专家。Router根据Token隐藏状态选择Top-K专家，例如从256个专家中选择8个。只有被选中的专家执行计算，因此每个Token的激活参数远小于总参数。模型可以扩大知识容量，而不让每次推理都使用全部权重。

节省计算不等于节省显存。所有专家权重仍需要被放入整个GPU集群；当单卡无法容纳全部专家时，就要使用Expert Parallel把不同专家分布到不同设备。于是计算问题变成了数据重排问题。

![图片](https://mmbiz.qpic.cn/sz_mmbiz_png/Ef4tgB23OtP7Sh123SeibfsEPno2k81znoB4flJvp7maBYYcuAACZAW1AKLNF7aQol3mWibtLF0jhWK9bxAdJdItYibUsJAhUic2ia1BOeRuIiaGg/640?wx_fmt=png&watermark=1&tp=webp&wxfrom=5&wx_lazy=1#imgIndex=0)

图1 MoE层中Token经过Router、专家与Combine的过程

## 二、Expert Parallel如何工作？

在EP中，每张GPU只保存部分专家。Router完成Top-K选择后，系统按目标专家重新排列Token，并通过All-to-All把Token发送到拥有这些专家的GPU。这一步叫Dispatch；专家完成Grouped GEMM后，结果通过第二次All-to-All返回，并恢复为原始Token顺序，这一步叫Combine。

如果一个Token选择多个专家，它的隐藏状态就可能被发送多份。通信量大致与批次Token数、隐藏维度、数据精度和Top-K成正比。跨节点时，还要经过网卡和交换网络；如果专家跨机架分布，网络距离会进一步放大延迟。

![图片](https://mmbiz.qpic.cn/mmbiz_png/Ef4tgB23OtPGdzZq0XD1Kncm1RXqRoQEgw5MxaOTVibm0mVnnCD0quucwib47zxpiaHicUa1XNYIqbYBffN3S7HvTEfXslCgzZh0R594ZkqpsuM/640?wx_fmt=png&watermark=1#imgIndex=1)

图2 Attention、Dispatch、专家计算与Combine构成MoE关键路径

## 三、为什么Prefill和Decode需要不同通信模式？

Prefill一次包含大量Token，Dispatch数据量大，适合通过批量化追求高吞吐；Decode每轮每个请求只有少量Token，数据包小、启动频繁，更关注低延迟和CUDA Graph兼容。DeepEP等通信库因此区分normal模式和low-latency模式。

| 阶段 | Token特征 | 通信目标 | 典型优化 |
| --- | --- | --- | --- |
| Prefill | 批量大、数据连续 | 提高总带宽 | 大块聚合、多队列、计算通信重叠 |
| Decode | 每轮Token少、频率高 | 降低单次延迟 | 低延迟Kernel、固定Buffer、CUDA Graph |
| 混合部署 | 两类流量同池 | 动态切换 | 自动模式或P/D分离 |

## 四、DeepEP解决的核心问题是什么？

DeepEP是一套面向Expert Parallel的高性能通信库，重点优化MoE的Dispatch和Combine，并支持FP8等低精度数据。它并不负责完整模型推理，而是替代通用Collective在MoE Token Shuffle场景中的关键路径。SGLang可以把DeepEP配置为All-to-All后端，并使用DeepGEMM、CUTLASS或FlashInfer等后端完成专家计算。

真正有效的优化不是单独追求通信带宽，而是让Attention、Dispatch、专家GEMM和Combine在不同Micro-batch之间重叠。SGLang的Two-Batch Overlap会在执行图中设置Yield点，让一个批次的计算遮蔽另一个批次的通信，从而减少GPU等待。

## 五、专家负载不均衡为什么比平均利用率更危险？

Router按照语义选择专家，不会保证每个批次都均匀。某些通用或热门专家可能接收大量Token，而其他专家负载很低。All-to-All是同步阶段，整批请求必须等待最慢GPU完成，因此端到端时间由最大负载决定，而不是平均负载。

![图片](https://mmbiz.qpic.cn/mmbiz_png/Ef4tgB23OtOe3xxePzqJL7iavDU8dOicxKG3pxZ9A8PnXDyia6CH66xp6P1tufl8U2yeH8UCRmgicPrLkYSACJXVgzFygm7vypDth8FLhdf0Vics/640?wx_fmt=png&watermark=1#imgIndex=2)

图3 热点专家导致部分GPU拥塞、其他GPU等待

专家负载均衡可以通过重新排列专家、复制热点专家、周期性统计激活分布等方法缓解。EPLB会根据专家激活统计计算更优放置方案；但业务流量变化后，历史分布可能失效，因此需要周期性重平衡，并评估迁移专家权重的成本。

判断负载均衡的关键指标 不要只看各GPU平均利用率，应观察每轮最大专家Token数、平均/最大计算时间比、热点专家持续时间、Dispatch队列和尾部GPU完成时间。

## 六、TP、DP、DPA和EP应该怎样组合？

| 并行方式 | 主要切分对象 | 优势 | 典型代价 |
| --- | --- | --- | --- |
| TP | 矩阵与权重张量 | 单模型跨卡、实现成熟 | 频繁All-Reduce，跨节点代价高 |
| DP | 请求副本 | 扩展吞吐、隔离请求 | 每个副本需完整模型或部分权重 |
| DPA | Attention数据并行 | 扩大Decode并发与KV容量 | 需要与MoE/TP布局协调 |
| EP | 专家权重 | 容纳大MoE、减少单卡权重 | Dispatch/Combine All-to-All |
| PP | 模型层 | 跨节点容纳超大模型 | 流水气泡与微批调度 |

大型MoE部署通常是多种并行组合。一个常见思路是Attention部分使用TP或DPA，MoE部分使用EP；在P/D分离后，Prefill与Decode还可以采用不同的并行度和通信模式。组合空间很大，因此必须用模型结构和实际流量驱动，而不是复制公开启动参数。

## 七、网络为什么会限制MoE扩展规模？

单节点内可以通过NVLink/NVSwitch完成高带宽GPU互联，跨节点则依赖InfiniBand或RoCE。随着EP跨越更多节点，Token Shuffle会占用大量双向网络带宽，并与P/D KV传输、TP Collective和存储流量竞争。理论上的GPU算力增加，可能被网络拥塞抵消。

B300集群设计不能只计算模型是否能装下，还要确认每个MoE层的All-to-All字节量、网络超额订阅、机架边界和多网卡绑定。专家放置应尽量利用高速Scale-up域，把低频或可容忍通信放到Scale-out域。

## 八、怎样测试MoE推理是否真的优化？

1.分别测试Prefill、Decode和混合流量，避免用大批量Prefill结果代表在线生成。

2.记录Dispatch、专家GEMM、Combine各自耗时，以及通信计算重叠比例。

3.记录每个专家和每张GPU的Token分布、最大/平均负载比与尾部完成时间。

4.对比NCCL基础实现、DeepEP normal、low-latency和自动模式。

5.逐步扩大EP节点数，观察吞吐扩展效率与跨机架网络拥塞。

6.在相同SLO下计算Output TPM、Goodput和每百万Token成本。

## 九、面向B300 Token工厂的建议

·先在单节点内确定MoE Kernel和量化基线，再扩大EP域。

·Prefill与Decode分别选择高吞吐和低延迟的All-to-All模式。

·部署EPLB或专家复制前，先用真实请求统计专家热度，而不是只用随机Token。

·为EP通信预留独立的带宽和QoS，避免与KV传输在同一链路无控制竞争。

·把通信耗时、负载偏斜和尾延迟接入统一监控，作为自动重平衡依据。

## 结语：MoE把计算问题变成了系统协同问题

MoE模型通过稀疏激活显著降低每Token计算量，但也让每个Token在GPU集群中经历动态路由、两次All-to-All和专家计算。最终产能取决于最慢链路、最热点专家和最差拓扑，而不是GPU峰值FLOPS。

最终建议 优化MoE推理时，先画出Token在每一层的移动路径，再谈算子。只有通信、专家计算、负载均衡和GPU拓扑共同优化，B300的算力才能真正转化为稳定Token产能。

## 参考资料

1\. SGLang：Expert Parallelism

2\. DeepEP官方项目

3\. DeepSeek EPLB官方项目

4\. SGLang：PD Disaggregation

5\. Least-Loaded Expert Parallelism论文

**微信扫一扫赞赏作者**