---
title: MoE 通信
tags: [AI-Infra, 推理, 通信]
aliases: [MoE Dispatch/Combine, All-to-All, dispatch, combine]
status: active
last_reviewed: 2026-09-28
sources:
  - raw/ai-infra/推理框架/DeepEP 推理框架.md
  - raw/clippings/MoE推理的真正瓶颈：不是计算，而是All-to-All通信.md
  - raw/clippings/DeepEP 背景调研.md
  - raw/PDFs/2607.20145v3.pdf
---

# MoE 通信(All-to-All vs AG/RS)

一句话定义:MoE 专家并行中 token 的 dispatch(送往专家)/ combine(按 gate 权重合并送回)两种数据布局路线——精准投递(All-to-All)或先共享视野再归约(AG/RS)。

## 核心要点

- MoE:`y_t = Σ gate(t,e)·Expert_e(x_t)`,token 位置会随路由改变所在 GPU
- **All-to-All**:按 router 结果分桶 → 多对多交换 → 本地专家计算 → 再交换回源;只发必要 token,贴合稀疏性;缺点:不规则、负载不均、跨节点贵
- **AG/RS**:All-Gather 让所有 GPU 看到全量 token → 本地筛选 → 专家计算 → Reduce-Scatter 按 token 归约回分片;通信规则,但广播体量随 EP 组规模放大
- 关键差异:一个 token 被多少 GPU 看见(All-to-All:Top-K 份;AG/RS:全体)
- 选型四问:Top-K 大小、EP 组规模、网络拓扑(NVLink/RDMA)、实现细节(permutation/load balancing/低精度/重叠)
- 工程措施:load balancing loss、capacity factor、token dropping 缓解负载不均
- **负载不均衡比平均利用率更危险**:All-to-All 是同步阶段,端到端时间由最慢 GPU 决定;缓解手段有专家重排、复制热点专家、EPLB 周期性重平衡(需评估迁移权重成本)
- 关键指标:每轮最大专家 Token 数、最大/平均计算时间比、热点专家持续时间、Dispatch 队列、尾部 GPU 完成时间
- 并行组合:大型 MoE 通常 Attention 用 TP/DPA、MoE 用 EP,PP 跨层;P/D 分离后 Prefill/Decode 可分别用不同并行度与通信模式
- 网络扩展:跨节点 Token Shuffle 会与 KV 传输、TP Collective 竞争带宽;B300 需核算每层 All-to-All 字节量、超额订阅、机架边界与多网卡绑定,专家尽量放高速 Scale-up 域
- DeepEP 分 normal(高吞吐,Prefill)与 low-latency(小包低延迟,Decode)模式;SGLang Two-Batch Overlap 用一批计算遮蔽另一批通信
- 设备发起路线:GPU 直接发 RDMA 的专用内核([[NCCL EP]])比 CPU 编排的 AllToAll dispatcher 更低延迟;内核细节见 [[DeepEP 通信内核]]

- V2 工程路径见 [[wiki/concepts/通信/DeepEP ElasticBuffer 与混合通信路径]]，token 布局和 channel 调度见 [[wiki/concepts/通信/DeepEP Token Layout 与 Warp Scheduling]]
- **适用边界(重要)**:本卡的「MoE 瓶颈 = All-to-All」主线是**推理/Decode 侧**结论(小包、延迟受限、跨节点、EP 组内热点)。在**全参训练**侧,昇腾万亿 MoE 的实测归因排序相反:TP+DP 归约类占通信 48.4% > PP 点对点 36.7% > **EP AllToAllV 仅 14.5%**(SLAI T-Rex 表 1)。差异是「并行度组合 × 消息尺寸 × 拓扑域」的联合函数,不是模型属性 → 见 [[wiki/concepts/通信/MoE 训练通信瓶颈归因]]

## 图示

![[Assets/DeepEP 推理框架-2.png]]

*MoE dispatch/combine 全流程:路由 → 送专家 → 加权合并回原分片(图源:DeepEP 文档)*

![[Assets/DeepEP 推理框架-3.jpg]]

*All-to-All:分桶 → 交换 → 本地计算 → 交换回源(图源:DeepEP 文档)*

![[Assets/DeepEP 推理框架-4.jpg]]

*AG/RS:AllGather 共享视野 → 本地筛选 → ReduceScatter 归约回分片(图源:DeepEP 文档)*

![[Assets/DeepEP 推理框架-6.jpg]]

*选型直觉图:EP 规模 vs Top-K(图源:DeepEP 文档)*

## 与其他概念的关系

- 原语:[[AllReduce]](RS 是其阶段)、[[集合通信原语]]
- 场景:[[DeepSeek-V3]](MoE 训练通信)、[[GIN 设备发起网络通信]](DeepEP 集成)
- 内核实现:[[DeepEP 通信内核]]、[[NCCL EP]](LL/HT 两种算法模式)
- 并行策略:[[专家并行 EP]](EP 切专家,All-to-All 是其通信瓶颈——**仅限推理侧**)、[[wiki/concepts/通信/MoE 训练通信瓶颈归因]](训练侧对照)、[[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]](万亿 MoE 全参训练的通信与 kernel 一手实测)

## 待深挖(知识缺口)

- DeepEP normal 内核 warp pipeline 与归约细节(LL 内核已由 [[DeepEP 通信内核]] 覆盖)
- EP 与 P/D 分离后 Prefill/Decode 各自的通信预算实测
