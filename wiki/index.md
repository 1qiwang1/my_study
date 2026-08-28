---
title: 知识库总导航
tags: [AI-Infra, 索引]
---

# 知识库总导航

这是知识库的导航地图:先按主题进 MOC,再深入概念卡;溯源时回到 raw 原始资料。

## 主题地图(MOC)

- [[wiki/MOCs/通信]] — NCCL、AllReduce、拓扑优化
- [[wiki/MOCs/训练]] — Megatron、TP/SP/DP
- [[wiki/MOCs/推理]] — KV Cache、DeepEP、Mooncake、低延迟通信
- [[wiki/MOCs/算子]] — 计算算子、通信算子
- [[wiki/MOCs/CUDA与GPU]] — CUDA 编程、GPU 架构、P2P 与同步
- [[wiki/MOCs/论文]] — 论文精读
- [[wiki/MOCs/Transformer 模型]] — Transformer 架构、模型压缩

## 最新摄入

- 2026-08-25：[[wiki/summaries/摘要-2026-08-25-AGxLL_R固定与动态CTA分阶段对照]]（219固定1 CTA vs 211动态CTA，新增[[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]）
- 2026-08-24:[[wiki/summaries/摘要-2026-08-24-Codex对话-合并访存Coalescing]](合并访存,新建 [[wiki/concepts/CUDA与GPU/合并访存 Coalescing]])
- 2026-08-24:[[wiki/summaries/摘要-Bank-Conflict-剪藏合集]](bank conflict 三篇,含来源纠错,更新 [[wiki/concepts/CUDA与GPU/共享内存与 Bank 冲突]])
- 2026-08-24:[[wiki/summaries/摘要-AllReduce-LSA-Multimem性能测试]]、[[wiki/summaries/摘要-DeepEP-V2架构与混合通信]]、[[wiki/summaries/摘要-DeepEP性能测试与参数模型]]
- 2026-08-24:[[wiki/summaries/摘要-2026-08-24-AGxLL_R分阶段计时与8卡实测]](L2/GMEM、分阶段插桩、polling 计数与 8-rank 实测)
- 2026-08-23:[[wiki/summaries/摘要-2026-08-23-Codex对话-DeviceAPI与AGxLLR深读]](Device API 全景、AGxLL_R、LSA/Multimem、共享内存、SIMT/SIMD、H20 规格)
- 2026-08-23:[[wiki/summaries/摘要-NCCL-EP]](NCCL EP 论文,含 [[wiki/concepts/论文/NCCL EP]]、[[wiki/concepts/论文/DeepEP 通信内核]])
- 2026-08-21:[[wiki/summaries/NCCL-RSxLD_AGxST-Kernel-源码流程]]
- 2026-08-21:[[wiki/summaries/AGxLL_R-Kernel-阶段完成时间测量方案]]
- 2026-08-21:[[wiki/summaries/本机-Codex-NCCL与H20工作汇总]]
- 2026-08-21:[[wiki/summaries/vLLM-Custom-AllReduce-多卡通信与拓扑优化]]
- 2026-08-21:[[wiki/summaries/NCCL-Symmetric-Kernel-拆解]]
- 2026-08-21:批量摄入 AI Infra 26 篇文档(详见 `wiki/.ingested.json`)

## 概念卡

概念卡按模块分文件夹存放(`wiki/concepts/<模块>/`):

通信:

- [[wiki/concepts/通信/NCCL]]、[[wiki/concepts/通信/集合通信原语]]、[[wiki/concepts/通信/AllReduce]]、[[wiki/concepts/通信/Ring AllReduce]]
- [[wiki/concepts/通信/NCCL 算法与协议]]、[[wiki/concepts/通信/NCCL 内部机制与拓扑发现]]
- [[wiki/concepts/通信/Custom AllReduce (vLLM)]]、[[wiki/concepts/通信/NVLink SHARP (NVLS)]]、[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
- [[wiki/concepts/通信/PCIe 拓扑与通信性能]]、[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]
- [[wiki/concepts/通信/通信层次与硬件互联]]、[[wiki/concepts/通信/NCCL 代价模型]]、[[wiki/concepts/通信/NCCL 环境变量与调试]]
- [[wiki/concepts/通信/NCCL Device API]]、[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]、[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]、[[wiki/concepts/通信/NCCL 实验能力前置检查]]
- [[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
- [[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]
- [[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]
- [[wiki/concepts/通信/AGxLL_R 内核数据流]]、[[wiki/concepts/通信/LSA 与 Multimem 寻址与同步]]
- [[wiki/concepts/通信/NCCL LL recvReduce polling 计数]]
- [[wiki/concepts/通信/AllReduce LSA 与 Multimem 性能分区]]、[[wiki/concepts/通信/DeepEP ElasticBuffer 与混合通信路径]]、[[wiki/concepts/通信/DeepEP Token Layout 与 Warp Scheduling]]、[[wiki/concepts/通信/DeepEP 性能参数与拐点]]

训练:

- [[wiki/concepts/训练/张量并行]]、[[wiki/concepts/训练/序列并行]]、[[wiki/concepts/训练/数据并行]]、[[wiki/concepts/训练/流水线并行]]、[[wiki/concepts/训练/分布式训练进程组]]
- [[wiki/concepts/训练/激活重计算]]、[[wiki/concepts/训练/计算访存比]]

推理:

- [[wiki/concepts/推理/LLM 推理延迟指标]]、[[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/推理/FlashAttention]]、[[wiki/concepts/推理/Prefill 与 Decode]]
- [[wiki/concepts/论文/NCCL EP]]、[[wiki/concepts/论文/DeepEP 通信内核]](MoE 设备发起通信)

论文(跨模块视图,卡片归入各主题模块):

- [[wiki/concepts/论文/NCCLX 大规模集合通信]]、[[wiki/concepts/论文/GIN 设备发起网络通信]]、[[wiki/concepts/论文/DeepSeek-V3]]、[[wiki/concepts/论文/Mooncake 解耦推理架构]]、[[wiki/concepts/论文/MLA 多头潜在注意力]]、[[wiki/concepts/论文/MTP 多 token 预测]]、[[wiki/concepts/论文/DualPipe 流水线调度]]、[[wiki/concepts/论文/NCCL EP]]、[[wiki/concepts/论文/DeepEP 通信内核]]

CUDA / 基础:

- [[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]、[[wiki/concepts/CUDA与GPU/CUDA 编程要点]]
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]、[[wiki/concepts/CUDA与GPU/H20 与远端 GPU GMEM 延迟]]
- [[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]
- [[wiki/concepts/CUDA与GPU/共享内存与 Bank 冲突]]、[[wiki/concepts/CUDA与GPU/合并访存 Coalescing]]、[[wiki/concepts/CUDA与GPU/SIMT 与 SIMD]]
- [[wiki/concepts/Transformer 模型/Transformer 架构]]、[[wiki/concepts/Transformer 模型/模型量化与剪枝]]

## 标签聚合

- `AI-Infra` — 全部知识库内容
- `通信` — NCCL、AllReduce、拓扑
- `训练` — 分布式训练、Megatron
- `推理` — LLM 推理框架、KV Cache
- `算子` — 计算 / 通信算子
- `CUDA` — CUDA 编程与 GPU 架构
- `论文` — 论文精读
- `模型` — Transformer、量化剪枝

## 待办与知识缺口

- [x] 摄入 AI Infra 26 篇文档(含 8 篇空壳占位,已标记)
- [x] 补 NCCL Device API 概念卡
- [ ] 补 NCCL Copy Engine collectives 概念卡
- [ ] NCCL EP HT 模式性能数据补充(论文发布时未公开,等后续版本)
- [ ] GPI 后端能力/依赖矩阵、GDAKI vs GPI 实测对比
- [ ] 补 ZeRO 数据并行优化概念卡
- [ ] 每周跑一次 Lint 和复习队列

## 复习队列

> 由 Review 操作生成,按 `last_reviewed` 最久优先。
