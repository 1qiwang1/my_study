---
title: "摘要 — NCCL EP: Towards a Unified Expert Parallel Communication API for NCCL"
tags: [AI-Infra, 通信, 论文, 摘要]
source: raw/clippings/NCCL EP Towards a Unified Expert Parallel Communication API for NCCL.md
ingested: 2026-08-23
---

# 摘要:NCCL EP — 基于 NCCL Device API 的统一 MoE 通信库

## 一句话总结

NVIDIA 用 NCCL Device API 从零构建 MoE 通信库,以统一原语 `ncclEpDispatch`/`ncclEpCombine` 覆盖推理 decode(LL 模式)与训练/prefill(HT 模式),把 DeepEP、Hybrid-EP 的内核收编进 NCCL 生态。

## 核心要点

- **动机**:MoE 通信(动态路由、不规则消息、负载不均)与标准 AllToAll 不匹配;DeepEP/Hybrid-EP 等设备发起通信库性能好但生态碎片化、依赖 NVSHMEM/IBGDA、LL/HT 各一套 API
- **设计**:统一 API + 两层资源管理(Group 长生命周期缓冲/QP;Handle 每次 forward 路由状态)+ C/Python 双接口 + `ncclNDTensor_t` 张量抽象(语义标签、FP8 scales)
- **LL 模式**(decode,1–128 token):全 N×N mesh 直连,NVLink 域内 LSA + 跨节点 GIN RDMA;双缓冲与 `send_only` 分段执行重叠 dispatch/combine;内核源自 DeepEP
- **LL 内存优化**(论文亮点):消息头携带路由信息、按目标 rank 发送、combine 用 `idx(t,k)=t·K+k` 缓存寻址,缓冲从 O(E·B·P) 降到 O(N·B·P)+O(B·K·P),N=64/E=512/K=8 时约 **14×**
- **HT 模式**(训练/prefill,4096+ token):层次化通信,节点内 NVLink/TMA 聚合后再跨节点 RDMA;warp-specialized 持久化 kernel,4–16 SM 跑满带宽;内核源自 Hybrid-EP,IBGDA 换成 NCCL GIN
- **框架集成**:Megatron-LM v0.12 Flex 插件(训练)、vLLM v0.10 All2All 后端(推理);统一 buffer 抽象层
- **评测**:LL dispatch 2–8 节点持平/反超 DeepEP(8 节点优势明显,单节点 -4%);combine 1–4 节点落后 5–12%、8 节点追平;vLLM 端到端落后 DeepEP(NVSHMEM)7–10% 吞吐、7–9% ITL
- **局限**:HT 模式无性能数据(优化中);LL 目前仅支持混合 NVLink+RDMA 路径;combine 差距原因在调查;API 仍为实验性

## 产出概念卡

- [[NCCL EP]]
- [[DeepEP 通信内核]]

## 论文元信息

- arXiv:2603.13606v3(2026-04-02 修订);NVIDIA 团队 18 人
- 13 页、8 图、7 表;EOS H100 集群评测
