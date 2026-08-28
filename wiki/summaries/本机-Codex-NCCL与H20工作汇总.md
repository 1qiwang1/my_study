---
title: 摘要 — 本机 Codex 的 NCCL 与 H20 工作
tags: [AI-Infra, 通信, CUDA, 摘要]
source: raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
ingested: 2026-08-21
---

# 本机 Codex 的 NCCL 与 H20 工作汇总

## 核心结论

- 历史工作已经形成从 `ncclAllReduce` host enqueue、planner/tuner、GPU work 与 CPU proxy，到 Ring/Tree/NVLS/GIN primitives 和 stream completion 的源码链。
- Device API 的价值是让 LSA、Multimem、GIN 和 reduce/copy 成为模型 kernel 可编排的通信构件；收益要通过融合、流水和端到端 TTFT/TPOT/P99/吞吐验证。
- nccl-tests D0 与 D1-D4 不属于同一调度路径：D0 走 NCCL API/planner，D1-D4 是测试程序直接实现的 Device API kernel。
- H20 研究必须严格区分直接测量、H800/Hopper 代理数据和工程估计；拓扑/Fabric 状态不等于 CUDA P2P 可用。
- CUDA Event 是 whole-kernel/stream 边界的权威计时之一；`%globaltimer` 单线程阶段采样和 NCU replay 时间只能作为诊断证据。
- D3/D4 曾因容器缺少 Fabric IMEX 暴露而被阻塞；这不是已完成基准，也不能通过普通容器内重编译解决。

## 沉淀出的概念卡

- [[wiki/concepts/通信/NCCL Device API]]
- [[wiki/concepts/通信/NCCL AllReduce 源码执行链]]
- [[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]
- [[wiki/concepts/通信/NCCL 实验能力前置检查]]
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
- [[wiki/concepts/CUDA与GPU/H20 与远端 GPU GMEM 延迟]]

## 边界

- 本摘要是历史工作的导航，不取代原始日志、源码 revision 或重新测量。
- 集群状态、容器能力和软件版本均可能变化；运行结论必须 live verify。

