---
type: knowledge
topic: ai-infra
owner: topic:ai-infra
status: active
sub_area: inference
confidence: medium
source_ids: [SRC-ai-infra-013, SRC-ai-infra-020]
research_ids: []
created: 2026-08-29
updated: 2026-08-29
---

# MoE 通信：All-to-All 与 AG/RS

## 定义

MoE 专家并行（EP）中 dispatch/combine 的两种数据布局路线：All-to-All（按 router 结果精准搬运 token）与 All-Gather/Reduce-Scatter（先共享 token 视野、本地筛选、按 token 归约）。

## 当前理解

- **All-to-All**：token 分桶后精准发往目标专家 rank，Top-K 小、EP 大、路由稀疏时最省字节；代价是不规则通信、负载不均、跨节点多对多昂贵。
- **AG/RS**：All-Gather 让每卡看到完整 token 视野再本地筛选，Reduce-Scatter 把专家贡献求和与返回 owner 合并成一个 collective；通信形状规则，但 EP 越大广播越贵。
- **比较的核心不是 collective 数量**，而是 tensor 布局、token 复制份数、负载均匀性与通信计算重叠。
- **工程细节**：token permutation、capacity padding、expert load balancing、低精度 dispatch、反向传播中的反向 collective，性能差异可能超过理论公式。
- **实例**：DeepEP（DeepSeek 生态）与 GIN（NCCL Device API）都在优化 MoE 通信路径。

## 证据

- [[SRC-013 DeepEP 推理框架（MoE 通信）]]、[[SRC-020 DeepSeek-V3 Technical Report]]（MoE 架构与 DualPipe）。

## 反例 / 争议

- "All-to-All 才是 MoE 通信"、"AG 一定更慢"、"一个 vs 两个 collective"都是常见误解；真实选型依赖拓扑与实现。

## 不确定性

- 最优路线随 Top-K、EP 规模、网络拓扑与 kernel 实现变化，需实测。

## 开放问题

- 在单机 NVLink vs 跨机 RDMA 下，H20 集群 MoE 推理的 dispatch/combine 选型基准？

## 来源

[[SRC-013 DeepEP 推理框架（MoE 通信）]]、[[SRC-020 DeepSeek-V3 Technical Report]]
