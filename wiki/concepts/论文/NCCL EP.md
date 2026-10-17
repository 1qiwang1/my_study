---
title: NCCL EP
tags: [AI-Infra, 通信, 推理, 论文]
aliases: [NCCL Expert Parallel API, ncclEpDispatch, ncclEpCombine]
status: active
last_reviewed: 2026-09-21
sources:
  - raw/clippings/NCCL EP Towards a Unified Expert Parallel Communication API for NCCL.md
  - raw/PDFs/2603.13606v3.pdf
  - https://arxiv.org/abs/2603.13606
---

# NCCL EP(统一专家并行通信 API)

一句话定义:基于 NCCL Device API 从零构建的 MoE 通信库,用统一的 `ncclEpDispatch`/`ncclEpCombine` 原语同时覆盖低延迟 decode(LL)与高吞吐训练/prefill(HT)两种场景,把设备发起通信能力收编进 NCCL 生态。

## 核心要点

- **定位**:不是 NCCL 的替代品(对比 Meta NCCLX),也不是 NCCL 之外的独立栈(对比 DeepEP/NVSHMEM),而是 NCCL 生态内的 MoE 通信扩展
- **统一 API**:C 与 Python(ctypes)双接口;`ncclEpDispatch`(送 token 到专家)、`ncclEpCombine`(按 gate 权重归约回原 token)、`ncclEpComplete`(配合 `send_only=1` 的分段执行)、`ncclEpHandleGetNumRecvTokens`(HT 精确分配缓冲)
- **两层资源管理**:
  - `ncclEpGroup`:长生命周期,集体创建,持有算法模式、通信缓冲、全部对端 QP;可选 allocator 回调接入自定义内存池
  - `ncclEpHandle`:每次 forward 一个,持有路由状态;训练时 forward/backward 复用同一 handle
- **LL 模式**(decode,1–128 token):全 N×N mesh 直连,延迟优先;同 NVLink 域用 LSA load/store,跨节点用 GIN RDMA;双缓冲 + 分段执行实现 dispatch/combine 与专家计算重叠;输出 3D expert-major 布局直接喂 grouped GEMM
- **HT 模式**(训练/prefill,4096+ token):带宽优先;节点内 NVLink/TMA 聚合 token → 跨节点 RDMA → 目的节点 NVLink 分发;warp-specialized 持久化 kernel 占少数 SM,其余 SM 留给计算重叠;输出 2D 拼接 + 每专家 token 计数
- **实现基础**:全部用 NCCL Device API(LSA/GIN/Multimem),CPU 不在数据路径;计数器协调用 store-release/load-acquire(NVLink)或 `ncclGin_SignalAdd`(RDMA)
- **LL 内存优化**:消息头带路由信息、按目标 rank 发送、combine 缓存 (token, top-k 序号)→专家 映射,缓冲从 O(E·B·P) 降到 O(N·B·P)+O(B·K·P),典型配置约 14×
- **框架集成**:Megatron-LM v0.12 Flex 插件(HT)、vLLM v0.10 All2All 后端(两种模式);buffer 抽象层屏蔽底层设备操作
- **性能**:LL dispatch 多节点持平/反超 DeepEP(8 节点最优),combine 落后 5–12% 后追平;vLLM 端到端吞吐/ITL 落后 DeepEP 约 7–10%;注意对比口径(NCCL EP 为主机侧 C API 时间,含 launch 开销)

## 图示

![[Assets/NCCL-EP-架构.svg]]

*NCCL EP 总览:统一 API → LL/HT 双模式 → NCCL Device API → NVLink/RDMA(自绘)*

![[Assets/NCCL-EP-内存优化.svg]]

*LL 缓冲布局优化:DeepEP 每专家预留 B 槽 vs NCCL EP 按 rank 分桶 + 路由缓存寻址(自绘)*

## 与其他概念的关系

- 场景:[[MoE 通信]](dispatch/combine 语义与选型)
- 实现基础:[[NCCL Device API]]、[[GIN 设备发起网络通信]](LSA/GIN/Multimem)
- 内核来源:[[DeepEP 通信内核]](LL 设计)、Hybrid-EP(HT 设计,无独立卡)
- 阶段划分:[[Prefill 与 Decode]](LL↔decode、HT↔prefill)
- 模型场景:[[DeepSeek-V3]](DeepEP 优化对象与 7168 hidden 示例)
- 生态对比:[[NCCLX 大规模集合通信]](NCCL 替代品 vs NCCL 扩展)
- 全文精读:[[NCCL-EP-论文精读-2026-09-21]](2026-09-21 全文精读,含论文原图 8 张、表 7 个、公式 3 个)

## 应用/示例

```text
// 训练(HT):handle 在 forward/backward 间复用
ncclEpCreateGroup(&group, comm, &config, stream);
for (int l = 0; l < L; ++l) {
    topk = route(tokens);
    ncclEpCreateHandle(&ep[l], group, topk);
    ncclEpDispatch(ep[l], tokens, exp_in, ...);
    expert_ffn_forward(exp_in, exp_out);
    ncclEpCombine(ep[l], exp_out, tok_upd, ...);
}
// backward 复用 ep[l],最后 ncclEpHandleDestroy

// 推理(LL):send_only 分段执行,流水化多个微批次
ncclEpDispatch(ep[0], tokens[0], exp_in[0], ..., /*send_only=*/1, stream);
ncclEpDispatch(ep[1], tokens[1], exp_in[1], ..., /*send_only=*/1, stream);
ncclEpComplete(ep[0], NULL, stream);
expert_ffn_forward(exp_in[0], exp_out[0]);
ncclEpCombine(ep[0], exp_out[0], tok_upd[0], ...);
```

## 待深挖(知识缺口)

- HT 模式多节点性能数据与 Megatron 训练基准(论文发布时未公开)
- LL combine 落后 DeepEP 5–12% 的具体原因与优化进展
- 纯 NVLink 域内 / 纯 RDMA 路径(论文当前仅支持混合路径)
- 模式自动检测(论文列为未来工作)
