---
type: knowledge
topic: ai-infra
owner: topic:ai-infra
status: active
sub_area: foundation
confidence: medium
source_ids: [SRC-ai-infra-016, SRC-ai-infra-017, SRC-ai-infra-018, SRC-ai-infra-021]
research_ids: []
created: 2026-08-29
updated: 2026-08-29
---

# AllReduce 低延迟路径：Custom AR 与 Symmetric Kernel

## 定义

小消息 AllReduce 的延迟优化路线：vLLM Custom AllReduce（1-Stage/2-Stage + 拓扑感知）与 NCCL 2.27+ 的 Symmetric Memory + NVLink SHARP（NVLS）Symmetric Kernel。

## 当前理解

- **1-Stage**：数据搬运与同步合一（LL 式"数据即同步"）；**2-Stage**：Reduce-Scatter + All-Gather，把求和与同步拆分、减少同步开销。
- **PCIe 拓扑决定上限**：P2P 直连、PCIe Switch、跨 Switch 带宽竞争差异显著；vLLM 用 `cudaDeviceCanAccessPeer` 等条件决定是否启用 Custom AllReduce。
- **Symmetric Memory**：各卡内存注册成统一编址窗口，同 buffer 跨 rank 偏移一致，kernel 内直接寻址远端。
- **NVLS / multimem**：`multimem.ld_reduce`（load 并归约）、`multimem.st`（store 并多播），把归约/广播下沉到 NVSwitch。
- **收益归因**：NCCL 2.27 小消息延迟降 9 倍是 Symmetric Memory + SHARP + 拓扑算法 + 代价模型共同作用；代价模型 `baseLat + transfer term`（softmin 带宽封顶、softplus 小消息项、2.5% 容忍度选最少 CTA）。
- **Symmetric Kernel 命名**：AG/RS 是算法阶段、LD/ST 是读写远端、LL 是低延迟协议、MC 是多播。

## 证据

- [[SRC-016 NCCL Symmetric Kernel 拆解]]：B300×8 / 4090×4 实测与 kernel 拆解。
- [[SRC-017 vLLM Custom AllReduce]]：1/2-Stage 原理、PCIe 实测、Ping-Pong buffer 优化。
- [[SRC-018 本机 Codex 工作内容摘录]]：AGxLL_R 代价模型、CTA 分片、D0-D4 计时边界。

## 反例 / 争议

- Custom AllReduce 与 NCCL 新路径性能对比随版本变化（Symmetric Memory 后 NCCL 已反超）；NVLS 对 AG/RS 无带宽优势、SHARP 求和会连 flag 一起加（不适合 LL）。

## 不确定性

- 实测绑定具体硬件（H20/B300/4090）、NCCL 版本与拓扑；单机 vs 多机（GIN）结论不同。

## 开放问题

- H20 上 D3/D4（NVLS/Multimem）路径的正式测量尚未完成（容器缺 `fabric-imex-mgmt`）。

## 来源

[[SRC-016 NCCL Symmetric Kernel 拆解]]、[[SRC-017 vLLM Custom AllReduce]]、[[SRC-018 本机 Codex 工作内容摘录]]、[[SRC-021 GPU-Initiated Networking for NCCL]]
