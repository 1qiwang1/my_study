---
title: Kairos（Prefill Deflection）论文深度分析
tags: [AI-Infra, 推理, 系统架构, 论文, output]
created: 2026-09-07
status: active
sources:
  - https://arxiv.org/abs/2607.02043
  - wiki/concepts/推理/PD 分离.md
  - wiki/concepts/推理/Prefill 与 Decode.md
  - wiki/concepts/推理/KV Cache.md
  - output/技术报告/PD分离-Prefill-Decode-Disaggregation-技术文档.md
---

# Kairos（Prefill Deflection）论文深度分析

> **论文**：Towards Load-Aware Prefill Deflection for Disaggregated LLM Serving
> **作者**：Shrikara Arun, Anjaly Parayil, Srikant Bharadwaj, Renee St. Amant, Victor Rühle（Microsoft Research）
> **链接**：[arXiv:2607.02043](https://arxiv.org/abs/2607.02043)（cs.DC / cs.AI，2026-07-02）
> **系统名**：Kairos

## 一、一句话定位

Kairos 是一套面向 **PD 分离推理**的**主动式、负载感知的 Prefill 偏转（deflection）调度器**：它把本该发往 Prefill 节点的请求，在"划算且不违约"时改派到算力闲置的 Decode 节点上，用 chunked prefill 就地算完 Prefill，从而**消除跨节点 KV Cache 传输**，显著压低尾延迟。

## 二、背景与动机：PD 分离制造了一个新不对称

[[PD 分离]] 把 Prefill 和 Decode 拆到不同 GPU 池，解决了两阶段互相干扰（头阻塞、硬件错配）的问题。但 Kairos 指出，这种分离**本身又制造了一个新的不对称**：

- **Prefill 节点在突发、重尾负载下饱和**：因为 Prefill 是 compute-bound，大量长 Prompt 会把 Prefill 节点的算力打满。
- **Decode 节点算力闲置**：Decode 是 memory-bound（每步读整套权重 + 全部历史 KV），SM 大部分时间在等数据，算力大量空闲。

这是 [[Roofline 模型]] 视角的直接推论：Prefill 高算术强度、顶算力线；Decode 低算术强度、趴在带宽斜坡上。分离式架构把这个"算力/带宽"的差异，物理固化成了"算力池"和"带宽池"，于是负载一抖，一边打满、一边闲着。

## 三、关键实证发现：TTFT 的元凶不是 Prefill 计算

论文在 2 个 Prefill 节点 + 2 个 Decode 节点的 A100 集群（2P2D）上做了一个测量研究，得到全文最重要的反直觉结论：

> **Prefill 执行本身只占 P95 TTFT 的 2–23%，排队和跨节点 GPU-GPU KV Cache 传输占了其余 77–98%。**

同时观测到：

- Prefill 节点 SM 利用率高达 **84%**（饱和、长队）；
- Decode 节点 SM 利用率低至 **7.5%**（严重闲置）。

这个发现直接推翻了"PD 分离的瓶颈是 Prefill 算不动"的直觉。真正的长尾延迟来源是两件**非计算**的事：

1. **Prefill 节点排队**（队列堆积）；
2. **跨节点 KV Cache 传输**（Prefill 算完后要经网络把 KV 送到 Decode 节点，且这段传输在 TTFT 关键路径上）。

因此，Kairos 的立足点不是"加更多 Prefill 算力"，而是"把闲置的 Decode 算力拿过来消化 Prefill，同时绕开 KV 传输"。

## 四、核心机制：compute slack + chunked prefill + 就地计算

### 4.1 Decode 节点的"计算空闲（compute slack）"

Decode 每步是 memory-bound，GPU 的 Tensor Core / SM 在等 HBM 把权重和 KV 搬进来，这段时间可以拿来干别的活。这就是可被回收的"计算空闲"。

### 4.2 chunked prefill（借自 Sarathi-Serve）

把一段长 Prefill 拆成若干个小的 chunk，穿插进正在进行的 Decode batch 里执行，而不是一次性算完。微基准显示：往 Decode batch 里注入 `χ=512` 个 token 的 Prefill chunk，对单步延迟的影响很小。而当前系统 P50 TBT 约 50ms，SLO 上限可到 70ms（甚至 30ms），存在明确的"安全余量（headroom）"。

### 4.3 就地计算，消除 KV 传输

这是 Kairos 最巧妙的一点：被 deflected 的请求，其 Prefill 是在 **Decode 节点本地**算的，所以 KV Cache 本来就在要生成的那台机器上，**不需要跨节点传输**。前面第三节已经证明 KV 传输是长尾的大头，就地算就把它直接砍掉了。

## 五、系统架构与调度流程

Kairos 以一个 **Deflection Dispatcher** 挂在 Prefill 侧调度器里，通过心跳（每 100ms）维护全局负载视图（各节点等待的 Prefill token 数、当前 Decode batch 大小等）。

每个新请求 `r` 到达时，dispatcher 比较两条路径：

- **Prefill 路径**：发到负载最低的 Prefill 节点 → 排队 → Prefill → 跨节点传 KV → Decode 节点生成。
- **Deflection 路径**：直接改派到某个 Decode 节点 → 用 chunked prefill 与在途 Decode 交替执行 → 本地已就绪 KV → 直接生成。

系统选择"估算 TTFT 更小、且不违反在途请求 TBT SLO"的那条路径。

## 六、决策算法（时间感知，逐请求判定）

### 6.1 Prefill 侧 TTFT 估计

```text
TTFT_pf = T_wait + T_exec
```

`T_wait` 是 Prefill 节点的估算排队延迟，`T_exec` 是执行时间 + KV 传输开销。

### 6.2 Decode 侧安全 chunk 调度

对每个 Decode 节点 `n`，搜索一个 **TBT 安全的 chunk 调度** `X*`（一串 chunk 大小，在连续 step 里执行）。对每一步，混合 batch（Decode token + Prefill chunk `χ`）的延迟 `T_step` 必须满足：

```text
T_step ≤ SLO_TBT
```

找到安全调度后，估算 Decode 侧 TTFT：

```text
TTFT_dec = Σ T_step,i   （i=1..k 个 chunk step 之和）
```

### 6.3 偏转条件

只有当一个请求在 Decode 侧有显著延迟优势、且仍在全局 TTFT SLO 内时，才偏转到最优 Decode 节点 `n*`：

```text
TTFT_dec ≤ α × TTFT_pf      （α ≈ 1.3，为估计误差留余量）
```

`α` 是一个可调参数，用来给估计误差兜底（防止高估 Decode 侧收益而错误偏转）。

## 七、延迟建模：用线性回归做亚毫秒决策

为了让 dispatcher 在 **< 1ms** 内做出逐请求决策，Kairos 不用复杂模拟，而是用**部署时训练的线性回归模型**估计混合 batch 延迟：

```text
T_step = f(B_dec, KV_total, χ)
```

三个自变量：Decode batch 大小 `B_dec`、KV Cache 总 token 数 `KV_total`、Prefill chunk 大小 `χ`。测试中该模型 **MAPE < 10%**，精度足以支撑安全调度。

## 八、评估与结果

在 vLLM + DeepSeek-V2-Lite 上，用生产风格突发 trace 对比三类基线：DistServe、Splitwise（分离式）、TaiChi（聚合/统一式，arXiv:2508.01989）。

| 指标 | 结果 |
| --- | --- |
| P95 TTFT 降幅 | 最高 **81%** |
| SLO 达标率提升 | 最高 **79%** |
| 可持续吞吐 | 比基线高 **28.5%** 的请求率下仍保持 100% SLO 达标 |
| TBT 违约 | **零**（deflacted 请求未拖慢在途生成） |
| 路由开销 | 每请求 **亚毫秒级** |

另一个值得注意的行为是**自调节**：当 Decode 节点自身负载上升、可用 slack 减少时，Kairos 会自然地减少偏转数量，退回 Prefill 池——不需要人工调参。

## 九、与相关工作的关系

| 工作 | 年份/出处 | 与 Kairos 的关系 |
| --- | --- | --- |
| DistServe | OSDI 2024 | PD 分离的奠基工作，提出 Goodput；Kairos 的直接动机来源与基线 |
| Splitwise | ISCA 2024 | 相位拆分（prefill/decode + prompt/completion）；Kairos 挑战其核心假设 |
| Sarathi-Serve | OSDI 2024 | 提出 **chunked prefill**，Kairos 借用的核心机制 |
| TaiChi | arXiv:2508.01989 | 聚合/分离统一；作为"动态全局配置"的对照基线 |

关键区分：TaiChi 做的是**全局集群配置**层面的聚合/分离切换，而 Kairos 做的是**逐请求、时间感知**的在分离式框架内的偏转，两者粒度不同。

## 十、批判性分析

### 10.1 值得肯定的地方

1. **洞察锐利**：用实测把"Prefill 计算只占 TTFT 2-23%"这个反直觉事实量化出来，把优化目标从"加算力"正确转向"砍排队 + 砍 KV 传输"。
2. **机制优雅**：chunked prefill + 就地计算，一次动作同时解决两个问题（利用空闲算力 + 消除 KV 传输）。
3. **安全自调节**：TBT 安全约束 + `α` 余量 + 随负载自然回退，工程上可落地、不易翻车。
4. **开销可控**：亚毫秒路由 + 线性回归模型，适合在线生产。

### 10.2 局限与风险

1. **延迟模型 MAPE 最高 10%**：边缘情况下可能低估 Decode 侧延迟，导致误偏转、违反 TBT（论文自己承认）。
2. **集中式 dispatcher 瓶颈**：在极高请求率下，单一 dispatcher 可能成为新瓶颈，需分片/分布式化。
3. **KV 驻留未建模**：deflection 到 Decode 节点后，前缀缓存/KV 复用的收益与命中率没有被充分纳入 TTFT 估计，cached-prefix 场景可能估不准。
4. **`α=1.3` 是启发式**：缺乏理论保证，需按部署环境重调。
5. **适用边界**：依赖"Decode 有足够 compute slack"，在 Decode 本身已经高并发（带宽吃满、slack 少）时收益会显著收窄——论文自己也观察到这一点。

### 10.3 与知识库的连接

- 它正面回答了 [[Prefill 与 Decode]] 卡里遗留的待深挖项「Chunked Prefill 与连续批处理的结合」。
- 它是 [[PD 分离]] 技术文档第 9.2 节"未来演进"的深化，本质属于"动态 P/D 混合"这一类（打破 P/D 静态边界）。
- 与 [[Mooncake 解耦推理架构]] 的拓扑感知路由形成对照：Mooncake 优化"把 KV 传得更聪明"，Kairos 优化"干脆不传（就地算）"，两条路线互补而非互斥。
- 其 compute slack 的判定可追溯到 [[Roofline 模型]]（Decode memory-bound → SM 空闲）。

## 十一、待深挖 / 后续方向

- **前缀缓存 + deflection 的交互**：deflection 到 Decode 节点会不会破坏前缀缓存的局部性，是论文自己列出的未来工作。
- **分布式 dispatcher**：消除集中式单点瓶颈。
- **与 AF 分离的叠加**：如果 Decode 内部的 Attention/FFN 已经分离（[[AF 分离]]），"compute slack"的定义和位置会变，deflection 的落点需要重新设计。
- **更优调度策略**：论文目前是 FIFO + 偏转，未来可探索 prefix-aware、priority-based 的偏转。

## 十二、来源追溯

- 论文正文：[arXiv:2607.02043](https://arxiv.org/abs/2607.02043)（摘要 + HTML 完整版，含方法、公式、评估）
- 知识库：[[PD 分离]]、[[Prefill 与 Decode]]、[[wiki/concepts/推理/KV Cache]]、[[Roofline 模型]]、[[Mooncake 解耦推理架构]]、[[AF 分离]]
- 相关产出：[[PD分离-Prefill-Decode-Disaggregation-技术文档]]
