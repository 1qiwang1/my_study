---
title: PD 分离（Prefill-Decode Disaggregation）技术文档
tags: [AI-Infra, 推理, 系统架构, output]
created: 2026-09-07
status: active
sources:
  - wiki/concepts/推理/PD 分离.md
  - wiki/concepts/推理/Prefill 与 Decode.md
  - wiki/concepts/推理/KV Cache.md
  - wiki/concepts/论文/Mooncake 解耦推理架构.md
  - wiki/summaries/摘要-PD分离与AF分离.md
  - raw/笔记同步助手/2026-09-07/PD分离（Prefill‑Decode Disaggregation）技术详细分析.md
  - raw/笔记同步助手/2026-09-07/从 1-3 到 3-1：PD 分离配比选型逻辑分析.md
last_verified: 2026-10-17
---

# PD 分离（Prefill-Decode Disaggregation）技术文档

> 一句话定位：PD 分离是把 LLM 推理的两个阶段——计算密集的 Prefill 与访存密集的 Decode——部署到相互独立的资源池，中间传输 KV Cache，让硬件与负载精准匹配。它**不是切模型权重**，而是一种负载感知的系统架构创新。

## 一、摘要与定位

大模型推理有两个性格完全相反的阶段。Prefill（预填充）一次性处理整段输入 Prompt，是大矩阵乘大矩阵，吃算力；Decode（解码）逐 token 自回归生成，每步只算一个新 token，却要把整套权重和历史 KV 完整读一遍，吃显存带宽。

把两者混在同一批 GPU 上跑，会产生一个致命的互相干扰：一个长输入的 Prefill 长时间占用算力，会让旁边正在 Decode 的请求吐字抖动、尾延迟恶化——这就是**头阻塞（Head-of-Line Blocking）**。PD 分离的解法很直接：物理拆开，Prefill 单独一组节点、Decode 单独一组节点，Prefill 算完后把 KV Cache 通过高速网络交给 Decode 节点接着生成。

关键区分点（避免误读）：

- PD 分离拆分的是**任务执行链路**（谁先算、谁接着生成），模型权重在 Prefill 和 Decode 两侧都**完整加载**。
- 它区别于张量并行 TP（切一层内部矩阵）、流水线并行 PP（切层）、专家并行 EP（切专家），这些才是切参数/权重。

## 二、背景与动机

### 2.1 两阶段的瓶颈根因

用算术强度（Arithmetic Intensity，`AI = FLOPs / 搬运字节数`）可以一句话说清两者的区别（详见 [[Roofline 模型]]、[[Prefill 与 Decode]]）：

- **Prefill 更偏 compute-bound**：输入有大量 token，同一份权重被多行 token 复用，形成大 GEMM，算术强度高，较易提高计算利用率，短输入或小形状不保证达到屋顶。
- **Decode 更偏 memory-bound**：每步只推进 1 个 token，同一份权重这一轮被复用的次数很少，却要读一遍整套权重 + 全部历史 KV，算术强度极低，常偏访存，须由计数器验证，不能外推所有batch/精度。

一个量级估算：70B 模型 FP16 权重约 140GB，H100 HBM 带宽约 3.35TB/s，单请求 Decode 每生成一个 token 至少要读一遍权重 ≈ 140GB ÷ 3.35TB/s ≈ 42ms，吐字速度上限约 24 token/s。此估算仅对整份权重逐步从HBM读取的Dense场景成立，还须检查显存容量；TP/MoE/量化另算。batch影响摊销、step时间和排队，不保证单请求延迟不变。

### 2.2 混合部署的四大痛点

传统架构里 Prefill 和 Decode 跑在同一组 GPU 上，同一套硬件既要扛大矩阵计算、又要扛高频访存，天然矛盾：

1. **头阻塞**：长 Prompt 的 Prefill 计算耗时久，抢占 GPU 资源，阻塞正在进行的 Decode，造成 TPOT 抖动、P99 长尾恶化。
2. **硬件错配**：Prefill 吃算力、Decode 吃带宽，一张卡无法同时对两类负载做到最优；GPU 纸面利用率高，但有效吞吐 Goodput 低，大量算力闲置。
3. **扩缩容耦合**：Prefill 请求暴涨和 Decode 会话并发上涨必须整体扩容，无法针对性扩，成本浪费。
4. **长上下文放大矛盾**：上下文越长 KV Cache 体积越大，Decode 显存压力急剧上升，混合部署下抖动和 OOM 风险显著上升。

## 三、两阶段的资源画像

| 维度 | Prefill | Decode |
| --- | --- | --- |
| 每轮新增 token | 一段 Prompt 的许多 token | 每请求通常 1 个 |
| 典型矩阵形状 | 宽而高的大 GEMM | 窄 GEMM / 矩阵-向量 |
| 权重复用 | 高 | 小批时低，batch 增大后改善 |
| 常见瓶颈 | 大token批GEMM常偏算力，短输入也可受访存/启动影响 | 小batch常偏权重/KV流量，量化、大batch或通信可改变瓶颈 |
| 状态 | 产生KV，交接/缓存完成前管理生命周期 | 消费和追加KV，管理容量与会话生命周期 |
| 核心指标 | TTFT、吞吐 req/s | TPOT、并发数 |
| 扩缩容 | 取决于队列、模型装载、KV交接和调度 | 可以扩缩，需会话路由、KV迁移或排空，并非天生固定 |

> 一句话收束：**D 池决定最大并发，P 池决定上车速度**。

## 四、架构设计

### 4.1 三大组件

- **Prefill 集群（KV 生产者）**：完成输入 Prompt 的前向计算，生成完整每一层的 KV Cache。
- **Decode 集群（KV 消费者）**：拿到 KV Cache 后接管后续全部自回归生成，逐 token 输出。
- **KV 传输 + 调度组件**：把 KV Cache 从 Prefill 节点传到 Decode 节点，并做请求路由、P/D 实例发现、负载感知调度、P/D 配比管理、故障处理、SLO 管控。

### 4.2 完整工作流

1. 用户请求到达网关，路由分发到 Prefill 节点；
2. Prefill 节点完成全部输入的前向计算，生成全层 KV Cache；
3. 通过 RDMA/NVLink 高速网络，把 KV Cache 块传输到目标 Decode 节点（**只传 KV Cache，不传原始 Prompt、不传模型权重**）；
4. Decode 节点拿到 KV，接管后续自回归生成，逐 token 输出给用户；
5. 生成结束后 Decode 节点释放 KV Cache 显存，接收下一轮会话。

> 关键约束：KV Cache 传输延迟必须控制在几十 ms 级别，否则传输开销会直接抵消 PD 分离的收益。

### 4.3 分层架构

1. **硬件层**：Prefill 节点优先高 FP 算力 GPU（侧重 TFLOPS），Decode 节点优先大显存、高带宽 GPU（算力要求更低，可用性价比推理卡）。
2. **推理引擎层**：支持 disaggregated prefill，实现 KV Cache 块管理、BlockTable、零拷贝传输接口（vLLM、SGLang、MindIE、DistServe 均已支持）。
3. **KV 传输层**：RDMA、NVLink、高速以太网；高级方案引入分布式 KV 缓存池（Mooncake），KV 不直接点对点拷贝，而是写入共享池按需拉取。
4. **调度控制平面**：请求网关、PD 调度器，完成路由、服务发现、负载感知调度、配比管理、故障处理、SLO 管控。
5. **业务应用层**：对外兼容标准 OpenAI 接口，上层业务无感知。

## 五、核心挑战与工程难点

PD 分离不是零成本方案，生产落地面临四类问题：

### 5.1 KV Cache 传输开销

KV Cache 体积随上下文长度线性膨胀，上万 token 上下文可达数 GB。普通以太网传输延迟高，会直接拉高 TTFT；生产必须用 RDMA/NVLink。优化手段：

- **分块传输**：把 KV 按块（block）切分，边算边传、与计算重叠。
- **层间预填充**：每算完一层立即异步传输该层 KV（Mooncake 的做法）。
- **分布式 KV 共享池**：写入共享缓存池，Decode 按需拉取，支持会话迁移与复用。
- **前缀缓存复用**：相同前缀的 KV 只算一次、只传一次。
- **KV 压缩 / 量化**：FP8 化或低秩压缩降低传输字节。

### 5.2 调度复杂度

需要同时维护两套集群的负载状态：Prefill 队列长度、Decode 显存占用、KV 缓存池水位，并做负载均衡、会话亲和、故障转移。普通 K8s 原生调度无法直接满足，需要专门 PD 调度组件。

### 5.3 故障域放大

Prefill、传输链路、Decode 任意环节故障，整个会话失败。需要会话重试、KV 缓存备份、故障熔断、降级策略。

### 5.4 资源配比调优

P/D 实例配比不是固定值，业务流量变化（短 prompt 变多 / 长 prompt 暴涨）配比需要动态调整，静态配比容易出现一边空闲、一边打满。

## 六、配比模型（量化核心）

这一节回答 PD 分离最实用的问题：**多少卡给 P、多少卡给 D？** 结论是——配比不是设计参数，而是被你的模型、流量、上下文水位算出来的结果。

### 6.1 六环节性能链

配比要算，先得会算每一侧的性能。这条链有六个环节，前一环的输出就是后一环的输入。

**第 1 环：权重显存**

```text
权重(GB) = 参数量(B) × 精度字节数
```

FP8 就是 1 字节/参数，300B = 300GB。特别注意 MoE：**激活参数只省算力、不省显存**——456B（激活 45B）的模型必须按 456GB 存全量专家，因为路由逐 token 动态选专家，所有专家都得在显存里待命。

**第 2 环：单请求 KV Cache**

```text
单 token KV = 2 × 层数 × KV头数 × head_dim × 精度字节
单请求 KV  = 单 token KV × 上下文水位
```

（DeepSeek-R1/V3 用 MLA，KV 被压成低秩潜变量，需按压缩维度另算，不套此式。）水位取业务上下文分布的 P99——这是整条链里最敏感的变量：取错一倍，后面所有并发、配比全部错一倍。

**第 3 环：Decode 单实例并发（显存约束）**

```text
可用 KV = (单卡显存 × TP − 权重 − TP × 运行时20GB) × 0.85
并发    = 可用 KV ÷ 单请求 KV
```

TP 的顺序不能反：先验权重装得下，再取"装得下"的最小 TP——300B FP8 模型，2 张 141GB 的 H200（282GB）装不下，必须 TP=4 起步。

**第 4 环：Decode TPOT 校验（带宽约束）**

```text
TPOT = 并发 × 单请求 KV ÷ 实例总带宽
```

Decode 每生成一个 token 都要把全部历史 KV 读一遍，并发越高、每步读取量越大、生成越慢。显存"放得下"不代表带宽"扛得住"：

```text
并发上限 = min(显存容量上限, 带宽 SLA 上限)   # 两约束取短板
```

**第 5 环：Prefill 吞吐（算力约束）**

```text
单请求 FLOPs = 2 × 参数量 × prompt 长度
耗时        = FLOPs ÷ (TP × 单卡算力 × MFU)
```

P 侧 TP 由 TTFT 目标决定，卡越多算得越快——和 D 侧"TP 能小就小"方向相反，这也是两池必须分开的微观原因。

**第 6 环：配比校验（Little's Law）**

```text
D 池并发 = P 池供给速率 × 停留时长
停留时长 = 生成 token 数 × TPOT
```

请求在 D 池"赖"得越久，维持同样并发所需的 P 供给速率就越小。

### 6.2 配比公式

把 P、D 两侧都换算成"每卡每秒生产多少 token"，配比就现形了：

```text
P 侧每卡产能 = 单卡有效算力 ÷ (2 × 参数量)        # 每秒能 prefill 多少 token
D 侧每卡产能 = 单卡带宽 ÷ 单请求平均 KV            # 每秒能支撑多少输出 token

P:D 卡数比 = (D每卡产能 ÷ P每卡产能) × (输入长度 ÷ 输出长度)
```

代入 H200 + 300B 级 FP8 模型、8K 水位：P 每卡约 1,300 prefill token/s，D 每卡约 3,750 输出 token/s，于是 `P:D ≈ 2.8 × (输入÷输出)`。

读这条曲线的三个要点：

1. **输入相对输出越长，P 占比越高**。长文摘要（16K:1K）P 占 98%，长写作（1K:8K）P 只占 26%——同一个模型，配比可以从 45:1 滑到 1:2.7。
2. **大模型 P 偏重，小模型 D 偏重**。300B 模型 Prefill 每 token 要 600 GFLOPs，算力被拉紧；7B 只要 14 GFLOPs，P 侧轻松，瓶颈转移到 D 的 KV。
3. **水位通过 KV 直接移动曲线**。上下文水位翻倍，D 每卡产能减半，同样流量需要双倍 D 卡。

### 6.3 案例：为什么 1:3 和 2.2:1 都对

业界有两个看起来完全相反的摆法，其实都是各自流量的正确答案：

- **SGLang 社区 96×H100 部署 DeepSeek-R1，3P:9D（P:D=1:3）**：R1 是思维链模型，输出动辄几千 token，S_out 极大 → 曲线左端，D 占 75%。
- **512 卡 H200 方案，352P:160D（P:D≈2.2:1）**：均衡偏长生成场景，落在曲线中段，P 占 69%。

所以"有没有建议配比"的正确回答是：**没有固定值，但有公式和区间**——300B 级模型、通用对话场景，按 P:D = 2:1 ~ 4:1 起步规划；思维链、Agent 等长输出场景降到 1:1 附近；摘要类长输入场景上到 8:1。再用实测流量代入公式校准，偏差不会超过一倍。

### 6.4 五步操作法 + 避坑清单

1. **画像流量**：统计输入长度、输出长度、上下文水位（P99）、峰值到达速率——最值得花时间的环节。
2. **定 D**：按第 2/3 环公式算单实例并发（先验权重装得下），SLA 并发 ÷ 单实例并发 = D 实例数，这部分雷打不动。
3. **定 P**：按第 5 环算单请求 Prefill 耗时定 TP，峰值速率 ÷ 单实例吞吐 = P maxReplicas，这部分弹性伸缩。
4. **校验配比**：P 峰值吞吐 × 平均停留时长 ≥ D 目标并发，再对照公式。
5. **留余量**：所有数字打 30%-50% 富裕，并让一部分卡处于两池之间可调配。

避坑：权重 = 参数 × 精度字节（FP8 就是 1 字节）；MoE 按总参数存；KV 从架构公式推、不抄现成数；水位按业务 P99；TP 先验装得下再定；显存、带宽双约束都要过；D 池不做弹性；配比不抄别人、按自己的流量算。

## 七、代表系统对比

| 系统 | 定位 | KV 传输 | 调度 / 特点 | 成熟度 |
| --- | --- | --- | --- | --- |
| DistServe | 学术原型（OSDI 2024） | 点对点 | 提出 Goodput（满足延迟 SLO 的有效吞吐）优先 | 原型 |
| Splitwise | 学术前身（2024，微软） | 点对点 | 首次系统性拆 Prefill/Decode + prompt/completion 相位 | 原型 |
| Mooncake | 生产标杆（FAST 2025，Kimi） | 分布式 KV 池（DRAM/SSD） | KVCache 中心、拓扑感知路由、百万级长上下文 | 生产 |
| vLLM | 开源引擎 | 点对点（NIXL connector） | disaggregated prefill 原生支持 | 中小规模成熟 |
| NVIDIA Dynamo | 官方调度框架 | NIXL RDMA + KV 感知路由 | Planner 动态配比、KV-aware 路由、GB200 NVL72 | 生产 |
| 华为 MindIE / CANN | 昇腾生态 | — | 国产算力 PD 部署 | 生产 |
| 字节 AIBrix | 云原生（K8s） | — | 云原生编排 PD 分离 | 生产 |

**NVIDIA Dynamo 的 KV 传输流程**（代表 RDMA 零拷贝路径）：请求先路由到 Decode worker → 选 Prefill worker（round-robin 或 KV-aware）→ 同时发给两侧 → Prefill 用 RDMA 把 KV 直接写进 Decode 的 GPU 显存（Decode 轮询等待完成）→ Prefill 确认后释放传输元数据 → Decode 开始生成。RDMA 连接一次性建立、跨请求复用，CPU 参与极少。

## 八、适用与不适用场景

**适合 PD 分离**：

- 在线大模型服务、Chat 类业务（并发会话大、长短 Prompt 混合）
- 超长上下文（文档解析、知识库问答、Agent 长任务，8K~1M）
- 流量潮汐明显（白天并发暴涨、晚间长 Prompt 批量）
- 硬件异构混合集群（多代际 GPU/NPU 混用）
- Agent 多轮工具调用、会话可迁移场景

**不适合 / 收益有限**：

- 纯批量离线推理（全是长 Prompt、生成 token 短、几乎无 Decode 并发）
- 小规模部署（几卡以内，架构复杂度大于性能收益）
- 无 RDMA 高速网络环境（KV 传输延迟过高，抵消收益）

> 一条公道话：2026 年有论文《Revisiting Disaggregated LLM Serving》专门提醒，PD 分离的收益取决于负载形态、SLO 设置和集群配置，负载简单、规模不大时混部 + 连续批处理就够了。

## 九、未来演进

### 9.1 动态 PD 混合 / DOPD

不完全物理硬隔离，部分 GPU 可动态切换 Prefill/Decode 角色，应对流量剧烈波动。2026 年的 DOPD（Dynamic PD-Disaggregation）正是朝"按负载动态求解 P/D 配比"演进。

### 9.2 Prefill Deflection（Kairos）

2026 年的 Kairos（arXiv:2607.02043）发现一个新不对称：突发、重尾负载下 Prefill 节点饱和、Decode 节点算力闲置。在 2P2D 的 A100 集群上，Prefill 执行只占 P95 TTFT 的 2-23%，排队和跨节点 KV 传输占了其余。解法是让 Decode 节点把部分请求的 Prefill 当 chunked-prefill 步骤、穿插进正在进行的 Decode batch，在 Decode 侧就地算完 Prefill，从而**消除跨节点 KV 传输**。在 vLLM + DeepSeek-V2-Lite 上，P95 TTFT 最高降 81%、SLO 达标率最高提升 79%，路由开销亚毫秒级。

### 9.3 跨集群广域 PD（PDD）

利用广域以太网调度多地异构算力，打破单机房边界（无问芯穹 PDD 的 P-RLD-MD 三级接力是代表）。

### 9.4 向 AF 分离深化

PD 按阶段切，下一步切到算子粒度：Decode 内部 Attention（读 KV，memory-bound）和 FFN/Expert（大矩阵乘，compute-bound）再拆一刀，即 [[AF 分离]]。分离式架构正在从"分阶段"走向"分算子"。

## 十、总结与选型建议

PD 分离本质是**负载感知的推理系统架构创新**，不是模型算法优化。它通过解耦计算密集的 Prefill 与访存密集的 Decode，实现硬件、负载、业务三者匹配，是长上下文大模型、大规模在线服务、Agent 基础设施的关键底座。

核心结论：

1. **动机**：Prefill compute-bound、Decode memory-bound，混部导致头阻塞与硬件错配。
2. **架构**：Prefill 池 + Decode 池 + KV 传输 + 调度，只传 KV 不传权重。
3. **配比**：`P:D ≈ (产D/产P) × (输入/输出)`，被流量算出来、不是设计出来。
4. **代价**：KV 传输开销、调度复杂度、故障域放大、配比调优——有明确的网络与运维成本。
5. **判断**：规模不到别碰，先把连续批处理和 KV 管理做扎实（性价比最高），再根据模型结构和 SLO 决定要不要上分离架构。

## 来源追溯

**知识库**：[[PD 分离]]、[[Prefill 与 Decode]]、[[wiki/concepts/推理/KV Cache]]、[[Mooncake 解耦推理架构]]、[[AF 分离]]、[[Roofline 模型]]、[[NUMA 与 NUMA 亲和性]]、[[摘要-PD分离与AF分离]]。

**原始资料**：`raw/笔记同步助手/2026-09-07/PD分离（Prefill‑Decode Disaggregation）技术详细分析.md`、`raw/笔记同步助手/2026-09-07/从 1-3 到 3-1：PD 分离配比选型逻辑分析.md`、`raw/笔记同步助手/2026-09-07/一文讲透大模型并行推理架构.md`。

**网络来源**：DistServe（OSDI 2024）、Splitwise（2024）、Mooncake（FAST 2025）、NVIDIA Dynamo 文档（SGLang Disaggregation / NIXL）、Kairos（arXiv:2607.02043，2026）、DOPD（2026）、Revisiting Disaggregated LLM Serving（2026）。

> 适用边界与依据：[[wiki/concepts/推理/Prefill 与 Decode]]与 [[wiki/concepts/算子/Roofline 模型]]，需注明batch、形状、精度和计时范围；原始资料保留其来源身份。
