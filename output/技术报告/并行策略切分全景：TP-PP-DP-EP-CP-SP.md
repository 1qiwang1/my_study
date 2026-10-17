---
title: 并行策略切分全景：TP / PP / DP / EP / CP / SP
tags: [AI-Infra, 训练, 推理, 并行, output]
created: 2026-09-07
status: active
sources:
  - wiki/concepts/训练/张量并行.md
  - wiki/concepts/训练/流水线并行.md
  - wiki/concepts/训练/数据并行.md
  - wiki/concepts/训练/专家并行 EP.md
  - wiki/concepts/训练/上下文并行 CP.md
  - wiki/concepts/训练/序列并行.md
  - wiki/concepts/推理/MoE 通信.md
last_verified: 2026-10-17
---

# 并行策略切分全景：TP / PP / DP / EP / CP / SP

> 一句话：所有"并行策略"本质都是**选一个维度来切**——TP 切矩阵/head、PP 切层、DP 切请求、EP 切专家、CP 切序列、SP 切序列里的 element-wise 区域。判断一个策略该不该用，就是判断"瓶颈在哪个维度，就切哪个维度"。

## 一、先建立统一坐标系

大模型多卡部署需要并行的原因只有三个：**装不下**（单卡放不下权重/KV）、**不够快**（单请求延迟不达标）、**不够省**（吞吐上不去）。六种主流并行各切一个维度：

| 策略 | 全称 | 切分对象 | 主要解决问题 | 通信原语 |
| --- | --- | --- | --- | --- |
| TP | Tensor Parallel | 一层内部的矩阵 / Attention head | 单层太宽、模型放不下 | AllReduce / AllGather |
| PP | Pipeline Parallel | Transformer 层（深度） | 模型跨节点放置 | 层间激活（P2P） |
| DP | Data Parallel | 请求 / batch | 整体吞吐与并发 | 梯度 AllReduce（训练） |
| EP | Expert Parallel | MoE 专家 | 专家权重分布 | All-to-All |
| CP | Context Parallel | Token 序列（上下文） | 超长上下文 | KV 轮转 / All-to-All |
| SP | Sequence Parallel | 序列维度上 element-wise 区域的 activation | 消除 TP 无法切分的激活冗余 | Reduce-Scatter + All-Gather |

一句口诀：

> **一层太宽用 TP，模型太深用 PP，请求太多用 DP，专家太多用 EP，上下文太长用 CP。**

> SP 是 TP 的配套：TP 切不动的 LayerNorm/Dropout 等逐元素区域，用 SP 按序列切掉激活冗余。

下面按统一五段式模板逐个拆解：切哪里 → 怎么切 → 影响 → 机内/机间 → 通信量。

## 二、逐个拆解

### 2.1 TP 张量并行：切一层内部

**切哪里**：一层内部的权重矩阵（Q/K/V 投影、FFN 中间维、输出投影）和 Attention head。

**怎么切**：把一个大矩阵按行或按列拆到多张卡，每卡算一个分块，再用集合通信合并。

- **行切（Row Parallel）**：输入 X 也按列切，最后 AllReduce 求和。
- **列切（Column Parallel）**：X 保持完整，最后 AllGather 拼接。
- MLP 层经典做法：权重 A 列切、B 行切，中间无需通信，整层只需 forward 一次 AllReduce + backward 一次 AllReduce。
- Attention：多头天然独立，按 head 切 Q/K/V，输出投影行切。

**影响**：单请求延迟降得最实在（一层计算被多卡摊开），每卡权重占用也下降；但通信最频繁。

**机内/机间**：基本**只能机内**。每层都有高频 AllReduce，跨机走网络会把收益吃光，必须靠 NVLink/NVSwitch 撑着；常见 TP=4 或 TP=8。

**通信量**：每个 Transformer 层（Attention + MLP）约 4 次 AllReduce（≈ 8·b·S·h，b=batch、S=序列、h=隐藏维）。这是所有并行里通信最重的一类。

### 2.2 PP 流水线并行：切层

**切哪里**：Transformer 层（模型深度）。

**怎么切**：80 层模型 PP=4 → 每阶段 20 层，请求像流水线一样依次流过各阶段。

**影响**：可跨节点扩展、单请求依次经过所有阶段；但单个 batch 拆成 micro-batch 流水执行时，阶段间有**流水线气泡**（前卡等后卡），batch 小时 GPU 利用率难看。推理场景单独用不多，通常作 TP 的补充。

**机内/机间**：**适合跨机**。前向传激活、训练反向还传梯度，成本由张量体积、micro-batch、链路与重叠决定；典型是"机内 TP、跨机 PP"。

**通信量**：层间只传激活（量级 b·S·h），是几种并行里通信量最小的。

### 2.3 DP 数据并行：切请求

**切哪里**：请求流量（不切模型）。

**怎么切**：复制多份模型，每份（Replica / Model Instance / Worker Group）处理不同请求。

**影响**：提高整体吞吐和并发，但**不降低单请求延迟**——一个请求在单实例上要 10 秒，DP=4 后它大概率还是要 10 秒，只是系统能同时处理更多请求。

**训练 vs 推理**：

- **训练**：每副本独立算梯度，然后梯度 AllReduce 保持参数一致（bucket同步可与反向重叠，但暴露通信由梯度字节、链路、bucket和计算共同决定）。
- **推理**：副本间**几乎零通信**，纯横向复制；MoE 场景里更精细的形式是 **DP Attention**（见第五节）。

**机内/机间**：**适合跨机**，因为训练只有梯度同步、推理近乎无通信。

**通信量**：训练时梯度 AllReduce（梯度大小 ≈ 参数量）；推理时零通信（复制）。

### 2.4 EP 专家并行：切专家

**切哪里**：MoE 的专家集合（不切 Q/K/V head、不切层）。

**怎么切**：把完整专家分布到不同 rank，`384 experts ÷ EP32 = 每卡 12 个专家`；token 由 Router 选 Top-K 专家，通过 **All-to-All**（dispatch 送往专家 / combine 送回结果）发到专家所在 rank 计算再送回。

**影响**：MoE 总参数巨大但所有专家权重都得在显存待命，EP 是 MoE 模型的**必选项**；代价是 All-to-All 流量不规则、专家负载不均时最慢 rank 拖累全局。

**机内/机间**：视情况。专家尽量放高速 Scale-up 域（NVLink）内；跨节点时 All-to-All 会与 KV 传输、TP collective 竞争带宽，需核算字节量与超额订阅。

**通信量**：All-to-All，流量 ≈ 每 token 激活的 Top-K 份 hidden state，受 Top-K 大小、EP 度、网络拓扑影响（详见 [[MoE 通信]] 的 All-to-All vs AG/RS 选型）。

### 2.5 CP 上下文并行：切序列

**切哪里**：Token 序列（上下文维度），`[S, B, H] → [S/C, B, H]`。

**怎么切**：每个 CP rank 处理一个序列分片。关键在 Attention：**Q 留在本地，KV 必须跨 rank 流动**（每个 query 要 attend 其他 shard 的 K/V）。两种实现：

- **Ring CP**：KV block 沿 ring 轮转，每个 rank 依次算 local Q × 不同 KV block；因 KV 分块到达，必须用 **online softmax**。
- **Ulysses CP**：用 All-to-All 把 `[S/C, heads, d]` 转成 `[S, heads/C, d]`（sequence shard → head shard），attention 完再 reverse A2A。

**影响**：主要省 **activation 显存**与单 rank 局部序列长度，不直接省 parameter/optimizer state；解决长上下文下 Attention 计算随长度膨胀的问题。注意 CP 不保证线性加速——新增的 KV 通信可能抵消收益。

**机内/机间**：视情况。短上下文可能无收益，长上下文越长越有价值；CP 度太大后通信暴露增加。

**通信量**：≈ S × KV_heads × head_dim。**GQA 能显著压小 CP 通信**（KV heads 少 → 通信少），所以 GQA + CP 天然契合。

### 2.6 SP 序列并行：切 element-wise 区域的激活

**切哪里**：序列维度上**非 token-mixing 区域**（LayerNorm / Dropout 等逐元素操作）的 activation，不切 Attention 本身。

**怎么切**：SP 与 TP 用**同一进程组**，按序列维度均匀切分（如 1024 tokens / TP4 → 每卡 256）；通信上是把 AllReduce 拆成 **Reduce-Scatter + All-Gather**，前向 Reduce-Scatter 只拿自己分片的激活，反向 All-Gather 恢复完整梯度。

**影响**：TP 无法切分 element-wise 算子（这些算子对每个 token 独立作用，不按隐藏维/head 切），导致每张 TP 卡都持有完整序列激活，产生显存冗余。SP 直接按序列切掉这份冗余，激活内存降 t 倍（t = TP 度）；对比激活重计算（省显存但加 30-40% 计算），SP 是更干净的解法。

**与 CP 的区别**：CP 整个 block 都 sequence-sharded（Attention 本身也被切、要解决跨 shard KV 依赖）；SP 的 Attention 仍完整依赖 TP layout，只切 Attention 之外的 element-wise 区域。

**机内/机间**：跟随 TP，**机内**（与 TP 同进程组、同域）。

**通信量**：Reduce-Scatter + All-Gather，总量约等于它替换掉的那次 AllReduce（量级 b·S·h），但只在 element-wise 区域发生、且每卡只拿 1/t 分片。

## 三、通信量对比

把六种策略的通信代价并排看，量级差异立刻清楚：

| 策略 | 通信类型 | 单次通信量级 | 频率 | 带宽敏感度 |
| --- | --- | --- | --- | --- |
| TP | AllReduce / AllGather | ≈ 8·b·S·h / 层 | 每层多次 | 极高（机内 NVLink） |
| PP | P2P 激活 | ≈ b·S·h / 层间 | 每阶段一次 | 低 |
| DP | 梯度 AllReduce（训练） | ≈ 参数量 | 每 step 一次 | 中 |
| EP | All-to-All | ≈ Top-K × token 数 | 每 MoE 层 | 高（不规则） |
| CP | KV 轮转 / A2A | ≈ S × KV_heads × head_dim | 每层 | 高（长上下文） |
| SP | RS + AG | ≈ b·S·h（替换 AllReduce） | element-wise 区域 | 中（随 TP 同域） |

几个关键结论：

- **TP 通信最重、最频繁**，这是它出不了机厢的根本原因。
- **PP 通信最轻**，所以最耐跨机。
- **DP 推理零通信**，是最"便宜"的横向扩展。
- **SP 通信量与它替换的 AllReduce 相当，但把激活内存降 t 倍**，是省显存、不省通信。
- **EP 和 CP 的通信量都随特定结构参数变化**（EP 随 Top-K/EP 度，CP 随 KV heads/序列长），是优化时要重点核算的两类。

## 四、机内 vs 机间：配置决策规则

| 策略 | 默认放置 | 原因 | 反例 / 例外 |
| --- | --- | --- | --- |
| TP | 机内 | 每层高频 AllReduce 依赖 NVLink | 超节点（GB200 NVL72）扩大域后可跨更大范围 |
| PP | 可跨机 | 相邻stage激活/梯度传输，须核算延迟和带宽预算 | 层数、micro-batch和阶段平衡决定收益 |
| DP | 跨机 | 推理零通信、训练仅梯度同步 | — |
| EP | 优先高速域 | All-to-All 不规则、与 KV/TP 争带宽 | 跨节点需核算字节量 |
| CP | 视长度 | 短序列无收益、长序列才划算 | 通信随 KV heads/序列长增长 |
| SP | 机内（随 TP） | 与 TP 同进程组、同域 | — |

一句话规则：**互联决定并行边界**。TP 的边界就是 NVLink 域，出域就要掂量通信代价；超节点正在扩大这个域，所以选型要把硬件路线图考虑进去。

## 五、组合与正交性：GPU 数不是简单相乘

这是实际部署最容易踩的坑。

**通常相乘的**：

- `TP=8, DP=4` → 4 个模型副本 × 每副本 8 卡 = 32 卡。
- `TP=8, PP=2` → 2 个流水线阶段 × 每阶段 8 卡 = 16 卡。

**不一定相乘的**：

- `TP=8, EP=8`：MoE 里非专家层用 TP、专家层用 EP，**复用同一组 GPU**，可能仍只用 8 卡而非 64 卡。
- `TP=8, CP=2`：有些实现 CP 独立（→16 卡），有些 Attention CP 复用 TP rank（→8 卡）。
- `SP 与 TP`：SP **固定与 TP 同进程组**，不是独立相乘维度——`TP=8` 时 SP 就在这 8 卡里按序列切，不额外加卡。

所以看到 `TP=8, DP=2, EP=8, CP=2` 不能直接算 `8×2×8×2=256`。**判断真实 GPU 数要看 world_size、并行进程组、rank 映射、框架实现**，而不是数参数。

一个更精细的 MoE 组合（32 卡）：

- Attention：4 个 TP8 组（DP0~DP3），组内 TP 合算同一请求、组间 DP 处理不同请求——这是 **DP Attention**。
- MoE：一个全局 EP32 专家域，384 专家 ÷ 32 = 每卡 12 个，专家权重全局分片、不随 DP 复制。
- LM head：词表可切/可复制，不受 head 数约束。

于是 `TP8/DP4/EP32` 不是"4 份完整 1T 模型"，被复制的是公共 Attention 路径，占模型大头的 MoE expert 权重由 32 卡共同保存一份全局池。

## 六、一个综合案例把前面串起来

以 MoE + 长上下文模型为例，一个 token 在这套拓扑里怎么走：

```text
请求 A → 分给 DP0
  ↓
DP0 的 8 张卡用 TP 共同完成 Attention（Q/K/V 按 head 切）
  ↓
Router 为每个 token 选出 Top-8 专家
  ↓
token hidden states 通过 EP32 的 All-to-All 发往专家所在 rank
  ↓
专家计算完成，结果 combine 回 DP0
  ↓
进入下一层 Attention（若长上下文，可叠加 CP 切序列）
```

两种数据要分清：**EP 跨 rank 传的是当前层 token hidden states + 路由信息；KV cache 属于 Attention 状态，稳态留在请求所属 TP 组**，只有 PD 角色交接时才跨节点传输（见 [[PD 分离]]）。

## 七、总结与选型路径

**口诀**：一层太宽用 TP，模型太深用 PP，请求太多用 DP，专家太多用 EP，上下文太长用 CP；TP 切不动的 element-wise 区域，用 SP 切激活冗余。

**选型决策表**：

| 你遇到的问题 | 优先策略 |
| --- | --- |
| 单卡装不下 / 单请求太慢 | TP 机内起步，不够叠 PP / EP |
| MoE 模型 | EP 基本必选，注意专家负载均衡 |
| 吞吐不够 | 先做连续批处理 + KV 管理，再谈 DP |
| 跨节点放不下 | PP 跨机，层间只传激活 |
| 超长上下文（128K~1M） | CP 切序列，注意 KV 通信 |
| TP 后激活显存仍吃紧 | SP 按序列切 element-wise 区域，激活内存降 t 倍 |

最终判断标准始终是：**瓶颈发生在哪个维度，就切哪个维度**。切之前先看清楚是"模型装不下""单请求慢"还是"并发吞吐不够"，否则堆再多的并行参数也打不到点子上。

## 来源追溯

- 概念卡：[[张量并行]]、[[流水线并行]]、[[数据并行]]、[[专家并行 EP]]、[[上下文并行 CP]]、[[序列并行]]、[[MoE 通信]]
- 相关：[[PD 分离]]（把 Prefill/Decode 两个阶段也拆开）、[[AF 分离]]（进一步拆到算子粒度）

> 适用边界与依据：[[wiki/concepts/训练/数据并行]]、[[wiki/concepts/训练/张量并行]]及原始Megatron资料；带宽排序取决于字节、频次和重叠；原始资料保留其来源身份。
