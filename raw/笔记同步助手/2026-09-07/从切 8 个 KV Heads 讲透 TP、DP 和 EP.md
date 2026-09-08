---
author: 魏新宇
source: 微信公众号
url: https://mp.weixin.qq.com/s?__biz=MzAwMDc2NjQ4Nw==&mid=2663563670&idx=1&sn=bab96e8cfc6af862d8e045c7329c13c1&chksm=803e78c77c64f812f6306360190572f352d0ab27679d70eadd0d9eba092767e67b020fd16590&mpshare=1&scene=1&srcid=0907Dx1Vcal6bb0GFK7AgkhR&sharer_shareinfo=ebbf80851b57c7db8fa5b6178d3f5e05&sharer_shareinfo_first=ebbf80851b57c7db8fa5b6178d3f5e05#rd
saved: 2026-09-07 16:06:20
tags:
  - 笔记同步助手
id: 33de0323-d5e0-488a-9d71-548d188430e9
---

公众号名称：大魏分享

作者名称：魏新宇

发布时间：2026-08-27 13:08

原文链接：[https://github.com/david-xinyuwei/david-share](https://github.com/david-xinyuwei/david-share)

# 从切 8 个 KV Heads 讲透 TP、DP 和 EP

> 卡越多，不一定越容易切。MiMo-V2.5-Pro 有 128 个 Query heads，却只有 8 组 KV（Key-Value，键值）heads；真正限制 Attention 并行度的，恰恰是这个更小的数字。

---

📌 **更多推理优化实践在 GitHub**

-   **GitHub Repo**
    
    ：https://github.com/david-xinyuwei/david-share
    
-   **本系列**
    
    ：`DL-Algorithm-Insights/`
    

---

_Author: 魏新宇 (Xinyu Wei) | Microsoft AI and Apps GBB Senior System Engineer_

---

## 先把几个词说清楚

| 缩写 | 英文全称 | 本文中的意思 |
| --- | --- | --- |
| GPU | Graphics Processing Unit | 图形处理器，也就是文章里的“卡” |
| Q / K / V | Query / Key / Value | Attention 中的查询、键和值 |
| KV | Key-Value | K 与 V 的合称；KV cache 保存历史 token 的 K/V 状态 |
| TP | Tensor Parallelism | 张量并行，多张卡合做同一份计算 |
| DP | Data Parallelism | 数据并行，多组卡分别处理不同请求 |
| EP | Expert Parallelism | 专家并行，把完整专家分散到不同 ranks |
| MoE | Mixture of Experts | 混合专家模型，每个 token 只激活部分专家 |
| GQA | Grouped Query Attention | 分组查询注意力，多组 Q 共享较少的 KV heads |
| SWA | Sliding Window Attention | 滑动窗口注意力，只关注局部历史窗口 |
| MTP | Multi-Token Prediction | 多 Token 预测，用轻量模块预测后续多个 token |
| LM head | Language Model head | 语言模型输出头，把 hidden state 投影到词表 |
| FP8 | 8-bit Floating Point | 8 位浮点格式，用于权重、激活或 KV cache 等低精度表示 |
| PD | Prefill/Decode Disaggregation | 预填充/解码分离，把 Prefill 和 Decode 部署到不同服务或节点 |

---

## 一个反直觉的问题

一台服务器有 8 张 GPU，Attention Tensor Parallelism（TP，张量并行）设成 8，模型能正常运行。

现在增加到两台服务器、16 张 GPU。直觉上，把 TP 从 8 改成 16，应该能把模型切得更细：

```
8 张卡能切，16 张卡应该更能切。
```

实际情况却可能相反：服务在加载权重时就失败，连第一个请求都收不到。

问题不在 GPU 数量，也不在某张“特殊的卡”。真正的限制来自模型 Attention 的 head 布局，以及 checkpoint 当初是怎样分片、量化和保存的。

这篇文章从这个具体问题出发，依次讲清楚：

-   模型里到底有哪些“head”；
    
-   为什么 Query head 能继续切，KV head 却卡住了；
    
-   强行切半个 KV head 会改变哪些计算和通信；
    
-   Data Parallelism（DP，数据并行）如何绕开这个限制；
    
-   `TP8 / DP4 / EP32`
    
    到底如何在同一批 32 张 GPU 上同时成立；
    
-   TP、DP 和 Expert Parallelism（EP，专家并行）分别切什么。
    

![[Assets/95bac64fda3d230cedec7446c377d702_MD5.png]]

图 1：Attention head、LM head 和 MTP module 名字里都可能出现“head”，但它们不是同一种可分割对象。

---

## 先把模型里的“head”数清楚

以公开模型 `XiaomiMiMo/MiMo-V2.5-Pro` 为例，官方配置给出的关键结构如下。

| 组件 | 数量或形状 | 它是什么 |
| --- | --- | --- |
| Transformer layers | 70 | 1 个 Dense 层 + 69 个 MoE 层 |
| Global Attention layers | 10 | 可以看完整历史上下文 |
| Sliding Window Attention layers | 60 | 每层只看 128-token 局部窗口 |
| Query heads | 128 / Attention 层 | 产生查询向量 Q |
| Key heads | 8 / Attention 层 | 产生匹配索引 K |
| Value heads | 8 / Attention 层 | 产生被汇总的内容 V |
| Q/K head dimension | 192 | 每个 Q、K head 的宽度 |
| V head dimension | 128 | 每个 V head 的宽度 |
| LM head | 1 个输出模块 | 把 6144 维 hidden state 投影到 152,576 词表 |
| MTP modules | 3 | Multi-Token Prediction（多 Token 预测）模块，不是 Attention head |
| Routed experts | 384 / MoE 层 | 每个 MoE 层拥有的专家总数 |
| Experts per token | 8 | 每个 token 实际激活的专家数 |

来源：

-   XiaomiMiMo 官方模型卡：https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro
    
-   官方 `config.json`：https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/blob/main/config.json
    

这里最容易混淆三件事。

`1 Dense + 69 MoE` 描述每层的 FFN 类型，`10 Global + 60 SWA` 描述每层的 Attention 类型；这是两条交叉分类轴。第 0 层既是唯一的 Dense FFN 层，也是 10 个 Global Attention 层之一。

### LM head 不是 152,576 个 Attention heads

LM head 是一个输出投影模块：

```
[hidden_size = 6144]
          ↓ LM head
[vocab_size = 152576]
```

它可以按词表维度或 hidden 维度做矩阵分片，也可以按运行时策略复制。它没有“只有一个，所以不能被 TP8 整除”的问题。

### 3 个 MTP modules 也不是 3 个 Attention heads

MTP（Multi-Token Prediction，多 Token 预测）用三个轻量模块预测后续 token，帮助 speculative decoding（推测解码）。这里的 3 表示预测模块层数，不参与 `128 ÷ TP` 或 `8 ÷ TP` 的 head 分配。

### MiMo-V2.5-Pro 没有一部分 MQA、一部分 GQA

这个模型混合的是两种**注意范围**：

```
10 层 Global Attention
60 层 Sliding Window Attention
```

两类层使用的都是：

```
128 个 Q heads
8 个 K heads
8 个 V heads
```

这属于 GQA（Grouped Query Attention，分组查询注意力）。每 16 个 Q heads 共用一组 K/V：

![[Assets/2e45d8ab6658365042cfcf8859e9896b_MD5.png]]

MQA（Multi-Query Attention，多查询注意力）只有 1 组 KV heads；MHA（Multi-Head Attention，多头注意力）则让 Q、K、V head 数量相同。不要把 Global Attention 的 `GA` 和 GQA 混在一起。

![[Assets/7dcd64580b4e3ddb19fa7a36def587a2_MD5.png]]

图 2：Hybrid Attention 描述“看多远”，MHA/GQA/MQA 描述“Q 如何共享 K/V”，它们是两条不同的分类轴。

---

## 为什么 TP8 刚好，TP16 却卡住

TP 的基本动作是：把同一层的大矩阵或多个 heads 分给一组 GPU，共同处理**同一批请求**。

对 MiMo-V2.5-Pro，Attention TP8 的分配非常整齐：

| 每个 Attention TP rank | 分到多少 |
| --- | --- |
| Q heads | `128 ÷ 8 = 16` |
| K heads | `8 ÷ 8 = 1` |
| V heads | `8 ÷ 8 = 1` |
| Q rows | `16 × 192 = 3072` |
| K rows | `1 × 192 = 192` |
| V rows | `1 × 128 = 128` |
| fused QKV rows | `3072 + 192 + 128 = 3392` |

每张 GPU 不是“Q 卡”“KV 卡”或“LM 卡”。同一个 rank 同时持有这一层的 Q/K/V 分片、输出投影分片，以及运行时分配给它的其他模型权重。

如果把 Attention TP 直接改成 16：

```
Q：128 ÷ 16 = 8 heads / rank     可以
K：  8 ÷ 16 = 0.5 head / rank   当前路径不支持
V：  8 ÷ 16 = 0.5 head / rank   当前路径不支持
```

真正卡住的是 K/V，不是 Q，更不是 LM head。

![[Assets/e1b2d982118d2f1f729db8403ed7d8b5_MD5.png]]

图 3：TP16 不是 GPU 不够，而是 8 组 KV heads 无法按当前“完整 head 分配”路径平均放到 16 个 Attention ranks。

---

## 这不是纯数学限制，而是 checkpoint 与 Kernel 合同

从数学上说，一个 192 维的 K head 当然可以切成两半：

```
rank 0：K 的前 96 维
rank 1：K 的后 96 维
```

但 Attention 不能让两边各算各的就结束。

对于一个 Query 和 Key：

![[Assets/5b0b18d5d9aad788c76d2769f6da9c50_MD5.png]]

两张卡必须先把部分点积相加，才能进入 Softmax。V 也要保持分片并在后面合并，或者再做一次通信。

于是“切半个 head”会牵动整条路径：

1.  Q/K/V 权重加载方式；
    
2.  FP8 scale 的分片与索引；
    
3.  KV cache 的内存布局；
    
4.  QK 点积在 Softmax 前的跨卡归约；
    
5.  V 输出的分片与合并；
    
6.  Global Attention、SWA 和 Paged Attention kernel；
    
7.  Prefill/Decode 之间的 KV 序列化合同。
    

MiMo-V2.5-Pro 的公开 FP8 fused-QKV checkpoint 是按 Attention TP8 的 rank 交错方式导出的。SGLang 官方支持说明记录了一个直接失败签名：把错误的并行参数用于加载时，checkpoint 中的 scale shape 为 `[216, 48]`，运行时却构造出 `[212, 48]`。

这两个数字来自不同的分块顺序：

```
每个 TP8 rank 的 fused-QKV rows = 3392
FP8 block rows / rank            = ceil(3392 ÷ 128) = 27
checkpoint 保存 8 个独立分片    = 8 × 27 = 216

如果先把 8 个分片拼平再分块：
ceil((3392 × 8) ÷ 128) = ceil(27136 ÷ 128) = 212
```

`216` 保留了“每个 TP8 rank 独立量化”的边界；`212` 则错误地把它当成一整块连续矩阵。两者不是 padding 几行就能静默忽略的差异。

这不是“精度可能差一点”，而是权重无法按预期落到参数上，服务启动失败。

来源：SGLang MiMo-V2.5-Pro day-0 support：https://github.com/sgl-project/sglang/pull/23808

![[Assets/c1212770a994a1df344d3ef51d04ac16_MD5.png]]

图 4：切 head 内部维度并非不可实现，但必须在 Softmax 前汇总部分点积，并重做 V 输出、KV cache 和 kernel 合同。

---

## 两个看似简单的绕法，为什么都不理想

### 绕法一：复制 KV heads

如果 8 个 KV heads 不够分给 16 张卡，可以让相邻两张卡各存一份相同的 KV head：

```
rank 0、1   → 都保存 KV head 0
rank 2、3   → 都保存 KV head 1
...
rank 14、15 → 都保存 KV head 7
```

一些通用 GQA runtime 会采用类似策略。但它有两个代价：

-   KV cache 被复制，增加卡数没有扩大有效 KV 容量；
    
-   当前 FP8 fused-QKV checkpoint 仍按 TP8 rank 分片，复制 KV 并不能自动修好 weight loader 和 scale shape。
    

它可以是某些模型、某些 checkpoint 的合法实现，却不是把这个模型的 `--tp` 从 8 改成 16 就能得到的免费能力。

### 绕法二：让每个 head 横着切

这就是前面讨论的 head-dimension parallel Attention。它能扩大单个请求使用的设备范围，但会把跨卡通信放进每层 Attention 的关键路径。

数学上可行，工程上需要一条新的分布式 Attention 实现。没有对应 kernel、checkpoint adapter 和 KV layout，就不能把它当作配置选项。

---

## 实际解法：不要把 Attention TP 扩到 16

两台 8-GPU 服务器可以组成两个独立的 Attention TP8 组：

```
Attention 组 A：GPU 0–7，处理请求集合 A
Attention 组 B：GPU 8–15，处理请求集合 B
```

这就是 DP Attention（Data-Parallel Attention，数据并行注意力）的核心：

-   每组内部仍是 Attention TP8；
    
-   不同组处理不同请求；
    
-   每组拥有自己的请求状态和 KV cache；
    
-   Attention 公共权重在组之间复制；
    
-   MoE experts 可以继续在更大的 EP 域中全局分片。
    

当前 SGLang 的关键关系是：

![[Assets/d08c4aff650ea92676029f952f846cb6_MD5.png]]

两节点 16 GPU 的官方示例使用：

```
--tp 16 --dp 2 --ep 16 --enable-dp-attention
```

因此：

```
effective Attention TP = 16 ÷ 2 = 8
```

这里的 `--tp 16` 是全局 rank 域，不表示每个 Attention 计算真的拆成 TP16。启用 DP Attention 后，它被分成两个 effective TP8 组。

同理，四节点 32 GPU 的概念拓扑是：

```
--tp 32 --dp 4 --ep 32 --enable-dp-attention
```

注意不是 `32 × 4 × 32` 张卡。仍然只有 32 个 ranks，只是同一批 ranks 在不同模块中加入不同的通信组。

---

## TP8 / DP4 / EP32 到底怎么切

以 32 张 GPU 为例。

### Attention：四个 TP8 组

```
DP0：ranks  0–7  → Attention TP8
DP1：ranks  8–15 → Attention TP8
DP2：ranks 16–23 → Attention TP8
DP3：ranks 24–31 → Attention TP8
```

每组内部，每个 rank 仍然拿到：

```
16 个 Q heads
1 个 K head
1 个 V head
```

四个组处理不同请求，所以这是数据并行；组内八张卡共同完成同一请求，所以组内又是张量并行。

### MoE：一个全局 EP32 专家域

每个 MoE 层有 384 个 routed experts：

![[Assets/f287a7aa2d213d7855001104a6508bfe_MD5.png]]

每个 EP rank 保存 12 个完整专家。每个 token 只激活 8 个专家；这个 `top-8` 是 Router 的选择数，不需要除以 32。

### LM head：不是这次 TP8 限制的来源

LM head 是输出矩阵。运行时可以对词表维度分片、复制，或使用专门的 DP LM-head 路径。它是否分片由框架实现决定，不受“只有 8 个 KV heads”这个约束。

152,576 这个词表大小恰好可以被 8 和 32 整除，但即使不能整除，常见 runtime 也可以 padding 词表行。它不是当前 fused-QKV 启动失败的控制点。

![[Assets/16dbc9071e7b40d2e6888212ce5014e7_MD5.png]]

图 5：同一批 32 个 ranks 在 Attention 阶段组成 4 个 TP8 组，在 MoE 阶段又共同组成 1 个 EP32 专家域。

---

## 一个 token 在这套拓扑中怎样走

假设请求 A 被分给 DP0。

```
请求 A
  ↓
DP0 的 8 张卡共同完成 Attention
  ↓
Router 为每个 token 选出 8 个 experts
  ↓
token hidden states 通过 EP32 AllToAll 发往专家所在 ranks
  ↓
专家计算完成，结果 combine 回 DP0
  ↓
DP0 进入下一层 Attention
```

这里要区分两种完全不同的数据：

-   EP 跨节点传的是当前层的 token hidden states 和路由信息；
    
-   KV cache 属于 Attention 状态，稳态下留在请求所属的 TP8 Attention 组。
    

因此，EP32 扩大的是专家权重分布域，不会让一个请求的 KV cache 自动铺到全部 32 张卡上。

PD（Prefill/Decode Disaggregation，预填充/解码分离）是例外。Prefill 和 Decode 在不同服务器时，Prefill 算好的 KV cache 会通过 Mooncake 等传输引擎交给 Decode 节点。那是角色交接时的 KV 点对点传输，不是每一层 EP AllToAll。

![[Assets/6dff29712a1204a83a7d32dcdfa826a4_MD5.png]]

图 6：hidden states 跟随 EP 路由跨专家域；KV cache 跟随请求归属留在 Attention 组，只有 PD 角色交接时跨节点传输。

---

## DP 和 TP 到底差在哪

这两个概念最容易因为“都用了多张卡”而混在一起。

### TP：多张卡合做同一个请求

TP 切的是同一个算子的权重和计算：

```
同一个请求
  ├─ rank 0 算一部分
  ├─ rank 1 算一部分
  └─ ...
最后通过 collective 合成完整结果
```

特点是：

-   权重在 TP 组内分片；
    
-   单个请求同时占用整组 GPU；
    
-   多层都需要同步通信；
    
-   可以降低每卡权重占用；
    
-   对尾延迟、慢 rank 和跨节点通信很敏感。
    

### DP：多组卡分别做不同请求

DP 不切同一个请求：

```
请求 A → DP0
请求 B → DP1
请求 C → DP2
请求 D → DP3
```

普通 DP 会复制整套模型。DP Attention + EP 则更精细：

-   Attention 和公共层按 DP 组复制；
    
-   每组内部继续用 TP8；
    
-   专家权重不随 DP 组复制，而是通过 EP32 全局分片。
    

所以 `TP8 / DP4 / EP32` 不是“4 份完整 1T 模型”。被复制的是公共 Attention 路径；占模型绝大多数的 MoE expert 权重由 32 张卡共同保存一份全局专家池。

### EP：数据去找专家

EP 不切 Q/K/V heads。它把完整 experts 分散到不同 ranks：

```
384 experts ÷ EP32 = 12 experts / rank
```

Router 选择哪些 experts，token 就通过 dispatch 去哪些 ranks；算完再 combine 回原来的 Attention 组。

![[Assets/6b2d3972d8e163b9bc754e587f5ed7bc_MD5.png]]

图 7：TP 切一项计算，DP 切请求集合，EP 切专家集合。三者可以在同一模型层里同时出现。

---

## 哪些数字必须整除，哪些不是

| 数字 | 本拓扑中的约束 | 原因 |
| --- | --- | --- |
| 128 Q heads | 必须能被 effective Attention TP8 分配 | 每 rank 16 个 Q heads |
| 8 K heads | 当前 checkpoint/runtime 要求 effective TP8 | 每 rank 1 个完整 K head |
| 8 V heads | 当前 checkpoint/runtime 要求 effective TP8 | 每 rank 1 个完整 V head |
| Q/K dim 192 | 当前策略不按 TP8 切 head 内部维度 | 完整 head 归一个 Attention rank |
| V dim 128 | 当前策略不按 TP8 切 head 内部维度 | 与 K 非对称，由专用 kernel 支持 |
| 384 experts | EP32 下均分为每 rank 12 个 | 当前 DeepEP/均匀 expert placement 合同 |
| top-8 experts/token | 不除以 EP32 | 表示 Router 每 token 选择 8 个专家 |
| 3 MTP modules | 不除以 TP8 | 是预测模块层数，不是 Attention heads |
| 70 layers | 没有 PP 时不按 GPU 数切 | 只有 Pipeline Parallelism 才按层切阶段 |
| 1 个 LM head | 不做“1 ÷ 8” | 它是矩阵模块，不是 Attention head 个数 |

最准确的说法不是“KV head 永远不能切”，而是：

> 这个 FP8 fused-QKV checkpoint 与当前 SGLang loading/kernel 路径要求 effective Attention TP=8。若要切单个 KV head 的内部维度，需要新的 checkpoint adapter、KV layout 和 distributed Attention kernel。

---

## 强行改成 TP16，会留下什么后遗症

| 做法 | 能否启动 | 主要后果 |
| --- | --- | --- |
| 直接把 `--tp 8` 改成 `--tp 16` | 当前路径不能 | FP8 scale/weight shape 不匹配，启动失败 |
| 把单个 KV head 横切两半 | 需要新实现 | Softmax 前增加归约；V、KV layout、所有 Attention kernel 都要改 |
| 复制 KV heads 到两张卡 | 取决于 runtime/checkpoint | KV cache 复制，增加 GPU 却不扩大有效 KV 池 |
| 使用 DP Attention | 官方路径 | 保持 effective TP8；增加请求吞吐，但单请求 KV 仍只属于一个 TP8 组 |
| 使用 EP32 | 官方 MoE 路径 | 专家权重跨 32 ranks 分片；增加 MoE AllToAll，不改变 Attention head ownership |

这里没有免费的午餐：

-   TP16 想扩大单请求 Attention 域，就要付出新的跨卡归约和 kernel 复杂度；
    
-   DP4 保持成熟 TP8 路径，代价是公共权重复制，收益是总请求吞吐；
    
-   EP32 节省专家权重副本，代价是动态 AllToAll 与负载均衡。
    

---

## 设计并行拓扑时，按这个顺序问

### 一、checkpoint 是按什么 TP 导出的？

先看权重和 quantization scale 的真实布局。参数名字能写成 16，不代表 checkpoint 能按 16 加载。

### 二、Attention 的最小可分单元是什么？

检查 Q heads、KV heads、head dimension，以及 runtime 是分 head、复制 KV，还是支持 head-dimension parallel。

### 三、模型的大头权重在哪里？

Dense 模型主要看 TP/PP；MoE 模型还要看 experts 是否应该用 EP 分开，避免把每个专家都切成很窄的矩阵。

### 四、目标是单请求延迟，还是集群总吞吐？

-   想让一个请求用更多卡：关注 TP、PP、Context Parallelism；
    
-   想同时处理更多请求：关注 DP；
    
-   想分散 MoE expert 权重：关注 EP。
    

如果目标没说清楚，“把并行度调大”没有意义。

---

## 最后记住六句话

**第一句**：GPU 不是 Q 卡、KV 卡或 LM 卡；每个 rank 同时持有多个模块的分片。

**第二句**：MiMo-V2.5-Pro 的 10 个 Global Attention 层和 60 个 SWA 层都是 `128 Q / 8 KV` 的 GQA，不是 MQA/GQA 混用。

**第三句**：TP8 能跑、TP16 不能直接跑，控制点是 8 个 KV heads 与 TP8-interleaved fused-QKV checkpoint。

**第四句**：DP Attention 不是切半个 KV head，而是多开几个完整 TP8 Attention 组，分别处理不同请求。

**第五句**：`TP8 / DP4 / EP32` 中，Attention 有 4 个 TP8 组，384 个 experts 则通过 EP32 分成每卡 12 个。

**第六句**：TP 切同一个计算，DP 切请求，EP 切专家；它们不是三选一，而是可以同时存在的三条并行轴。

---

## 参考资料

-   XiaomiMiMo/MiMo-V2.5-Pro 模型卡：https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro
    
-   MiMo-V2.5-Pro `config.json`：https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/blob/main/config.json
    
-   SGLang MiMo-V2.5 Cookbook：https://docs.sglang.io/cookbook/autoregressive/Xiaomi/MiMo-V2.5
    
-   SGLang MiMo-V2.5-Pro day-0 support：https://github.com/sgl-project/sglang/pull/23808
    

> 文中的模型结构、head 数量和 shape 来自公开配置；并行约束特指公开 FP8 fused-QKV checkpoint 与对应 SGLang 路径。其他模型、checkpoint 或 runtime 可能支持 KV replication、不同 TP layout 或 head-dimension parallel，不能直接套用本文结论。

  

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/e146f02a_1788768379532?u=https%3A%2F%2Fmp.weixin.qq.com%2Fs%3F__biz%3DMzAwMDc2NjQ4Nw%3D%3D%26mid%3D2663563670%26idx%3D1%26sn%3Dbab96e8cfc6af862d8e045c7329c13c1%26chksm%3D803e78c77c64f812f6306360190572f352d0ab27679d70eadd0d9eba092767e67b020fd16590%26mpshare%3D1%26scene%3D1%26srcid%3D0907Dx1Vcal6bb0GFK7AgkhR%26sharer_shareinfo%3Debbf80851b57c7db8fa5b6178d3f5e05%26sharer_shareinfo_first%3Debbf80851b57c7db8fa5b6178d3f5e05%23rd&s=obsidian)