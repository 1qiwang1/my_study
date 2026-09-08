---
author: 这是啥算法
source: AI整理 - 小红书
url: https://www.xiaohongshu.com/discovery/item/6a927a67000000001f00039a?app_platform=ios&app_version=9.44.1&share_from_user_hidden=true&xsec_source=app_share&type=normal&xsec_token=CBSBeNcbpa0Ot85UREIBKF0ZJF8FxytxU1n6nAx3sArvo=&author_share=1&xhsshare=WeixinSession&shareRedId=N0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8&apptime=1788321591&share_id=54952ec4c7c941128d0f600970b8997b&code=ACvGJboJOue
saved: 2026-09-02 12:02:59
tags:
  - 笔记同步助手
id: 21f4cd2d-b0a7-45f4-b428-8358b14393bc
---

# Megatron 核心十问 07｜CP

## Megatron 核心十问 07｜Context Parallel (CP)

**一句话** CP = 沿 sequence/context 维切整个 Transformer block 的 activation，让长上下文训练可扩展；代价是 Attention 必须跨 rank 获取其他 sequence shard 的 KV。

### Q1: 为什么长上下文下只有 TP 不够？

TP 主要切：

-   hidden / model dimension

但长 context 的 activation 仍然随 sequence 增长。继续增大 TP 会：

-   GEMM 变小
-   communication / compute ratio 变差
-   collective 更难 hide

所以 128K / 1M context 下需要直接切 sequence：**Context Parallel**。

### Q2: CP 怎么切输入？

CP = C 时：

-   `[S, B, H]` → `[S/C, B, H]`

例如：

-   S = 128K
-   CP = 4

每 rank：**32K tokens**

### Q3: CP 主要省什么显存？

主要降低：**activation memory**

parameter / optimizer state 不因为 CP 直接减少。长 context 下，activation 往往是主要显存压力来源。

### Q4: 为什么 local Q 可以保留本地，但 K/V 需要跨 rank？

每个 CP rank 只负责自己 local query token 的 output。所以：

-   Q local 即可

但每个 query 需要 attend 到**其他 sequence shard 的 K/V**，所以：

-   **Q 可以 local，KV 必须跨 CP rank 流动**。

### Q5: Ring CP 怎么工作？

假设 CP=4：

-   rank0: Q0 K0 V0
-   rank1: Q1 K1 V1
-   rank2: Q2 K2 V2
-   rank3: Q3 K3 V3

**Q 留在本地。KV block 沿 ring 轮转。** 每个 rank 依次处理：

-   local Q × 不同 KV block

### Q6: 为什么 Ring CP 需要 online softmax？

因为 KV 是分块到达的，**不能**先对每个 block 单独 softmax 后直接相加。需要维护：

-   running max
-   running denominator
-   running output accumulator

这样才能等价得到完整 attention softmax。

### Q7: 为什么 causal attention 的 sequence shard 不一定简单连续切？

如果简单：

-   rank0 拿前 1/4
-   rank3 拿后 1/4

后面的 token 能看到更长历史，compute 更重。所以实际可能使用：

-   **zig-zag / load-balanced partition**

让每个 rank 的 causal attention FLOPs 更均衡。

### Q8：Ulysses-style CP 是什么？

**Ring CP**：sequence 少，heads 完整

**Ulysses A2A**：把 layout 从

-   `[S/CP, heads, d]`

变成

-   `[S, heads/CP, d]`

也就是：通过 A2A，把 sequence shard 转成 head shard。Attention 完成后再 reverse A2A 恢复。

### Q9：为什么 GQA + CP 很自然？

Ring CP 主要通信：**KV**

GQA 减少：**KV heads**

所以 CP 通信量近似：`S × KV_heads × head_dim`

KV heads 越少：

-   CP 通信越小
-   KV activation 越小
-   长 context 越容易扩展

### Q10: CP 的主要 tradeoff 是什么？

**收益：**

-   activation memory ↓
-   local sequence ↓
-   长 context 扩展能力 ↑

**代价：**

-   KV communication
-   online softmax / ring scheduling
-   topology 更复杂

CP degree 太大后通信暴露增加。

---

### SP / CP 快速对比

**SP**

-   主要切非 token-mixing 区域的 sequence activation
-   Attention 本身仍依赖完整 TP layout
-   通信重组：AG + RS

**CP**

-   整个 block 都 sequence-sharded
-   Attention 本身也被切
-   必须解决跨 shard KV dependency

---

### 易错点

**易错 1**：CP 主要切 parameter。 **错。** 主要切 activation。

**易错 2**：CP 中 Q/K/V 都必须跨 rank 发送。 **不一定。** Ring CP 中通常 Q local，主要轮转 KV。

**易错 3**：128K / CP2 = 16K。 **错。** 应该是：64K。

**易错 4**：Ring CP 可以对每个 KV block 独立 softmax 再相加。 **错。** 必须使用 online softmax 修正。

**易错 5**：Ulysses 和 Ring 是同一种通信模式。 **错。**

-   Ring 主要轮转 KV。
-   Ulysses 通过 A2A 做 sequence/head layout 转换。

---

### 面试计算题

**题 1** 已知：

-   S = 128K
-   CP = 4
-   H = 8192

回答：

-   ① 每 rank token 数？
-   ② local activation shape？
-   ③ 哪些 tensor 需要跨 rank？

**题 2** 解释 Ring CP：Q local，KV rotating，为什么能得到完整 attention？

**题 3** 已知：

-   Q heads = 64
-   KV heads = 8
-   TP = 8
-   CP = 4

回答：

-   ① 每 TP rank 有多少 KV heads？
-   ② 每个 CP rank 在 ring 中发送什么？
-   ③ GQA 为什么降低 CP payload？

---

### 30 秒快速复习

| 问题 | 回答 |
| --- | --- |
| 切什么？ | sequence/context |
| 省什么？ | activation |
| Q？ | local |
| KV？ | 跨 CP rank |
| Ring？ | KV rotating |
| 为什么 online softmax？ | KV 分块到达 |
| GQA + CP？ | KV heads 少 → CP 通信少 |

---

**最后一句** CP 的核心是把长 context activation 切开，同时通过 KV 交换重建完整 Attention；它本质上是在"显存压力"和"跨 sequence 通信"之间做 tradeoff。

![[Assets/378ba9417d903ba09199b9e8e65c1c1e_MD5.jpg|Image]]![[Assets/8483be11d63c2e0d348dca22307be284_MD5.jpg|Image]]![[Assets/57944997c0df20165af0b22a91df0cc8_MD5.jpg|Image]]![[Assets/c6e952d5123d75646f532c0e6a128724_MD5.jpg|Image]]![[Assets/c27c7c8efab269a2973b75afd00a913b_MD5.jpg|Image]]![[Assets/c364b7590ff80545489ab2d5e3eff340_MD5.jpg|Image]]![[Assets/6354338ec2b16d43947ddcf7532425c7_MD5.jpg|Image]]![[Assets/baa851de7d1dee56d2dc948bc5e1df4c_MD5.jpg|Image]]![[Assets/55dff5bc1fe53deba84b3eeab3896fea_MD5.jpg|Image]]![[Assets/9dce5dd43b196e2336f7a296d4d3b178_MD5.jpg|Image]]![[Assets/f67fb4503339b45e6c6737144b20dbe9_MD5.jpg|Image]]![[Assets/5a79c6940acbc9bf8f670658000d398d_MD5.jpg|Image]]![[Assets/edb4f4bcda4fc7a7a8d401bd77bbbf64_MD5.jpg|Image]]![[Assets/662b3bc907fe5fb1b0459944f145b798_MD5.jpg|Image]]

识别 2,930 字 · 本次未扣积分 · 积分余额 1200

AI整理设置可以[点此调整](https://my.bijitongbu.site/settings)

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/49a39ef2-3383-486c-82f8-3e08fcc5bdec?u=https%3A%2F%2Fwww.xiaohongshu.com%2Fdiscovery%2Fitem%2F6a927a67000000001f00039a%3Fapp_platform%3Dios%26app_version%3D9.44.1%26share_from_user_hidden%3Dtrue%26xsec_source%3Dapp_share%26type%3Dnormal%26xsec_token%3DCBSBeNcbpa0Ot85UREIBKF0ZJF8FxytxU1n6nAx3sArvo%3D%26author_share%3D1%26xhsshare%3DWeixinSession%26shareRedId%3DN0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8%26apptime%3D1788321591%26share_id%3D54952ec4c7c941128d0f600970b8997b%26code%3DACvGJboJOue&s=vtoa)