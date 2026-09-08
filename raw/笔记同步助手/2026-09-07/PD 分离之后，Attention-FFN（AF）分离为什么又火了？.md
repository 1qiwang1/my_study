---
author: 张量叙事
source: 微信公众号
url: https://mp.weixin.qq.com/s?__biz=MzY5MjI1MDE1OQ==&mid=2247484070&idx=1&sn=202d832c28526673ddb9ab4f848ac9a5&chksm=f56d31383d7b69568ca896dbc0d4d7ce2afa469b3e9667b8dd3e7a6e1b92c24812246e56aa0e&mpshare=1&scene=1&srcid=0907spNR132OS5tfgFCdFamK&sharer_shareinfo=5b25d7e638209ff95e8944b31d0a7ea3&sharer_shareinfo_first=5b25d7e638209ff95e8944b31d0a7ea3#rd
saved: 2026-09-07 14:38:49
tags:
  - 笔记同步助手
id: 950316f2-2d48-4de4-99fc-fb1ad248436c
---

公众号名称：张量叙事

作者名称：张量叙事

发布时间：2026-07-16 09:28

![[Assets/424c8ee838a9e9ac9c5e4d29093fb5cd_MD5.png]]

**当大家还在研究 PD 分离（Prefill-Decode Separation）时，大模型推理架构已经开始进入下一阶段——Attention-FFN（AF）分离。**

它不是一种新的模型，也不是新的并行算法，而是一种全新的推理资源组织方式。

如果说 PD 分离解决的是**不同推理阶段的资源利用率**，那么 AF 分离解决的，则是 **Transformer 内部不同计算类型的资源利用率**。

---

# 一、为什么会出现 AF 分离？

![[Assets/60916377f88f67fd28284b7d559029e5_MD5.png]]

过去几年，大模型推理几乎所有优化，都围绕一个目标展开：

**让 GPU 一直做自己最擅长的事情。**

从：

-   • Continuous Batching
    
-   • PagedAttention
    
-   • Prefix Cache
    
-   • Speculative Decoding
    
-   • PD 分离（Prefill/Decode）
    
-   • Context Parallel（CP）
    

到今天的 AF 分离，本质都是同一个思路。

只不过：

前面的技术优化的是**请求**。

AF 分离开始优化**Transformer Block 本身**。

一个标准 Transformer Block 可以简化为：

```
Input
   │
Attention
   │
Add & Norm
   │
FFN（MoE Expert）
   │
Add & Norm
   │
Output
```

以前部署时，每张 GPU 都同时负责：

-   • Attention
    
-   • FFN
    

看起来很合理。

但实际上：

这两部分几乎是两种完全不同的计算。

---

## Attention：显存带宽决定速度

Attention 每生成一个 Token，都需要：

-   • 读取 KV Cache
    
-   • QK 计算
    
-   • Softmax
    
-   • Value 聚合
    

真正耗时的是：

**读取 KV Cache。**

因此：

Attention 更容易受到：

HBM Bandwidth

限制。

GPU 更像这样：

```
HBM ███████████ 100%

Tensor Core ██ 20%
```

属于：

**Memory Bound。**

---

## FFN：Tensor Core 决定速度

FFN 完全不同。

尤其是：

DeepSeek V4

GLM5.2

MiniMax M3

Qwen3-MoE

这些 MoE 模型。

真正耗时的是：

大量 Expert GEMM。

GPU：

```
Tensor Core ███████████ 95%

HBM ██ 30%
```

属于：

**Compute Bound。**

于是：

Attention 和 FFN：

一个吃带宽。

一个吃算力。

放在同一张 GPU 上，

GPU 就会不断切换工作状态。

这也是 AF 分离出现的根本原因。

---

# 二、AF 分离到底是什么？

![[Assets/e0c31797c5e2a150f0ccd979c5f69af3_MD5.png]]

AF 分离并不是把模型拆成前半部分和后半部分。

真正拆开的，是：

Attention

和

FFN。

传统部署：

```
GPU

Attention

↓

FFN

↓

Attention

↓

FFN
```

AF 分离以后：

```
Hidden State
                     │
                     ▼
        ┌──────────────────┐
        │ Attention Pool   │
        └──────────────────┘
                     │
             Hidden State
                     │
                     ▼
        ┌──────────────────┐
        │   FFN Pool       │
        └──────────────────┘
                     │
                     ▼
                下一层继续执行
```

Attention Pool：

负责：

-   • FlashAttention
    
-   • KV Cache
    
-   • QKV Projection
    

FFN Pool：

负责：

-   • MoE Router
    
-   • Expert GEMM
    
-   • Linear
    

二者之间仅传递 Hidden State。

因此：

Attention GPU 可以一直优化：

KV Cache。

FFN GPU 可以一直优化：

Tensor Core。

资源利用率明显提高。

---

# 三、推理部署中如何实践 AF 分离？

![[Assets/b028812477064a191d4935b0902bcf11_MD5.png]]

AF 分离目前仍属于前沿推理架构，SGLang、vLLM 等主流框架还没有完全成熟的生产级实现，但其工程实践路径已经比较清晰。

## 第一阶段：业务级资源池（今天就能做）

大多数企业首先会按业务划分模型资源池，例如：

```
办公模型池
MiniMax M3

研发模型池
GLM5.2

Agent 模型池
DeepSeek V4 Pro
```

不同业务使用不同模型，提高整体资源利用率。

---

## 第二阶段：计算级资源池

随着 MoE 模型越来越多，可以进一步拆分推理 Worker：

```
Attention Worker

+

FFN Worker
```

Attention Worker：

专门负责：

-   • KV Cache
    
-   • FlashAttention
    

FFN Worker：

专门负责：

-   • Expert
    
-   • GEMM
    

两者之间通过高速网络传输 Hidden State。

如果部署在：

-   • NVLink
    
-   • NVSwitch
    
-   • 100G/200G RDMA
    

通信开销通常远小于 Expert 的计算时间。

---

## 第三阶段：统一推理资源池

未来推理平台更可能演进为：

```
AI Gateway
                      │
      ┌───────────────┼──────────────┐
      │               │              │
 Prefill Pool   Decode Pool   Attention Pool
                                       │
                                       ▼
                                  FFN Pool
```

AI 网关根据：

-   • 请求类型
    
-   • 上下文长度
    
-   • 模型架构
    

自动选择不同资源池。

此时：

PD 分离、

CP、

AF 分离

可以同时存在。

---

# 四、哪些模型最适合 AF 分离？

![[Assets/88f62f8659406d3a07016c207ceead2d_MD5.png]]

并不是所有模型都值得做 AF 分离。

### ① MoE 模型（★★★★★）

代表：

-   • DeepSeek V4
    
-   • GLM5.2
    
-   • MiniMax M3
    
-   • Qwen3-MoE
    

Attention：

Memory Bound。

Expert：

Compute Bound。

两者差异越大，

AF 分离收益越明显。

因此：

MoE 是 AF 分离最大的受益者。

---

### ② 长上下文模型（★★★★☆）

例如：

256K

512K

1M Context

随着上下文增加：

KV Cache 急剧增长。

Attention 越来越偏向：

Memory Bound。

AF 分离收益进一步放大。

---

### ③ Agent 场景（★★★★☆）

Agent：

上下文长、

推理轮次多、

工具调用频繁。

Attention 与 Expert 长时间交替执行。

因此：

AF 分离通常比普通聊天收益更明显。

---

### ④ Dense 模型（★★☆☆☆）

例如：

Llama、

Qwen Dense。

虽然也可以做，

但收益通常低于：

-   • Continuous Batching
    
-   • Prefix Cache
    
-   • PD 分离。
    

---

### 一个简单判断标准

如果同时满足：

✅ MoE

✅ 长上下文（128K 以上）

✅ 大规模 GPU 集群

那么：

AF 分离值得重点关注。

---

# 五、AF 分离和 PD 分离有什么区别？

![[Assets/6eca56dcfddb79f33e9f6567a08a9d69_MD5.png]]

很多人第一次看到 AF 分离，

都会认为：

是不是就是 PD 分离的升级版？

其实不是。

二者解决的是完全不同的问题。

| PD 分离 | AF 分离 |
| --- | --- |
| 拆分 Prefill / Decode | 拆分 Attention / FFN |
| 面向推理阶段 | 面向模型内部计算 |
| 优化请求调度 | 优化 GPU 利用率 |
| 解决长输入阻塞 | 解决 Memory/Compute 失衡 |

可以理解为：

PD 分离：

解决：

**什么时候算。**

AF 分离：

解决：

**谁来算。**

因此：

两者并不是替代关系。

未来：

更可能同时存在。

例如：

```
Prefill Pool

↓

Decode Pool

↓

Attention Pool

↓

FFN Pool
```

形成更加细粒度的推理资源调度体系。

---

# 六、未来的大模型推理架构会是什么样？

![[Assets/3806716ebeb34e581d7c4403829e6cbf_MD5.png]]

过去几年，

推理架构的发展非常明显：

```
Continuous Batching
        │
        ▼
PagedAttention
        │
        ▼
Prefix Cache
        │
        ▼
PD 分离
        │
        ▼
Context Parallel（CP）
        │
        ▼
Attention-FFN 分离（AF）
```

可以看到：

优化粒度越来越细。

从：

请求调度，

到：

上下文，

再到：

Transformer Block 内部。

AF 分离代表着推理系统开始从"部署模型"转向"调度计算"。

未来，一个推理平台可能不再是一组 GPU 部署一个模型，而是由 Prefill、Decode、Attention、FFN 等多个资源池协同组成，由 AI 网关根据请求特征动态调度最优执行路径。

---

# 写在最后

如果说 **PD 分离**解决的是**不同推理阶段如何共享 GPU**，那么 **AF 分离**解决的是**Transformer 内部不同计算如何充分利用 GPU**。

随着 DeepSeek V4、GLM5.2、MiniMax M3 等 MoE 模型逐渐成为主流，以及百万 Token 长上下文和 Agent 应用不断普及，Attention 与 FFN 的资源需求差异会越来越明显。

AF 分离或许不会取代 PD 分离，但它很可能成为下一代大模型推理架构的重要组成部分，推动推理平台从"模型部署"走向真正的"计算资源调度"。

  

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/53132cde_1788763127536?u=https%3A%2F%2Fmp.weixin.qq.com%2Fs%3F__biz%3DMzY5MjI1MDE1OQ%3D%3D%26mid%3D2247484070%26idx%3D1%26sn%3D202d832c28526673ddb9ab4f848ac9a5%26chksm%3Df56d31383d7b69568ca896dbc0d4d7ce2afa469b3e9667b8dd3e7a6e1b92c24812246e56aa0e%26mpshare%3D1%26scene%3D1%26srcid%3D0907spNR132OS5tfgFCdFamK%26sharer_shareinfo%3D5b25d7e638209ff95e8944b31d0a7ea3%26sharer_shareinfo_first%3D5b25d7e638209ff95e8944b31d0a7ea3%23rd&s=obsidian)