---
author: 西瓜呆呆熊
source: AI整理 - 小红书
url: https://www.xiaohongshu.com/discovery/item/6a955a3d00000000250197a1?app_platform=ios&app_version=9.44.1&share_from_user_hidden=true&xsec_source=app_share&type=normal&xsec_token=CBn1jrTcbOEZT6dwcUymmea8a-ZcDjWVzEWtgXd7Vj9ZY=&author_share=1&xhsshare=WeixinSession&shareRedId=N0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8&apptime=1788321631&share_id=2f0201fba8da4306824cdf104533e7e9&code=2vM5znQTsZ
saved: 2026-09-02 12:03:29
tags:
  - 笔记同步助手
id: 83bca7e6-1eca-4519-b4d4-1a83653e59bc
---

# Roofline：一张图看懂算力与带宽瓶颈

第 6 章我们看到 GPU 的算力峰值（8100 GFLOPS）和显存带宽（320 GB/s）相差好几个量级，热点数据放在哪一层决定性能。本章学一个把这两件事拼到一张图上的工具——Roofline 模型。它能让你一眼看出一个 kernel 是被算力卡住（compute-bound）还是被访存卡住（memory-bound），从而知道该往哪个方向优化。这是后续所有推理优化分析的通用语言。

> OS 类比：Roofline 就像系统监控里同时看 CPU 利用率和磁盘 I/O。如果一个进程 CPU 跑满 100% 但磁盘 I/O 只有 5%，它是 compute-bound；如果 CPU 才 10% 但磁盘 I/O 跑满，它是 I/O-bound。Roofline 把这同样的判断用一张图统一起来，并以算术强度作为横轴，让你能直接落点。

### 7.1 什么是 Roofline Model

Roofline 是 Williams、Waterman、Patterson 三人在 2008 年提出的简单模型，回答一个问题：一个 kernel 在某硬件上最高能跑多快？

核心观察：一个 kernel 的性能（吞吐量，FLOP/s）受限于两个瓶颈中的较慢者：

-   **算力瓶颈**：硬件峰值算力 Π（peak FLOPs/s），如 T4 FP32 = 8100 GFLOPS。
-   **访存瓶颈**：硬件峰值带宽 β（peak Bytes/s），如 T4 = 320 GB/s。每从显存读 1 字节能换到的最大算力是 β × AI（AI 是算术强度，下节定义）。

所以 kernel 的可达性能是两者的下取小：

**Roofline 性能上界**

$$P(I) = \\min(\\Pi,\\ \\beta I)$$

其中 P 为可达性能，Π 为峰值算力，β 为峰值显存带宽，I 为算术强度（Arithmetic Intensity，AI）。

画在图上：横轴是 AI（对数），纵轴是性能（对数）。带宽限制 β × AI 是一条斜率为 1 的对数斜线；算力限制 Π 是一条水平线。两线相交形成一个屋顶形状（roof），所以叫 Roofline。交点对应的 AI 叫脊点（ridge point）。

### 7.2 算术强度 AI = FLOPS / 字节数

算术强度（Arithmetic Intensity, AI）是一个 kernel 的每字节访存能换到多少 FLOP。它是 kernel 的固有属性（取决于算法），跟硬件无关：

**算术强度**

$$I \\equiv AI = \\frac{F\_{\\text{kernel}}}{B\_{\\text{HBM}}} = \\frac{\\text{kernel 总 FLOP 数}}{\\text{kernel 从显存读写的总字节数}}$$

分子是计算量，分母是访存量。AI 越大，说明这个 kernel 算得勤、搬得少，越偏 compute-bound；AI 越小，说明搬得多、算得少，越偏 memory-bound。Roofline 把算法的 AI 和硬件的脊点对比，就能判断瓶颈。

几个典型 kernel 的 AI（粗略，便于建立直觉）：

| Kernel | 计算 | 访存 | AI |
| --- | --- | --- | --- |
| vector add（c=a+b，逐元素） | 2·N（N 个 add） | 读 a,b + 写 c = 12·N 字节（FP32×3） | 2/12 ≈ 0.17（FP32）或 0.08（含读地址开销） |
| reduction（sum(a)） | N（N 个 add） | 读 a = 4·N 字节 | 1/4 = 0.25 |
| matmul 朴素 C=A·B（N³） | 2·N³ | 读 A,B + 写 C ≈ 2·N²·4 字节（FP32，远小于 N³） | ≈ N（如 N=1024 时 AI≈1024） |
| matmul tiled（分块） | 2·N³ | 通过 shared memory 复用，访存降到 2·N³/T 字节 | ≈ T（如 T=32 时 AI≈32） |

> 注意 AI 这个缩写很容易跟人工智能混淆，本书约定：AI 单独出现且讲 Roofline 时指算术强度；AI-ML/大模型场景里指人工智能。在 Roofline 上下文里，AI 是硬件无关、算法相关的常数。

### 7.3 脊点 = 峰值算力 / 峰值带宽

脊点是硬件的固有属性，跟算法无关。它回答：算法的 AI 要多大，才能把算力这条水平线撞上？数学上就是令两条线相交：

**Roofline 脊点**

当 I < I\* 时，kernel 倾向于受带宽限制；当 I ≥ I\* 时，kernel 倾向于受算力限制。

把三代卡都算一遍（FP32 + HBM 带宽）：

-   **T4**：AI\* = 8100 GFLOPS / 320 GB/s = 25.3 FLOP/Byte。AI 要 ≥ 25.3 才能跑满算力。
-   **A100 40GB**：AI\* = 19500 GFLOPS / 1555 GB/s = 12.5 FLOP/Byte。HBM2e 带宽拉得高，脊点几乎砍半。
-   **H100 SXM**：AI\* = 51000 GFLOPS / 3350 GB/s = 15.2 FLOP/Byte。算力和带宽同时大涨，脊点反而比 A100 略升——这就是常说的"新卡对 kernel 算术强度更挑剔"的来源。

含义：T4 上一个 kernel 的 AI 必须大于 25.3 才能跑满算力；如果 AI 只有 1，则最多跑到 β × 1 = 320 GFLOPS，只占算力的 320/8100 ≈ 4%——这就是 memory-bound 时的浪费。把这套数字用 FP16 + Tensor Core 重算一遍会得到更低的脊点（因为 TC 把算力顶得更高），这就是为什么 LLM 推理几乎一律走 FP16/INT8 路径。

### 7.4 用 Roofline 判断 compute-bound vs memory-bound

**GPU 实测脊点对比**

| GPU | FP32 算力 | 带宽 | 脊点 AI\* | 含义 |
| --- | --- | --- | --- | --- |
| T4（推理入门） | 8100 GFLOPS | 320 GB/s | 25.3 | AI > 25 才能跑满算力 |
| V100（训练经典） | 15700 GFLOPS | 900 GB/s | 17.4 | 带宽相对宽裕 |
| A100 40GB | 19500 GFLOPS | 1555 GB/s | 12.5 | HBM2e 带宽极高，脊点更低 |
| H100 SXM | 51000 GFLOPS | 3350 GB/s | 15.2 | HBM3 + 极高算力 |

> **提示**：脊点越低意味着硬件越容易跑满算力——A100 脊点 12.5 比 T4 的 25.3 低，所以同样的 kernel 在 A100 上更容易达到 compute-bound。这也是为什么 A100/H100 做长序列 LLM 推理更香：带宽高，memory-bound kernel 的天花板被抬高了。

#### 瓶颈判定

有了 AI 和脊点，判断一个 kernel 是哪种瓶颈只需一行：

$$P(I) = \\begin{cases} \\beta I, & I < I^\* \\quad (\\text{memory-bound}) \\ \\Pi, & I \\geq I^\* \\quad (\\text{compute-bound}) \\end{cases}$$

```
if (kernel_AI < 脊点 AI*) {
    // memory-bound: 受带宽限制
    // 优化方向：减少访存 (tiling、kernel 融合、压缩、cache 复用)
    性能上限 = β × kernel_AI;
} else {
    // compute-bound: 受算力限制
    // 优化方向：减少计算（算法改进、Tensor Core、低精度）
    性能上限 = Π;
}
```

两种瓶颈的优化策略完全不同，方向选错就是白费力气：

-   memory-bound kernel 去减少计算量毫无意义，因为算力本来就跑不满，瓶颈在搬运。
-   compute-bound kernel 去减少访存也帮助不大，因为算力才是瓶颈，搬运早就不是问题。

LLM 推理的现实是：decode 阶段几乎全部 memory-bound（每步只算 1 个 token，但要读整个 KV Cache，AI 极低）；prefill 阶段长序列时偏 compute-bound（一次算很多 token，矩阵乘算力拉满）。这正解释了为什么 FlashAttention 优化的是 prefill（compute-bound 内做 fused kernel 减少 scores 显存峰值），而 PagedAttention / Continuous Batching 优化的是 decode（memory-bound 内减少访存浪费、提升带宽利用）。

---

### 7.5 实例：四个 kernel 在 Roofline 上的位置

#### memory-bound 区 vs compute-bound 区（T4 Roofline）

**图 7.2 memory-bound 区与 compute-bound 区。** 脊点 AI\* = 25.3 把图一分为二：左侧（AI 较小）受带宽限制，性能随 AI 线性提升，优化应减少访存；右侧（AI 较大）顶到算力上限，性能不再随 AI 提升，优化应减少计算。两类瓶颈的优化策略完全相反。

#### 把四个 kernel 落到 T4 的 Roofline 上

把 7.2 节表里的四个 kernel 落到 T4 的 Roofline 上，直觉会立刻清晰。先算每个的 AI 和可达性能，对照后面附上的 T4 实测带宽（vector add 实测约 263 GB/s，reduction 实测约 75–101 GB/s，matmul 用 cuBLAS 实测 304–483 GFLOPS）：

##### ① vector add: `c[i] = a[i] + b[i]`（FP32, N 元素）

**例 1：Vector Add, $c\_i = a\_i + b\_i$**

-   $F = 2N$（按原文口径；若一次加法计 1 FLOP，则 $F = N$）
-   $B = 4N + 4N + 4N = 12N$ Bytes
-   $I = \\dfrac{2N}{12N} \\approx 0.17$（按 $F = N$ 则约为 0.08）
-   $P\_{\\max} = \\min(8100,\\ 320 \\times 0.08) = 25.6$ GFLOP/s

原文给出的 T4 实测带宽约为 263 GB/s，折算约 21 GFLOP/s；结论为 **memory-bound**。

##### ② reduction: `s = sum(a)`（FP32, N 元素）

**例 2：Reduction, $s = \\sum\_i a\_i$**

-   $F = N$
-   $B = 4N$ Bytes
-   $I = \\dfrac{N}{4N} = 0.25$
-   $P\_{\\max} = \\min(8100,\\ 320 \\times 0.25) = 80$ GFLOP/s

原文给出的 T4 实测结果为：朴素版本约 19 GFLOP/s，warp shuffle 优化后约 25 GFLOP/s；结论为 **memory-bound**。

##### ③ matmul 朴素: `C = A·B`（FP32, N×N）

**例 3：朴素矩阵乘, $C = AB$**

-   $F = 2N^3$
-   $B\_{\\min} \\approx 12N^2$ Bytes（理论下界）
-   $B\_{\\text{实际}} \\approx 8N^3$ Bytes（朴素实现缺少复用）
-   $I \\approx \\dfrac{2N^3}{8N^3} = 0.25$
-   $P\_{\\max} = \\min(8100,\\ 320 \\times 0.25) = 80$ GFLOP/s

原文强调：缺少数据复用时，朴素实现的实际访存接近 $O(N^3)$，因而仍是 **memory-bound**。

##### ④ matmul tiled: `C = A·B`，T = 32 分块（FP32）

**例 4：Tiled Matrix Multiplication, T = 32**

-   $F = 2N^3$
-   $B \\approx \\dfrac{2N^3}{T}$
-   $I \\approx \\dfrac{2N^3}{2N^3 / T} = T = 32$
-   $P\_{\\max} = \\min(8100,\\ 320 \\times 32) = 8100$ GFLOP/s

计算量不变，但 shared memory 复用把算术强度推过脊点，理论瓶颈由带宽转向算力。

四个点画在图 7.3 上，差距一目了然：vector add 和 reduction 远在脊点左侧，趴在带宽斜线上；朴素 matmul 也是 memory-bound（这是初学者最常误以为 matmul 天生 compute-bound 的误区——朴素

7.5 实例：四个 KERNEL 在 ROOFLINE 上的位置

写法不是）；tiled matmul 跨过脊点，顶到算力水平线。同一个数学运算（matmul），朴素和 tiled 差 100 倍性能——这就是为什么 cuBLAS、cuDNN、FlashAttention 这类库要花极大工程去写 tiled kernel。

四个 kernel 在 T4 Roofline 上的位置：① vector add（AI=1685 → 25.6 GFLOPS）和 ② 朴素 matmul（AI=0.25 → BLAS/BS 上限 80 GFLOPS，但在 T4 上只跑出 0.05 左右的 GFLOPS，趴在了 bandwidth 斜线上）③ reduction（AI≈3.2）④ tiled matmul（T=3，P=8100 GFLOPS）都位于脊点（25.3）两侧。但朴素 matmul 也显 memory-bound，tiling 后才跨过脊点；同一数学运算，朴素 vs tiled 性能差 100 倍，这就是 cuBLAS/cuDNN/FlashAttention 的存在理由。

图 7.3 四个 kernel 在 T4 Roofline 上的位置。vector add、reduction、朴素 matmul 都在脊点左侧的 memory-bound 区，性能被带宽压在低位；tiled matmul 跨过脊点跑到 compute-bound 区，性能跃升到 8100 GFLOPS。朴素 matmul 不是天生 compute-bound，是 tiling 把它推过脊点的。

> **提示**
> 
> 把 7.5 节的四个点跟第 5 章的 MHA 对照：prefill 阶段长序列时，attention 的 QK^T 和 attn@V 是大矩阵乘，AI 高，接近 compute-bound；decode 阶段每步只算 1 个 token 的 Q，却要读整个 KV Cache，AI 极低，是 memory-bound。这就是为什么这两阶段要用完全不同的优化（FlashAttention vs PagedAttention）。

### 本章小结

-   Roofline 把算力上限和带宽上限画在一张对数图上：纵轴性能，横轴算术强度 AI。性能 = min(PI, β×AI)。
-   算术强度 AI = FLOPs / Bytes 是算法的固有属性，越大越偏 compute-bound；脊点 AI\* = PI/β 是硬件的固有属性，T4 上为 25.3，A100 12.5，H100 15.2。
-   AI < 脊点 → memory-bound，优化应减少访存；AI > 脊点 → compute-bound，优化应减少计算。方向选错就白费力气。
-   四个实例验证：vector add / reduction / 朴素 matmul 都趴在带宽斜线上（memory-bound），tiled matmul 跨过脊点顶到算力线（compute-bound）。同一运算，朴素 vs tiled 差 100 倍，这就是高性能库存在的理由。

---

### 第 7 章 · 补充图

**图 7.A** T4 / A100 / H100 三条 Roofline 对比（脊点右移）

-   对应章节：7.3 脊点
-   读图重点：同一 kernel 在不同硬件上的瓶颈位置可能发生变化。

---

下一段（朴素实现 → tiling → Tensor Core 的优化路径）请等下一轮整理。

第 7 章·补充图  
  
图 7.B  
优化让 kernel 在 Roofline 上移动  
(朴素 → tiling → tensor core)  
  
图 7.B 优化让 kernel 在 roofline 上移动 (朴素 → tiling → tensor core)  
![[Assets/4dc0ef711bf0d9e94f4a1f982c7a2f4f_MD5.jpg|Image]]![[Assets/632c5198443835aaed382df64db8faa6_MD5.jpg|Image]]![[Assets/dd37e6dc8c382146b3588ccb44b17a09_MD5.jpg|Image]]![[Assets/7f896e09f1b966f32c2ed61363d8f5ca_MD5.jpg|Image]]![[Assets/c74125387323b2733674380b73913bf7_MD5.jpg|Image]]![[Assets/dc0fa86ae18f8830c866112730481af7_MD5.jpg|Image]]![[Assets/507b3c1d4c780767c5ef25eb34f68723_MD5.jpg|Image]]![[Assets/79313e24e1000a1d3ae15ac08a3b6623_MD5.jpg|Image]]![[Assets/d41ec1db1f691e26e3685afc1e24a1c8_MD5.jpg|Image]]![[Assets/54a7882a9a4f184f1e17dd0708997448_MD5.jpg|Image]]![[Assets/7a7793a31f43c3b366c0c10a229e8da3_MD5.jpg|Image]]
一个 kernel 跑得慢，到底该减少计算，还是减少显存读写？  
  
这组图用 Roofline 把问题量化：先计算算术强度 \`AI = FLOPs / Bytes\`，再结合硬件脊点，判断 kernel 属于 compute-bound 还是 memory-bound。随后把 vector add、reduction、朴素 matmul 和 tiled matmul 逐一放到图上，解释数据复用和 tiling 为什么能让 kernel 沿 Roofline 向右上移动。  
  
文末两张补充图继续对比不同 GPU 的 Roofline，并展示从朴素实现到 tiling、Tensor Core 的优化路径。看完后，你就能判断优化重点应该放在计算、访存还是数据复用。  
  
#Roofline #CUDA #GPU性能 #AIInfra #大模型推理 #大模型 #算法 #算子开发

识别 12,368 字 · 本次未扣积分 · 积分余额 1200

AI整理设置可以[点此调整](https://my.bijitongbu.site/settings)

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/35f6b516-c6b5-41f9-9cfe-6922318b89a0?u=https%3A%2F%2Fwww.xiaohongshu.com%2Fdiscovery%2Fitem%2F6a955a3d00000000250197a1%3Fapp_platform%3Dios%26app_version%3D9.44.1%26share_from_user_hidden%3Dtrue%26xsec_source%3Dapp_share%26type%3Dnormal%26xsec_token%3DCBn1jrTcbOEZT6dwcUymmea8a-ZcDjWVzEWtgXd7Vj9ZY%3D%26author_share%3D1%26xhsshare%3DWeixinSession%26shareRedId%3DN0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8%26apptime%3D1788321631%26share_id%3D2f0201fba8da4306824cdf104533e7e9%26code%3D2vM5znQTsZ&s=vtoa)