---
author: 芯旮旯
source: 微信公众号
url: https://mp.weixin.qq.com/s?__biz=Mzg5MzU0OTE0OA==&mid=2247484348&idx=1&sn=9625029ecfef16d890a45a9382e8c28a&chksm=c1a908b7788d34cf02c95b506ce289fc38a3708ad995772758475698a4de04a59b9dabdf84d8&mpshare=1&scene=1&srcid=0908GnZZuaosSyywf2jgcrQD&sharer_shareinfo=7049cca58492babcdf3039aa95f5cd8b&sharer_shareinfo_first=7049cca58492babcdf3039aa95f5cd8b#rd
saved: 2026-09-08 13:36:56
tags:
  - 笔记同步助手
id: 7e61eb23-1215-43dc-8c92-cb49bbf34b3b
---

公众号名称：AI芯旮旯

作者名称：芯旮旯

发布时间：2026-08-15 10:53

Grouped GEMM, 顾名思义，支持不同形状矩阵分组的 GEMM。本文试图回答以下三个问题：

1\. Grouped GEMM 到底解决了什么问题？

2\. 为什么 Batch GEMM 不够用？

3\. 在 A100 和 H20 这两代 GPU 上，优化策略为何截然不同？

  

## 一、从Batch GEMM到Grouped GEMM

先看 Batch GEMM 的数学定义：

C\[i\] = A\[i\] × B\[i\]，i = 0, 1, ..., batch\_size - 1

关键约束：所有 A\[i\] 形状相同（均为 M×K），所有 B\[i\] 形状相同（均为 K×N）。GPU 上单个 kernel 启动，三维 Grid 覆盖全部计算，内存连续、访存合并，一切都很好。

问题出在"形状相同"上。当各组的 M 维度不一样大，Batch GEMM 的做法是 Padding**，**把所有组对齐到最大值。

举一个具体例子：3个请求，M 分别为 2、4、8，假设K=N=8。Pad到M=8 后计算量为 3×8×8×8 = 1536，有效计算为 2×8×8 + 4×8×8 + 8×8×8 = 896，浪费约42%。

Grouped GEMM 取消了"形状相同"的约束：

C\[i\] = A\[i\] × B\[i\]，A\[i\] ∈ R^(Mi×K)，B\[i\] ∈ R^(K×Ni)

每个组独立指定形状，单次 kernel 启动，内部动态调度，零 Padding。

  

## 二、LLM 推理中的 Grouped GEMM

Batch GEMM 的 Padding 浪费在 LLM 推理中特别严重，原因有两个：

**Continuous Batching**

不同请求的序列长度天然不同。Decode 阶段，有的请求刚生成了 1 个 token，有的已经生成了 32 个。Attention 计算中的 Q×K^T，每个请求的 M 维度就是当前 token 数，组间差异极大。

### MoE 路由

以 DeepSeek-V3 为例，256 个路由专家中每个 token 只激活 8 个。不同专家分到的 token 数差异巨大，热门专家可能分到上百个 token，冷门专家只有个位数。FFN 计算中的 gate×weight 就是典型的 Grouped GEMM：每个专家是一个 Group，M 就是该专家收到的 token 数。

两个因素叠加，Grouped GEMM 在 LLM 推理中分组数量=batch\_size× num\_activated\_experts（MoE 场景），或batch\_size × num\_heads（Attention 场景），各组M维度极不规则，Padding 浪费率轻松超过 50%。

  

## 三、Prefill与Decode优化策略

讨论 Grouped GEMM 优化之前，必须先区分 Prefill 和 Decode 两个阶段——这不仅是概念区分，而是直接决定优化策略选择的关键。

| 维度 | Prefill | Decode |
| --- | --- | --- |
| M 维度 | 大（128～4096） | 小（1～32） |
| 算术强度 | 高（计算密集） | 低（访存密集） |
| 核心瓶颈 | 算力 | 带宽 |

Prefill 阶段，M 远大于 64，WGMMA 的 M=64 约束天然满足，核心任务是喂饱 Tensor Core。

Decode 阶段，M 极小（1～32），WGMMA 的 M=64 成为硬约束，SwapAB 应运而生；同时 token 按路由分散到不同专家，负载极度不均，Block Swizzling 变得关键。

同一个优化策略，在两个阶段效果可能截然相反**。**比如 SwapAB，Prefill 阶段用了反而引入额外转置开销；Block Swizzling 在 MoE Decode 中价值最大，在 Prefill 中意义有限。

  

## 四、A100：喂饱 Tensor Core

A100 是带宽受限的卡（2.0 TB/s HBM，624 TOPS INT8），优化重心是让 Tensor Core 不闲着。

MMA 指令集：灵活但昂贵

A100 的 Tensor Core 驱动指令是 `mma.sync`，Warp 级同步，32 个线程协同发射。操作数必须预加载到寄存器，结果也写回寄存器。关键优势：M 维度无硬性对齐要求，小 M 场景直接计算，无需绕道。

SASS 指令映射：

-   FP16 → HMMA.16816（Tensor Core）
-   INT8 → IMMA.16832（Tensor Core）
-   INT4 → IMMA.16864（Tensor Core 原生支持）

注意 INT4 在 A100 上走 Tensor Core 而非 CUDA Core，K 维度 tile 为 64（INT8 的 2 倍），吞吐密度更高。

四项优化手段

### 1\. 合并分组（Group Fusion）

当多个 Group 的 M 都较小时（如 M=16），每个 Group 单独计算无法充分利用 Tensor Core 的吞吐能力。Group Fusion 的做法是：将多个小 Group 在逻辑上拼接成一个大的 GEMM，一次 kernel 调用完成所有计算，而非启动多个小 kernel。

具体怎么拼？假设有 8 个 Group，每个的 A 矩阵是 \[16, K\]，B 矩阵是 \[K, N\]。Fusion 后在逻辑上构造出一个 \[128, K\] 的大 A 矩阵，把 8 个小 A 沿 M 方向首尾相接。这个大矩阵在物理内存中并不存在，而是通过一个指针数组（或偏移量数组）来维护每个小 A 的起始地址和 M 大小。CUDA 核函数内部遍历这个指针数组，逐个取出小 A 进行分块计算，但从调度器视角看，这是一个单一的、M=128 的大 GEMM 任务，足以喂饱 SM。

适用条件：多个 Group 的 K 和 N 必须相同（这是 Grouped GEMM 的前提），只有 M 可以不同。Fusion 通常只合并 M 较小的 Group，因为 M 越大，单个 Group 本身已足以利用 Tensor Core 并行度，无需合并。

**2\. Block Swizzling**：解决Group 之间大小不均带来的负载失衡问题。

具体来说，每个 Group 的矩阵乘法会被切分成若干个CTA（Cooperative Thread Array，即 CUDA 中的 Thread Block），每个CTA 负责输出矩阵的一个 Tile。问题在于：大Group 产生大量 CTA，小Group 只产生少数几个 CTA。

如果按 Group ID 顺序提交 CTA（如 G1 的所有 CTA 排完再排 G2 的），硬件调度器只是简单的 FIFO（先来先服务），很可能出现"前半程 SM 全在忙大 Group，后半程只剩小 Group、大量 SM 空闲"的局面。

Block Swizzling 的做法是：在软件层打乱 CTA 的提交顺序——不按 G1、G2、G3……的顺序提交，而是采用 Round-Robin 交错方式（G1\_CTA1, G2\_CTA1,G3\_CTA1, G1\_CTA2, G2\_CTA2……），重排CTA 启动顺序，引导硬件调度器（GigaThread Engine）将 CTA 更均匀地分发到各 SM，将"先大后小"的集中式负载变为"大小穿插"的均匀分布。

**3\. L2 缓存驻留**：A100 的 40MB L2 在 MoE 场景中价值显著。

同一 Group（即同一专家）在计算中反复访问其权重 B，B 的 tile 首次从 HBM（数百纳秒）加载到 L2 后，后续访问可直接命中 L2（数十纳秒），大幅降低访存延迟。Prefill 阶段 M 较大，同一 Group 内部的多次计算复用同一份 B 的 tile，命中率理想；Decode 阶段 Group 数量暴增（每个 token 独立成组），但单组 M 仅为 1，L2 的收益主要来自不同 Group 的权重 B 在 SM 间的自然复用，而微小 Group 带来的负载不均问题则由 Block Swizzling 解决。此外，所有专家权重在显存中连续存放，有利于预取和 Cache 局部性，进一步提升命中率。

**4\. INT8/INT4 量化加速**：A100 的 INT8 和 INT4 均有 Tensor Core 原生支持，吞吐翻倍。但 INT8 要求 K 为 32 倍数，INT4 要求 K 为 64 倍数。

  

## 五、H20：显存带宽之王

前述A100的优化手段在H20上并非全部适用，根本原因在于两代芯片的瓶颈发生了转移：

**Group Fusion** 在A100上效果显著，因为M越大越能喂饱Tensor Core；但H20的WGMMA有M=64的硬约束，且算力本身偏弱，Fusion后即便达到M=64，Tensor Core也远未饱和，收益被稀释。更关键的是，Fusion强行改变M维度后，会与SwapAB的触发条件（M<32）冲突，实践中两者互斥，通常二选一。

**L2 Cache驻留** 在A100上是核心优化，因为HBM带宽是瓶颈；H20的HBM带宽翻倍至4.0 TB/s，L2命中的边际收益下降，虽仍有价值，但不再是决定性手段。

**INT8/INT4量化**被H20的FP8路线取代——FP8 Tensor Core吞吐是BF16的2倍，精度损失更小，且无需K对齐到32/64的硬性要求，成为H20的首选。

H20 是典型的"算力换显存"芯片（148 TFLOPS，4.0 TB/s 带宽），带宽充裕而算力有限，如何将每一Flops计算效率发挥到极致至关重要。

WGMMA 指令集：高效但有限制

H20 的核心指令是 `wgmma.mma_async`，Warp Group 级（128 线程），异步执行。**M 维度固定为 64**，这是 SwapAB 存在的根本原因。

WGMMA 的真正优势在于以共享内存为中心：Tensor Core 直接读 SMEM，无需寄存器中转，大幅降低寄存器压力。配合 TMA（Tensor Memory Accelerator），单线程即可发起 HBM→SMEM 异步传输，其余线程同时执行计算，构成双缓冲流水线：

不同 Group 的权重 B 形状一致，TMA 只需切换基地址即可预取下一组，调度开销极低。

SwapAB：把 M 的限制变成 N 的自由

WGMMA 要求 M=64，但 N 只需是 8 的倍数。SwapAB 的核心变换：

C\[M,N\] = A\[M,K\] × B\[K,N\] ⇒ C^T\[N,M\] = B^T\[N,K\] × A^T\[K,M\]

原始问题中 M=16（不满足 M≥64），SwapAB 后变成新问题中 N=16（满足 N 为 8 倍数），完美绕过硬件约束。

LMSYS 在 H20 上部署 DeepSeek-R1 的实测：BS=2 提升 8.1%，BS=4 提升 7.7%，BS=20-56 仅提升 2%——M 越大，SwapAB 收益越小。

> SwapAB 是计算等价变换，理论上不影响精度。但 FP8 低精度下累加顺序改变可能引入舍入差异。FlashInfer 选择 M=32 作为自动切换分界点，M≥32 用常规内核。

**六、小结**

Grouped GEMM 的本质，是软件的不规则性与芯片规则性之间的矛盾：LLM 推理天然产生变长分组，而 GPU 的 SIMT/Tensor Core 天然需要规则的分块。

三条核心认知：

**1\. 阶段决定策略。**Prefill 的 M 大，核心是喂饱算力；Decode 的 M 小，核心是绕过对齐限制 + 负载均衡。

**2\. 架构决定路径。**A100 的 MMA 灵活但寄存器贵，优化靠合并分组和L2驻留；H20的WGMMA 高效但M有限制，优化靠SwapAB和TMA流水线。

**3\. 计算库选型因地制宜。**DeepGEMM 为 MoE Decode 深度定制（Swizzle + FP8 + JIT），CUTLASS 追求全场景通用（全类型 + 可定制 epilogue）。没有最好，只有最匹配场景的选择。

**理解底层原理，一起为自己的核心价值加分！**

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/120ad60c_1788845815532?u=https%3A%2F%2Fmp.weixin.qq.com%2Fs%3F__biz%3DMzg5MzU0OTE0OA%3D%3D%26mid%3D2247484348%26idx%3D1%26sn%3D9625029ecfef16d890a45a9382e8c28a%26chksm%3Dc1a908b7788d34cf02c95b506ce289fc38a3708ad995772758475698a4de04a59b9dabdf84d8%26mpshare%3D1%26scene%3D1%26srcid%3D0908GnZZuaosSyywf2jgcrQD%26sharer_shareinfo%3D7049cca58492babcdf3039aa95f5cd8b%26sharer_shareinfo_first%3D7049cca58492babcdf3039aa95f5cd8b%23rd&s=obsidian)