---
author: AI Infra研究会
source: AI整理 - 小红书
url: https://www.xiaohongshu.com/discovery/item/6a95928e000000002802a05a?app_platform=ios&app_version=9.44.1&share_from_user_hidden=true&xsec_source=app_share&type=normal&xsec_token=CBn1jrTcbOEZT6dwcUymmea3aZuxvuz6sV8TIKzqQqRoQ=&author_share=1&xhsshare=WeixinSession&shareRedId=N0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8&apptime=1788320642&share_id=a72a32eab54b4c77a57e688cc384e841&code=9qEe72hRacd
saved: 2026-09-02 11:48:19
tags:
  - 笔记同步助手
id: e26b4eed-89fe-4ae0-af00-43a5f9c5fb0d
---

# CUDA编程：规约（Reduce）算子

### 00 一句话讲清：什么是规约

> **Reduce: many numbers in, one number out**

规约就是把一大堆数按某个规则合并成一个数（或者少得多的几个数）。求和、求最大值、求平均、求内积，都是规约。它的特征非常好认：输入是高维的，输出是低维的，信息在合并的过程中被压缩掉了。

跟逐元素算子对比一下就更清楚了：

-   **逐元素算子（Elementwise）**：输出第 i 个数只看输入第 i 个数，线程之间互不打交道，写起来一个循环就完了。
-   **规约算子（Reduce）**：输出的那一个数要看所有输入。线程之间必须交换数据、必须同步等待，还得考虑合并的顺序。

#### 为什么值得专门学

规约是 GPU 编程里第一个真正需要「线程协作」的算子，也是学 CUDA 的经典练手题。把 sum 这一个算子从最朴素写到接近带宽上限，基本上就把 GPU 优化的常用套路全过了一遍：

-   硬件常识：线程组织 / 内存分级 / SIMT / Bank Conflict / 原子操作
-   优化套路：消除 divergence、消除 bank conflict、展开、模板化、Grid Loop、向量化
-   现代写法：Warp Shuffle、两段式 kernel、数值精度处理

**本文路线图**：硬件常识 → 常见规约算子 → 三层规约框架 → v0~v7 优化之旅 → Warp Shuffle → 收尾策略 → 数值精度 → 行规约 → 如何判断优化到头。

---

### 01 先补齐几个硬件常识

> 不了解硬件，后面的优化会看起来像玄学

下面这几条是理解规约优化的最小知识集。

#### 1.1 线程是怎么组织的

从大到小是四层：

| 层级 | 说明 |
| --- | --- |
| Grid（网格） | 一次 kernel 启动的全部线程 |
| Block（线程块） | 调度到同一个 SM 上执行的一组线程，上限 1024 个。同一个 Block 内的线程可以共享 shared memory、可以用 `__syncthreads()` 互相等待 |
| Warp（线程束） | 32 个线程为一组，是硬件真正的调度单位。从 G80 到 H100，warp size 一直是 32，没变过 |
| Thread（线程） | 最小执行单元，有自己私有的寄存器 |

**关键点**：跨 Block 的线程无法直接通信、也无法互相等待。这句话直接决定了规约必须写成「分层」的形式——先在 Block 内部合并，再把各个 Block 的结果合并。

#### 1.2 内存是分级的

| 层级 | 特点 |
| --- | --- |
| 全局内存（HBM / 显存） | 容量大，但带宽只有约 1 TB/s 级别，延迟几百个周期 |
| 共享内存（Shared Memory） | 本质是片上 SRAM。Block 内可见，带宽是显存的上百倍，延迟低一两个数量级 |
| 寄存器 | 线程私有，最快，但数量有限 |

优化的总方针始终没变：**把数据尽快搬到更快的层级上，在那里把活干完，减少对显存的往返。**

#### 1.3 SIMT 与 Warp Divergence

同一个 warp 里的 32 个线程共用一个指令发射单元，也就是说它们只能执行同一条指令。

一旦代码里出现 `if (tid % 2 == 0)` 这种让同一 warp 内线程走向不同分支的写法，硬件只能：先让满足条件的线程跑、其他线程闲着，再反过来跑另一批——两个分支串行执行，时间直接翻倍。这就是 **warp divergence**。

反过来，如果分支的粒度是「整个 warp 要么全进要么全不进」，那就完全没有 divergence，因为不活跃的 warp 干脆不会被调度。

> 这一点是后面 v2 优化的核心。

#### 1.4 Shared Memory 的 Bank Conflict

共享内存在硬件上被切成 32 个 bank，可以同时服务 32 个不同 bank 的访问。

-   同一 warp 内 32 个线程访问 32 个不同的 bank → 一次搞定，完美。
-   同一 warp 内多个线程访问**同一个 bank 的不同地址** → 硬件只能排队串行，几路冲突就慢几倍。最坏是 32 路冲突，等于把并行度打回 1。
-   **特例**：多个线程访问同一个 bank 的同一个地址 → 这叫**广播**，硬件有专门优化，不算冲突。

**编号规则**：连续的 4 字节依次落在 bank 0、1、2、……、31，然后回绕。所以一旦线程访问的下标是「跳着走」的，比如步长 32，那所有线程就全都撞在同一个 bank 上。

#### 1.5 原子操作不是免费的

`atomicAdd` 能让不同 Block 往同一个地址累加，但代价是序列化：同一时刻只能有一个请求成功，其他排队重试。

如果几十万个 Block 全往一个地址上砸原子加，这个地址就成了整个 kernel 的瓶颈。

好消息是现代 GPU（Maxwell 之后）的原子操作是在 L2 缓存上做的，比早期在显存上做快得多，所以「每个 Block 出一个结果、原子加到全局」这种量级通常还扛得住。但如果连每个线程都去原子加，那必然崩。

#### 小结：五条硬件常识

1.  跨 Block 不能通信
2.  内存分级
3.  Warp Divergence
4.  Bank Conflict
5.  原子加会序列化

记住这五条，后面 v0 → v7 的每一步优化都能对应到其中一条，一点都不玄学。

### 02 常见的规约算子有哪些

合并规则可以换，骨架完全一样

规约的「合并规则」可以换，但骨架完全一样。这也是为什么值得把它写成模板：

| 算子 | 合并规则 | 典型出处 |
| --- | --- | --- |
| Sum | 相加 | BatchNorm 求均值、损失函数求和 |
| Max / Min | 取较大 / 较小 | MaxPooling、Softmax 的减最大值 |
| ArgMax | 比较并携带下标 | 分类推理取 top-1 |
| Mean | 先求和再除个数 | LayerNorm、全局平均池化 |
| Variance | 求和 + 求平方和 | LayerNorm、BatchNorm |
| Dot Product | 先逐元素相乘再求和 | 注意力打分、相似度计算 |
| All / Any | 逻辑与 / 逻辑或 | mask 判断、早停条件 |
| Norm | 平方和再开根 | 梯度裁剪 |

**算子融合的典型用法**

注意 Variance 和 Dot Product 这类，其实是「先做一次逐元素运算，再做一次规约」，工程上通常融合成一个 kernel：乘完直接留在寄存器里参与累加，不写回显存。这就是算子融合在规约上的典型用法。

**结合律**

还有一点值得记住：规约要求合并规则满足结合律，否则不能随便改变合并顺序。加法和取最大值都满足，所以我们才敢用树形结构去并行。而浮点加法严格说不满足结合律（有舍入误差），这就带来了后面要讲的确定性问题。

### 03 整体思路：三层规约

Thread-level → Block-level → Grid-level

因为跨 Block 不能通信，标准做法是分层：

**1\. 线程级（Thread-level）**

每个线程先自己在寄存器里串行累加一批数据（读几个就加几个，不用同步）。

**2\. Block 级（Block-level）**

Block 内的线程通过 shared memory 或 warp shuffle 做树形合并，得到一个 Block 的局部结果。

**3\. Grid 级（Grid-level）**

把各 Block 的局部结果合并成最终结果，要么用原子加，要么写到一块临时显存里再启动第二个 kernel 收尾。

后面所有的优化，都是在优化这三层里的某一层。

-   线程级 → 让每个线程多干活（v3、v6、v7）；
-   Block 级 → 消除 divergence / bank conflict，用 shuffle（v1、v2、v4、v5）；
-   Grid 级 → 固定 Block 数、原子加或两段式（v6、第六节）。

### 04 优化之旅：从朴素到打满带宽

假设是对一个长度 N 的 float 数组求和。

**baseline：CPU 串行**

一个循环从头加到尾，N-1 次加法全部串在一条链上，没有任何并行度。这是我们要打败的对手，也是验证正确性的参照。

注意 CPU 与 GPU 结果会有微小差异，比较时要用容差而不是判等。

**v0：共享内存 + 树形折半，但用了取模**

思路：每个线程搬一个数进 shared memory，然后每一轮让一半的线程把「自己」和「隔一段距离的那个」加起来，距离逐轮翻倍，log 轮之后结果落在 0 号位置。

```
__global__ void reduce_v0(const float* in, float* out, int n) {
    __shared__ float smem[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    smem[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) { // 问题就在这里
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, smem[0]);
}
```

两个明显的问题：

-   取模运算很慢，整数取模在 GPU 上要几十个周期，而且它出现在最内层循环里。
-   严重的 warp divergence。`tid % (2*s) == 0` 让同一个 warp 里只有零星几个线程干活，其他全在空跑，但整个 warp 的时间都被占着。

**v1：用乘加代替取模**

既然「每隔 2s 个线程干一次活」，那干脆让前面连续的一批线程直接算出自己该处理哪个下标：

```
for (int s = 1; s < blockDim.x; s *= 2) {
    int index = 2 * s * tid;
    if (index < blockDim.x) {
        smem[index] += smem[index + s];
    }
    __syncthreads();
}
```

好处是取模没了，活跃线程也变连续了（divergence 大幅缓解）。但访存下标是跳着走的：步长 2\*s 一旦达到 32，所有活跃线程就全撞在同一个 bank 上，最坏 32 路冲突。性能上去了，但没到位。

**v2：反转循环方向，彻底干掉 bank conflict**

这一步是整个优化里最巧妙的地方。把步长从「从小到大」改成「从大到小」：

```
for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
        smem[tid] += smem[tid + s];
    }
    __syncthreads();
}
```

变化看着很小，收益是双份的：

-   活跃线程永远是编号最小的那一批（`tid < s`）。前几个 warp 全员干活、后面的 warp 全员摸鱼，而全员摸鱼的 warp 根本不会被调度——divergence 归零。
-   访存下标完全连续（`smem[tid]` 和 `smem[tid+s]` 都是连续段），32 个线程落在 32 个不同 bank 上——bank conflict 归零。

一个循环方向的改动，同时解决了两个问题。

### 优化之旅（续）

#### v3 让每个线程多干一点活

前面的版本里，每个线程只搬一个数，然后立刻进入需要同步的树形阶段。这有两个浪费：Block 数量太多，意味着最后的原子加次数太多；单个线程的「计算/访存比」太低，还有大量空闲的寄存器和指令发射槽没用上。

改法：一个线程先读两个（甚至更多）元素，在寄存器里加完再放进 shared memory。Block 数量直接减半：

```
int i = blockDim.x * (blockIdx.x * 2) + threadIdx.x;
float v = 0.0f;
if (i < n)         v += in[i];
if (i + blockDim.x < n)  v += in[i + blockDim.x];
smem[tid] = v;
__syncthreads();
```

注意读的是 `i` 和 `i + blockDim.x`，不是 `2*i` 和 `2*i+1` ——必须保持相邻线程读相邻地址，否则全局内存的访存合并就被破坏了，代价远大于收益。这是新手最容易踩的坑。这一步通常是整条优化路径上收益最大的一步。

#### v4 展开最后一个 warp

树形规约到只剩 32 个线程（也就是一个 warp）以内时，情况变了：同一个 warp 内的线程天然是同步执行的，不再需要 `__syncthreads()`。而这时候还继续走循环，等于每轮都白付一次全 Block 同步的开销。所以把最后 6 轮手写展开：

```
__device__ void warpReduce(volatile float* smem, int tid) {
    smem[tid] += smem[tid + 32];
    smem[tid] += smem[tid + 16];
    smem[tid] += smem[tid + 8];
    smem[tid] += smem[tid + 4];
    smem[tid] += smem[tid + 2];
    smem[tid] += smem[tid + 1];
}
```

`volatile` 是必须的，不是可选的。没有它，编译器会觉得「这块 shared memory 反正没人改，我把它缓存到寄存器里吧」，结果各线程读到的是过期的旧值，答案直接错。`volatile` 强迫每次都真正去读写共享内存。（更现代的写法是用 `__syncwarp()` 或 cooperative groups，见第五节。）

#### v5 模板化，把循环开销也消掉

Block 大小在编译期其实是已知的，那就把它做成模板参数，让编译器在编译期就把循环条件算死、把分支全部剪掉：

```
template <unsigned int blockSize>
__global__ void reduce_v5(const float* in, float* out, int n) {
    // ...
    if (blockSize >= 512) { if (tid < 256) smem[tid] += smem[tid + 256]; __syncthreads(); }
    if (blockSize >= 256) { if (tid < 128) smem[tid] += smem[tid + 128];  __syncthreads(); }
    if (blockSize >= 128) { if (tid < 64)  smem[tid] += smem[tid + 64];   __syncthreads(); }
    if (tid < 32) warpReduce<blockSize>(smem, tid);
    // ...
}
```

那些 `if (blockSize >= 512)` 在编译期就被判定为真或假，假的整段代码直接消失，真的则展开成裸指令。循环变量的自增、比较、跳转全部没了——这就是所谓的零开销抽象。

#### v6 Grid Loop（网格跨步循环）

前面的版本里，Block 数量是跟着 N 变的。N 一大，Block 就成千上万个，调度开销和原子加竞争都跟着涨；N 小的时候又启动不满 GPU。Grid Loop 的思路是把 Block 数量固定成「刚好占满 GPU」的规模（一般按 SM 数量乘以每个 SM 能驻留的 Block 数来定），然后让每个线程用一个大步长在整个数组上循环走一遍，边走边在寄存器里累加：

```
float sum = 0.0f;
for (int i = blockIdx.x * blockDim.x + threadIdx.x;
     i < n; i += blockDim.x * gridDim.x) {
    sum += in[i];
}
smem[tid] = sum;
__syncthreads();
// 然后跟常规 Block 内规约
```

##### Grid Loop 的好处一串

-   步长是 `blockDim.x * gridDim.x`，相邻线程依然读相邻地址，访存合并完美保持。
-   寄存器累加阶段完全不需要同步，纯粹是「读 + 加」，计算访存比拉满。
-   数据规模和 kernel 配置解耦了：同一份配置能处理任意大的 N，也不会在 N 小时浪费。
-   Block 数固定，原子加次数固定，尾部效应（tail effect）也小。

#### 向量化访存

既然瓶颈在带宽，那就用更宽的指令一次搬更多数据。把 4 个连续的 float 打包成 float4 读：

```
const float4* in4 = reinterpret_cast<const float4*>(in);
int n4 = n / 4;
float sum = 0.0f;
for (int i = blockIdx.x * blockDim.x + threadIdx.x;
     i < n4; i += blockDim.x * gridDim.x) {
    float4 v = in4[i];
    sum += v.x + v.y + v.z + v.w;
}
// 尾部不足 4 个的元素单独处理
for (int i = n4 * 4 + blockIdx.x * blockDim.x + threadIdx.x;
     i < n; i += blockDim.x * gridDim.x) {
    sum += in[i];
}
```

配合 `__restrict__` 告诉编译器指针不重叠，能让它更放心地做指令重排和预取。两个注意事项：

1.  地址必须 16 字节对齐，否则 float4 访存直接出错。用 `cudaMalloc` 得到的首地址是对齐的，但如果是从中间偏移出来的子数组就要自己检查。
2.  尾部元素不能忘，N 不是 4 的倍数是常态。

#### Grid / Block 配置的演变

| 版本 | Grid 大小怎么定 |
| --- | --- |
| v0 - v2 | 跟着 N 变 |
| v3 - v5 | 跟着 N 减半 |
| v6 - v7 | 不看 N，按 GPU 的 SM 数量固定下来 |

#### 06 最后一层怎么合：原子加还是两段式

Grid 级合并的两条路线。

**A 原子加**

每个 Block 算完直接 atomicAdd 到全局那一个 float 上。

代码最简单，Block 数不多时性能也很好。

缺点是结果不确定——每次运行的累加顺序都不一样，浮点舍入误差不同，所以两次跑同一份数据可能得到略微不同的答案。这在调试和复现实验时非常烦人。

**B 两段式 kernel**

第一个 kernel 把每个 Block 的结果写到一块长度等于 Block 数的临时显存里，第二个 kernel（通常只用一个 Block）再把这些结果规约成最终答案。

多了一次 kernel 启动和一次显存往返，但结果是确定的、可复现的。

**中 工程上的折中：Decoupled Look-back / 单 kernel 多阶段**

用一个 kernel 内部的原子计数器判断自己是不是最后一个完成的 Block，由它顺手做收尾。这样既只启动一次 kernel，又保持了固定的合并顺序。CUB 里的一些实现走的就是这个路子。

#### 07 数值精度这件事

规约是深度学习里最容易出精度问题的算子。

原因很直接：要把成千上万个数加在一起，误差会累积。

① 串行累加最差

加到后面，累加器已经很大，再加一个很小的数时，小数直接被舍入吃掉。数据量越大越明显。

② 树形规约天然更准

因为每次相加的两个数量级相近，舍入误差不会被放大。这算是并行规约的一个意外红利——它不仅更快，通常还更准。

③ 累加器用更高精度

输入是 fp16 或 bf16 时，几乎必须用 fp32 做累加器，否则很快就加不动了。这也是 Tensor Core 默认「低精度输入、fp32 累加」的原因。

④ Kahan 求和

可以用一个额外的变量补偿每次的舍入误差，精度提升明显，代价是加法次数翻倍。对带宽受限的规约来说，多算几条指令基本不影响时间，所以在精度敏感的场景很值得用。

⑤ Softmax / LayerNorm 里的规约要特别小心

Softmax 必须先减去最大值再取指数，否则直接溢出；求方差不要用「平方和减均值平方」那种写法，数值上不稳定，宁可走 Welford 那种在线更新的方式。

#### 08 不只是「加成一个数」：行规约

按维度规约 · LayerNorm / Softmax 全是这个形态。

实际网络里更常见的是按某个维度规约，比如一个矩阵按行求和（LayerNorm、Softmax 全是这个形态）。这时候线程怎么映射就有讲究了：

一个 Block 管一行：最常见。Block 内做规约，天然不需要跨 Block 通信。适合行比较长的情况（比如几千个元素）。

一个 Warp 管一行：行比较短时用（比如几十到几百个元素），一个 Block 里塞好几个 warp，各管各的行，连 `__syncthreads()` 都不用。

一个线程管一行：行极短（几个元素）时才用，此时要保证相邻线程读的是相邻列，也就是数据布局得配合，否则访存合并全废。

**按列规约怎么办**

反过来，如果要按列规约（也就是跨行合并），那访存天然就是跳着走的。这时候要么调整线程映射让一个 warp 覆盖连续的一段列、在寄存器里纵向累加，要么先转置。

判断标准始终是那一条：同一个 warp 里的 32 个线程，读的地址是不是连着的。

#### 09 怎么知道优化到头了

规约是带宽受限算子，用 Roofline 判断。

规约是带宽受限算子：每个元素读一次、只做一次加法，算力根本用不满。判断优化空间的方法很简单：把「要读的总字节数」除以「显卡的实测显存带宽」，得到理论最短时间，再和实测时间对比。如果实测已经到理论值的九成以上，那就到头了，再折腾指令层面的优化也不会有收益。

**实测参考（RTX 4090，对 10 亿多个 float 求和）**

| 版本 | 耗时 | 有效带宽 |
| --- | --- | --- |
| v0 取模版 | 2.83 ms | 958 GB/s |
| v1 乘加下标 | 1.85 ms | 958 GB/s |
| v2 反转循环 | 1.63 ms | 956 GB/s |
| v3 单线掉双元素 | 1.12 ms | 956 GB/s |
| v4 展开末 warp | 1.12 ms |  |
| v5 模板展开 | 1.12 ms |  |
| v6 Grid Loop | 1.12 ms |  |
| v7 向量化访存 | 1.12 ms |  |

可以看到 v3 之后就饱和了。原因是这张卡的显存带宽本身在 1 TB/s 量级，958 GB/s 已经贴着上限；同时它的 L2 很大、指令发射极快，原子加的压力和循环控制的开销都被硬件吸收掉了，所以 v4 到 v7 那些指令层面的优化在这里显不出来。但这不代表 v4–v7 没意义：

-   换成老架构、或者共享内存吃紧、occupancy 上不去的场景，展开和模板化的收益会重新显现。
-   Grid Loop 的价值不在峰值性能，而在鲁棒性——它让同一份代码在 N 从几千到几十亿的范围内都表现稳定。
-   向量化访存在数据类型是 fp16 / bf16 时收益更明显，因为一条指令能搬 8 个元素，指令数省得更多。

换一台机器结论就可能变，所以永远要自己测。

![[Assets/c6e32b7e1aa47842487e0a7ec6e919f2_MD5.jpg|Image]]![[Assets/5ace9031d3cfb0a644e566b9510f60a1_MD5.jpg|Image]]![[Assets/a8fe40142f5b972a1839c9d7e650b489_MD5.jpg|Image]]![[Assets/d37843e6873cf882b2c456edab89fc2a_MD5.jpg|Image]]![[Assets/063f2c95df12a42e5fcf205c17eba250_MD5.jpg|Image]]![[Assets/c68b5bfa171c6929c4d4df0caaf1af73_MD5.jpg|Image]]![[Assets/c9691eb3ad3d7c9e5ac3c869ad33f642_MD5.jpg|Image]]![[Assets/3ed688034df352f6aef5dfb28d36f15a_MD5.jpg|Image]]![[Assets/e9b99963147553bad0a8cff6ff366257_MD5.jpg|Image]]![[Assets/6513782c5b98328a63b79e1886f04b5a_MD5.jpg|Image]]![[Assets/b70c23bd336388e94b8569d75e866e70_MD5.jpg|Image]]![[Assets/3307370f009e091a84dbd251bd53c36e_MD5.jpg|Image]]![[Assets/0d0267d08afc6e86f5a25d5b37cd6999_MD5.jpg|Image]]![[Assets/248b985773c2ee21a1552a9eff94e151_MD5.jpg|Image]]![[Assets/2747cd95e256f8fbfce55ffd7c1ab2b2_MD5.jpg|Image]]![[Assets/e36ccb21cdf952751209f9edd48a05ea_MD5.jpg|Image]]![[Assets/ae64e8d2dd12ccec5ea411d492e8e2c8_MD5.jpg|Image]]

#cuda #cuda编程 #cuda算子 #cuda面试 #cuda面试 #cuda配置 #cuda开发 #CUDA学习 #AIinfra #aiinfra学习

识别 10,326 字 · 本次未扣积分 · 积分余额 1200

AI整理设置可以[点此调整](https://my.bijitongbu.site/settings)

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/9ac3dba7-73e3-431a-8df1-c0167e8d3e23?u=https%3A%2F%2Fwww.xiaohongshu.com%2Fdiscovery%2Fitem%2F6a95928e000000002802a05a%3Fapp_platform%3Dios%26app_version%3D9.44.1%26share_from_user_hidden%3Dtrue%26xsec_source%3Dapp_share%26type%3Dnormal%26xsec_token%3DCBn1jrTcbOEZT6dwcUymmea3aZuxvuz6sV8TIKzqQqRoQ%3D%26author_share%3D1%26xhsshare%3DWeixinSession%26shareRedId%3DN0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8%26apptime%3D1788320642%26share_id%3Da72a32eab54b4c77a57e688cc384e841%26code%3D9qEe72hRacd&s=vtoa)