---
title: DeepEP 推理框架
source: https://zcno7tebsuja.feishu.cn/wiki/PYlVw2HiGivo8AkDcbNcsVdsnqh
tags:
  - AI-Infra
type: raw
topic: ai-infra
source_type: article
sub_area: inference
compile_status: compiled
routing_confidence: 1.0
routing_reason: my_study/raw 迁移
migrated_from: ai-infra/推理框架/DeepEP 推理框架.md
owner: topic:ai-infra
---
# MoE 通信到底在搬什么？All-to-All 和 All-Gather/Reduce-Scatter 一次讲清

## 从 dispatch / combine 看懂 All-to-All 与 All-Gather/Reduce-Scatter 的数据布局选择

> MoE=混合专家，EP=专家并行。

![[DeepEP 推理框架-1.jpg]]

MoE 的一句话定义是：**参数很多，但每个 token 只激活少数专家**。

这句话很容易让人只盯着“计算量省了多少”。但在多 GPU 训练或推理里，MoE 真正难的地方经常不是专家内部的矩阵乘法，而是 token 的位置变化。

一个 token 当前在 GPU0 上，不代表它需要的 expert 也在 GPU0 上。router 可能把它分给 GPU3 上的 Expert 6。于是 MoE 层必须完成两件事：先把 token 激活送到专家所在 GPU，再把专家输出送回 token 原来的位置。

这两件事通常叫：

- **dispatch**：把 token 送到对应专家；
- **combine / collect**：把专家输出按 gate 权重合并，并回到原 token 分片。

本文要讲的 All-to-All 和 All-Gather / Reduce-Scatter，不是两个孤立知识点。它们其实是在回答同一个问题：**MoE 的 dispatch / combine 到底应该怎样组织数据？**

![[DeepEP 推理框架-2.png]]

图 1 建议按 ①②③④ 看：token 先在源 GPU 的本地分片里，router 为每个 token 选择 Top-K expert，然后 dispatch 把 token 送到专家所在 GPU，最后 combine 把专家输出按 gate 权重合并，并恢复原 token 顺序。

MoE 的输出可以写成：

`y_t = Σ gate(t, e) · Expert_e(x_t)`

其中 `t` 是 token，`e` 是被选中的专家。通信方式不同，本质上是在改变 `x_t` 怎么到达 `Expert_e`，以及多个专家输出在哪里相加。

## 先把场景固定：专家被切到不同 GPU 上

普通 Transformer 的 FFN 层，每个 token 都走同一套参数。MoE 把 FFN 替换成多个 expert，router 对每个 token 做 Top-K 选择，例如 Top-1 或 Top-2。

如果专家都在同一张 GPU 上，通信问题不明显。但专家数量和参数规模一大，就会把专家分布到多张 GPU，这就是 Expert Parallelism，简称 EP。

一个简单的 EP 组可以这样理解：

- GPU0 持有 Expert 0、1；
- GPU1 持有 Expert 2、3；
- GPU2 持有 Expert 4、5；
- GPU3 持有 Expert 6、7。

现在 GPU0 上的 token A 被 router 选中 Expert 6，它就要去 GPU3；token B 被选中 Expert 2 和 Expert 5，它就要分别去 GPU1 和 GPU2。

所以 MoE 通信的核心不是“所有 GPU 交换所有东西”，而是：**每个 token 根据 router 结果，临时改变自己所在的 GPU；专家算完以后，它还要回到原来的 token 顺序里。**

接下来我们看两条路线。

第一条路线是 All-to-All：按 router 结果精准搬 token。

第二条路线是 All-Gather / Reduce-Scatter：先共享 token 视野，再本地筛选与归约。

## All-to-All：按路由结果，把 token 精准送到专家那里

All-to-All 是 MoE EP 中最直观、也最常见的通信路线。

它的思路像快递分拣：每个源 GPU 先根据 router 结果，把本地 token 按“目标专家所在 GPU”分桶。然后所有 GPU 同时做一次 All-to-All，GPU0 给 GPU1 发一批，给 GPU2 发一批，给 GPU3 发一批；其他 GPU 也做同样的事。

通信完成后，每张 GPU 手里拿到的，正好是本地专家需要处理的 token。

![[DeepEP 推理框架-3.jpg]]

图 2 的重点是四步。

① **分桶**：每个源 GPU 根据 router 结果，把本地 token 按目标 expert 所在 GPU 分桶。这里不仅要放 token 激活，还要记录 token 的原始位置、目标 expert id、gate 权重等元数据。

② **Dispatch A2A**：所有 GPU 做多对多交换。每个 rank 都可能给其他 rank 发送 token，也可能从其他 rank 接收 token。交换结束后，token 已经到达目标 expert 所在 rank。

③ **本地专家计算**：每张 GPU 只运行自己持有的 expert。为了提高 GEMM 效率，系统通常会把发给同一个 expert 的 token 拼成更规整的 batch。

④ **Combine A2A**：专家输出再通过一次 All-to-All 回到源 GPU。源 GPU 按 gate 权重加权求和，并把 token 输出恢复到原来的顺序。

所以一个 MoE 层的正向传播里，All-to-All 通常会出现两次：一次用于 dispatch，一次用于 combine。反向传播时，方向会反过来：combine 的反向类似 dispatch，dispatch 的反向类似 combine。

### 为什么 All-to-All 很自然？因为它足够稀疏

All-to-All 最大的优点是“只发必要 token”。

在 Top-1 MoE 里，一个 token 只去一个专家；在 Top-2 MoE 里，一个 token 通常去两个专家。假设 EP 组有 64 张 GPU，一个 token 实际只需要其中 1 到 2 张 GPU 看到它。All-to-All 不会把它广播给所有 GPU，而是直接送到目标专家所在 rank。

这非常符合 MoE 的稀疏性：**模型参数很多，但每个 token 只访问少量参数；通信也最好只围绕这些少量专家发生。**

工程上，All-to-All 还方便保持专家本地性。每张 GPU 只负责自己持有的 expert，拿到 token 后可以把同一专家的 token 拼成 batch，做更高效的 GEMM。

### All-to-All 的麻烦：不规则、负载不均、跨节点痛

All-to-All 的问题也来自它的优点：因为它按真实路由结果发送，所以通信形状天然不规则。

第一，专家负载可能不均。router 如果把太多 token 分给某几个 expert，那么对应 GPU 会收到更多 token，其他 GPU 可能空等。MoE 训练里常见的 load balancing loss、capacity factor、token dropping，本质上都在缓解这个问题。

第二，系统要维护复杂的元数据。token 发出去之前要分桶，回来之后要恢复原顺序；Top-2 时还要记录两个专家输出如何加权；不同 rank 之间的 send/recv split size 也可能变化。

第三，跨节点 All-to-All 往往很贵。单机 NVLink 里，多对多交换还能被高速互联兜住；一旦 EP 组跨节点，RDMA 带宽、网络拥塞、小包调度和同步等待都会放大 MoE 层的开销。

所以 All-to-All 的总结是：**它是稀疏搬运路线，适合 Top-K 小、EP 规模大、希望只移动必要 token 的场景；但它会带来不规则通信和负载均衡问题。**

## AG/RS：不是精准投递，而是先共享视野

All-to-All 的直觉是“token 去找专家”。

AG/RS 的直觉刚好反过来：**先让专家所在 GPU 看到更完整的 token 视野，再由每张 GPU 本地挑自己专家需要的 token。**

这里的 AG 指 All-Gather，RS 指 Reduce-Scatter。

![[DeepEP 推理框架-4.jpg]]

图 3 的关键不是“多了两个 collective”，而是数据布局变了。

① **All-Gather**：EP 组内每张 GPU 一开始只持有一部分 token。All-Gather 之后，每张 GPU 都看到了这一层的完整 token 视野。

② **本地筛选**：每张 GPU 在本地判断哪些 token 需要自己持有的 expert。需要的保留，不需要的丢弃。

③ **本地专家计算**：本地 expert 只处理筛选后留下的 token，并生成部分输出。注意，这里没有把 MoE 变成稠密模型；每张 GPU 仍然只运行自己持有的专家。

④ **Reduce-Scatter**：所有 GPU 按 token 维度把专家贡献求和，然后把最终 token 输出切回原来的 GPU 分片。

### All-Gather：dispatch 不再“投递”，而是“广播后筛选”

假设一个 EP 组有 4 张 GPU，每张 GPU 一开始只持有四分之一 token。All-to-All 的做法是：每张 GPU 根据 router 结果，把 token 发给目标专家所在 GPU。

AG/RS 的做法不同。它先执行 All-Gather，让 EP 组内每张 GPU 都拿到这一层的全部 token 激活。接下来，每张 GPU 在本地判断：哪些 token 需要我持有的专家？

- GPU0 只保留需要 Expert 0、1 的 token；
- GPU1 只保留需要 Expert 2、3 的 token；
- GPU2 只保留需要 Expert 4、5 的 token；
- GPU3 只保留需要 Expert 6、7 的 token。

不需要本地专家处理的 token，直接丢弃。

这一步看起来有点“浪费”：为什么要让所有 GPU 都看到所有 token？原因是它把不规则的稀疏投递，换成了规则的 All-Gather。通信库和硬件往往更擅长处理规则 collective，而不是每一层、每一步都变化的变长 All-to-All。

但这个“规则”不是免费的。EP 组越大，All-Gather 让每张 GPU 都看到全量 token 的成本越高，显存和带宽压力也越明显。

### Reduce-Scatter：combine 不只是“发回”，而是“求和后切分”

MoE 的 combine 在数学上是一个求和：

`y_t = Σ gate(t, e) · Expert_e(x_t)`

如果一个 token 选了多个专家，那么不同 GPU 可能各自产生一部分专家输出。最后需要把这些输出按 gate 权重加起来，并让 token 回到原来的分片位置。

All-to-All 的做法是把每个专家输出发回源 GPU，再由源 GPU 合并。

AG/RS 的做法是：每张 GPU 构造一个“部分输出”。本地专家算过的 token 位置上写入非零值，没有贡献的位置可以看作零。然后执行 Reduce-Scatter：

- **Reduce**：把各 GPU 对同一 token 的专家贡献相加；
- **Scatter**：把最终 token 输出切回原来的 GPU 分片。

这一步把“专家输出求和”和“结果返回 owner”合成了一个 collective。也就是说，RS 不是简单的通信替换，而是利用了 MoE combine 的数学结构。

AG/RS 的总结是：**它牺牲了一部分稀疏搬运的精确性，换来更规则的通信形状；dispatch 像共享视野，combine 像按 token 归约。**

## 直接对比：两种方式到底差在哪里？

可以用一个问题区分 All-to-All 和 AG/RS：**一个 token 会被多少 GPU 看见？**

在 All-to-All 里，token 只会被送到被选中专家所在的 GPU。Top-1 通常是一份，Top-2 通常是两份。通信量主要随 Top-K 增长，也受专家分布和路由负载影响。

在 AG/RS 里，dispatch 阶段会让 EP 组内每张 GPU 都看到 token。通信量对 Top-K 不那么敏感，但会随 EP 组规模变大而变重。

![[DeepEP 推理框架-5.jpg]]

图 4 里最值得看的不是表头，而是第三行“token 可见范围”。

All-to-All 让 token 通常只被 Top-K 对应的 rank 看到，所以更贴近 MoE 的稀疏性；AG/RS 则让 EP 组内 rank 先看到 token，再本地选择，因此通信形状更规则，但也更容易引入“多看、多存、多丢弃”的成本。

再看第四行“通信形状 / 工程代价”。All-to-All 的难点是消息大小不均、分桶复杂、容易受负载不均和跨节点影响；AG/RS 的难点是广播视野过大，显存和带宽压力可能被放大。

所以真正的差异不是一个 collective 对两个 collective，而是两种数据布局策略：**All-to-All 是按路由结果重排 token；AG/RS 是先扩展 token 可见范围，再把专家贡献规约回分片。**

## 三个容易误解的地方

### 误解一：All-to-All 才是 MoE 通信，AG/RS 不是

不是。

All-to-All 更贴近“token 按 expert 分发”的直觉，所以很多 MoE 系统和教程会首先这样解释。但从数据流看，只要能完成 dispatch 和 combine，AG/RS 也可以表达同类 MoE 通信，只是组织方式不同。

把它们放在同一张图里看，会更清楚：A2A 是“精准投递”；AG/RS 是“先共享，再筛选，再归约”。

### 误解二：All-Gather 一定更慢

也不能这么说。

All-Gather 可能搬了更多 token，尤其当 Top-K 很小、EP 组很大时，这个成本非常明显。但它的通信形状更规则，Reduce-Scatter 又能把求和和切分合在一起。在某些 Top-K 更大、token 触达更多 rank、或者 All-to-All 实现不理想的场景里，AG/RS 可能有竞争力。

更准确的说法是：**AG/RS 用冗余可见性换规则通信；All-to-All 用稀疏搬运换不规则通信。**

### 误解三：这是“一个 collective”和“两个 collective”的数量比较

不是。

All-to-All 路线在正向里通常也有 dispatch 和 combine 两次交换；AG/RS 也有 All-Gather 和 Reduce-Scatter 两个阶段。真正要比较的是：通信前后 tensor 怎么布局、token 复制了几份、每个 rank 收到的数据是否均匀、collective 是否容易和计算重叠。

也就是说，不要只数 collective 个数，要看数据流。

## 工程上怎么选：看四个问题

如果只想记一个方向，可以这样判断：

**Top-K 小、EP 组大、路由稀疏明显时，All-to-All 更自然；Top-K 变大、token 经常触达多个 rank、或者规则 collective 更容易吃满网络时，AG/RS 值得评估。**

但真实系统里，边界不会这么干净。更可靠的是看四个问题。

第一，看 Top-K 和 token 触达 rank 数。Top-K 越小，All-to-All 越能利用 MoE 的稀疏性；Top-K 越大，精准投递本身也要复制更多 token，AG/RS 的相对劣势可能缩小。

第二，看 EP 组规模。EP 组越大，All-Gather 的“人人都看见所有 token”越贵；All-to-All 只发目标 rank 的优势越明显。

第三，看网络拓扑。单机 NVLink、跨机 RDMA、PCIe 环境的瓶颈不同。All-to-All 怕小包和不规则流量，AG/RS 怕广播体量过大。

第四，看实现细节。MoE 通信不是裸 collective 就结束了，还包括 token permutation、capacity padding、expert load balancing、低精度 dispatch、通信计算重叠、反向传播中的反向 collective。不同框架和 kernel 的性能差异，可能比理论公式更大。

![[DeepEP 推理框架-6.jpg]]

图 5 可以作为一个直觉选型图。横轴表示 EP 组规模和跨节点程度增加，纵轴表示 Top-K 或每个 token 触达 rank 数增加。

左下角通常更偏向 All-to-All：Top-K 小、专家分布稀疏，精准搬运更省字节。右下角要警惕 AG 的广播成本：EP 组越大，所有 rank 看全量 token 越容易吃显存和带宽。

上方区域表示 AG/RS 值得评估：当 Top-K 变大、token 触达 rank 数增加、系统更看重规则 collective 时，广播后筛选的劣势可能被规则通信抵消。

但灰区一定要实测，因为拓扑、负载均衡、capacity padding、kernel 实现和通信计算重叠都可能改变结论。

所以，选型时不要把问题问成“MoE 到底应该用 All-to-All 还是 AG/RS”。更好的问法是：

**在我的 EP 规模、Top-K、网络拓扑和实现条件下，哪种数据布局让 token 搬得更少、等得更少、算得更满？**

## 一句话总结

如果你只记一句话：

**All-to-All 是“按照 router 的结果精准搬 token”；All-Gather / Reduce-Scatter 是“先让 EP 组内 GPU 看到完整 token 视野，再把专家结果归约回原分片”。**

它们不是两个割裂的通信知识点，而是 MoE 专家并行里 dispatch / combine 的两种数据布局选择。

前者更稀疏，后者更规则；前者怕不均匀和跨节点多对多，后者怕冗余广播和显存压力。真正把 MoE 通信想清楚，不是记住某个 collective 的名字，而是看懂 token 在专家并行组里如何去、如何算、如何回来。
