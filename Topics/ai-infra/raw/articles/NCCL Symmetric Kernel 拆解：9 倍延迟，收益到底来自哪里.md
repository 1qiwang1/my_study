---
title: "NCCL Symmetric Kernel 拆解：\"9 倍延迟\"，收益到底来自哪里"
source: "https://zhuanlan.zhihu.com/p/2062623313650771532"
author:
  - "[[上班吃热干面]]"
published:
created: 2026-08-20
description: "NCCL_Symmetric_Kernel_拆解 摘要： 本文以 NCCL 的 Symmetric Kernel 和 NVLink SHARP 为切入点，梳理 AllReduce / AllGather / ReduceScatter 在 Symmetric Memory 与 NVLS 场景下的实现逻辑。 此外，借助 NCCL …"
tags:
  - "clippings"
type: raw
topic: ai-infra
source_type: article
sub_area: foundation
compile_status: compiled
routing_confidence: 1.0
routing_reason: my_study/raw/clippings 迁移
migrated_from: clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
owner: topic:ai-infra
---
58 人赞同了该文章

NCCL\_Symmetric\_ [Kernel](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=Kernel&zhida_source=entity) \_拆解

> **摘要：** 本文以 NCCL 的 Symmetric Kernel 和 [NVLink](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=NVLink&zhida_source=entity) SHARP 为切入点，梳理 AllReduce / AllGather / [ReduceScatter](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=ReduceScatter&zhida_source=entity) 在 Symmetric Memory 与 NVLS 场景下的实现逻辑。  
>   
> 此外， **借助 NCCL 内部的 kernel 代价模型和实测数据，** 把 **“性能收益到底来自哪里”这个问题逐项理清** 。 网上讲 Symmetric Memory [注册机制](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%B3%A8%E5%86%8C%E6%9C%BA%E5%88%B6&zhida_source=entity) 和用法的文章不少，但把收益来源拆开揉碎讲的并不多——这也是笔者想补上的一块。文章不会陷进逐行代码，重点是讲清楚数据怎么流动、账怎么算：知其然，也知其所以然。  
>   
> 希望能对大家理清这些实现的底层逻辑和收益来源有所帮助~

### 1 背景

NVSHMEM 玩了很多年的对称内存，NCCL 自己也早有基于SHARP的NVLS原语。到了 2.27，NCCL 憋了个大的：正式引入 Symmetric Memory，并在这套地址体系之上，结合拓扑层面的重新设计，把 SHARP 的能力重新组织了一遍，一口气端出了一整套 Symmetric Kernel，核心目标是优化延迟瓶颈场景。

了解过这个特性的朋友，多半都读过 NVIDIA 那篇官方博客（ [Enabling Fast Inference and Resilient Training with NCCL 2.27](https://link.zhihu.com/?target=https%3A//developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27/) ），里面放了这样一张图：

![](https://pic3.zhimg.com/v2-48cc9d0df48157d6745d0884489ee67c_1440w.jpg)

图 1：官方博客中 NCCL 2.26 vs 2.27 的 AllReduce 延迟对比（GB200，32 ranks）。小消息延迟最高降低 9 倍。

小消息延迟直降 9 倍，全消息段普遍受益。第一眼看到，叹为观止；再看一眼，心生好奇，收益到底来自哪里。于是自然生出三个问题：

1. **这些收益，全是 Symmetric Memory 和 SHARP 这两个特性的功劳吗？**
2. **如果不全是，各方的贡献分别有多少？**
3. **这些 [Symmetric Kernel](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=3&q=Symmetric+Kernel&zhida_source=entity) 内部到底是怎么实现的？**

带着这三个问题，笔者把 NCCL 里 Symmetric Kernel 相关的代码捋了一遍（本文基于 NCCL 2.30 的代码），试着把这笔账算清楚。 **此处只讨论单机场景** ，多机（GIN 路径）的水更深，留待以后。

另外，Symmetric Kernel 的 [拓扑算法](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%8B%93%E6%89%91%E7%AE%97%E6%B3%95&zhida_source=entity) 和 vLLM Custom AllReduce 相似度很高，后文会反复拿它作参照。笔者之前写过一篇 [《以 vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化》](https://zhuanlan.zhihu.com/p/2036554187035644932) ，感兴趣的话可以简单看看，读过的话，看本文会更顺。

### 2 基础知识

正式讲 kernel 实现逻辑和性能收益之前，先来简单了解三个概念。

### 2.1 何为Symmetric Memory：

回想一下传统做法：进程间要做 GPU 通信，每块 buffer 都得走一遍 [IPC](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=IPC&zhida_source=entity) 注册、交换 handle，每个进程才能拿到其他 GPU 上的地址。buffer 一多、一换，注册开销和管理复杂度都跟着来。

Symmetric Memory 的思路是 [内存池化](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%86%85%E5%AD%98%E6%B1%A0%E5%8C%96&zhida_source=entity) ：每张卡预留一段内存，集体注册成一个统一编址的虚拟地址窗口，并保证同一个 buffer 在所有 rank 上的偏移完全一致。注册完之后，kernel 里访问远端数据就变成了一件很朴素的事—— **本卡地址加一个固定偏移，就是对面卡上相对应的同一个位置的 buffer** 。

至于 [地址映射](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%9C%B0%E5%9D%80%E6%98%A0%E5%B0%84&zhida_source=entity) 和注册的实现细节，网上已有不错的文章，这里简单知道“偏移一致、 [直接寻址](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E7%9B%B4%E6%8E%A5%E5%AF%BB%E5%9D%80&zhida_source=entity) ”这个基本概念就够了。

![](https://pic3.zhimg.com/v2-9776eae5a7b31aa94d684143d6b67c3a_1440w.jpg)

图 2：Symmetric Memory 示意——各卡预留内存注册成统一的虚拟地址窗口，跨卡访问只差一个偏移。

### 2.2 NVLink SHARP：让NVSwitch替 GPU 干活

SHARP（Scalable Hierarchical Aggregation and Reduction Protocol）原本是 InfiniBand [交换机](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E4%BA%A4%E6%8D%A2%E6%9C%BA&zhida_source=entity) 上的在网计算技术；从 Hopper 一代的 NVSwitch 开始，同样的思路搬进了 NVLink 域，也就是 NVLS。落到 [CUDA](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=CUDA&zhida_source=entity) 指令层面，是一类叫 multimem 的 [PTX 指令](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=PTX+%E6%8C%87%E4%BB%A4&zhida_source=entity) ，配一种特殊的 **[多播地址](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%A4%9A%E6%92%AD%E5%9C%B0%E5%9D%80&zhida_source=entity)** ——一个多播地址背后，站着 N 张卡上的 N 份 [物理内存](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E7%89%A9%E7%90%86%E5%86%85%E5%AD%98&zhida_source=entity) ：

- `multimem.ld_reduce` ：发一条 load，NVSwitch 从 N 张卡各取一份数据（包括自己）， **在NVSwitch内部完成归约** ，只把一个结果送回发起者。GPU 拿到的直接就是和。
- `multimem.st` ：发一条 store，NVSwitch 把这份数据 **复制成 N 份** ，分发给组内所有卡。

一条指令，驱动 N 份数据在NVSwitch里流动——这是后文所有“MC”（Multicast）字样 kernel 的 [物理基础](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E7%89%A9%E7%90%86%E5%9F%BA%E7%A1%80&zhida_source=entity) 。

### 2.3 Symmetric kernel 名字含义

NCCL 源码里的 kernel 列表（ `src/include/sym_kernels.h` ），一串名字颇有 [密码学](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%AF%86%E7%A0%81%E5%AD%A6&zhida_source=entity) 气息： `AllReduce_RSxLDMC_AGxSTMC` 、 `AllGather_TmaSTMC` ……

![](https://pic4.zhimg.com/v2-f31dedb0dbd12e3f3d146b9393ef5679_1440w.jpg)

图 3：当前 NCCL 支持的 symmetric kernel 一览。

其实命名规则相当整齐，掌握几个 [词根](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E8%AF%8D%E6%A0%B9&zhida_source=entity) 就能见名知义：

| 词根 | 含义 |
| --- | --- |
| AG / RS | AllGather / ReduceScatter，作为算法阶段出现在名字里 |
| LD / ST | 跨卡搬数用读远端（load）还是写远端（store） |
| LL | Low Latency 协议：8B 数据配 8B 标志位打包成 16B，一条指令同时完成传数与同步 |
| MC | Multicast，即 NVLS：借 NVSwitch 做在网归约与多播 |
| Tma | Tensor Memory Accelerator，异步搬数据 |
| \_R | 收尾时在本地做一次 Reduce |

`AllReduce_RSxLD_AGxST` ——先用“读远端”做一遍 ReduceScatter，再用“写远端”做一遍 AllGather；

`AllReduce_AGxLL_R` ——用 [LL 协议](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=LL+%E5%8D%8F%E8%AE%AE&zhida_source=entity) 做全量 AllGather，收齐后本地 Reduce。是不是一下就好理解了。

名字看着多，骨架其实只有两副： **1-Stage** （一步到位，适合小消息）和 **2-Stage** （先分片归约再收集，适合大消息），其余都是在这两副骨架上叠 LL / [TMA](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=TMA&zhida_source=entity) / MC 的 [排列组合](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%8E%92%E5%88%97%E7%BB%84%E5%90%88&zhida_source=entity) 。这套拓扑与 vLLM Custom AllReduce 的 1-stage / 2-stage 如出一辙——但 [数据传输](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%95%B0%E6%8D%AE%E4%BC%A0%E8%BE%93&zhida_source=entity) 方式上各有取舍，下面展开。

（列表里还有几个带 `RailA2A` / `RailRing` 字样的，是多机路径，本文按下不表。）

### 3 四种玩法：以 AllReduce 为例逐个拆解

### 3.1 小消息的答案：AGxLL\_R——数据即同步

**核心思想：每张卡把自己的完整数据写给所有卡，各卡收齐后在本地完成 Reduce，写进自己的输出。** 对每张卡来说相当于先做了一次 AllGather，这便是名字里 AG 的来历。

![](https://pic2.zhimg.com/v2-af23b459789e661d2aea37e8e42114c7_1440w.jpg)

图 4：AGxLL\_R 数据流（以 4 卡为例）。数据经由每张卡的 LL slot buffer 中转，而非直写用户 buffer。

拓扑上它和 vLLM 的 1-stage 是同一个思路，但数据传输有两处明显不同：

其一，方向相反。NCCL 选择 **写远端** （把数据推给其他GPU），vLLM 是 **读远端** （从其他GPU拉取数据）。

其二，NCCL 用了 **LL（Low Latency）协议** 。每条写指令固定搬 16 字节，格式是 `{data_lo, epoch, data_hi, epoch}` ——8B 有效数据拆成两半，中间夹着两份 epoch 标志。接收方轮询这 16B，直到两个标志位都等于当前轮次的 epoch，才认这 8B 数据有效。数据和标志排叠在一起、靠一条 `st.relaxed.sys.v4.u32` 写出。

```cpp
// 简化示意（节选自 LL 广播路径,multimem 开关决定写 N 次还是写 1 次）
// multimem == false：对每个 rank 各写一条
for (每个 rank r, 共 nRanks 个) {
  uint4* buf = ncclGetResourceBufferPeerPointer(comm, handle.bufHandle, team, r);
  buf += slotOffset + elt;
  // 一条 16B 写: {data_lo, epoch, data_hi, epoch}
  asm volatile("st.relaxed.sys.v4.u32 [%0],{%1,%3,%2,%3};"
               :: "l"(buf), "r"(u32[0]), "r"(u32[1]), "r"(epoch));
}

// multimem == true：只写一条,地址换成多播地址,NVSwitch进行数据分发
uint4* bufmc = ncclGetResourceBufferMultimemPointer(comm, handle.bufHandle, mmHandle);
bufmc += slotOffset + elt;
asm volatile("st.relaxed.sys.v4.u32 [%0],{%1,%3,%2,%3};"
             :: "l"(bufmc), "r"(u32[0]), "r"(u32[1]), "r"(epoch));
```

这个设计换来的就是 **全程没有 barrier** 。每 8B 数据自带 [同步信号](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%90%8C%E6%AD%A5%E4%BF%A1%E5%8F%B7&zhida_source=entity) ，写到即同步到。作为对比，vLLM 的做法是数据就位后先做一次全卡 barrier，各卡再互相读取——而一次跨卡 barrier 的往返就是 [微秒级](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%BE%AE%E7%A7%92%E7%BA%A7&zhida_source=entity) ，对小消息来说这就是主要成本。LL 的代价则是带宽减半（一半字节是标志位），拿带宽换延迟，小消息场景稳赚。

顺带提两个实现上的巧思：跨卡数据并不直接写进对方的用户 buffer，而是写进一块专门的 LL 资源区（slot buffer），接收方从自己的资源区里取；每轮通信结束 epoch 自增并翻转双缓冲，旧数据的标志位自然对不上新 epoch，于是 **连清零都省了** 。

### 3.2 AGxLLMC\_R——让NVSwitch群发

在 3.1 的基础上只改一处：写远端时不再对 N 张卡逐个写，而是对 **多播地址** 写一条，NVSwitch 负责复制给组内所有卡（包括发起者自己也会收到一份）。

算一下流量的变化：不开 MC 时，每卡要写 N 份（N-1 份跨卡加 1 份本地 slot），收 (N-1)·P；开 MC 后只需写 1 份出去，但收的变成了 N·P——自己广播的那份也会绕一圈回来。

接收的数据反而变多了，这不是更亏吗？小消息场景不能这么看：延迟主导时，重要的是 **指令条数和 [关键路径](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%85%B3%E9%94%AE%E8%B7%AF%E5%BE%84&zhida_source=entity)** ，4 条写变 1 条写，出口压力也小了。NCCL 自己的代价模型也印证了这个判断——MC 版只是把 [有效带宽](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%9C%89%E6%95%88%E5%B8%A6%E5%AE%BD&zhida_source=entity) 乘了个 1.1 的系数，注释写得直白：

```
case ncclSymkKernelId_AllReduce_AGxLL_R:
  busBytes = nRanks * nBytes * LL_BusFactor;
  break;
case ncclSymkKernelId_AllReduce_AGxLLMC_R:
  busBytes = nRanks * nBytes * LL_BusFactor;
  busMultiplier = 1.1; // To beat non-MC LL
  break;
```

官方也只肯给它 10% 的甜头，可见 MC 在小消息上仅仅只是锦上添花。

至于为什么两个版本的 `busBytes` （实际传输量）定得一模一样，笔者猜测是延迟主导场景下，虽然非MC场景只需要往远端写N-1份数据，但是往本地写一份数据这个指令和数据的延迟是没有省略的，为了减小误差，同时也防止代价模型在评估性能的时候，过于偏向非MC场景，因此这里也将 `busBytes` 设置为N。

这里补一句上面代码里的 `LL_BusFactor = 9` 并不是指“LL 协议线上数据膨胀 9 倍”，其实线上冗余只有 2 倍（8B 标志配 8B 数据）；剩下的部分是把“指令碎、要轮询标志、没法深度展开流水”这些 **时间开销折算出来** 的经验系数。NCCL 注释的原话是 “2X the bytes, plus some processing, plus no unrolling”——一个纯粹为了让代价模型好用的工程数字。

### 3.3 大消息的答案：RSxLD\_AGxST——各自负责一段

消息一大，AGxLL 那种“人人持有全量数据”的玩法就撑不住了——流量随卡数线性膨胀。此时换 2-Stage：

**核心思想：把数据切成 N 段，rank i 只负责第 i 段——从所有卡读来这一段求和（ReduceScatter），再把求好的结果写回给所有卡（AllGather）。**

![](https://pic3.zhimg.com/v2-f7013fbb93967216882a0715c581180a_1440w.jpg)

图 5：RSxLD\_AGxST 数据流。阶段一读远端归约，阶段二直接把寄存器里的结果写给所有卡。

原理和 vLLM 的 2-stage 相似，实现上有三处差异：

1. **vLLM 两个阶段全用读远端；NCCL 是阶段一读、阶段二写。** 这个实现有一定的好处：求和结果还躺在寄存器里时，顺手就 ST 给所有卡了；换成 vLLM 的读法，结果得先落回本地 buffer，再等其他卡来读——多一次中转。
2. NCCL 版本可选 [TMA 搬数](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=TMA+%E6%90%AC%E6%95%B0&zhida_source=entity) （ `RSxTmaLD_AGxTmaST` ）或者使用NVLS。

跨卡流量：每卡收 (N-1)/N·P、发 (N-1)/N·P，两阶段合计 busBytes = 2(N-1)P/N。有意思的是， **这个数和经典 Ring AllReduce 一模一样** ——Ring 在带宽上其实并不吃亏，它输在要走 2(N-1) 步；而 2-Stage 无论多少张卡都是 2 步。小消息死于步数，这句话后面还会应验。

### 3.4 RSxLDMC\_AGxSTMC——归约求和交给Switch

简单来说就是2-Stage 叠上 NVLS：

**阶段一** ：对自己负责的那段数据发 `multimem.ld_reduce` ，一条指令，NVSwitch从 N 张卡各取一份、内部求和、只回一个结果—— **GPU 全程零加法** 。 **阶段二** ：对多播地址发 `multimem.st` ，一条写，NVSwitch复制分发给全组。

![](https://pic4.zhimg.com/v2-e2ae4464c2ee58e40769c26a231c2223_1440w.jpg)

图 6：RSxLDMC\_AGxSTMC 数据流。归约在 NVSwitch 内完成，GPU 只负责发指令。

把每卡的收发数据量出来（P 为每卡数据量）：

| 每卡流量 | 普通版（LD/ST） | MC 版（LDMC/STMC） |
| --- | --- | --- |
| RS 阶段·收 | (N-1)/N·P | P/N（只收归约结果） |
| RS 阶段·发 | (N-1)/N·P | P（全部数据都会被NVSwitch取走，含自己那段） |
| AG 阶段·发 | (N-1)/N·P | P/N（写一次多播） |
| AG 阶段·收 | (N-1)/N·P | P（N 份齐收，含自己那份回流） |
| 合计（收 = 发） | 2(N-1)/N·P | (1+1/N)·P |

代入数字：4 卡时 1.5P 对 1.25P， **只省约 17%** ；8 卡时 1.75P 对 1.125P，省约 36%。“省一半”是 N 趋于无穷的 [极限值](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%9E%81%E9%99%90%E5%80%BC&zhida_source=entity) （2 对 1）。卡越多 MC 越香—— **这也解释了为什么到了 NVL72 时代，NVIDIA 对这套东西如此起劲。**

NCCL [代价模型](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=5&q=%E4%BB%A3%E4%BB%B7%E6%A8%A1%E5%9E%8B&zhida_source=entity) 里的公式与上面的推理一致，进一步验证了上面的说法：

```
case ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST:
case ncclSymkKernelId_AllReduce_RSxLD_AGxST:
  busBytes = 2 * nBytes * (nRanks - 1) / nRanks;   // 2(N-1)P/N
  break;
case ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC:
  busBytes = nBytes / nRanks + nBytes;             // (1+1/N)P
  busMultiplier = nRanks;
  nMaxBlocks = nMaxBlocksNvls;
  break;
```

除了数据流量上的优势，MC 版还有哪些好处？三处：

- **SM 几乎不干活。** 归约在NVSwitch里完成，GPU 零加法，于是极少的 block 就能喂满 [链路](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E9%93%BE%E8%B7%AF&zhida_source=entity) ——代码里 `nMaxBlocksNvls = divUp(16 或 32, nRanks)` ，4 卡 Hopper 场景只给 4 个 block。官方博客给过参照：ring 系 kernel 要吃 16 个以上 SM，SHARP 路径 6 个以内搞定。省下的 SM 都是计算 kernel 的。
- **单条指令的“ [杠杆](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%9D%A0%E6%9D%86&zhida_source=entity) ”。** 一条 multimem 指令驱动 N 份数据流动，同样的 SM 数，驱动的总线流量是 N 倍——这正是上面 `busMultiplier = nRanks` 的含义（它作用在有效带宽上，防止模型因为 MC 只给 4 个 block 而误判它慢），这块后续也会进一步提到。
- **[峰值带宽](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%B3%B0%E5%80%BC%E5%B8%A6%E5%AE%BD&zhida_source=entity) 上限更高。** 代价模型里 MC 路径的 peakBw 给到 480 GB/s（Hopper，非 MC 为 320）、1000 GB/s（Blackwell，非 MC 为 600）——NVLS 的聚合能力减少了数据传输量，抬高了带宽天花板。

### 3.5 ReduceScatter 和 AllGather：两阶段拆开

看懂了 2-Stage AllReduce，RS 和 AG 就是把它拆成两半：RS 是前一半，AG 是后一半。逻辑类似这里不再重复，只讲两件值得单拎的事。

**第一件：nBytes 的语义变了。** 对 RS/AG，NCCL 接口和代价模型里的 nBytes 是 **每卡的段大小 S** ，不是总量。nccl-tests 里 `-b` 给的是总 buffer，内部会除以 nranks 再按 16B 对齐：

```
// nccl-tests/src/reduce_scatter.cu
size_t base = (count/nranks) & ~(16/eltSize - 1);
*recvcount = base;   // 每卡实际参与的段

// nccl-tests/src/all_gather.c
size_t base = (count/nranks) & ~(16/eltSize - 1);
*sendcount = base;
```

**第二件：MC 在这两个原语上根本不省流量，甚至倒贴。** 以 ReduceScatter 的 LDMC 为例：它在读侧用 `ld_reduce` ，输出直接普通 store 落本地。但这种多播指令是对一组内所有GPU都生效的——发起者自己那份数据也会被拉到 Switch中。于是每卡被拉走的数据是 N·S， **比普通版的 (N-1)·S 还多** 。AllGather 的 STMC 同理：发只需 S（一次多播），收却是 N·S（含自己那份回流），瓶颈在收侧。

有意思的是，NCCL 代价模型里MC Kernel的 busBytes 也写成了 (N-1)·S，旁边注释挂着一句相当坦诚的自白：

```
case ncclSymkKernelId_ReduceScatter_LDMC:
  busBytes = (nRanks - 1) * nBytes; // Wrong. Should be nRanks*nBytes but we want to beat non-MC.
  busMultiplier = 0.55 * nRanks;
  nMaxBlocks = nMaxBlocksNvls;
  break;
```

“Wrong”——官方明知这笔账不对，故意压低报价，就是想让选择器选中 MC 版。图什么？ **还是省 SM** 。( [https://github.com/NVIDIA/nccl/issues/1506)里官方的回应说得很清楚：NVLS](https://link.zhihu.com/?target=https%3A//github.com/NVIDIA/nccl/issues/1506%29%25E9%2587%258C%25E5%25AE%2598%25E6%2596%25B9%25E7%259A%2584%25E5%259B%259E%25E5%25BA%2594%25E8%25AF%25B4%25E5%25BE%2597%25E5%25BE%2588%25E6%25B8%2585%25E6%25A5%259A%25EF%25BC%259ANVLS) 对 AllGather、ReduceScatter 这类单向原语没有带宽优势，优势在于用更少的 SM 达到同样的带宽。至于 `0.55 * nRanks` 这个系数——单向原语只有一侧被多播“放大”，耗时取决于没被放大的那一侧——笔者推测 0.55 是内部实测拟合出来的经验值，有更好解释的欢迎评论区讨论。

另一个衍生问题： **为什么 LL 只有 MC 广播版（LLMC），没有 MC 归约版？** 因为 `ld_reduce` 是无差别求和，LL 数据里夹着的 epoch 标志也会被一起加进去，协议直接报废。 [issue #1506](https://link.zhihu.com/?target=https%3A//github.com/NVIDIA/nccl/issues/1506) 里同样提过这一点。

### 4 代价模型：NCCL 选取Kernel的策略

同一个原语七八种 kernel 实现，运行时到底用哪个？NCCL 在 `ncclSymkPickKernel` （ `src/sym_kernels.cc` ）里有一个代价模型，给每个候选 kernel 报个预估耗时，取最短的。前面我们已经反复引用它的 busBytes 公式来体现不同实现方式的 [数据冗余](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%95%B0%E6%8D%AE%E5%86%97%E4%BD%99&zhida_source=entity) 量，这一节来详细理解一下该模型，能对不同算法的理论性能差距有进一步的理解。

### 4.1 一个朴素的公式

通信耗时最朴素的模型，一条固定开销加一条流量除以带宽：

```
time(µs) = baseLat + busBytes / Bw
```

很好理解，但直接用有两个毛病：

- **Bw 不该是常数。** GPU 中参与搬数的 SM 越多带宽越高，但链路有物理上限，不能无限涨。
- **[小数据](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E5%B0%8F%E6%95%B0%E6%8D%AE&zhida_source=entity) 时传输项该消失。** 几 KB 的消息，耗时完全由 baseLat 主导，那点传输时间理论应该按零算。

### 4.2 softmin 与 softplus

NCCL 的解法是给这两处各配一个“软”函数：

```
static double softmin(double x, double ceiling, double softness) {
  // looks like a smooth version of: min(x, ceiling)
  return ceiling - softness * std::log1p((std::exp(ceiling/softness) - 1) * std::exp(-x/softness));
}
static double softplus(double x, double softness) {
  // looks like a smooth version of: max(0, x)
  double z = x / softness;
  return 100.0 <= z ? x : softness * std::log1p(std::exp(z));
}
static double model(double busBytes, double baseLat, int nSMs,
                    double smBw, double busMultiplier, double peakBw) {
  double bw = softmin(nSMs * smBw * busMultiplier, peakBw, smBw);
  return baseLat + softplus(busBytes / bw - 1, 1);
}
```

拆开看就两句话：

**带宽项** ： `bw = softmin(nSMs × smBw × busMultiplier, peakBw)` ——带宽随 block 数线性上涨，逼近 peakBw 时平滑封顶。

![](https://pic2.zhimg.com/v2-6824bb7ac95207a93d19de6208133d5d_1440w.jpg)

图 7：softmin——SM 越多带宽越高，但在 peakBw 处平滑封顶。

**传输项** ： `softplus(busBytes/bw − 1, 1)` ——传输时间不足 1µs 时被平滑地抹到近零（延迟主导区），超过后 [渐近线](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%B8%90%E8%BF%91%E7%BA%BF&zhida_source=entity) 性增长（带宽主导区）。

![](https://pic1.zhimg.com/v2-6161f03ee03d1594afb8f9fc1ca116c4_1440w.jpg)

图 8：softplus——小于 1µs 的传输项近似归零，之后平滑过渡到线性。

为什么非要“软”？因为 kernel 选择本质上是在多条 [代价曲线](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E4%BB%A3%E4%BB%B7%E6%9B%B2%E7%BA%BF&zhida_source=entity) 之间取最小值。曲线要是带折角，交叉点附近的选择就会随数据量微小变化来回跳，产生性能毛刺；磨圆了，切换才是渐进的。

### 4.3 SM 是要留给计算的：两级惩罚

模型算出来之后，NCCL 并不是无脑取性能最优，而是处处流露出一个执念： **通信少占 SM，把 SM 留给计算** 。这个执念落成了两级机制。

第一级，单个 kernel 内部选 block 数：先用最大 block 数（64）算出参考峰值，再从最小值起步，找到第一个“慢不超过 2.5%”的 block 数就收手：

```
*nBlocks = nMaxBlocks;
*timeUs = model(busBytes, baseLat, nMaxBlocks, smBw, busMultiplier, peakBw);
// Use least number of blocks that puts us within a tolerance of peak performance.
for (int bn = nMinBlocks; bn < nMaxBlocks; bn++) {
  double time = model(busBytes, baseLat, bn, smBw, busMultiplier, peakBw);
  if (time <= 1.025 * (*timeUs)) { *nBlocks = bn; *timeUs = time; break; }
}
```

第二级，kernel 之间横向比价时，比的不是裸耗时，而是加权后的 `kTime × (1 + 0.025 × nBlocks)` ——每占一个 block，报价上浮 2.5%：

```
constexpr float smPenalty = .025f; // 2.5% percent increase in time per SM
if (kTime * (1.0f + smPenalty * kBlocks) < bestTime * (1.0f + smPenalty * bestBlocks)) { ... }
```

在通信计算重叠已成日常的今天，通信 kernel 的耗时只是 [显性成本](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%98%BE%E6%80%A7%E6%88%90%E6%9C%AC&zhida_source=entity) ，占住的 SM 才是 [隐性成本](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E9%9A%90%E6%80%A7%E6%88%90%E6%9C%AC&zhida_source=entity) 。这两处 2.5% 说明 NVIDIA 把这件事看得很重——也再次呼应了 MC 系 kernel “少 SM 高带宽”的立身之本。

### 4.4 不同 kernel 的理论参数

先看架构常数（代码判据是 `cudaArch < 1000` ，即 Blackwell 之前和之后两套；这些数值应是官方在标准机型上实测标定的经验值）：

| 常数 | Blackwell 之前（Hopper 等） | Blackwell 及以后 |
| --- | --- | --- |
| baseLat (µs) | LL 类 4.5；其余 7.8 | LL 类：AG 8.5 / 其余 11；非 LL：AR 19.5 / 其余 13.0 |
| smBw (GB/s) | AllReduce 65；其余 44 | 统一 55 |
| peakBw (GB/s) | RSxLDMC\_AGxSTMC 480；其余 320 | RSxLDMC\_AGxSTMC 1000；其余 600 |

再把第 3 章分散各处的 busBytes 汇总成一张总表（P 为每卡数据量，S 为每卡段大小，N 为卡数； `LL_BusFactor = 9` ）：

| Kernel | busBytes | 步数 | busMultiplier | 最大 block 数 |
| --- | --- | --- | --- | --- |
| AllReduce |  |  |  |  |
| （参照）Ring | 2(N-1)P/N | 2(N-1) | — | — |
| AGxLL\_R | N·P·9 | 1 | 1 | 64 |
| AGxLLMC\_R | N·P·9 | 1 | 1.1 | 64 |
| RSx(Tma)LD\_AGx(Tma)ST | 2(N-1)P/N | 2 | 1 | 64 |
| RSxLDMC\_AGxSTMC | (1+1/N)P | 2 | N | 16 或 32 / N |
| AllGather |  |  |  |  |
| LL / LLMC | N·S·9 | 1 | 1 / 1.1 | 64 |
| (Tma)ST | (N-1)S | 1 | 1 | 64 |
| (Tma)STMC | (N-1)S（注释：Wrong） | 1 | 0.55N | 16 或 32 / N |
| ReduceScatter |  |  |  |  |
| LL | N·S·9 | 1 | 1 | 64 |
| (Tma)LD | (N-1)S | 1 | 1 | 64 |
| LDMC | (N-1)S（注释：Wrong） | 1 | 0.55N | 16 或 32 / N |

这张表配合 4.2 的模型，就能手算任意场景下 NCCL 会选哪个 kernel。举个笔者验证过的例子：4 卡、f32、512KB AllReduce，手算模型给出 RSxLD\_AGxST、6 个 block、预估 9.446785µs；

![](https://picx.zhimg.com/v2-48cd51207e12bd6ee1c0ca3bbb1dbca7_1440w.jpg)

图 9：multimem 指令的流量示意——一条 load/store，NVSwitch侧扇入/扇出 N 份数据，这是 busMultiplier = N 的物理含义。

### 5 实测：收益到底记在谁头上

理论捋完，回头看开篇的问题就有了答案。相比老的 Ring 路径，Symmetric Kernel 的收益来源可以拆成三层：

- **拓扑与算法** ：步数从 2(N-1) 降到 1~2 步，小消息的 LL 协议再把 barrier 干掉；
- **NVLS/MC** ：AllReduce 流量小幅缩减、 [聚合带宽](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E8%81%9A%E5%90%88%E5%B8%A6%E5%AE%BD&zhida_source=entity) 上限更高，所有原语一律大幅省 SM；
- **Symmetric Memory 本身** ：免去逐 buffer 的 IPC 注册与地址交换，并让上面这些单 kernel 直接寻址的实现成为可能——更像地基，而非直接的提速项。

哪层贡献最大？有个很顺手的验证思路：vLLM Custom AllReduce 用的是同款 1-stage/2-stage 拓扑，但走传统 IPC 注册、没有 Symmetric Memory、没有 LL、没有 NVLS。 **拿它和 NCCL 一起跑，拓扑之外的因素就被剥离出来了。**

### 5.1 有 NVSwitch的测试 ：B300 × 8

先看官方给的结果。就是开篇图 1 那张 32 ranks 的对比图，小消息延迟差距近一个 [数量级](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%95%B0%E9%87%8F%E7%BA%A7&zhida_source=entity) ——这里不再重复贴图。

再看笔者在 B300 × 8 上的对照实验——vLLM Custom AllReduce 对阵 NCCL（未启用 symmetric kernel 的默认路径）：

![](https://pic4.zhimg.com/v2-02f2649257fcc22f8e3cc7cbf2d02343_1440w.jpg)

图 10：B300 × 8，fp16 AllReduce 延迟：vLLM Custom AllReduce vs NCCL 默认路径。

两段结论都很有信息量：

**小消息段（1KB~128KB）：vLLM 快 2~3 倍。** 注意，vLLM 既没用 Symmetric Memory 也没用 LL 协议，更没碰 NVLS，纯靠“一步全交换”的拓扑就比默认 NCCL 的多步 ring/tree 快很多。这说明官方对比图里小消息端的巨大提升， **相当一部分应记在拓扑与算法头上** ，而不全是两个新特性的功劳。

**大消息段：NCCL 反超，交叉点在 256KB 附近，到 16MB 时约快 1.6 倍。** 这时默认 NCCL 用上了 NVLS，busBytes 的账面优势和NVSwitch聚合带宽开始兑现——大消息端的收益，NVLS 是主要的因素。

AllGather 这边，官方 2.28 博客的图正好可以拿来验证 3.5 节的推论：

![](https://pic3.zhimg.com/v2-d512aeaeef2f6f9489473409c56a3b98_1440w.jpg)

图 11：官方 2.28 博客中 AllGather 的对比。小消息延迟占优；大消息段 MC 版带宽略逊于非 MC 版。

小消息延迟确实占优（步数少、免 barrier），而大消息段 MC 版带宽略低于非 MC——正是“收侧 N·S 对 (N-1)·S”那笔冗余账的直接体现。理论和实测，也就能对上了。

### 5.2 没有 NVLink 行不行：4090 x 4

一个冷知识： **Symmetric Memory 并不非 NVLink 不可** ，本质要求是 [P2P](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=P2P&zhida_source=entity) 可达加 [VMM](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=VMM&zhida_source=entity) 支持（ [nccl-tests issue #333](https://link.zhihu.com/?target=https%3A//github.com/NVIDIA/nccl-tests/issues/333) 里官方也提到了symmetric可以不需要nvlink）。NCCL 里拦路的只是一行保守的检查，注释掉即可解锁：

```
// src/sym_kernels.cc
bool ncclSymkAvailable(struct ncclComm* comm, ...) {
  if (!comm->isAllDirectNvlink) return false;   // ← 注释掉这行
  if (!ncclSymkImplemented(coll, red, ty)) return false;
  return (ncclSymkMask(comm, coll, red, ty, nElts) != 0);
}
```

笔者在 4 × RTX 4090（ [PCIe](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=PCIe&zhida_source=entity) ，无 NVLink 无 NVSwitch）上做了尝试，几个观察：

1. **功能正常，性能确实有提升。**
2. **代价模型的 [绝对值](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E7%BB%9D%E5%AF%B9%E5%80%BC&zhida_source=entity) 失真。** 模型常数是按 NVLink 带宽标定的，PCIe 上 512KB 预估 9.4µs、实测约 47µs。好在选 kernel 看的是相对排序，大方向仍然合理。
3. **MC 无法使用。** 没有 NVSwitch 就没有 `nvlsSupport` ，MC 系 kernel 在掩码阶段就被清掉了，只能玩非 MC 半区。

顺着这个思路，还有一组很自然的三方对比：同一台 PCIe 机器上，NCCL Ring、vLLM Custom AllReduce、NCCL Symmetric（强开）各跑一轮——拓扑收益和 Symmetric Memory 本身的收益就能进一步拆开。

> 要让 vLLM Custom AllReduce 能够在 4090 上跑，需要做些修改（ **vLLM Custom AllReduce 原本不支持非 NVLink 的架构** ）。

笔者 fork 了一份 vLLM 代码并且做了使能 Custom AllReduce 的改动，如果大家要复现可以在这里取代码 [https://github.com/shenyt-sanshui/vllm/commit/0bdafc409b6fa522761f0a18f9aad2cf3ab47d3e。](https://link.zhihu.com/?target=https%3A//github.com/shenyt-sanshui/vllm/commit/0bdafc409b6fa522761f0a18f9aad2cf3ab47d3e%25E3%2580%2582) 使用步骤只需要安装该版本的vllm，然后在vllm目录下执行下面指令即可。

```
// 为了能够用上symmetric memory Kernel的NCCL，注意这里要让vllm选取自己编译的nccl 
export VLLM_NCCL_SO_PATH=/nccl/build/lib/libnccl.so.2 
NCCL_GRAPH_MIXING_SUPPORT=0 NCCL_CUMEM_ENABLE=1 VLLM_USE_NCCL_SYMM_MEM=1 VLLM_CUSTOM_AR_ON_PCIE=1 VLLM_SKIP_P2P_CHECK=1 FLASHINFER_DISABLE_VERSION_CHECK=1 torchrun --nproc_per_node=4 ./benchmarks/kernels/benchmark_device_communicators.py    --num-warmup 20 --num-trials 100 --graph-cycles 100
```

如下便是测试结果，可以看到延迟场景下，ca\_1stage已经很接近pynccl-symm的结果了， **之所以还有点差距主要是pynccl-symm采用了low-latency协议。**

![](https://pica.zhimg.com/v2-55bea284bb4b4288ef6b8766599e82a6_1440w.jpg)

图 12：vllm custom allreduce和nccl性能对比

### 6 回到开头的三个问题

**一、收益全是 Symmetric Memory 和 SHARP 的功劳吗？** 不全是。小消息端的大头来自拓扑与算法——步数锐减加 LL 免 barrier；这套打法 vLLM 用传统 IPC 注册在 8 卡下照样能打出 2~3 倍，而规模更大时拓扑收益通常还会进一步放大。官方那张 9 倍图里（32 ranks），拓扑优化占了很大的分量。

**二、各自的贡献是什么？** 按场景分账：小消息看 [拓扑和](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%8B%93%E6%89%91%E5%92%8C&zhida_source=entity) LL；大消息 AllReduce 看 NVLS（流量小幅节省，4 卡约 17%，卡越多省越多，外加更高的聚合带宽上限）；AllGather / ReduceScatter 的 MC 版不省流量甚至倒贴，收益来源是 少SM和步骤少，延迟小——而“少占 SM”这件事的价值在通信计算重叠的场景里常被低估，NCCL 代价模型里两处 2.5% 的 [惩罚因子](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E6%83%A9%E7%BD%9A%E5%9B%A0%E5%AD%90&zhida_source=entity) 有所体现。

**三、实现细节如何？** 两副骨架（1-Stage / 2-Stage）加三种不同的特性（LL / TMA / MC），加上“省 SM”这个优势。展开都在第 3、4 章了。

遗憾的是， **写这篇文章时笔者手头已没有多卡 Hopper / Blackwell 机器，没法做NVLink场景下更 [细粒度](https://zhida.zhihu.com/search?content_id=279442288&content_type=Article&match_order=1&q=%E7%BB%86%E7%B2%92%E5%BA%A6&zhida_source=entity) 的逐项拆解；** 多机场景（GIN 路径）和 2.28 的 Copy Engine collectives 也都值得单开一篇。这些坑，留待以后吧。

**账算到这里，那张 9 倍图背后原理也便清楚了——它是拓扑、协议、硬件特性各记一笔的总和。耳听为虚，代码为实。**

*如有错误或遗漏，欢迎大家评论区指正交流～*

### 7 参考资料

1. NCCL 源码： [NVIDIA/nccl](https://link.zhihu.com/?target=https%3A//github.com/NVIDIA/nccl)
2. NVIDIA 官方博客（引入 Symmetric Memory 与低延迟 kernel）： *[Enabling Fast Inference and Resilient Training with NCCL 2.27](https://link.zhihu.com/?target=https%3A//developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27/)*
3. 笔者前文： [《以 vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化》](https://zhuanlan.zhihu.com/p/2036554187035644932)
4. NVIDIA 官方博客（Device API 与 Copy Engine collectives，含 8 卡 Blackwell AllGather 数据）： *[Fusing Communication and Compute with New Device API and Copy Engine Collectives in NVIDIA NCCL 2.28](https://link.zhihu.com/?target=https%3A//developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/)*
5. 知乎： [《NCCL Symmetric Memory不深入解读》](https://zhuanlan.zhihu.com/p/1932515428309141450) ——kernel 实现的逐段解读
6. 知乎： [《NCCL Symmetric Memory 入门之一 —— 背景与概念》](https://zhuanlan.zhihu.com/p/2051401415369798216) ——地址转换机制
7. 论文： *[Demystifying NVSHMEM: A System-Level Analysis on Symmetric Memory and Device-Initiated Operations in GPU Communication](https://link.zhihu.com/?target=https%3A//arxiv.org/html/2606.05951v1)* ——对称内存原理
8. 论文： [arXiv:2511.15076](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2511.15076) ——NCCL 引入 Symmetric Memory 的相关工作
9. GitHub issue： [NVIDIA/nccl#1506 allgather performance using NVLS is poor](https://link.zhihu.com/?target=https%3A//%3Ci%3Egithub.com/NVIDIA/nccl/issues/1506) ——官方确认 NVLS 对 AG/RS 无带宽优势、SHARP 求和会连 flag 一起加所以不适合 LL
10. GitHub issue： [NVIDIA/nccl#1083](https://link.zhihu.com/?target=https%3A//github.com/NVIDIA/nccl/issues/1083) ——早在 2023 年就有人报告 ReduceScatter + MC 性能不升反降
11. GitHub issue： [NVIDIA/nccl-tests#333](https://link.zhihu.com/?target=https%3A//github.com/NVIDIA/nccl-tests/issues/333) ——多种机器上 symmetric memory 的实测讨论，以及“不必须 NVLink”的佐证
12. NCCL issue： *[RFERFE: nvls/symmetric multimem algorithm optimization](https://link.zhihu.com/?target=https%3A//github.com/NVIDIA/nccl/issues/2072)* ——multimem 的流量传递模式讨论
13. 论文： *[A Switch-Centric In-Network Architecture for Accelerating LLM Inference in Shared-Memory Network](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2603.28239)* （2026）——让NVSwitch支持量化、归约后直接广播的后续演进方向

还没有人送礼物，鼓励一下作者吧

发布于 2026-07-20 20:21・广东[NCCL](https://www.zhihu.com/topic/27852923)[豆包AI工作任务模式-各类文件智能整理优化](http://www.doubao.com/download/desktop?ug_apk_token=NNU6U&ad_platform_id=zhihu_feed_lead&ug_callback_url=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3D632204aa-8571-4574-97ab-d5701e5bc9cd%26os%3D3%26zid%3D1629%26zaid%3D3775682%26zcid%3D3786177%26cid%3D3786177%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fX4DPhIMYnsIWncPeA93swArk1W2fAg%3D&cb=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3D632204aa-8571-4574-97ab-d5701e5bc9cd%26os%3D3%26zid%3D1629%26zaid%3D3775682%26zcid%3D3786177%26cid%3D3786177%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fX4DPhIMYnsIWncPeA93swArk1W2fAg%3D&ug_semver=v1.0.0&spu=biz%3D0%26ci%3D3786177%26si%3D2c0e744c-329f-4ac4-ad7b-e415bbd0337e%26ts%3D1785946821%26zid%3D1629)

[

从资料管理到内容生成，支持在本地电脑整理文件、处理文档，优化表格与PPT，多类型办公需求均可高效满足。

](http://www.doubao.com/download/desktop?ug_apk_token=NNU6U&ad_platform_id=zhihu_feed_lead&ug_callback_url=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3D632204aa-8571-4574-97ab-d5701e5bc9cd%26os%3D3%26zid%3D1629%26zaid%3D3775682%26zcid%3D3786177%26cid%3D3786177%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fX4DPhIMYnsIWncPeA93swArk1W2fAg%3D&cb=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3D632204aa-8571-4574-97ab-d5701e5bc9cd%26os%3D3%26zid%3D1629%26zaid%3D3775682%26zcid%3D3786177%26cid%3D3786177%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fX4DPhIMYnsIWncPeA93swArk1W2fAg%3D&ug_semver=v1.0.0&spu=biz%3D0%26ci%3D3786177%26si%3D2c0e744c-329f-4ac4-ad7b-e415bbd0337e%26ts%3D1785946821%26zid%3D1629)

赞同 58