---
title: CUDA 内存序与缓冲复用：从发布消费到 Epoch
doc_type: technical-report
subtype: mechanism
directions: [CUDA算子开发]
tags: [AI-Infra, CUDA, 同步, 内存序, 通信, Epoch]
status: active
provenance: original
source_version: "CUDA Programming Guide 在线章节（2026-10-18读取）；Purlin 2609.36954v1；LL-NCCL 2607.16100v1"
last_verified: 2026-10-18
sources:
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
  - https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html
  - https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
  - raw/PDFs/2609.36954v1.pdf
  - raw/PDFs/2607.16100v1.pdf
---

# CUDA 内存序与缓冲复用：从发布消费到 Epoch

延伸阅读：[[output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议]] 补充固定版本NCCL指令、PTX volatile与C++ volatile的层次差异、cache/proxy、cluster和TMA源码例子。本篇原有论文/模型与验收基线保留，新增链接不表示重验全部正文。

## 1. 核心答案：先把四个问题拆开

通信算子常有这段逻辑：写数据，设置 flag；另一侧等 flag，再读数据。随后为了省空间，继续复用同一个 buffer。正确性不是“加一个同步函数”就结束，而是要回答四个独立问题：

| 问题 | 需要证明什么 | 最常见的偷换 |
| --- | --- | --- |
| 原子性 atomicity | 并发访问 flag 的方式是否具有所需原子保证 | flag 是普通整型也不会撕裂，所以协议没问题 |
| 顺序 ordering | 写数据是否 happens-before 读数据 | 源代码里已经先写 payload 再写 flag |
| 会合 rendezvous | 哪些线程必须到达、等待谁完成 | 同 warp 自动同步；fence 等于 barrier |
| 生命周期与进展 lifetime / progress | 谁允许再次覆盖；等待对象是否有机会继续执行 | 双缓冲天然安全；内存序正确就不可能死锁 |

本篇的结论是：**发布链保护“写完才能读”，回收链保护“读完才能覆盖”；epoch 识别是哪一代，scope 限定谁被保证，任何一个都不能替代另外几个。**

阅读后应能完成三件事：画出一对线程的 happens-before 链；指出 warp/block/跨卡例子的适用条件；用具体调度反驳“只要双缓冲就不会覆盖”。本篇是机制讲解，不是 NCCL/Purlin 实现证明或性能报告。

## 2. 背景、朴素实现与范围

### 2.1 一个看似合理但不充分的版本

```text
生产者：payload = 本轮数据；ready = 1
消费者：while ready != 1: 等待；读取 payload
```

这里同时缺少明确的 flag 原子访问、发布/消费内存序和轮次识别。即使让轮询每次都执行一次 load，也不能据此建立跨线程同步。对于存在未排序冲突访问的 CUDA C++ 程序，问题可能是未定义行为，不宜只解释为“缓存更新慢，最后总会正确”。

接着把 `ready` 改成有序原子，只解决第一次传递。若消费者还没读完，生产者又写了下一轮，payload 仍可能被覆盖。所以“通知成功”与“可以重用”需要分开建模。

### 2.2 本篇固定哪些假设

- 从普通 CUDA 线程执行的 load/store 和原子 flag 开始；单 GPU 示例默认同一 memory synchronization domain。
- 正例首先限定一个生产者、一个消费者（SPSC），每代只有这两方访问 payload，代际单调递增且不回绕。多线程/多消费者的扩展单独说明。
- warp 例子限定现代独立线程调度架构，block 为完整一维 32 线程；block 例子要求所有参与线程一致到达 barrier。
- 跨卡仅讨论单机 GPU 分配内存的能力检查及语义条件，不包含机间 RDMA。
- `cp.async`、TMA、Copy Engine 以及外部设备访问有各自的完成/同步要求；不能在只发起异步操作后直接套用“普通写已完成”的推导。
- 本机无 `nvcc`，本轮没有 CUDA 编译、GPU 压力测试或远程实验。文中 CUDA 是带前提的代码片段，Python 是有限抽象模型。

先修：[[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]、[[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]。主卡按 [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]] → [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]] → [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]] 阅读。

## 3. 总体机制地图：参与者与保证的边界

![[Assets/K01-synchronization-scopes-original.svg]]

图1｜本库原创语义图，依据 NVIDIA CUDA C++ Memory Model §5.7.1–5.7.3、Language Extensions 的同步函数章节。先看每行左边的参与者，再看右边机制和下方限制。最关键的是：**warp mask 不是原子作用域，device-scope 原子也不是所有 blocks 的会合点。** 本图没有表达 cluster、异步事务 barrier 或调度/延迟模型。

选 scope 时，不是只检查发送方。双方原子操作的作用域都必须覆盖对方：不同 blocks 之间，一侧用 block scope、另一侧用 device scope，不能因为“有一个更大的 scope”就算通过。当前官方 device scope 定义还包含相同 memory synchronization domain 的条件；本篇的同卡正例都保留该假设。

对于跨 GPU，问题分两步：

1. 数据地址是否可访问：Peer Access / IPC / VMM 回答映射与访问权限。
2. 协议操作是否具有相应保证：分配类型、system-scope 原子能力、双方作用域和顺序是否成立。

例如，**GPU 分配内存且只被 GPU 线程并发访问**时，官方 §5.7.3 要求核验从访问 GPU 到分配拥有者的 native P2P atomic 能力（或符合其单 GPU 并发访问等特例）。应按实际访问方向调用 `cudaDeviceGetP2PAttribute(..., cudaDevP2PAttrNativeAtomicSupported, srcDev, dstDev)` 并检查返回值；不能只测 `cudaDeviceCanAccessPeer`。managed、host-mapped 等其他内存类型有不同条件，不可把这一条查询当所有 system-scope 场景的通用证书。实践入口见 [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]。

## 4. 发布链与回收链：数据、状态和依赖

### 4.1 发布链到底证明了什么

![[Assets/K01-publication-original.svg]]

图2｜本库原创 SPSC 时序，依据 CUDA C++ Memory Model §5.7.3–5.7.5 的原子同步与消息传递语义。先沿蓝色链读完一代，再沿绿色链回到生产者。蓝色箭头要求 acquire 观察对应 release；绿色箭头要求所有旧数据读取结束后才发 ACK。支持“正向就绪 + 反向回收”的闭环，不表示其他线程会被自动调度，也不代表任意异步访问都已完成。

定义四个事件：

- `W_e`：生产者写完第 e 代 payload。
- `S_e`：生产者向 ready 做 release store，值为 e。
- `L_e`：消费者 acquire load，读到这次发布的 e。
- `R_e`：消费者随后读取第 e 代 payload。

按本篇直接 store/load 形式，`W_e` 在该线程内早于 `S_e`，`S_e` 与观察它的 `L_e` 同步，`L_e` 又早于 `R_e`，组合得到 `W_e happens-before R_e`。这里“读到 e”不是装饰：读到初始化值、旧代值，或从不匹配的原子对象取值，都不能接出这条指定发布链。

release 不等于“把整张卡所有尚未完成的写都发布”。如果 payload 由其他线程写入，必须先让那些写入顺序传递到发布线程。仅由 lane 0 设置 ready，不能自动纳入其他 lanes/CTAs 尚未完成的工作。

### 4.2 多生产者怎样汇聚到一个发布者

假设一个 block 内每线程写一个互不重叠的元素：

```text
所有线程：写自己的 payload 切片
所有线程：一致执行 __syncthreads()
lane 0：release 发布 ready
```

barrier 在这里把 block 内的完成与可见性汇聚到 leader；随后 leader 的 release 才能承接这批结果。若跨 CTA，`__syncthreads()` 无法汇聚其他 blocks，需要另一个跨 CTA 协议。

Purlin 的吞吐路径提供了值得学习的结构：各 staging CTA 完成切片后对同一完成计数器做 `acq_rel` RMW，最后完成者对外发布 chunk（§3.2，PDF 第7页）。理解重点不是“有个 counter”，而是**写入→每名生产者的 release 部分→计数器的观察/汇聚→最终发布**。具体实现仍需检查 CTA 内部汇聚、计数器初始值/复位、scope 与下一轮隔离。本篇没有审计该库源码，不能由论文几句话宣称这些全部验证通过。

用一个同 GPU、同同步域的两 CTA 构造例子，可以把这件事算清楚。假设每个 CTA 已通过内部合法同步把本 CTA 的写入汇聚到一个 leader；计数器从0开始，本代恰好有两个 leader 各加一次，所有相关原子 scope 都覆盖参与者：

| 顺序 | 动作 | 读到/写出的计数 | 该步承接什么 |
| --- | --- | --- | --- |
| 1 | CTA A完成切片A，其leader做 `fetch_add(1, acq_rel)` | 读0，写1 | release部分携带A的写入 |
| 2 | CTA B完成切片B，其leader做相同RMW | 读1，写2 | acquire部分承接A的发布；B自身写入也已汇聚 |
| 3 | B因返回旧值1而成为最后完成者，release发布ready | ready=e | 最终发布同时承接A、B的写入 |
| 4 | 消费者acquire观察ready=e，再读两片 | A+B | 两条写入依赖经leader接通到消费者 |

这是根据内存模型构造的说明，不是 Purlin 源码执行 trace。若 B 只做 relaxed RMW，计数仍可能正确到2，但不能据此继承上述 acquire 边；若每个 CTA 内只有 leader 的切片完成，计数也不能代表全 CTA 完成。下一代把 count 清零还必须放在安全回收之后，否则上一代的完成者可能与新一代混算。交换A/B谁最后完成不改变推理结构。

### 4.3 回收链补上另一个方向

消费者结束旧 payload 的全部访问后，release 写 `done=e`；生产者 acquire 看到这个值后再覆盖，得到：

```text
R_e 完成 → done.store(e, release)
         → done.load(acquire) 观察 e → 下一次写同一槽位
```

此时 ready 是生产者向消费者发的“可读通知”，done 是消费者向生产者还的“覆盖许可”。如果消费者把指针继续交给另一个异步操作，或还有第二个消费者尚在读取，不能提前归还。

| 阶段 | 前置状态 | 谁做什么 | 建立/保留的依赖 |
| --- | --- | --- | --- |
| 取得槽位 | 首轮 free，或上一代 done 已被 acquire | 生产者获得写权限 | 旧读取在新写之前 |
| 填充 | 独占本代写权限 | 完成普通 payload 写入 | 还不能让消费者读 |
| 发布 | 本代所有写已汇聚完成 | release 更新 ready | 为匹配 acquire 提供发布点 |
| 消费 | acquire 观察本代 ready | 消费者读取，必要时拷至私有结果 | 生产者不得覆盖 |
| 归还 | 本代所有旧槽位访问结束 | release 更新 done | 下一代写入有等待依据 |

这是本库的条件化协议推导，不是性能数据。没有任何一行表示 release 是“通知已被接收”的阻塞调用。

## 5. Warp / Block 同步正反例与设计取舍

### 5.1 Warp：别从锁步直觉推导共享内存顺序

下列片段假设 block 为 `(32,1,1)`，32 个 lanes 都执行此段，`s` 为 `__shared__ int s[32]`，out 有32个元素：

```cpp
unsigned lane = threadIdx.x;
s[lane] = int(lane);
__syncwarp(0xffffffffu);
out[lane] = s[(lane + 1) & 31];
```

构造的期望输出是 `1,2,...,31,0`。跨 lane 的 shared-memory 写读由 `__syncwarp` 连接。删除它，不能依赖“同一个 warp”补出保证。若只让低16个 lanes 参与，应在可证明的共同执行点确定参与 mask，并让所有被点名且未退出的 lanes 到达约定调用；不能在分支内部随手用 `__activemask()` 就声称恢复了原计划的合作集合。旧架构另有约束，不应把本例当跨代无条件模板。

`__shfl_sync` 可以直接交换寄存器值，适合某些 warp 规约；但其参与协调不等于替用户的任意 shared-memory 读写建立所需的屏障。对象不同，保证不能按函数名里的 sync 混用。

### 5.2 Block：循环复用常常需要两个边界

假设二维 tile 的具体地址映射已经正确，所有线程都完整参与每轮：

```text
for each tile:
    写入本轮 shared tile
    __syncthreads()     // A：所有写结束，才允许跨线程读取
    读取并完成本轮计算
    __syncthreads()     // B：所有读取结束，才允许下一轮覆盖
```

去掉 A，读可能早于其他线程的写；去掉 B，快线程进入下一轮写，慢线程仍读旧 tile。B 和图2的绿色回收链作用相近，但 API 与参与范围不同。

错误变体：只有 `tid < valid` 的线程调用 `__syncthreads()`，其他未退出线程走另一路径。尾部数据不完整，应该让无效线程写中性值或跳过实际访存，仍保持 barrier 的合法一致参与，而不是把 barrier 放进不一致分支。

### 5.3 为什么不全部改成“大屏障”

一个合法的更大范围同步可能简化局部证明，但会引入更多等待，并可能要求 cooperative launch 等执行前提。反过来，细粒度 release/acquire 可以让不相关工作继续进行，却增加了代际、所有权和进展的证明义务。选小范围机制的价值是缩小必要依赖，不是“屏障少就是正确且快”。本篇无计时数据，不给固定加速倍数。

## 6. 完整执行例子：单槽闭环，再扩到双槽

### 6.1 一个带回收的 SPSC 代码骨架

以下为本库原创 CUDA C++ 片段，**没有编译/实测**，不是可直接运行的完整程序。它省略分配、初始化 kernel、launch、错误检查和超时控制，目的是把内存序写清楚。

```cpp
#include <cuda/atomic>

using Flag = cuda::atomic_ref<unsigned long long,
                              cuda::thread_scope_device>;
struct Slot {
    int payload[2];
    alignas(Flag::required_alignment) unsigned long long ready;
    alignas(Flag::required_alignment) unsigned long long done;
};

// 恰好一个生产者，按 e=1..N 调用，N<=1000000。
__device__ void produce(Slot& s, unsigned long long e) {
    Flag ready(s.ready), done(s.done);
    while (done.load(cuda::memory_order_acquire) != e - 1) {}
    s.payload[0] = int(e);
    s.payload[1] = 1000 + int(e);
    ready.store(e, cuda::memory_order_release);
}

// 恰好一个消费者，同样按 e=1..N 调用；out 不与槽位重叠。
__device__ void consume(Slot& s, unsigned long long e, int* out) {
    Flag ready(s.ready), done(s.done);
    while (ready.load(cuda::memory_order_acquire) != e) {}
    out[0] = s.payload[0];
    out[1] = s.payload[1];
    done.store(e, cuda::memory_order_release);
}
```

前提不能省略：

- `ready=done=0` 的初始化在两方开始前完成；对象生存期、地址对齐和存储支持该原子访问，协议期间 flag 都按一致的原子方式访问。
- 两名执行者属于同 GPU、同同步域；其他线程不读写这份 payload/flag。e 严格从1开始，两方顺序一致，不回绕、不跳轮、不共享给第二次并发调用。
- out 是该代独立的合法输出区；消费者结束所有旧槽位读取后才 ACK。若输出稍后还依赖该槽位，需要把完成点延后。
- **内存序证明只说明 safety，不证明 liveness。** 不应把两条任意跨 block 的自旋循环直接当成可靠 launch 方案；消费者可能占住资源，让生产者没有机会驻留。完整程序需单独确定可保证的执行/调度方式。
- 跨 GPU 不能只把 typedef 改成 system scope 就算移植完成；先过第3节的能力、分配和映射检查。

用两代手算：

| 步骤 | ready/done | payload 或结果 | 谁还能做什么 |
| --- | --- | --- | --- |
| 初始 | 0 / 0 | 未发布 | P 的 e1 通过 `done==0` |
| P 写并发布 e1 | 1 / 0 | `[1,1001]` | C 可 acquire e1；P 的 e2 仍等 `done==1` |
| C 读 e1 | 1 / 0 | out1=`[1,1001]` | 不能提前覆盖旧槽 |
| C 归还 e1 | 1 / 1 | out1 不再依赖旧槽 | P acquire 后可写 e2 |
| P 写并发布 e2 | 2 / 1 | `[2,1002]` | C 只接受 e2，不把旧 ready 当新结果 |
| C 读完并归还 e2 | 2 / 2 | out2=`[2,1002]` | 闭环结束或进入 e3 |

此表是推导例子，不是 GPU trace。尤其生产者等待的是上一代 done，而不是“ready 已发布所以自己可以继续写”。

### 6.2 双缓冲究竟增加了什么

![[Assets/K01-epoch-reuse-original.svg]]

图3｜本库原创双槽反例与修正，映射 `slot=(e−1) mod 2`。上半部先看生产者 e1/e2/e3，再看消费者 e1 的长读取区间；下半部定位 done=1 的归还边。结论是双槽增加可在途容量，却不消除复用时的读写冲突。本图是构造调度，不是弱内存模拟或论文原图。

一般有 S 个槽位时，`slot(e)=(e−1) mod S`，e 和 e+S 使用同一地址。正确性要求同槽满足：

$$
\operatorname{endRead}(e) \prec_{\mathrm{HB}} \operatorname{beginWrite}(e+S)
$$

其中 HB 表示 happens-before，不是测量出来的时间差。首轮 free 状态与后续 done 状态必须分别定义；多个消费者需汇聚全部完成者。缓冲容量 S 决定能承受多少尚未归还的代，不意味着生产者可永远领先。

### 6.3 Epoch、布尔 flag 与 ABA

epoch 让消费者判断“这是不是我在等的 e”。没有代际或正确 reset 握手的常量 `ready=1`，第二轮可能直接命中第一轮留下的值，读到上一轮或正在修改的 payload。使用逐代序号可以排除此类旧值误认，但仍然不能排除 e+S 提前覆写 e。

布尔位翻转并不一定错：若完整握手限制了同时在途的代，位协议也可能正确；需要证明它不会把两轮前的同值误认。宽计数器只是让回绕更晚发生，不能代替回绕策略。reset 若与生产者发送竞争，也可能把新通知清成初值。因此回绕、reset、取消、超时及 graph 重放都应有明确的所有权和静默条件，而不是“出错就 memset”。

## 7. 对照论文、反例与验证方法

### 7.1 Purlin：不能只摘出 epoch 奇偶

本次回查 [[raw/PDFs/2609.36954v1.pdf]] 的 §3.2、Algorithm 1、§4.1–4.2（PDF 第7–10页）：

- staging/reduce 的最后完成者发布本 chunk 的就绪；gather 的最后完成者发布 `consumed`。
- Algorithm 1 第2行在 staging 仍存放 live data 时等待，第15行发布消费完成。这些是复用分析的必要部分，不能只保留奇偶换缓冲就声称证明了协议。
- §4.1 定义循环 chunk slots，§4.2 用持久64位 epoch 记通知身份、按奇偶选缓冲，并说明以 chunk 数向上取奇数更新，变长 collective 取跨 rank 最大值。

这里的 **consumed、epoch、循环布局**共同组成论文设计。它与本篇显式 done 的用途可以对应，但不等于实现字段、粒度和生命周期完全相同；本篇没有给 Purlin 源码正确性认证，也没有验证多 stream 共享实例、计数回绕或异常恢复。

### 7.2 LL-NCCL：双向依赖提供隐式 credit

![[Assets/LL-NCCL-图4.png]]

图4｜原图引用，复用已有 Assets，不重复下载或重绘。Siyuan Shen 等，*Every µs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives*，arXiv:2607.16100v1，§IV-3，Fig.4，PDF 第4页；解释续于第5页，[原文](https://arxiv.org/abs/2607.16100v1)。原图横向①②③为时间，各列上/下分别是 GPU0/1，黑框是活动缓冲；红色等待路径是关键。它表达作者设计的时序，不是本库测量。内部学习引用不构成对外复用许可确认。

读图时不要只数两个 Buffer。较快的 GPU0 可进入 Buffer1 发送下一 chunk，但仍要等待慢 GPU1 的对应数据，才能继续推进。论文把这类接收依赖解释为隐式发送许可，并要求每轮对每个 peer 至多通信一次，避免同一远端地址的重复 store。**防止无限领先的是双向通信的依赖，双缓冲只是给该调度提供两套地址。**

§V-i（PDF第7页）还区分了无这种双向独立轮次条件的算法，ring 的跨步依赖不能直接照搬“无 barrier”。LL 的数据/flag 打包和 sentinel 的取值排除及 reset 都有专用前提；不能把论文的16字节包或 cache-line 原子主张泛化为 CUDA 任意多字节访问原子。本篇只使用图4解释复用依赖，不分析 LL128 atomic 的硬件原子细节。

### 7.3 正反例与证据矩阵

| 写法/推断 | 哪里成立或断开 | 预期检查方式 | 证据身份 |
| --- | --- | --- | --- |
| 普通/volatile flag 轮询 | 没有建立所需的原子与顺序关系 | 先做语义审查，不等“跑错一次”才判断 | 官方内存模型；非实测 |
| flag 是原子，但 release 或 acquire 改 relaxed | 本篇普通 payload 的发布链缺边；可能产生数据竞争 | 画 HB 图并构造负例；错误结果不保证在一次运行出现 | 语义推导；GPU负例未运行 |
| 跨 block 仍用 block-scope flag | 作用域未互相覆盖 | 检查双方 scope，而非只看一侧 | 官方 §5.7.3 |
| 有 ready 的 release/acquire，没 done/credit | 正向就绪成立，但不能防下一代覆盖 | 慢消费者、快生产者；有限状态反例 | 本库抽象模型已运行，非GPU验证 |
| block tile 只保留“写后”barrier | 下一轮写可能与上一轮读取冲突 | 共享内存 hazard 检查、循环多轮 | 构造反例；GPU未运行 |
| 合法 mask 的 warp 交换或两端 barrier 的 block 复用 | 满足参与、范围、生命周期等条件才是正例 | 检查 launch/分支/mask，再跑相应工具 | 官方语义+构造片段，未编译 |
| 单槽 SPSC ready+done 闭环 | 具有两条 HB 链；仍需对象、范围、进展等前提 | 代码/协议审查+逐代输出核验+压力 | 条件化推导；GPU待验证 |
| “Sanitizer无报错，所以跨GPU协议正确” | 工具检查范围不能覆盖所有弱内存、作用域和调度问题 | 对照每个工具能力及协议证明 | 官方工具范围；不能作完备证明 |

### 7.4 已执行：有限 SPSC 生命周期模型

配套可复查源码：[K01-buffer-reuse-model.py](../../Assets/K01-buffer-reuse-model.py)。在知识库根目录运行：

```bash
python3 Assets/K01-buffer-reuse-model.py
```

模型把写 payload、发布 ready、观察 ready、读 payload、归还 done 拆成可交错的动作；使用有限状态搜索检查覆盖 live generation、读错代和非终态无后继。每个动作自身是顺序一致且不可分割的，普通发布顺序已由模型假设，**不是 CUDA 弱内存模拟器**。

2026-10-18 本机实际结果：

| 槽位数 S | ACK：1 / 4 / 5 代分别访问的不同状态数 | 关闭 credit，4代的结果 |
| --- | --- | --- |
| 1 | 6 / 21 / 26，未发现模型定义的违规 | 找到覆盖 live e1 的反例 |
| 2 | 6 / 39 / 50，未发现模型定义的违规 | e3 写 slot0 时 e1 未回收 |
| 3 | 6 / 51 / 68，未发现模型定义的违规 | 本轮未搜索关闭credit的三槽用例 |

双槽最短反例：`P写e1到slot0 → 发布e1 → P写e2到slot1 → 发布e2 → P写e3到slot0`，此时没有任何消费者 ACK。检查器在非法覆盖动作处停止，所以不是“完整读出了错误值”的 trace。它已经足以反驳“只有双缓冲就必安全”。

9组 ACK 用例和2组预期反例均通过模型自检。这个结果只覆盖有限 SPSC 抽象状态；既不证明任意代数/多消费者扩展，也不验证 cache、atomic scope、对象对齐、异步引擎、GPU调度或论文实现，更没有性能结论。

### 7.5 待执行：GPU 验证设计与工具边界

GPU 实验由 [[任务管理]] K01-1 单独管理，本轮没有启动。下一次有明确环境和授权时，应先编译最小完整程序，不能把上面函数片段当现成测试程序。

| 测试 | 固定/改变条件 | 观察与验收 |
| --- | --- | --- |
| Warp shared 交换 | 完整32 lanes；再设计低16 lanes合法mask；与缺同步负例分开 | 正例输出一致；racecheck 检查 shared hazard，synccheck 检查参与错误；负例不报错也不能视为合法 |
| Block 循环 tile | 两个 barrier 对照删除A或B；不同block尺寸、尾部和多轮 | 正例与CPU参考一致；记录 shared hazard 和非法参与诊断 |
| SPSC 发布/消费 | 先确定具有合理进展保证的执行布局；固定scope、同域和初始化；再改变memory order | 每代 payload 带代际及校验值；记录次数和首个错代；UB负例只作诊断，不对具体错误值做规范预测 |
| Epoch / credit | 1/2/3槽、消费者延迟、多轮、可控的小位宽回绕设计 | 不允许提前覆盖；回绕策略需独立证明，不能直接把64位截成小计数后照用 |
| 双GPU | 分配类型、访问方向、P2P/native atomic能力、双方system scope | 不满足前提则标unsupported并停止该路径；满足后再做逐代校验，不能以跑通推导其他平台 |
| 进展与失败 | 资源限制、延迟、超时和参与者异常 | 外部超时可诊断挂起，但不授权超时后强行覆盖/释放仍被访问的内存 |

待有完整测试二进制后，典型检查命令为：

```bash
compute-sanitizer --tool memcheck ./k01_test
compute-sanitizer --tool racecheck ./k01_test
compute-sanitizer --tool synccheck ./k01_test
compute-sanitizer --tool initcheck ./k01_test
```

`k01_test` 只是未来测试程序的占位名称，本轮未创建、未执行。按 [Compute Sanitizer 官方说明](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)，memcheck 查越界/未对齐等访问，racecheck 聚焦 shared-memory hazards，synccheck 查同步原语使用问题，initcheck 查未初始化 global memory。尤其不能把 racecheck 当跨 GPU 全局内存发布协议的完备检测器。

实验记录还应冻结 GPU/拓扑、driver/toolkit、编译器和选项、源码 commit、launch/stream/同步域、分配类型、轮数、错误检查及原始输出。sanitizer 会改变运行时序；“未报错”“压力测试未失败”和“协议经证明正确”属于不同证据。

## 8. 应用、自检与来源

实际排查按这个顺序：**圈定参与者 → 找 payload 与 flag → 画正向发布链 → 画反向复用链 → 检查 scope/平台 → 检查进展 → 运行合适验证**。不要先凭经验添加 fence，再从“没有复现错误”倒推正确性。

自检题：

1. 在图2中删去绿色链，蓝色链是否仍成立？为何程序仍可能错？
2. 把 e 和 slot 分开：S=3 时，e2 的同槽下一代是哪一代，必须等谁完成？
3. 若 payload 由4个 CTA 写、2个 CTA 读，分别需要在哪两个方向汇聚完成？
4. LL-NCCL 图4去掉 GPU1→GPU0 的通信，为什么不能只保留两个 Buffer 就继续沿用原证明？
5. 若消费者仅把旧槽位交给异步搬运就 ACK，哪一条生命周期前提被破坏？

关联：[[wiki/concepts/算子/规约 Reduce 算子]]、[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]、[[wiki/concepts/CUDA与GPU/CUDA Stream 与 Event 异步组织]]；论文背景见 [[output/论文精读/Purlin-论文精读-2026-10-05]]、[[output/论文精读/LL-NCCL-论文精读-2026-09-26]]。

### 一手资料与本次核验边界

- [CUDA C++ Memory Model](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html)：§5.7.1 scope、§5.7.3 atomicity、§5.7.4 data races及fence同步条件、§5.7.5 message passing。本轮已读取相关在线内容；在线页可更新，不以此声称固定某个 Toolkit 安装版本。
- [CUDA Language Extensions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)：Synchronization Functions 与 warp shuffle；[Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)：Independent Thread Scheduling。使用的是文档语义，不是本机编译结果。
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)：工具职责和调用方式，本轮未运行 GPU 工具。
- [[raw/PDFs/2609.36954v1.pdf]]：Purlin，§3.2/Algorithm1（第7–8页）、§4.1–4.2（第9–10页），本轮回查这些原文/页面；不扩展为全篇或源码重审。
- [[raw/PDFs/2607.16100v1.pdf]]：Shen等，§IV-3/Fig.4（第4–5页）、§V-i（第7页），本轮核对双向通信与复用条件。图4复用既有清晰原图；其他硬件原子算法未在本篇验证。

本篇的 `last_verified` 只覆盖上述语义/原文定位、图文与有限模型结果。文档交付和 GPU 验证分开记录；不更新用户掌握程度，不把 AI 整理视为人工复习。
