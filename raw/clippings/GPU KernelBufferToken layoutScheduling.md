---
title: "GPU Kernel/Buffer/Token layout/Scheduling"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/GPU%20KernelBufferToken%20layoutScheduling/"
author:
  - "[[qianyiyi]]"
published:
created: 2026-08-24
description: "GPU Kernel/Buffer/Token layout/Scheduling"
tags:
  - "clippings"
ingested: true
---
DeepEP GPU Kernel · Buffer · Token Layout · Scheduling

从 MoE All-to-All 的直觉出发，一路走到 CUDA kernel、对称内存、Token 字节布局、warp/CTA 分工与性能调优。

**阅读方式** ：初学者先看第 1～2 节和每节的“结论”；有 CUDA 经验的同学重点看第 3～6 节；做性能分析或移植的同学直接看第 7～9 节。文中以当前仓库的 **legacy 路径** 和新的 **elastic/device API 路径** 为依据，两者思想相通，但数据结构和通信后端不可混用。

## 1\. 一张图建立心智模型

DeepEP 解决 MoE（Mixture of Experts）中两次不规则 All-to-All：路由器把每个 token 发往 Top-K expert（ **dispatch** ），expert 计算后再把结果送回原 token 并按权重归并（ **combine** ）。

**① Router 输出**  
`x [T,H]`  
`topk_idx [T,K]`

→

**② Layout/Notify**  
计数、前缀和、slot 分配

→

**③ Dispatch**  
pack → NVLink/RDMA → unpack

→

**④ Expert GEMM**  
按 local expert 连续排布

→

**⑤ Combine**  
反向传输、加权归约

**四个主题的关系不是并列，而是一条因果链：**

- **Token layout** 决定“一条消息包含什么、多少字节、如何对齐”；
- **Buffer 管理** 决定“消息放在哪里、容量够不够、生产者/消费者如何同步”；
- **Scheduling** 决定“由哪个 CTA/warp/channel 在何时搬哪一段”；
- **GPU Kernel** 把以上约束融合为 notify、dispatch、combine 等设备端流水线。

## 1.1 名词速查

| 名词 | 本文含义 |
| --- | --- |
| rank | 一个参与 EP 通信的 GPU 进程 |
| expert | MoE 专家；通常均匀映射到 rank，experts\_per\_rank = E / R |
| token | 一行 hidden vector，以及与路由/回程相关的元数据 |
| CTA | Cooperative Thread Array，即 CUDA thread block |
| warp | 32 个线程；DeepEP 中经常把一个 warp 当成一条独立 channel |
| channel | 逻辑通信流水线，负责 token 空间的一部分；legacy internode 常见 num\_channels = num\_sms / 2 |
| NVL | 节点内 NVLink 路径 |
| RDMA | 节点间 GPU Direct RDMA 路径 |
| LSA | NCCL Local Symmetric Access，本地对称访问 |
| symmetric buffer | 各 rank 以相同逻辑布局注册、可由远端寻址的通信内存 |
| cached mode | 复用上次 dispatch 产生的路由/前缀和元数据，跳过重复 notify 计算 |

## 2\. 从 Python API 走到 Kernel

## 2.1 典型调用链

Python: Buffer.get\_dispatch\_layout(topk\_idx, num\_experts)  
└─ C++: legacy::Buffer::get\_dispatch\_layout  
└─ CUDA: legacy/layout.cu::get\_dispatch\_layout  
  
Python: Buffer.dispatch(...)  
├─ intranode\_dispatch → legacy/intranode.cu  
├─ internode\_dispatch → legacy/internode.cu  
└─ low\_latency\_dispatch→ legacy/internode\_ll.cu  
  
Python: Buffer.combine(...)  
├─ intranode\_combine → legacy/intranode.cu  
├─ internode\_combine → legacy/internode.cu  
└─ low\_latency\_combine → legacy/internode\_ll.cu

新的 elastic/device API 路径把可复用逻辑放在 deep\_ep/include/deep\_ep/：

- common/layout.cuh：WorkspaceLayout、TokenLayout、BufferLayout；
- impls/dispatch.cuh、impls/combine.cuh：设备端核心实现；
- impls/hybrid\_dispatch.cuh、hybrid\_combine.cuh：scale-up/scale-out 混合路径；
- csrc/kernels/elastic/\*.hpp：host launch 与 API 封装；
- csrc/kernels/backend/：NCCL、NVSHMEM、对称内存等后端。

## 2.2 为什么先 layout，再搬数据？

路由是稀疏且动态的。发送方必须先知道：每个 rank/expert 会收到多少 token、每条 channel 的区间、每个 token 的目标 slot。否则接收方既无法预分配输出，也无法判断传输完成。

legacy/layout.cu::get\_dispatch\_layout 扫描 topk\_idx\[T,K\]，输出：

- num\_tokens\_per\_rank\[R\]：去往每个 rank 的 **去重 token 数** ；同一 token 的多个 expert 若同属一个 rank，只对该 rank 计一次；
- num\_tokens\_per\_rdma\_rank\[R\_rdma\]：去往每个 RDMA rank/节点的去重 token 数；
- num\_tokens\_per\_expert\[E\]：每个 expert 的 token-assignment 数；这里 Top-K 的每个有效 expert 都计数；
- is\_token\_in\_rank\[T,R\]：token 是否需要发到对应 rank。

不要混淆“token 数”和“token-expert assignment 数”。一个 token 的 K 个 expert 可能跨多个 rank；通信层可能对同一目标 rank 只发一份 hidden，但 expert 计数仍按每个 assignment 统计。

## 3\. GPU Kernel 实现

## 3.1 Kernel 不只是 memcpy

DeepEP kernel 通常同时完成四类工作：

1. **控制面** ：计数交换、barrier、head/tail、完成信号；  
	2\. **数据面** ：hidden、scale、Top-K index/weight、source metadata 的 pack/unpack；  
	3\. **寻址** ：rank/expert/channel → buffer offset 或远端对称指针；  
	4\. **调度** ：warp 角色划分、token stride、NVLink/RDMA 两级转发。

因此性能往往受字节搬运、链路带宽、同步与原子争用限制。

## 3.2 Dispatch 的阶段

| 阶段 | 主要动作 | 关键产物/状态 |
| --- | --- | --- |
| Layout | 扫描 topk\_idx | per-rank/per-expert count、token-rank mask |
| Notify | 跨 rank 交换 count，做 prefix sum | 接收 token 数、channel prefix、目标 slot |
| Pack/Send | 读取 token，打包 hidden + metadata | send buffer 或直接写远端 recv buffer |
| Forward | internode 下执行 RDMA 与节点内 NVLink 两级搬运 | RDMA/NVL queue head/tail |
| Unpack | 按 local expert 整理输出 | recv\_x、recv\_topk\_idx/weight、recv\_src\_idx |

在新的 impls/dispatch.cuh 中，一个 CTA 内显式区分 notify warps 与 dispatch warps：notify warp 做路由计数归约、远端通知和 prefix sum；dispatch warp 把 token 载入共享内存，再写入本地 send buffer 或远端对称 recv buffer。源码注释 **“We treat each warp as a channel”** 是理解其调度的关键。

数据路径的典型序列为：

global x\[token\] --TMA load--> shared TokenLayout  
├─ 写 hidden / scale  
├─ 写 topk\_idx / topk\_weight  
└─ 写 src\_token\_global\_idx / dst expert metadata  
shared token --TMA store--> local send buffer  
├─ NVLink/LSA: 对称指针直接 store  
└─ RDMA/GIN: gin.put(send → remote recv)

## 3.3 Combine 的阶段

Combine 沿 dispatch 的源信息反向路由：expert 输出先返回源 rank，再恢复原 token 顺序；Top-K 多路结果按权重相加。其核心不是简单逆置，而是 **scatter + weighted reduce** ：

y\[token,:\] = Σ(k=0..K-1) expert\_out\[token,k,:\] × topk\_weight\[token,k\]

src\_meta/src\_idx 保存“这条 expert 输出原本属于哪个 rank、哪个 token”，combined\_\*\_head 与 dispatch 的 prefix metadata 决定反向 slot。实现还可融合 bias 与归约，减少一次全局内存往返。

## 3.4 三种运行路径

| 路径 | 适用场景 | 特征 |
| --- | --- | --- |
| intranode | 全部 rank 位于同一 NVLink 域 | 直接访问 peer buffer，路径短 |
| internode normal | 跨节点、吞吐优先 | NVLink + RDMA 两级 pipeline，多 channel、chunk queue |
| low latency | 解码阶段小 batch、低时延优先 | 专用 RDMA 双缓冲、固定上界、减少 host 参与和动态调度 |

## 4\. Buffer 管理

## 4.1 Buffer 的三层视角

**对象层** ：legacy::Buffer 持有 rank 拓扑、通信 stream、事件、NVLink buffer 指针数组和 RDMA symmetric buffer。

**区域层** ：一块大内存切成控制区、数据区、metadata 区、queue/signal 区，避免热路径频繁分配。

**消息层** ：每个 token 由 TokenLayout 描述；BufferLayout 再按 rank、channel、slot 分片。

legacy Buffer 的核心成员包括：

- buffer\_ptrs\[8\] / buffer\_ptrs\_gpu：同一 NVLink 域各 peer 的 buffer；
- rdma\_buffer\_ptr：NVSHMEM/IBGDA 可访问的对称 RDMA buffer；
- comm\_stream：通信专用 CUDA stream；
- barrier\_signal\_ptrs\_gpu：跨 GPU 同步信号；
- low\_latency\_buffer\_idx：低时延双缓冲 ping-pong 索引。

## 4.2 Normal internode buffer

Config::get\_nvl\_buffer\_size\_hint() 和 get\_rdma\_buffer\_size\_hint() 根据 hidden\_bytes、rank 数、channel 数与 chunk capacity 计算容量。总体可按下式理解：

buffer\_bytes ≈ control\_bytes  
\+ channels × peers × recv\_capacity × bytes\_per\_token  
\+ metadata\_bytes

其中 bytes\_per\_token 不仅是 hidden，还可能包含 scale、Top-K index/weight 和 SourceMeta。源码最终按 128B，再按 LEGACY\_NUM\_BUFFER\_ALIGNMENT\_BYTES 对齐。容量参数过小会导致生产速度超过环形/分块接收区承载能力；过大则占用宝贵 HBM。

## 4.3 Queue、head/tail 与完成协议

chunked 传输把每条 channel 当成生产者—消费者队列：

- send\_head：发送方已推进到的位置；
- recv\_head/tail：接收或转发方已消费/可覆盖的位置；
- prefix matrix：每个 (dst\_rank, channel) 的逻辑起点/累计数量；
- barrier/signal：确保控制信息可见后再读取数据，数据完成后再复用 slot。

**正确性原则** ：发布完成信号之前必须保证 payload 对远端可见；复用 slot 之前必须确认消费者已经推进。跨 GPU 场景不能用普通 syncthreads() 代替系统/设备作用域的内存序与远端信号。

## 4.4 Low-latency 双缓冲

LowLatencyLayout 为 dispatch/combine 各准备两套 buffer（ping/pong）。每套包含 send、symmetric recv、count/signal 等区域；send 区按 dispatch 与 combine 的最大需求取 max() 复用空间。双缓冲让第 N 批消费时，第 N+1 批可进入另一套区域，减少清零和等待对关键路径的影响。

低时延 buffer 的大小依赖 num\_max\_dispatch\_tokens\_per\_rank、hidden、rank、expert。该参数是容量上界，不是平均 token 数；路由倾斜时仍必须满足最坏 rank/expert 的占用。

## 5\. Token Layout

## 5.1 一个 token 消息里有什么？

新的 common/layout.cuh::TokenLayout 把一条 token 组织成连续字节区域：

hidden  
H × dtype

scale factors  
SF bytes

topk\_idx  
K × int32

topk\_weight  
K × fp32

src token/global idx  
int32

dst expert metadata  
K × int32

源码中的 metadata 字节数：

num\_metadata\_bytes = K × (sizeof(int) + sizeof(float))  
\+ (with\_metadata? (1 + K) × sizeof(int): 0)

也就是 Top-K index、Top-K weight，以及可选的 1 个 source token index 和 K 个目标 expert metadata。TokenLayout 提供各字段 getter，避免 kernel 中手写易错 offset。

## 5.2 BufferLayout 的层次寻址

BufferLayout\<kWithMBarrier> 在 TokenLayout 上增加 \[rank/channel\]\[slot\] 维度：

base  
├─ rank 0 / channel 0  
│ ├─ token slot 0  
│ ├─ token slot 1  
│ └─... max\_num\_tokens\_per\_rank-1  
├─ rank 1 / channel 1  
└─...

常见寻址形式可抽象为：

token\_ptr = base  
\+ outer\_index × max\_tokens × token\_stride  
\+ slot\_index × token\_stride

get\_rank\_buffer()、get\_channel\_buffer()、get\_token\_buffer() 把这个公式封装起来。共享内存中的 TMA staging buffer 可带 mbarrier；全局/对称 buffer 通常不带。

## 5.3 Layout 设计为何影响性能

- hidden 连续，使 warp/TMA 能做大粒度合并访问；
- metadata 紧随 payload，便于一次消息携带路由恢复信息；
- 固定 stride 使远端 slot 可 O(1) 计算，无需指针链；
- 对齐到 int4/128B 有利于向量化 load/store 与链路事务；
- 代价是固定上界可能产生 padding 和容量浪费。

## 6\. Scheduling：CTA、Warp 与 Channel 如何分工

## 6.1 三层调度

| 层次 | 负责什么 | DeepEP 中的典型策略 |
| --- | --- | --- |
| CTA/SM | 并行覆盖 token 或 expert/rank 分组 | num\_sms 控制常驻/启动 CTA 数 |
| warp | 扮演 notify、dispatch、RDMA sender/receiver、NVL forwarder 等角色 | warp 专职化，减少分支与同步范围 |
| lane | 搬连续字节、处理 Top-K 项、做 warp reduce/prefix sum | 32 lane 合并访存，shuffle/reduce |

## 6.2 Layout kernel 的 CTA 切分

legacy/layout.cu 启动的 SM/CTA 数为：

num\_sms = ceil(num\_experts / kNumExpertsPerSM)  
\+ ceil(num\_ranks / kNumRanksPerSM)

前一组 CTA 统计 per-expert，后一组 CTA 统计 per-rank/per-RDMA-rank。每个线程以 stride 扫 token，在 shared memory 中维护局部计数，最后归约写全局结果。这避免所有 token 对同一全局 counter 的高争用 atomic。

## 6.3 Dispatch kernel 的 warp 专职化

elastic dispatch.cuh 的一个 CTA 里：

- 前 kNumNotifyWarps 个 warp：统计、跨 rank notify、等待并解码计数、做 prefix sum；
- 后 kNumDispatchWarps 个 warp：每 warp 一条 channel，按 grid-stride 处理 token；
- 每个 dispatch warp 拥有独立 shared staging token 和 mbarrier，避免 warp 间互相踩踏。

token 遍历近似为：

token\_start = dispatch\_warp\_idx × kNumSMs + sm\_idx  
token\_stride = kNumDispatchWarps × kNumSMs

这使 token 均匀铺到所有 (SM, dispatch warp)，同时固定每条流水线的状态归属。

## 6.4 Normal internode：num\_channels 与 num\_sms 的关系

跨节点路径需要成对承担不同阶段，例如 RDMA 发送/接收与 NVLink 转发。legacy 配置要求跨节点时 num\_sms 为偶数，并令 num\_channels = num\_sms / 2。channel 将 token 空间切成连续 task range，配合 rdma\_channel\_prefix\_matrix 和 gbl\_channel\_prefix\_matrix 独立推进，形成多条并行 pipeline。

**调参直觉** ：channel 太少，链路与 SM 并行度不足；太多，会增加控制矩阵、queue 状态、原子/轮询开销，并切碎传输。最佳点取决于 token 数、hidden bytes、链路带宽与拓扑。

## 6.5 Cached dispatch

模型解码中路由模式或返回映射可在 dispatch→combine 间复用。cached mode 保存 channel prefix、rank prefix、source metadata/head 等 handle：后续阶段直接使用 slot 映射，省掉计数交换和 prefix 构造。它优化的是 **控制面延迟** ，但要求 handle 与本批 token、拓扑、配置严格匹配。

## 7\. 性能模型与调优方法

## 7.1 先判断瓶颈类型

单向 dispatch 的有效负载近似：

payload ≈ Σtoken (目标 rank 去重数) × (hidden\_bytes + scale\_bytes + metadata\_bytes)

理想通信时间下界：

t\_min ≥ max(NVL\_bytes / NVL\_effective\_BW,  
RDMA\_bytes / RDMA\_effective\_BW,  
kernel\_control\_latency)

观察现象：大 hidden/大 token 时通常带宽受限；小 batch 解码通常固定启动、notify、barrier 和轮询延迟占比更高；路由倾斜则由最忙 rank/expert 决定尾延迟。

## 7.2 参数影响

| 参数 | 增大后的收益 | 风险 |
| --- | --- | --- |
| num\_sms | 更多并行 CTA/channel，可能提高吞吐 | 抢占计算 SM，控制开销上升 |
| chunk send/recv tokens | 更大批量、更少 queue 周转 | buffer 变大，流水线首包延迟增加 |
| num\_max\_dispatch\_tokens\_per\_rank | 容纳更差路由倾斜 | 低时延 RDMA buffer 线性膨胀 |
| Top-K | 专家选择更丰富 | assignment、metadata、combine 归约量增加 |
| hidden bytes | 链路事务效率可能提高 | 通信字节线性增加，更易带宽受限 |

## 7.3 推荐分析顺序

1. **先验容量** ：验证最坏路由是否超过 per-rank/per-expert slot；  
	2\. **看时间线** ：区分 layout/notify、NVLink、RDMA、combine reduce；  
	3\. **算有效带宽** ：只用有效 payload，不把 padding/控制区误算成业务字节；  
	4\. **看负载倾斜** ：比较 num\_tokens\_per\_rank/expert 的 max、均值和 P99；  
	5\. **扫参数** ：固定模型形状，分别扫描 num\_sms 和 chunk capacity，避免同时改变多个变量；  
	6\. **检查重叠** ：通信 stream 与 expert GEMM 是否真正并行，是否因 event/host sync 串行化。

## 8\. 正确性与排障清单

| 现象 | 优先检查 |
| --- | --- |
| 偶发脏数据/上一批数据 | 完成信号前的数据可见性、buffer index、清零范围、stream event |
| 大 token 才越界 | size hint、chunk recv capacity、最坏路由倾斜、对齐后的真实 stride |
| 只在跨节点挂起 | RDMA peer/rank 映射、queue head/tail、远端 signal、IBGDA/NVSHMEM 初始化 |
| combine 顺序错误 | src\_meta/src\_idx、cached handle 是否来自同一次 dispatch、prefix/head 维度 |
| 性能随 num\_sms 增大反降 | SM 抢占、channel 过碎、原子/轮询、控制矩阵尺寸 |
| 同节点正常、8 卡以上异常 | NVL rank 与 global/RDMA rank 的换算，固定 LEGACY\_NUM\_MAX\_NVL\_PEERS=8 假设 |

调试时建议为一小批 token 人工构造 Top-K：全发同一 expert、均匀分布、跨 rank 但同节点、跨节点四组用例；逐项核对 count → prefix → slot → src index → combine 输出，远比随机输入容易定位。

## 9\. 源码地图：从哪里继续读

| 目标 | 文件 | 建议关注 |
| --- | --- | --- |
| Python 用户接口 | deep\_ep/buffers/legacy.py、elastic.py | 参数、handle、async/event 语义 |
| C++ Buffer 生命周期与调用链 | csrc/legacy/buffer.hpp、csrc/elastic/buffer.hpp | 分配、stream、dispatch/combine 编排 |
| 容量公式 | csrc/legacy/config.hpp | NVL/RDMA size hint、LowLatencyLayout |
| 路由计数 | csrc/kernels/legacy/layout.cu | per-expert/rank 统计与 CTA 切分 |
| 节点内数据面 | csrc/kernels/legacy/intranode.cu | NVLink queue 与 pack/unpack |
| 跨节点吞吐路径 | csrc/kernels/legacy/internode.cu | notify、RDMA/NVL 两级 pipeline、channel prefix |
| 跨节点低时延路径 | csrc/kernels/legacy/internode\_ll.cu | 双缓冲、IBGDA、固定容量 |
| 新布局抽象 | deep\_ep/include/deep\_ep/common/layout.cuh | WorkspaceLayout、TokenLayout、BufferLayout |
| 新 dispatch/combine | deep\_ep/include/deep\_ep/impls/dispatch.cuh、combine.cuh | warp role、TMA、GIN/LSA |
| 通信后端 | csrc/kernels/backend/ | NCCL window、LSA pointer、NVSHMEM、对称内存 |

## 9.1 给不同经验层级的 takeaway

**0 基础**  
记住 dispatch 是按 Top-K 发 token，combine 是按源 token 收回并归约；CTA=block，warp=32 threads。

**CUDA 开发**  
重点理解固定 stride layout、warp 专职化、shared staging、queue 与内存序。

**性能工程**  
先量化有效字节、链路下界和路由倾斜，再调 num\_sms/channel/chunk。

**架构/移植**  
保持 layout、slot 协议、远端可见性和 rank 映射不变量；后端 API 可以替换，协议不能含糊。

**一句话总结** ：DeepEP 的核心优化不是“写一个更快的 memcpy”，而是让 layout、对称 buffer、通信协议和 warp/CTA 调度共同构成一条可流水、可重叠、少 host 参与的 MoE token 数据通路。