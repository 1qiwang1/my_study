---
title: GPU-Initiated Networking for NCCL · 深度分析
tags: [AI-Infra, 通信, NCCL, GIN, Device-API, 论文, 分析报告]
status: active
last_reviewed: 2026-09-01
source: raw/PDFs/2511.15076v2.pdf
---

# GPU-Initiated Networking for NCCL（GIN）· 深度分析

> 来源：[[raw/PDFs/2511.15076v2.pdf]]（arXiv 2511.15076v2，13 页）
> 本文基于原论文通读，并对照本机 NCCL 2.30.7 源码与知识库既有卡片整理。

---

## 0. 一句话定位

GIN 是 NCCL 2.28 Device API 里**跨节点**的那一块：让 GPU 线程在 CUDA kernel 内部直接发起 RDMA 网络操作（put / signal），免去 CPU 协调。它和 LSA（节点内 load/store）、Multimem（节点内 NVLink SHARP 多播）并列，构成"设备发起通信"的三件套；本文只讲 GIN。

一句话概括这篇论文的贡献：**把"GPU 自己发网络包"这件事，从 NVSHMEM 那种独立生态，搬进了 NCCL 的统一运行时里，并用 GDAKI（直连网卡）+ Proxy（CPU 兜底）双后端兼顾性能与可移植性。**

---

## 1. 背景：为什么要 GIN

传统 GPU 通信是 **host-initiated**：CPU 编排所有通信、发 kernel、做 host-device 同步。这带来三类开销：kernel launch 开销、经 host memory 的 PCIe 中转、CPU 调度延迟。对小消息、细粒度、要跟计算融合的场景（MoE 动态 token 路由、JAX/Triton 编译器生成 kernel、推理 decode），这些开销占主导。

历史沿革（论文 Section II 梳理得很清楚）：

| 技术 | 年份 | 能力 | 局限 |
| --- | --- | --- | --- |
| GPUDirect RDMA | 2013 | 网卡经 PCIe BAR 直读 GPU 显存，去掉 CPU/host 中转 | 一致性只在 kernel 边界，不能边算边通信 |
| GPUDirect Async（GDAKI） | 2016 | GPU 直接写 NIC doorbell 触发预配置操作 | CPU 要预构造描述符，做不到完全自治 |
| NVSHMEM | 2017+ | GPU 内核内可调 put/get/atomic，IBGDA 后端 | 独立运行时，不在 NCCL 生态里 |
| DOCA GPUNetIO | 近年 | 生产级 device-side RDMA verbs | 有硬件门槛（ConnectX-6Dx+） |
| **NCCL GIN** | 2.28 | 把设备发起网络搬进 NCCL，双后端 | 本文主角 |

硬件差异也直接影响设计：**InfiniBand 端口延迟 ~130ns、RoCE ~400ns**，但 RoCE 便宜、兼容以太网；两者共用 verbs API。这也是 GIN 要做"GDAKI + Proxy"双后端的原因——不是所有部署都有直连网卡能力。

---

## 2. GIN 架构：三层 + 双语义

### 2.1 三层架构

1. **NCCL Core（host 侧）**：扩展通信器初始化、GIN 资源管理、内存窗口集体注册（`ncclCommWindowRegister`）。
2. **Device GIN API（device 侧）**：暴露给 CUDA kernel 的 `ncclGin` 对象，统一接口，底层分派到 GDAKI 或 Proxy。
3. **GIN Network Plugin**：可插拔网络后端，定义远端数据搬运操作；InfiniBand 传输同时实现了 GDAKI 和 Proxy，外部厂商也可自己写 plugin（libnccl-net）。

### 2.2 单边语义与内存窗口

- **One-sided**：`put`（远端写）、`put with signal`（写 + 远端通知），不需要接收方参与握手。
- **Window-based symmetric memory**：所有 rank 集体注册 buffer 成 window，获得全部 peer 的远端访问 key，实现零拷贝；寻址用 `(window, offset)` 而非裸指针。**容量允许不对称**（prefill rank 可注册比 decode rank 更大的 buffer），但 2.28 当前实现仍强制等大小，后续放开。
- **GIN context**：抽象"GPU↔NIC 之间的一条通道"，每个 context 封装 QP 等网络资源；一个 communicator 可建多个 context，并行利用多网卡/多端口/多 QP。

### 2.3 异步完成与排序语义

- **Counter（本地完成）**：发送方追踪源 buffer 何时可复用；`flush` 追踪当前 context 上所有已投递操作，`counter` 可逐操作追踪。
- **Signal（远端完成）**：确认数据已到达对端并对远端 GPU 线程可见；用 **ID 寻址**（不是 OpenSHMEM 的地址寻址），简化资源管理、利于硬件实现。
- **排序语义**：默认**无序**（最大化吞吐）；只保证"同一 context、同一 peer 上的 put → signal"有序——signal 到达即意味着之前所有 put 已完成且可见。`flush` 只保证本地完成，不保证远端可见。

> 这是 GIN 最关键的设计取舍：**不在全局强加顺序，只通过 signal 做选择性保序**。它让应用能"发一堆 put，最后挂一个 signal"，用最少的同步代价换取 release-acquire 语义。

### 2.4 Device API 概览

`ncclGin` 的接口分四类（论文 Listing 1）：

- 数据搬运：`put` / `putValue` / `signal`
- 本地完成：`flush` / `readCounter` / `waitCounter` / `resetCounter`
- 远端完成：`readSignal` / `waitSignal` / `resetSignal`
- 网络 barrier：`ncclGinBarrierSession`

`put` 还接收两个用户提示（可见性 scope、操作后预期的可见性），交给 GPU 内存模型做 fence 优化。论文 Listing 2 给了一个"单向环交换"的最小示例：`put` 到 peer 的 recvWin 并 `SignalInc`，再 `waitSignal` 等前驱，`resetSignal` 复用。

---

## 3. 双后端：GDAKI vs Proxy

| 维度 | GDAKI | Proxy |
| --- | --- | --- |
| 通信路径 | GPU ↔ NIC 直连 | GPU → CPU ↔ NIC |
| CPU 参与 | 零 | 每 communicator 一个专属 proxy 线程 |
| 推进模型 | 网卡硬件自主轮询 GPU 内存、执行 RDMA、写回 GPU 可见 CQ | GPU 写 64B 描述符进 lock-free 队列，CPU 线程轮询、经 plugin 的 `iput/iput_signal` 提交 |
| 硬件要求 | ConnectX-6Dx+、CUDA 12.2+、nv_peer_mem/dmabuf、GPU-NIC 同 PCIe 根复合体 | 任意 RDMA 网卡（IB/RoCE/iWARP）、任意 CUDA、Volta+ |
| 实现基础 | DOCA GPUNetIO device verbs | plugin 的 CPU 侧 `iput/test/regMr` |
| 调试 | 只有 device 侧 | 有 host 侧插桩，好调试 |
| 适用 | 生产 HPC/AI 集群 | 开发、老旧/多厂商网络 |

运行时在 `ncclCommInitRank` 时探测 DOCA GPUNetIO 能力，自动选后端，可用 `NCCL_GIN_BACKEND` 覆盖。

> 补充（对照本机 2.30 源码）：论文口径是"双后端"，但 NCCL 2.30 已新增第三个 **GPI** 后端（DOCA Verbs 系、sm90+ 走 TMA 路径）。读这篇文章时要注意它讲的是 2.28。

---

## 4. DeepEP 集成：把 NVSHMEM 换到 GIN

DeepEP 原本用 NVSHMEM + IBGDA 实现 dispatch/combine（HT 高吞吐 + LL 低延迟两套内核）。集成 GIN 要解决四个翻译问题：

1. **多通信器映射**：GIN 每个 communicator 提供 4 个 context；DeepEP HT 要 24 QP、LL 要 8–16 QP，所以需要 `⌈QPs/4⌉` 个 communicator，按 `comm_id = id/4, ctx_id = id%4` 确定性选择。
2. **内存管理**：把指针换算成 `(window, offset)`，buffer 注册进所有通信器并存 window handle 到 GPU 内存。
3. **同步映射**：内存原子 → signal 原子；HT 每 channel 两个 signal（head/tail），LL 每 expert 一个 signal。
4. **语义保持**：用 **zero-byte put + SignalAdd** 模拟 release-acquire——先发数据、最后发一个空载荷带 signal，signal 到达即保证前面数据已可见。

HT 内核：SM 分工（奇数 SM 做 Sender/NVLink Receiver，偶数 SM 做 Forwarder），head/tail 信号做环形缓冲流控，`single-threaded put + __syncwarp()` 保持 warp-collective 语义。

LL 内核：全 all-to-all RDMA mesh，每 expert 一个 signal，`G=⌈N/S⌉` 个 warp group 分配专家（如 288 expert / 132 SM），混合 NVLink-RDMA（`nccl_get_p2p_ptr` 判断有 NVLink 就直拷，否则走 `put`），combine 用 TMA load warp + FP32 归约 + 可选 LogFMT 压缩。

---

## 5. 评测结果（EOS DGX H100）

硬件：DGX H100 节点，8×H100 80GB/节点，8×400Gbit IB（compute），NVLink 900GB/s 双向；NVSHMEM 3.4.5 vs NCCL 2.28；DeepEP 1.2.1。

| 场景 | NCCL GIN | NVSHMEM | 结论 |
| --- | --- | --- | --- |
| 小消息 put+signal 往返（4B~128B） | GDAKI 16.7µs / Proxy 18.0µs | IBRC 16.0µs / IBGDA 24.3µs | GDAKI 直连路径 ≈ IBRC，Proxy 只慢 1.3µs |
| HT kernel（2 节点 BF16 dispatch） | 84.36 GB/s | 84.97 GB/s | 相差 <1% |
| HT kernel（8 节点 dispatch） | ~53–54 GB/s | ~53–54 GB/s | 1–2% 内持平 |
| LL kernel（1 节点，NVLink 开） | dispatch 185.28 GB/s / 40.62µs | 182.15 GB/s / 41.43µs | GIN 略优 |
| LL kernel（2 节点，NVLink 开） | 142.51µs | 157.00µs | GIN 低 9% |
| LL kernel（纯 RDMA） | 47.00 GB/s / 160.82µs | 46.79 / 160.67 | 1–2% 内持平 |

**核心结论**：GIN 的性能 ≈ NVSHMEM（多数 1–2% 内），但多了一份"统一运行时 + 拓扑感知 + 容错/弹性 + 分层通信器"的生态红利。

---

## 6. 关键数字速查

| 项目 | 数值 |
| --- | --- |
| Device API 三模式 | LSA（NVLink/PCIe）、Multimem（NVLink SHARP）、GIN（IB/RoCE RDMA） |
| GIN 单边原语 | put / putValue / signal |
| 完成机制 | counter（本地）/ signal（远端），ID 寻址 |
| GDAKI 小消息往返 | 16.7µs（IBRC 16.0 / IBGDA 24.3 / Proxy 18.0） |
| GDAKI 硬件门槛 | ConnectX-6Dx+、CUDA 12.2+、DOCA GPUNetIO |
| Proxy 兼容性 | 任意 RDMA 网卡、任意 CUDA、Volta+ |
| DeepEP QP 需求 | HT 24、LL 8–16；GIN 每 comm 4 context |
| IB vs RoCE 端口延迟 | ~130ns vs ~400ns |

---

## 7. 我的分析与评价

**GIN 的本质是"生态统一"而非"性能突破"**：单看延迟/带宽，它和 NVSHMEM 基本打平；真正的价值在于把设备发起网络纳入 NCCL 的统一抽象（LSA + Multimem + GIN），让上层（PyTorch / TRT-LLM / vLLM / SGLang / DeepEP / JAX / Triton）不再需要同时维护 NCCL 和 NVSHMEM 两套运行时。

**三个值得记住的设计取舍：**

1. **双后端 = 性能与可移植性的显式折中**。GDAKI 16.7µs 但门槛高；Proxy 18.0µs 却能跑在任何网卡上。这是 GIN 能广泛落地的前提。
2. **选择性排序（signal 才保序）**。默认无序、只在 put+signal 同 peer 上给 release-acquire，是单边语义下最省同步开销的正确姿势。
3. **zero-byte put + SignalAdd 模拟 release-acquire**。用一个空载荷把"数据可见"和"完成通知"解耦，是 DeepEP 从 NVSHMEM 原子迁移到 GIN signal 的巧妙映射。

**与 DeepSeek-V3 报告（[[output/技术报告/DeepSeek-V3技术报告-深度分析]]）的衔接**：V3 时代跨节点 all-to-all 是"用 20 个 SM 手工转发 + warp specialization"，Tensor Core 空转；GIN 把"设备发起网络"做成了标准 API，DeepEP 再基于它做 MoE 通信库——这是同一条技术路线从"论文级手工内核"到"统一运行时原语"的演进。

**局限与后续**：2.28 的 GIN 窗口仍强制等大小（不对称容量未完全落地）；性能优化还留了 WQE 批处理、doorbell 摊销等空间；API 还要继续扩展以覆盖更多通信模式。

---

## 8. 关联概念卡与双链

- [[wiki/concepts/论文/GIN 设备发起网络通信]]
- [[wiki/concepts/通信/NCCL Device API]]
- [[wiki/concepts/通信/LSA 与 Multimem 寻址与同步]]
- [[wiki/concepts/论文/DeepEP 通信内核]]
- [[wiki/concepts/论文/NCCL EP]]
- [[wiki/concepts/推理/MoE 通信]]
- [[wiki/summaries/摘要-论文-GPUInitiatedNetworking]]
- [[output/技术报告/DeepSeek-V3技术报告-深度分析]]（同一路线的上游）

---

## 9. 源码级实现详解（对照 NCCL 2.30.7）

> 本节把论文的 GIN 设计落到本机 `~/Code/nccl`（2.30.7）源码，说明它到底是怎么组织、怎么分派、三个后端分别长什么样。论文写的是 2.28 双后端口径，源码已经演化出第三后端 GPI。

### 9.1 文件布局

| 层次 | 关键文件 | 作用 |
| --- | --- | --- |
| 设备端公共 API | `src/include/nccl_device/gin.h` | `ncclGin` / `ncclGin_BackendMask` 类，put/putValue/signal/flush/counter/signal 全套方法 |
| 设备端通用定义 | `src/include/nccl_device/gin/gin_device_common.h` | 三后端编译开关、`ncclGinCtx`、`ncclGinApi_*` 模板、`ncclGinCall` 分派 |
| 设备端实现 | `src/include/nccl_device/impl/gin__funcs.h` | put/putValue/signal/readSignal/waitSignal 的 inline 实现 |
| 后端：GDAKI | `src/include/nccl_device/gin/gdaki/gin_gdaki.h` | DOCA GPUNetIO 直连网卡 |
| 后端：Proxy | `src/include/nccl_device/gin/proxy/gin_proxy.h` | CPU 辅助 |
| 后端：GPI | `src/include/nccl_device/gin/gpi/gin_gpi.h` | DOCA Verbs 系，sm_90+ 走 TMA |
| GIN barrier | `src/include/nccl_device/impl/gin_barrier__funcs.h` | `ncclGinBarrierSession` 的 sync |
| host 侧初始化 | `src/transport/net_ib/gin.cc` | GDAKI / Proxy 的内置 transport 初始化 |
| 插件接口 | `src/include/plugin/gin/gin_v14.h` | `ncclGin_v14_t` 插件生命周期 + `createContext` / `regMrSym` / `ginProgress` |
| 后端版本兼容 | `src/gin/gin_host.cc` | Proxy / GDAKI / GPI 各自的版本矩阵 |

### 9.2 三后端与编译开关

后端类型枚举（`src/include/nccl_device/core.h:170`，取值刻意对齐 `NCCL_NET_DEVICE_GIN_*`）：

```text
NCCL_GIN_TYPE_PROXY = 2
NCCL_GIN_TYPE_GDAKI = 3
NCCL_GIN_TYPE_GPI   = 4
```

编译期开关（`gin_device_common.h`）：

```text
NCCL_GIN_PROXY_ENABLE  默认 1（总是可用，最兜底）
NCCL_GIN_GDAKI_ENABLE  CUDA>=12.2 且 __CUDA_ARCH__>=700 时为 1
NCCL_GIN_GPI_ENABLE    CUDA>=12.2 且 __CUDA_ARCH__>=700 时为 1
```

`ncclGin` 默认就是"三后端并集"：

```cpp
using ncclGin = ncclGin_BackendMask<NCCL_GIN_BACKEND_MASK_ALL>;
// NCCL_GIN_BACKEND_MASK_ALL = Proxy|GDAKI|GPI 三 bit 或
```

### 9.3 设备端如何分派到后端

核心是"**后端无关的 API 模板 + 编译期分派**"。所有数据路径操作都先走 `ncclGinApi_*` 模板（`gin_device_common.h`）：

```cpp
ncclGinApi_Put       // put
ncclGinApi_PutValue  // putValue（<=8B 内联值）
ncclGinApi_Get       // get（读远端）
ncclGinApi_Signal?   // signal 复用 ncclGinApi_Put 的 hasWins=false
ncclGinApi_Flush / FlushAsync / Wait
ncclGinApi_GetSignalPtr / GetCounterPtr
ncclGinApi_ResetSignal / ResetCounter
```

分派函数 `ncclGinCall` / `ncclGinCallImpl` 根据 `ctx.backend`（运行时）或 `beMask`（编译期单后端）做 switch，落到 `ncclGinApi_*<NCCL_NET_DEVICE_GIN_PROXY/GDAKI/GPI>::call(...)`：

```cpp
template <template <ncclNetDeviceType> typename ApiFn, typename... Arg>
NCCL_DEVICE_INLINE static decltype(auto) ncclGinCall(ncclGinCtx ctx, Arg&&... arg) {
  return ncclGinCallImpl<ApiFn>(ctx.backendMask, ctx, ...);
}
```

当 `beMask` 只有一个 bit（`ncclGin_BackendOne<GPI>` 这种）时，switch 被编译期消掉，直接内联到对应后端，零分派开销——这是"后端可插拔但不牺牲性能"的关键技巧。

### 9.4 `put` 的完整实现链

以 `ncclGin.put(...)` 为例，一条链走下来（`impl/gin__funcs.h:512`）：

```text
ncclGin_BackendMask::put(...)
  1. ctx = this->_makeCtx();            // 从 comm 里取出 gin handle + contextId
  2. coop.sync();                        // 先对齐参与线程
  3. if (coop.thread_rank() == 0) {      // 只由一个线程发起
       ncclGinCall<ncclGinApi_Put>(
         ctx, ncclCoopThread(),
         teamRankToGinRank(comm, team, peer),   // team rank -> gin rank
         /*hasWins=*/true,
         ginWins[connectionId],                 // 目的 window
         4096 * ginOffset4K + dstOffset,        // 目的地址 = window 基址 + 4KB 对齐偏移 + 字节偏移
         ginWins[connectionId],                 // 源 window
         4096 * ginOffset4K + srcOffset,
         bytes,
         signalDescriptor, signalOp, signalOpArg,   // 远端完成动作（strong/weak VA 或 indexed）
         hasCounter, counterId,                     // 本地完成动作
         hasDescriptor, descriptor,                 // 可选 smem 描述符空间
         requiredRelease, givenRelease, optFlags);  // 内存序 hint + 优化 flag
     }
  4. coop.sync();
```

几个值得记住的实现细节：

- **单线程发起**：put 用 `coop.sync()` 保证只有一个 `thread_rank()==0` 的线程构造并提交请求，其余线程只参与同步——这是 warp/CTA 级协作的最小开销写法。
- **window 寻址**：远端地址 = `ginWins[connectionId] + (ginOffset4K << 12) + offset`。`ginOffset4K` 是 4KB 粒度的偏移字段，压缩了 window 元数据。
- **`signal()` 就是 `put(hasWins=false)`**：发一个不带数据、只带 signal 动作的请求（`impl/gin__funcs.h` signal 段），与 DeepEP 迁移时用的 `zero-byte put + SignalAdd` 完全对应。
- **`putValue` 按 1/2/4/8 字节分派**：`ncclGinPutValue_v2` 里 switch size，分别 cast 成 `uint8_t/uint16_t/uint32_t/uint64_t`，把小内联值直接写进远端。
- **多 segment window 会切分 put**：当 window 含多个物理段（`numSegments>1` 或含 HOST_NUMA 段）时，按段边界切 chunk 逐个 put，只有最后一个 chunk 才挂 signal/counter；遇到 sysmem 段还会把 release scope 提升到 `thread_scope_system`。

### 9.5 完成追踪与排序的源码表达

- **counter 用 56-bit rolling 比较**：`readCounter`/`waitCounter` 默认 `bits=56`，用 `rolling_less_equal` 处理无符号回绕（源码注释里给了实现）。counter 上限 56 bit，虽然不到 64。
- **signal 有 shadow**：`getSignalShadowPtr` / `increaseSignalShadow` / `waitSignalMeetShadow` / `waitSignalFollowShadow` 提供了一套"影子值"机制，让用户能自己维护信号水位，`waitSignalFollowShadow` 能"追上 shadow"并返回增量——这是流水线里高效轮询的便捷封装。
- **strong vs weak signal**（`gin.h` 顶部注释）：strong signal 保证"本次 put + 之前同一 context 对同一 peer 的所有 put 都已 settle"，weak 只保证"本次 put settle"。API 上把 `ncclGin_SignalInc/Add/VASignalInc/Add` 标记为 deprecated，要求显式写 `ncclGin_Strong*` / `ncclGin_Weak*`。
- **`flush` 只保证本地完成**：注释明确 "Flush does not guarantee that data has settled in remote memory"——它只让源 buffer 可复用，远端可见性交给 signal。

### 9.6 GPI 后端（2.30 新增，论文之外的第三后端）

GPI 在 `src/include/nccl_device/gin/gpi/gin_gpi.h`：

```text
#define DOCA_VERBS_USE_CUDA_WRAPPER / DOCA_VERBS_USE_NET_WRAPPER   // 走 DOCA Verbs 封装
#if __CUDA_ARCH__ >= 900
#define GPI_USE_TMA_ 1   // sm_90+ 用 TMA 路径
#endif
```

关键结构：

```cpp
struct ncclGinGpiRequest { uint64_t waitValue; uint64_t* flushCounterPtr; };
// gpi_gpu_channel_t* 从 ctx.handle 按 contextId 偏移取，每 context 一个 channel
// 资源共享三档：EXCLUSIVE / CTA / THREAD
```

GPI 的 `gpi_atomic_add` 按 `resource_sharing_mode` 分三档：EXCLUSIVE 用普通读写、CTA 用 `thread_scope_block` 的 `atomic_ref`、THREAD 用 `thread_scope_device`。这对应 `ncclGinResourceSharingMode`（GPU / CTA / THREAD）——同一 context 被不同粒度共享时，用不同作用域的原子保证正确性。

### 9.7 三后端部署矩阵

| 维度 | GDAKI | GPI | Proxy |
| --- | --- | --- | --- |
| 通信路径 | GPU ↔ NIC 直连 | GPU ↔ NIC 直连（DOCA Verbs） | GPU → CPU ↔ NIC |
| 硬件门槛 | ConnectX-6Dx+、CUDA 12.2+、DOCA GPUNetIO、GPU-NIC 同根复合体 | DOCA Verbs + sm_90+（TMA 路径） | 任意 RDMA 网卡（IB/RoCE/iWARP）、任意 CUDA、Volta+ |
| 数据路径 | GPU 写 WQE + 敲 doorbell | GPU 写 gpi channel 请求 | GPU 写 64B 描述符，CPU 线程轮询提交 |
| 进度推进 | NIC 硬件 | NIC 硬件 | CPU proxy 线程 |
| 完成机制 | counter/signal | waitValue + flushCounter | 插件 test → 回写 GPU 可见内存 |
| 内置/插件 | 内置（net_ib transport） | 外部 DOCA Verbs 插件 | 内置（net_ib transport） |
| 适用 | 生产 HPC/AI 集群 | 生产 HPC/AI 集群（TMA 时代） | 开发 / 老旧 / 多厂商网络 |

### 9.8 插件接口与 host 侧初始化

网络插件通过 `ncclGin_v14_t`（`src/include/plugin/gin/gin_v14.h`）暴露生命周期与资源接口：`init` / `getGinProperties` / `listen` / `connect` / `createContext` / `regMrSym`（+ `regMrSymDmaBuf`）/ `destroyContext` / `ginProgress` / `queryLastError` / `finalize`。`ginProgress` 是 Proxy 这类 CPU 辅助后端的心跳入口。

内置 transport 的初始化在 `src/transport/net_ib/gin.cc` 的 `ncclGinIbInitType`：`NCCL_GIN_TYPE_GDAKI` 走 GDAKI 初始化（并校验 peer mem 支持），`NCCL_GIN_TYPE_PROXY` 走 Proxy；GPI 走外部 DOCA Verbs 插件。host 侧 `src/gin/gin_host.cc` 维护三套后端版本兼容矩阵（`proxyBackendMinVersions` / `gdakiBackendMinVersions` / `gpiBackendMinVersions`），初始化时协商一个双方都支持的版本。

### 9.9 与论文的差异小结

1. 论文写的是 2.28 **双后端**（GDAKI + Proxy）；2.30.7 已是**三后端**（多 GPI），device API 里三个开关并列。
2. 论文的 `ncclGin` 四类接口（数据搬运 / 本地完成 / 远端完成 / barrier）在源码里还多了一组 **signal shadow** 便捷方法，以及 **get / flushAsync / wait（异步请求）** 等 2.30 扩展。
3. 论文强调"unordered by default + put/signal 保序"，源码里进一步细化为 **strong/weak signal** 两级保证，并把旧的 `ncclGin_SignalInc` 系标记 deprecated。
4. GPI 的 `resourceSharingMode`（EXCLUSIVE/CTA/THREAD）和 TMA 路径是 2.30 针对"多线程/多 CTA 共用一个 context"的工程扩展，论文未涉及。
