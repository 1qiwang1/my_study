---
title: "DeepEP RDMA/NVLink/GIN 通信流程"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20RDMANVLinkGIN%20%E9%80%9A%E4%BF%A1%E6%B5%81%E7%A8%8B/"
author:
  - "[[zhaoruocong]]"
published:
created: 2026-08-24
description: "DeepEP RDMA/NVLink/GIN 通信流程"
tags:
  - "clippings"
ingested: true
---
本文整理 DeepEP ElasticBuffer 中 RDMA、NVLink 与 GIN（GPU Initiated Network）的通信流程。重点不是泛泛介绍 RDMA/NVLink，而是沿着 DeepEP 的真实代码路径理解：host 初始化如何建立 NCCL device communicator 和 symmetric memory，kernel 内如何在 LSA/NVLink direct path 与 GIN/RDMA path 之间切换，以及 dispatch/combine/barrier 如何使用这两条路径。

## 1\. 一句话总览

DeepEP 的 ElasticBuffer 把通信域拆成二维：

world rank = scaleout\_rank\_idx \* num\_scaleup\_ranks + scaleup\_rank\_idx  
  
scaleup 维度：同一个 LSA/NVLink domain 内的 GPU，优先使用 symmetric pointer 直接写远端 GPU memory  
scaleout 维度：跨节点 / 跨 RDMA rail 的 GPU，使用 NCCL GIN 从 GPU kernel 内发起网络 put/signal/flush

最核心的判断可以记成：

get\_sym\_ptr(...) 能拿到远端指针 -> NVLink / LSA direct store  
get\_sym\_ptr(...) 返回 nullptr -> GIN / RDMA put, signal, flush

DeepEP 自己写 dispatch/combine/barrier CUDA kernel；它不是直接调用 NCCL collective kernel，而是在自己的 kernel 内调用 NCCL device API，例如 *ncclGin* 、 *ncclTeamLsa* 、 *ncclTeamRail* 、 *ncclGetLsaPointer* 等。

## 2\. 关键文件地图

| 模块 | 路径 | 作用 |
| --- | --- | --- |
| Python 入口 | deep\_ep/buffers/elastic.py | deep\_ep.ElasticBuffer(...) 构造函数；获取 NCCL comm handle；创建 C++ ElasticBuffer |
| NCCL comm handle | deep\_ep/utils/comm.py | 复用 PyTorch NCCL communicator 或通过 ncclGetUniqueId + ncclCommInitRank 创建新的 ncclComm\_t |
| C++ ElasticBuffer | csrc/elastic/buffer.hpp | Python \_C.ElasticBuffer 对应的 C++ runtime；负责 workspace/buffer 布局和 dispatch/combine/barrier launch |
| NCCL symmetric context | csrc/kernels/backend/nccl.cu | 创建 ncclDevComm\_t、GIN resources、symmetric memory、NCCL window，并计算 scaleup/scaleout 维度 |
| symmetric memory | csrc/kernels/backend/symmetric.hpp | 通过 NCCL memory/window 体系分配 GPU/CPU symmetric memory |
| device handle | deep\_ep/include/deep\_ep/common/handle.cuh | 封装 ncclGin、ncclTeamWorld/Lsa/Rail，并决定 NVLink direct 还是 GIN RDMA |
| barrier 实现 | deep\_ep/include/deep\_ep/common/comm.cuh | 实现 NVLink barrier 和 GIN barrier；dispatch/combine 都会调用 |
| dispatch kernel | deep\_ep/include/deep\_ep/impls/dispatch.cuh、hybrid\_dispatch.cuh | MoE dispatch 主通信流程 |
| combine kernel | deep\_ep/include/deep\_ep/impls/combine.cuh、hybrid\_combine.cuh | MoE combine 返回路径 |
| JIT launch | csrc/kernels/elastic/dispatch.hpp、combine.hpp、barrier.hpp | 根据参数实例化不同 kernel 模板并 launch |

## 3\. 初始化流程：从 Python 到 NCCL device communicator

### 3.1 Python ElasticBuffer 入口

Python 构造函数位置：

deep\_ep/buffers/elastic.py  
ElasticBuffer.\_\_init\_\_(...)

主要步骤：

1\. 记录 process group、rank、world size、hybrid 参数  
2\. 必要时设置 NCCL\_WIN\_STRIDE，给大 symmetric window 留足 VA 空间  
3\. get\_nccl\_comm\_handle(group, force\_new\_comm=...)  
4\. 计算 buffer size  
5\. check\_nvlink\_connections(group)  
6\. 选择 RDMA SL 和 QP 数量  
7\. 调用 \_C.ElasticBuffer(...) 进入 C++ runtime  
8\. 读取 logical domain size：num\_scaleout\_ranks / num\_scaleup\_ranks

关键调用：

self.nccl\_comm\_handle = get\_nccl\_comm\_handle(group, force\_new\_comm=num\_cpu\_bytes > 0)  
  
self.runtime = \_C.ElasticBuffer(  
group.rank(), group.size(),  
self.nccl\_comm\_handle.get(), cpu\_comm,  
num\_bytes, num\_cpu\_bytes,  
allow\_hybrid\_mode,  
allow\_multiple\_reduction,  
prefer\_overlap\_with\_compute,  
sl\_idx, num\_allocated\_qps,  
num\_cpu\_timeout\_secs, num\_gpu\_timeout\_secs,  
self.explicitly\_destroy)

### 3.2 ncclComm\_t 一定先于 ncclDevComm\_t

ncclDevCommCreate 之前必须已经有一个 host-side ncclComm\_t。DeepEP 的 get\_nccl\_comm\_handle 有两种来源：

方式 A：复用 PyTorch ProcessGroupNCCL 内部已经创建好的 ncclComm\_t  
方式 B：DeepEP 自己 ncclGetUniqueId + ncclCommInitRank 创建 ncclComm\_t

整体顺序是：

ncclGetUniqueId  
\-> ncclCommInitRank  
\-> ncclComm\_t  
\-> ncclDevCommCreate  
\-> ncclDevComm\_t

ncclDevComm\_t 是给 GPU kernel 使用的轻量 device communicator，不替代 ncclCommInitRank。

### 3.3 C++ ElasticBuffer 初始化

C++ 构造函数位置：

csrc/elastic/buffer.hpp  
ElasticBuffer::ElasticBuffer(...)

它主要做：

1\. 检查 buffer 对齐，DeepEP 要求 2 MB alignment  
2\. 计算 workspace 大小，并把 symmetric memory 布局定成：\[\[Workspace\]\[GPU buffer\]\]\[CPU buffer\]  
3\. 创建 NCCLSymmetricMemoryContext  
4\. 从 NCCL context 取 mapped\_window\_ptr 作为 workspace 起点  
5\. 分配 mapped host workspace，供 CPU sync / debug / metadata 使用

关键布局：

NCCL symmetric window:  
\[ workspace \]\[ GPU communication buffer \]\[ optional CPU buffer \]  
  
DeepEP runtime:  
workspace = mapped\_window\_ptr  
buffer = workspace + aligned\_workspace\_bytes

## 4\. NCCLSymmetricMemoryContext 做了什么

核心位置：

csrc/kernels/backend/nccl.cu  
NCCLSymmetricMemoryContext::NCCLSymmetricMemoryContext(...)

### 4.1 查询 NCCL 能力并申请 GIN resource

DeepEP 首先复用已有 ncclComm\_t：

comm = reinterpret\_cast<ncclComm\_t>(nccl\_comm);

然后查询 NCCL device API 能力：

ncclCommProperties props = NCCL\_COMM\_PROPERTIES\_INITIALIZER;  
ncclCommQueryProperties(comm, &props);

如果多 rank 且没有禁用 GIN，会配置 device communicator 的 GIN resource：

reqs.ginContextCount = num\_allocated\_qps;  
reqs.ginExclusiveContexts = true;  
reqs.ginQueueDepth = kGinQPDepth;  
reqs.ginTrafficClass = sl\_idx;  
reqs.ginSignalCount = num\_ranks + 2 \* 2;  
reqs.ginConnectionType = allow\_hybrid\_mode? NCCL\_GIN\_CONNECTION\_RAIL  
: NCCL\_GIN\_CONNECTION\_FULL;

这里的含义：

| 字段 | 含义 |
| --- | --- |
| ginContextCount | 要申请多少 GIN context，DeepEP 里基本对应可用 QP 数 |
| ginQueueDepth | 每个 GIN context 的队列深度 |
| ginTrafficClass | RDMA service level / traffic class |
| ginSignalCount | GIN signal 资源，用于 device-side barrier/通知 |
| NCCL\_GIN\_CONNECTION\_RAIL | hybrid 模式，跨节点只连 rail peer |
| NCCL\_GIN\_CONNECTION\_FULL | 非 hybrid 模式，使用 world 级连接 |

随后创建 GPU kernel 可读的 ncclDevComm\_t：

ncclDevCommCreate(comm, &reqs, static\_cast<ncclDevComm\_t\*>(dev\_comm.ptr));

### 4.2 计算 NVLink 与 RDMA 维度

NCCL 用 ncclTeamLsa(comm) 描述当前 rank 的 LSA team。LSA 可以理解为本地 load/store 可达域，典型情况下对应单节点 NVLink domain。

DeepEP 取：

ncclTeam\_t lsaTeam = ncclTeamLsa(comm);  
num\_nvl\_ranks = lsaTeam.nRanks;  
nvl\_rank\_idx = lsaTeam.rank;  
  
num\_rdma\_ranks = num\_ranks / num\_nvl\_ranks;  
rdma\_rank\_idx = rank\_idx / num\_nvl\_ranks;

然后映射到 DeepEP 的二维逻辑 rank：

if (allow\_hybrid\_mode) {  
num\_scaleout\_ranks = num\_rdma\_ranks;  
num\_scaleup\_ranks = num\_nvl\_ranks;  
scaleout\_rank\_idx = rdma\_rank\_idx;  
scaleup\_rank\_idx = nvl\_rank\_idx;  
} else {  
num\_scaleout\_ranks = 1;  
num\_scaleup\_ranks = num\_ranks;  
scaleout\_rank\_idx = 0;  
scaleup\_rank\_idx = rank\_idx;  
}  
  
is\_scaleup\_nvlink = num\_scaleup\_ranks == num\_nvl\_ranks;

hybrid 模式下可以理解成：

scaleout\_rank\_idx：当前 rank 属于第几个 scaleout / RDMA 维度的分组，通常对应第几个 node / LSA group。  
scaleup\_rank\_idx：当前 rank 在本地 scaleup / LSA / NVLink group 内的编号，也可以理解为本机内第几个 GPU / NVLink peer。

### 4.3 注册 symmetric memory window

DeepEP 创建 symmetric memory 后，把它注册给 NCCL window：

ncclCommWindowRegister(  
comm,  
raw\_window\_ptr,  
symmetric\_memory->num\_bytes,  
&window,  
NCCL\_WIN\_STRICT\_ORDERING);

然后拿当前 rank 对应的 LSA device pointer：

ncclGetLsaDevicePointer(window, 0, nvl\_rank\_idx, &mapped\_window\_ptr);

并缓存所有 LSA peer 的 base pointer：

for (int i = 0; i < num\_nvl\_ranks; ++i) {  
ncclGetLsaDevicePointer(window, 0, i, &nvl\_window\_ptrs\[i\]);  
}

这一步奠定了 NVLink direct path：kernel 只要知道某个 buffer 指针相对 window base 的 offset，就能计算同 LSA peer 的远端地址。

## 5\. ncclTeam 与 DeepEP 的 rank 坐标

NCCL device API 里预定义三种 team：

| Team | 含义 | 典型用途 |
| --- | --- | --- |
| ncclTeamWorld | 整个 communicator | 非 hybrid 全局 GIN，或全局 rank 映射 |
| ncclTeamLsa | 当前 rank load/store 可达的本地组 | NVLink / LSA direct pointer |
| ncclTeamRail | 跨 LSA 组、local index 相同的 peer | hybrid RDMA scaleout |

ncclTeam 本身只有三个字段：

struct ncclTeam {  
int nRanks, rank, stride;  
};

stride 是 team 中相邻成员在 world rank 上的步长。比如 3 个节点，每个节点 4 张 GPU：

Node0: 0 1 2 3  
Node1: 4 5 6 7  
Node2: 8 9 10 11

对 world rank 5 来说：

World team = { nRanks=12, rank=5, stride=1 } -> 0,1,2,...,11  
LSA team = { nRanks=4, rank=1, stride=1 } -> 4,5,6,7  
Rail team = { nRanks=3, rank=1, stride=4 } -> 1,5,9

Rail 的 stride = lsaSize，因为跨节点找同 local index 的 GPU 时，world rank 每次跳过一个 LSA group。

NCCL 的转换公式：

worldRank = comm.rank + (teamRank - team.rank) \* team.stride;

## 6\. NVLink 通信流程：LSA symmetric pointer direct store

### 6.1 什么时候走 NVLink

核心判断在：

deep\_ep/include/deep\_ep/common/handle.cuh  
handle::NCCLGin::get\_sym\_ptr<team\_t>(...)

DeepEP 会先判断目标 rank 是否在当前 LSA/NVLink 可访问范围内：

template \<typename team\_t>  
\_\_device\_\_ bool is\_nvlink\_accessible(const int& dst\_rank\_idx) const {  
if constexpr (std::is\_same\_v<team\_t, ncclTeamTagLsa>) {  
return true;  
}  
  
if constexpr (std::is\_same\_v<team\_t, ncclTeamTagWorld>) {  
return team\_rail.rank \* team\_lsa.nRanks <= dst\_rank\_idx &&  
dst\_rank\_idx < (team\_rail.rank + 1) \* team\_lsa.nRanks;  
}  
  
if constexpr (std::is\_same\_v<team\_t, ncclTeamTagRail>) {  
return team\_rail.rank == dst\_rank\_idx;  
}  
}

如果可访问，get\_sym\_ptr 根据 NCCL window offset 得到远端 LSA pointer：

const auto dst\_ptr = ncclGetLsaPointer(  
nccl\_window,  
get\_sym\_offset(ptr),  
dst\_nvl\_rank\_idx);

然后 kernel 可以直接对 dst\_ptr 做：

TMA store  
st.release.sys / st.relaxed.sys  
red.add.release.sys  
普通 load/store 可达的同步等待

### 6.2 NVLink path 的典型写入

在 hybrid dispatch 中，RDMA 到达目标 scaleout group 后，forward warp 会把 token 分发到目标 scaleup rank：

const auto dst\_ptr = gin.get\_sym\_ptr\<ncclTeamTagLsa>(  
scaleup\_buffer.get\_token\_buffer(stored\_dst\_slot\_idx).get\_base\_ptr(),  
stored\_dst\_scaleup\_rank\_idx);  
  
ptx::tma\_store\_1d(dst\_ptr, tma\_buffer.get\_base\_ptr(), tma\_buffer.get\_num\_bytes\<false>());

这就是典型 NVLink/LSA direct path：没有 gin.put，而是直接拿远端 symmetric pointer 并 TMA store。

### 6.3 NVLink path 的同步

NVLink barrier 在 comm.cuh 中实现：

nvlink\_barrier\_wo\_local\_sync(...)

核心思想：

1\. 每个 LSA peer 都能直接访问对方 workspace 中的 barrier signal  
2\. 使用 red\_add\_rel\_sys 向其他 LSA rank 的 signal 做原子加  
3\. 本地轮询自己的 signal，等所有 peer 到达  
4\. 用 phase/sign 避免不同轮 barrier 的信号混淆

## 7\. RDMA 通信流程：GIN over Rail / World team

### 7.1 GIN 是什么

GIN = GPU Initiated Network。它让 GPU kernel 内部直接发起网络操作，而不是由 CPU launch NCCL collective 或 CPU 发起通信。

DeepEP 中的 GIN 不是独立通信库，而是 NCCL device API 提供的 device-side primitive。典型调用包括：

gin.put(...)  
gin.putValue(...)  
gin.signal(...)  
gin.flush(...)  
gin.flushAsync(...)  
gin.wait(...)

对应封装在：

deep\_ep/include/deep\_ep/common/handle.cuh  
struct NCCLGin

### 7.2 GIN 是否只用于 RDMA

概念上可以这样记：GIN 主要服务 GPU initiated network，也就是 RDMA / scaleout 路径。

但看代码要更精确一点：DeepEP 的 NCCLGin wrapper 同时负责 team 和 symmetric pointer 逻辑。真正的 RDMA 网络操作发生在调用 NCCL GIN primitive 时：

gin.put(...)  
gin.putValue(...)  
gin.signal(...)  
gin.flush(...)

如果 get\_sym\_ptr 返回有效远端指针，DeepEP 就直接写远端 GPU memory，不走 gin.put。

### 7.3 hybrid 模式下的 RDMA team

hybrid 模式下，DeepEP 使用：

reqs.ginConnectionType = NCCL\_GIN\_CONNECTION\_RAIL;

kernel 里 RDMA 通常使用：

gin.put\<ncclTeamTagRail>(...)  
gin.red\_add\_rel\<ncclTeamTagRail>(...)

含义：跨 scaleout / rail peer 发网络请求。它不是发给任意 world rank，而是发给当前 rail team 中的目标 scaleout rank。

非 hybrid 多节点时，DeepEP 可能使用：

reqs.ginConnectionType = NCCL\_GIN\_CONNECTION\_FULL;  
gin.put\<ncclTeamTagWorld>(...)

这时跨 rank 通信以 World team 表示。

### 7.4 QP 是什么

QP = Queue Pair，是 RDMA/GIN 里的通信队列资源。DeepEP 会给不同 SM/warp/channel 分配不同 qp\_idx，减少排队和资源争用。

kernel 里常见模式：

const auto \[qp\_idx, sharing\_mode\] = comm::get\_qp\_mode<...>(...);  
const auto gin = handle::NCCLGin(nccl\_dev\_comm, nccl\_window, qp\_idx, sharing\_mode);

host 初始化时通过：

reqs.ginContextCount = num\_allocated\_qps;

给 NCCL device communicator 申请对应数量的 GIN context。

## 8\. Dispatch 全流程

Dispatch 的目标：根据 topk\_idx 把 token 发送到对应 expert 所在 rank 的接收 buffer 中。

JIT 选择逻辑在：

csrc/kernels/elastic/dispatch.hpp  
  
if (num\_scaleout\_ranks == 1) {  
dispatch\_impl<...>  
} else {  
hybrid\_dispatch\_impl<...>  
}

### 8.1 非 hybrid / 单 scaleout dispatch

单 scaleout 时使用 dispatch\_impl。

模板参数里：

typename team\_t = std::conditional\_t<kIsScaleupNVLink,  
ncclTeamTagLsa,  
ncclTeamTagWorld>

如果所有 scaleup ranks 正好是 NCCL LSA domain，team\_t = ncclTeamTagLsa，优先 NVLink direct。

关键流程：

1\. notify warps 扫 topk\_idx，统计每个目标 rank / expert 的 token 数量  
2\. 把 rank/expert count 写给所有 peer  
3\. 等待所有 peer 的 count 到达  
4\. 计算 prefix sum，确定每个 token 的接收 slot  
5\. dispatch warps load token 到 shared/TMA buffer  
6\. 如果目标可 NVLink 访问，直接 TMA store 到远端 recv buffer  
7\. 如果不可 NVLink 访问，则先写本地 send buffer，再 gin.put 到远端 recv buffer  
8\. barrier 确认数据到达  
9\. 触发 copy epilogue kernel 整理输出

关键分叉：

const auto dst\_ptr = stored\_dst\_slot\_idx >= 0?  
gin.get\_sym\_ptr<team\_t>(recv\_buffer.get\_token\_buffer(stored\_dst\_slot\_idx).get\_base\_ptr(),  
stored\_dst\_rank\_idx): nullptr;  
  
if (dst\_ptr!= nullptr) {  
ptx::tma\_store\_1d(dst\_ptr, tma\_buffer.get\_base\_ptr(), bytes);  
}  
  
if constexpr (not kIsScaleupNVLink) {  
if (stored\_dst\_slot\_idx >= 0 && dst\_ptr == nullptr) {  
gin.put<team\_t>(remote\_recv\_ptr, local\_send\_ptr, bytes, stored\_dst\_rank\_idx);  
}  
}

### 8.2 Hybrid dispatch：RDMA scaleout + NVLink scaleup

hybrid dispatch 使用 hybrid\_dispatch\_impl，是最能体现 DeepEP 设计的路径。

整体数据流：

source GPU  
\-> GIN RDMA over Rail team  
到目标 scaleout rank 的 scaleout\_recv\_buffer  
\-> LSA/NVLink direct store  
到目标 expert 所在 scaleup rank 的 scaleup\_buffer

详细步骤：

1\. notify warps 统计 token -> expert/rank 的数量  
2\. 通过 gin.put\<ncclTeamTagRail> 交换 scaleout 计数  
3\. 本 rank 根据各 scaleout peer 的计数，聚合出本地 scaleup ranks 的计数  
4\. 使用 ncclTeamTagLsa 把聚合后的 count 写给同 LSA 组内的 scaleup peers  
5\. scaleout warps 遍历本地 token，把需要跨 scaleout 的 token 写入 scaleout\_send\_buffer  
6\. 对非本地 scaleout 目标发 gin.put\<ncclTeamTagRail>  
7\. 对本地 scaleout 目标直接 bypass 写入 scaleout\_recv\_buffer  
8\. forward warps 等待 scaleout\_recv\_buffer 的 tail 更新  
9\. forward warps 读取到达的 token，计算目标 scaleup rank  
10\. 使用 get\_sym\_ptr\<ncclTeamTagLsa> 得到目标 GPU 指针，并 TMA store 到 scaleup\_buffer  
11\. scaleup barrier 确认数据到达  
12\. 触发 dispatch copy epilogue

关键 RDMA 写：

gin.put\<ncclTeamTagRail>(  
scaleout\_recv\_buffer.get\_token\_buffer(stored\_dst\_slot\_idx).get\_base\_ptr(),  
scaleout\_send\_buffer.get\_token\_buffer(token\_idx).get\_base\_ptr(),  
bytes,  
stored\_dst\_scaleout\_rank\_idx,  
ncclGinOptFlagsAggregateRequests);

关键 NVLink 分发：

const auto dst\_ptr = gin.get\_sym\_ptr\<ncclTeamTagLsa>(  
scaleup\_buffer.get\_token\_buffer(stored\_dst\_slot\_idx).get\_base\_ptr(),  
stored\_dst\_scaleup\_rank\_idx);  
  
ptx::tma\_store\_1d(dst\_ptr, tma\_buffer.get\_base\_ptr(), bytes);

### 8.3 Hybrid dispatch 的 buffer 布局

hybrid dispatch 里要把 buffer 分成两类：一类是每个 rank/GPU 都持有的 persistent global/symmetric buffer，另一类是 kernel block 内临时使用的 shared-memory staging buffer。

每个 rank/GPU 的 symmetric buffer:  
  
\[ scaleup\_buffer / scaleup\_recv\_buffer \]  
\[ scaleout\_send\_buffer \]  
\[ scaleout\_recv\_buffer \]  
  
每个 thread block 的 shared memory:  
  
\[ tma\_buffer per scaleout/forward warp \]

上面的 scaleup\_buffer、scaleout\_send\_buffer、scaleout\_recv\_buffer 都是 global memory / symmetric memory。它们在 NCCL window 里注册后，远端 GPU 可以通过 LSA/NVLink symmetric pointer 或 GIN/RDMA 访问。tma\_buffer 不属于这类显存常驻 buffer，它来自 kernel 的 dynamic shared memory，只在当前 block 执行期间存在。

| Buffer | 位置和生命周期 | 主要内容 | 谁写 | 谁读 |
| --- | --- | --- | --- | --- |
| scaleup\_buffer或者说 scaleup\_recv\_buffer | 每个 rank 都有的 symmetric global buffer。逻辑上按 \[num\_scaleup\_ranks, num\_scaleout\_ranks \* max\_tokens\_per\_rank\] 切分。 | 最终要交给本地 expert/scaleup rank 的 token。 | hybrid forward warps。通过 get\_sym\_ptr\<ncclTeamTagLsa> 拿到目标 scaleup GPU 的 symmetric pointer，再 TMA store。 | dispatch copy epilogue 从这里整理出最终 recv\_x、recv\_sf、recv\_topk\_idx、recv\_topk\_weights 等输出。 |
| scaleout\_send\_buffer | 每个 rank 都有的 symmetric global buffer。逻辑上是本 rank 的 RDMA outbound staging 区，常见形状可理解为 \[1, max\_tokens\_per\_rank\]。 | 准备跨 scaleout/node 发送的 token，格式已经是 DeepEP 内部 token layout，而不是原始 x。 | scaleout warps。它们先把原始输入 token 搬到 tma\_buffer，补 metadata，再 TMA store 到这里。 | GIN/RDMA path 以它作为 local source buffer，执行 gin.put\<ncclTeamTagRail> 写到远端 scaleout\_recv\_buffer。 |
| scaleout\_recv\_buffer | 每个 rank 都有的 symmetric global buffer。逻辑上按 \[num\_scaleout\_ranks, num\_channels \* max\_tokens\_per\_channel\] 切分，每个 source scaleout rank 都有自己的入口区，包括本地 self。 | 已经到达当前 scaleout rank 的 token。 | 远端 rail peer 通过 gin.put\<ncclTeamTagRail> 写入；如果目标 scaleout 就是本地，则 scaleout warps 直接 bypass 写入本地 self 槽位。 | forward warps 轮询对应 channel/tail，TMA load 到 tma\_buffer，计算最终 scaleup\_rank\_idx 后再写 scaleup\_buffer。 |
| tma\_buffer | 不是 global memory，而是 kernel 内 extern \_\_shared\_\_ 上切出来的临时 buffer。每个 scaleout/forward warp 有自己的一个 token staging 槽，生命周期只到当前 block 结束。 | 临时 token 工作台。因为是 BufferLayout\<true>，还带 TMA 需要的 mbarrier。 | TMA load 从 x 或 scaleout\_recv\_buffer 搬进来；warp 线程会补写或修改 metadata。 | TMA store 从这里写到 scaleout\_send\_buffer、scaleout\_recv\_buffer 或目标 scaleup\_buffer。RDMA/NVLink 对端不会直接访问它。 |

对应到 dispatch 数据流，可以记成：

remote scaleout token:  
stage 1: source rank 的 scaleout warp  
source rank 的 x  
\-> source rank 的 tma\_buffer slot  
\-> source rank 的 scaleout\_send\_buffer  
  
stage 2: GIN/RDMA Rail  
source rank 的 scaleout\_send\_buffer  
\-> remote relay rank 的 scaleout\_recv\_buffer  
  
stage 3: remote relay rank 的 forward warp  
remote relay rank 的 scaleout\_recv\_buffer  
\-> remote relay rank 的 tma\_buffer slot  
\-> NVLink/LSA store, or local store  
\-> target rank 的 scaleup\_buffer  
\-> target rank 的 recv\_x / recv metadata  
  
local scaleout token:  
source rank 的 scaleout warp:  
x  
\-> tma\_buffer  
\-> source rank 自己的 scaleout\_recv\_buffer  
  
source rank 的 forward warp:  
source rank 自己的 scaleout\_recv\_buffer  
\-> tma\_buffer  
\-> NVLink/LSA store, or local store  
\-> target rank 的 scaleup\_buffer  
\-> recv\_x / recv metadata

几个容易混的点：

- scaleup\_buffer 是最终接收 staging 区，不代表它自己就是 NVLink；NVLink 只是写入目标 GPU 这块 symmetric buffer 的路径。
- scaleout\_send\_buffer 是 RDMA 发送源 buffer；RDMA/GIN 不能直接从 shared memory 里的 tma\_buffer 发。
- scaleout\_recv\_buffer 里有 self/source scaleout 槽位，所以本地 scaleout 目标也会写它，只是这条路径不走 RDMA。
- tma\_buffer 是 shared memory，不是 cudaMalloc 出来的显存，也不能被远端 GPU/RDMA 直接访问。

## 9\. Combine 全流程

Combine 的目标：expert 计算完成后，把输出结果按照 dispatch 时保存的 metadata 发送回原始 token 所在 rank，并根据 top-k 权重做必要的 reduce。

JIT 选择逻辑在：

csrc/kernels/elastic/combine.hpp  
  
if (num\_scaleout\_ranks == 1) {  
combine\_impl<...>  
} else {  
hybrid\_combine\_impl<...>  
}

### 9.1 非 hybrid / 单 scaleout combine

combine\_impl 的典型逻辑：

1\. barrier，确保远端 dispatch buffer 可读  
2\. 根据 src\_metadata 找到原始 token、原始 rank、topk slot  
3\. 如果原始 rank 在 NVLink/LSA 可达范围内，直接写对方 recv buffer  
4\. 否则写本地 send buffer，再 gin.put 发回原始 rank  
5\. final barrier，确保数据到达

核心分叉：

const bool nvlink\_bypass = gin.is\_nvlink\_accessible<team\_t>(src\_rank\_idx);  
  
if (nvlink\_bypass) {  
token\_buffer.set\_base\_ptr(gin.get\_sym\_ptr<team\_t>(token\_buffer.get\_base\_ptr(), src\_rank\_idx));  
} else {  
// Use RDMA send buffer  
}

RDMA 发回：

gin.put<team\_t>(dst\_ptr, master\_token\_buffer.get\_base\_ptr(), bytes, src\_rank\_idx);

### 9.2 Hybrid combine：dispatch 的反向路径

hybrid combine 基本是 hybrid dispatch 的反向：

目标 expert GPU  
\-> LSA/NVLink scaleup 收集/规约  
\-> GIN RDMA over Rail team 发回原始 source scaleout rank  
\-> 原始 source rank 收到 combine 结果

关键阶段：

1\. scaleup warps 根据 dispatch 保存的 linked list / metadata，读取本地 expert 输出  
2\. 对同 LSA 组内目标使用 get\_sym\_ptr\<ncclTeamTagLsa> 直接写 scaleup buffer  
3\. forward/RDMA warps 重放 token\_metadata\_at\_forward，判断结果要发回哪个 src\_scaleout\_rank  
4\. 如果 src\_scaleout\_rank 是本地，直接写本地 recv buffer  
5\. 如果是远端，先写本地 scaleout\_send\_buffer，再 gin.put\<ncclTeamTagRail> 发回  
6\. 使用 tail/signal 机制通知各 scaleout peer  
7\. final barrier 或 signal wait 确保结果可见

典型 NVLink 写：

token\_buffer.set\_base\_ptr(  
gin.get\_sym\_ptr\<ncclTeamTagLsa>(token\_buffer.get\_base\_ptr(), dst\_scaleup\_rank\_idx));

典型 RDMA 写：

gin.put\<ncclTeamTagRail>(  
last\_recv\_token\_buffer\_ptr,  
last\_send\_token\_buffer\_ptr,  
token\_layout.get\_num\_bytes\<false>(),  
last\_src\_scaleout\_rank\_idx,  
flags);

## 10\. Barrier 流程

DeepEP 的 barrier 不是单纯调用 NCCL collective，而是自己的 CUDA kernel 调用 comm::gpu\_barrier。

入口：

deep\_ep/include/deep\_ep/impls/barrier.cuh  
  
\_\_global\_\_ void barrier\_impl(...) {  
const auto gin = handle::NCCLGin(nccl\_dev\_comm, nccl\_window, 0);  
comm::gpu\_barrier(...);  
}

gpu\_barrier 中分两层：

scaleup barrier:  
kIsScaleupNVLink == true -> nvlink\_barrier\_wo\_local\_sync  
kIsScaleupNVLink == false -> gin\_barrier\_wo\_local\_sync\<ncclTeamTagWorld>  
  
scaleout barrier:  
gin\_barrier\_wo\_local\_sync\<ncclTeamTagRail>

如果同时需要 scaleup 和 scaleout barrier，DeepEP 会让不同 SM 分工并行做：

SM0 -> scaleup barrier  
SM1..N-1 -> scaleout barrier

### 10.1 NVLink barrier

NVLink barrier 使用 LSA symmetric pointer：

1\. 每个 rank 找到其他 LSA rank 的 barrier signal pointer  
2\. 使用 system-scope release atomic add 写远端 signal  
3\. 本地轮询自己的 signal，直到收到所有 LSA peers 的到达信号

### 10.2 GIN barrier

GIN barrier 用于 RDMA/scaleout 或非 hybrid world：

1\. 必要时 flush 所有相关 QP，保证之前的 put/signal 已经进入正确顺序  
2\. 使用 gin.signal 给 team 内其他 peer 发送 signal  
3\. 轮询 GIN signal shadow 或 GDAKI signal memory  
4\. 等待所有 peers 到达

## 11\. Dispatch/Combine/Barrier 的关系

dispatch:  
把 token 从原始 rank 发到目标 expert rank  
hybrid: RDMA scaleout -> NVLink scaleup  
  
combine:  
把 expert 输出发回原始 token rank  
hybrid: NVLink scaleup -> RDMA scaleout  
  
barrier:  
保证对应阶段的远端写入已经对接收方可见  
dispatch/combine 前后都会用到

可以把三者理解成：

| 阶段 | 主要方向 | 关键通信机制 |
| --- | --- | --- |
| dispatch notify | 交换 token/expert count | GIN Rail + LSA direct counter update |
| dispatch data | source -> expert | 先 RDMA scaleout，再 NVLink scaleup |
| dispatch epilogue | 整理接收 buffer | 本地 kernel 整理 |
| combine data | expert -> source | 先 NVLink scaleup，再 RDMA scaleout |
| barrier | 阶段同步 | NVLink barrier + GIN barrier |

## 12\. GIN 与 NCCL collective 的区别

| 项目 | NCCL collective | NCCL GIN device API in DeepEP |
| --- | --- | --- |
| 触发方 | CPU 调 NCCL API | GPU kernel 内发起 |
| 粒度 | collective 操作，如 all\_reduce/all\_gather | 细粒度 put/signal/flush |
| kernel | NCCL 自己的 collective kernel | DeepEP 自己的 dispatch/combine/barrier kernel |
| 数据路径 | NCCL 根据拓扑调度 | DeepEP 显式控制 token routing |
| 适用场景 | 规整 collective | MoE token dispatch/combine 这种稀疏、不规则通信 |

## 13\. JIT 编译机制：运行时生成通信 kernel

JIT 是 Just-In-Time compilation，也就是“运行时即时编译”。在 DeepEP 里，它不是指 Python 的 torch.compile，而是指 DeepEP 自己的 CUDA 通信 kernel 在运行时按当前配置生成源码、调用 nvcc 编译成 cubin，然后加载执行。

安装 DeepEP 时主要编译 Python/C++ 扩展和 host 侧胶水代码；真正的 elastic 通信 kernel 大多是 header-only 模板实现。等到 dispatch / combine / barrier 第一次遇到某组参数时，launch 层才生成一个特化 kernel。

Python import deep\_ep  
\-> deep\_ep.\_\_init\_\_.py:init\_jit()  
\-> \_C.init\_jit(library\_root\_path, CUDA\_HOME, NCCL\_ROOT)  
\-> Compiler / KernelRuntime / IncludeParser 初始化  
  
第一次调用某个配置的通信 kernel  
\-> launch\_dispatch / launch\_combine / launch\_barrier  
\-> XxxRuntime::generate(args) 生成 CUDA 源码字符串  
\-> jit::compiler->build(name, code)  
\-> nvcc -cubin 编译成 kernel.cubin  
\-> KernelRuntime 加载 cubin 并找到 kernel symbol  
\-> XxxRuntime::launch(...)  
\-> jit::launch\_kernel(...)  
\-> cuLaunchKernelEx / cudaLaunchKernelExC

这样做的核心原因是：DeepEP 有很多运行时才知道、但适合变成编译期常量的参数。把这些参数塞进模板参数后，kernel 内部可以用 if constexpr、固定循环边界和固定资源布局，减少运行时分支。

| 参数类型 | 例子 | JIT 后的作用 |
| --- | --- | --- |
| 通信拓扑 | num\_scaleout\_ranks、num\_scaleup\_ranks、is\_scaleup\_nvlink | 决定 scaleup 走 NVLink/LSA 还是 GIN/World，scaleout 是否走 Rail |
| kernel 资源 | num\_sms、num\_qps、warp 分配、shared memory 大小 | 让 block/grid/cluster 和内部 warp 角色按当前配置特化 |
| 模型形状 | hidden、num\_topk、num\_experts、expert\_alignment | 让 token layout、拷贝粒度、循环展开更直接 |
| 模式开关 | hybrid / non-hybrid、reuse\_slot\_indices、do\_cpu\_sync | 选择 dispatch\_impl / hybrid\_dispatch\_impl 或 combine\_impl / hybrid\_combine\_impl |

JIT 缓存默认放在：

$HOME/.deep\_ep/cache

也可以通过环境变量指定：

EP\_JIT\_CACHE\_DIR=/path/to/cache

每个特化 kernel 会生成一个带 hash 的目录，里面通常至少有：

kernel.cu # 运行时生成出来的 CUDA 源码  
kernel.cubin # nvcc 编译后的 GPU binary

缓存 key 由 kernel name、nvcc 版本、编译 flags、生成出来的源码共同决定。因此 hidden/topk/rank 数/QP 数/SM 数/hybrid 模式等变化，都可能生成新的缓存项。第一次 cold start 会慢一些；后续同配置会命中进程内缓存或磁盘缓存，直接加载 cubin，不会每次都重新编译。

和 RDMA/NVLink/GIN 的关系可以这样理解：JIT 负责“生成哪一种特化 kernel”，通信路径仍然由 kernel 里的 NCCLGin、ncclTeam、LSA symmetric pointer 等逻辑执行。例如 hybrid 模式下会实例化 hybrid\_dispatch\_impl / hybrid\_combine\_impl；scaleup NVLink 可达时，kernel 内部优先通过 LSA symmetric pointer 直接访存；scaleout 维度则通过 GIN over Rail 发起 RDMA。

## 14\. 常见问题

### 13.1 GIN 只在 RDMA 上使用吗？

从概念上，是。GIN 的目标是 GPU initiated network，主要解决 GPU kernel 内发起 RDMA 网络通信的问题。

从 DeepEP 代码上，要看是否真的调用了 gin.put/signal/flush：

NCCLGin wrapper 出现 -> 不一定代表 RDMA  
get\_sym\_ptr 返回有效指针 -> NVLink/LSA direct  
调用 gin.put / gin.signal / flush -> GIN/RDMA path

### 13.2 为什么 hybrid 模式下用 Rail 而不是 World？

因为 DeepEP 先把跨节点通信收敛到同 local index 的 rail peer，再由目标节点内部通过 NVLink 分发给具体 GPU。这样减少全连接网络连接需求，也更贴合多 NIC / 多 rail 网络拓扑。

World full connection:  
任意 rank -> 任意 rank  
  
Rail connection:  
rank local-index k on node A -> rank local-index k on node B  
目标节点内部再走 NVLink 转发

### 13.3 每个 node 的 GPU 数必须一致吗？

NCCL 的 LSA team 要求所有 rank 使用相同的 LSA size，并且 LSA team 是连续 rank。NCCL 会根据各 node 连续 rank 段长度取 gcd 得到 lsaSize。如果节点 GPU 数不一致，lsaSize 可能被缩小，极端情况下退化到 1。

DeepEP 最舒服的使用方式是：

每个 node visible GPU 数一致  
world rank 按 node 连续排列  
LSA size 等于每 node GPU 数

否则 hybrid 的 scaleup/scaleout 语义会变弱，性能和行为都可能不符合预期。

## 15\. 建议阅读顺序

建议按下面顺序看代码：

1\. deep\_ep/buffers/elastic.py  
先看 Python ElasticBuffer 构造和 dispatch/combine API  
  
2\. deep\_ep/utils/comm.py  
看 ncclComm\_t 怎么来  
  
3\. csrc/elastic/buffer.hpp  
看 \_C.ElasticBuffer 和 launch\_dispatch / launch\_combine / launch\_barrier 调用  
  
4\. csrc/kernels/backend/nccl.cu  
看 ncclDevCommCreate、ncclTeamLsa、ncclCommWindowRegister、scaleup/scaleout 计算  
  
5\. deep\_ep/include/deep\_ep/common/handle.cuh  
看 get\_sym\_ptr、put、put\_value、red\_add\_rel 如何区分 NVLink/RDMA  
  
6\. deep\_ep/include/deep\_ep/common/comm.cuh  
看 gpu\_barrier、nvlink\_barrier、gin\_barrier  
  
7\. deep\_ep/include/deep\_ep/impls/hybrid\_dispatch.cuh  
看 RDMA scaleout -> NVLink scaleup  
  
8\. deep\_ep/include/deep\_ep/impls/hybrid\_combine.cuh  
看 NVLink scaleup -> RDMA scaleout

## 16\. 总结表

| 通信范围 | NCCL team | DeepEP 名称 | 机制 | 典型操作 |
| --- | --- | --- | --- | --- |
| 同 LSA/NVLink 组 | ncclTeamTagLsa | scaleup | symmetric pointer direct access | tma\_store\_1d、st\_release\_sys、red\_add\_rel\_sys |
| 跨 RDMA rail | ncclTeamTagRail | scaleout | GIN RDMA | gin.put、gin.signal、gin.flush |
| 非 hybrid 全局 | ncclTeamTagWorld | single scaleout + all ranks scaleup | GIN full 或 LSA bypass | gin.put\<World> / get\_sym\_ptr\<World> |
| 同步 | LSA / Rail / World | barrier | NVLink atomic + GIN signal | gpu\_barrier |

一句话收尾：DeepEP 的高性能来自“把 MoE 不规则 token routing 拆成可控的两级通信”：跨节点用 GIN/RDMA，节点内用 NVLink/LSA direct store，并把两者融合进自己的 GPU kernel 中执行。