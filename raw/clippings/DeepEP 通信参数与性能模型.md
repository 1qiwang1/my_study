---
title: "DeepEP 通信参数与性能模型"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E9%80%9A%E4%BF%A1%E5%8F%82%E6%95%B0%E4%B8%8E%E6%80%A7%E8%83%BD%E6%A8%A1%E5%9E%8B/"
author:
  - "[[XWikiGuest]]"
published:
created: 2026-08-24
description: "DeepEP 通信参数与性能模型"
tags:
  - "clippings"
ingested: true
---
本文整理 DeepEP V2 elastic dispatch/combine 中几个最容易混淆、但又直接影响性能的参数：hidden、token、top-k、SM、warp、channel、TMA、RDMA/NVLink 搬运。如何将这些概念和 DeepEP 源码设计、可控参数、环境变量、典型性能现象对应。

## 1\. 核心名词

| 名词 | 在 DeepEP 里的含义 | 主要影响 |
| --- | --- | --- |
| token | MoE dispatch 的一行输入激活，不是 tokenizer 的 token id。dispatch 输入 x 的 shape 是 \[num\_tokens, hidden\]。 | 决定总 **工作量** 和 **channel** 是否能被喂满。 |
| hidden | 每个 token 的 hidden **vector 长度** 。比如 hidden=7168 表示每个 token 有 7168 个元素。 | 决定每个 token 搬运多少字节，也决定 shared memory 中一份 tma\_buffer 多大。 |
| top-k | router 给每个 token 选择的 expert 数。topk\_idx shape 是 \[num\_tokens, num\_topk\]。 | 影响一个 token 可能命中的 rank、scaleout group、scaleup rank 数。 |
| expert | MoE 中的专家。DeepEP 根据 expert id 判断 token 应该发往哪个 rank。 | expert 分布决定 top-k 对通信拓扑的映射。 |
| rank | 通信参与者，通常对应一个 GPU 进程。 | 全局通信维度。 |
| scaleout rank | hybrid 模式中 RDMA / node / rail 维度的 rank。 | 决定跨节点 RDMA 通信。 |
| scaleup rank | 同一个 scaleout group 内的本地 rank，通常对应同 node 内 NVLink/LSA 可达 GPU。 | 决定 node 内 NVLink/LSA 转发。 |
| SM | GPU Streaming Multiprocessor。num\_sms ：通信 kernel 使用多少个逻辑 SM 工作单元。 | 决定通信占用多少 GPU 计算资源。 |
| warp | 32 个 CUDA thread 的执行组。DeepEP 把 warp 分成 notify、scaleout、forward 等角色。 | 决定每个 block 内的通信流水线组织。 |
| lane | warp 内的 thread 编号，0..31。 | 在不同代码段里临时承担不同角色，例如 lane i 维护 rank i 的 tail。 |
| channel | DeepEP 的 token 通信流水线编号。hybrid dispatch 中基本可以理解为一个 scaleout warp 和一个 forward warp 配成一条 channel。 | 决定 token 被切成多少条并行流水线。 |

## 2\. 源码入口

常用入口：

deep\_ep/buffers/elastic.py  
ElasticBuffer.dispatch(...)  
ElasticBuffer.get\_theoretical\_num\_sms(...)  
ElasticBuffer.get\_theoretical\_num\_qps(...)  
  
csrc/elastic/buffer.hpp  
dispatch(...) host 侧参数检查、num\_channels\_per\_sm 计算、buffer/handle 分配  
  
csrc/kernels/elastic/dispatch.hpp  
launch\_dispatch(...) 生成 JIT 参数、决定 warp 数、launch args  
  
deep\_ep/include/deep\_ep/impls/hybrid\_dispatch.cuh  
hybrid\_dispatch\_impl(...) 主通信 kernel  
  
deep\_ep/include/deep\_ep/common/layout.cuh  
TokenLayout / BufferLayout / WorkspaceLayout

Python dispatch 的输入定义在 elastic.py 文档注释里：

x:  
BF16 模式: Tensor \[num\_tokens, hidden\]  
FP8 模式: (x\_fp8, sf)，x\_fp8 shape 仍是 \[num\_tokens, hidden\]  
  
topk\_idx:  
\[num\_tokens, num\_topk\]，每个位置是 expert id，-1 表示无效选择  
  
topk\_weights:  
\[num\_tokens, num\_topk\]，每个 expert 的 router 权重

## 3\. num\_sms

如果 dispatch 调用时 num\_sms=0，DeepEP 会自动调用：

num\_sms = self.get\_theoretical\_num\_sms(num\_experts, num\_topk)

这个函数的目标不是算 CUDA occupancy，而是做带宽配平：

需要多少个 SM，才能让 SM 侧 HBM read/write 跟上 RDMA 或 NVLink 的瓶颈带宽。

它先估算一个 token 的 top-k 会命中多少个 group：

def get\_expected\_topk(num\_groups):  
return num\_groups \* (  
1 - C(num\_experts - num\_experts / num\_groups, num\_topk) / C(num\_experts, num\_topk)  
)

直观解释：

num\_experts 个 expert 均匀分到 num\_groups 个 group。  
一个 token 随机选 num\_topk 个 expert。  
get\_expected\_topk(num\_groups) 估算这个 token 平均会命中多少个不同 group。

hybrid 模式里会算两个期望：

num\_expected\_scaleout\_topk = get\_expected\_topk(num\_scaleout\_ranks)  
平均每个 token 命中多少个 scaleout group，也就是多少个 RDMA/node group。  
  
num\_expected\_topk = get\_expected\_topk(num\_ranks)  
平均每个 token 命中多少个全局 rank。

然后用一个归一化模型估算 traffic。可以把 num\_tokens \* num\_expected\_topk \* token\_bytes 看作 1。

hybrid 分支大致是：

sm\_read += 1 / num\_expected\_topk  
  
sm\_write += 1 / num\_expected\_topk  
sm\_write += (1 / num\_expected\_topk) \* (num\_expected\_scaleout\_topk / num\_scaleout\_ranks)  
rdma\_traffic += (1 / num\_expected\_topk) \* (  
num\_expected\_scaleout\_topk \* (1 - 1 / num\_scaleout\_ranks)  
)  
  
sm\_read += num\_expected\_scaleout\_topk / num\_expected\_topk  
sm\_write += 1  
nvlink\_traffic += 1 - (1 / num\_scaleup\_ranks)

含义：

| 项 | 含义 |
| --- | --- |
| sm\_read += 1 / E\_rank | scaleout warp 从原始 x 读 token。原始 token 读一次，但最终平均形成 E\_rank 个 rank-level copy。 |
| sm\_write += 1 / E\_rank | scaleout warp 写 scaleout\_send\_buffer。 |
| local bypass write | 目标 scaleout group 如果是本地，就直接写本地 scaleout\_recv\_buffer，不走 RDMA。 |
| rdma\_traffic | 远端 scaleout group 的 token package 走 RDMA/Gin put。 |
| forward sm\_read | forward warp 从 scaleout\_recv\_buffer 读 token package。 |
| forward sm\_write += 1 | forward warp 写最终 scaleup\_buffer，这是归一化基准。 |
| nvlink\_traffic | 写 scaleup\_buffer 时，目标不是本 GPU 的比例大约是 1 - 1 / num\_scaleup\_ranks。 |

接着比较 RDMA 和 NVLink 谁更慢：

if rdma\_traffic / rdma\_gbs > nvlink\_traffic / nvlink\_gbs:  
bounded\_traffic, bounded\_gbs = rdma\_traffic, rdma\_gbs  
else:  
bounded\_traffic, bounded\_gbs = nvlink\_traffic, nvlink\_gbs

最后按 HBM read/write 能力反推需要多少 SM：

num\_sms = max(  
bounded\_gbs / bounded\_traffic \* sm\_read / sm\_read\_gbs,  
bounded\_gbs / bounded\_traffic \* sm\_write / sm\_write\_gbs,  
)  
num\_sms = align(max(4, ceil(num\_sms \* 1.25)), 2)  
num\_sms = num\_sms if prefer\_overlap\_with\_compute else max(num\_sms, 64)  
num\_sms = min(num\_sms, num\_device\_sms)

这里默认假设：

sm\_read\_gbs = 200 GB/s per SM  
sm\_write\_gbs = 50 GB/s per SM

注意：get\_theoretical\_num\_sms 不直接输入 hidden 和 num\_tokens。因为它是归一化 steady-state 带宽模型。hidden 会同时放大 HBM/RDMA/NVLink 的数据量，所以在比例模型里被约掉了；num\_tokens 只影响总量，不改变 steady-state 比例。但实际性能里 hidden 和 num\_tokens 仍然很重要，见后面。

## 4\. num\_channels\_per\_sm

hybrid 模式下，host 侧会根据 shared memory 计算每个 SM 能开多少个 channel：

num\_channels\_per\_sm = min(  
(num\_smem\_bytes - notify\_smem\_bytes) / dispatch\_token\_layout.get\_num\_bytes\<true>(),  
32 - kNumNotifyWarps);  
  
num\_channels\_per\_sm = min(  
num\_smem\_bytes / combine\_token\_layout.get\_num\_bytes\<true>(),  
num\_channels\_per\_sm);  
  
num\_channels\_per\_sm = min(  
num\_channels\_per\_sm / 2,  
kNumMaxChannelsPerSM);  
  
if (!prefer\_overlap\_with\_compute)  
num\_channels\_per\_sm = min(num\_channels\_per\_sm, 4);

几个值：

num\_smem\_bytes  
来自 GPU 属性 sharedMemPerBlockOptin，表示一个 block opt-in 后最多能申请多少 dynamic shared memory。  
  
notify\_smem\_bytes  
cached\_mode 为 0。  
非 cached 模式为 align(num\_ranks + num\_experts, kNumNotifyWarps \* 32) \* sizeof(int)。  
kNumNotifyWarps 默认是 4，所以按 128 个 int 对齐。  
  
dispatch\_token\_layout.get\_num\_bytes\<true>()  
shared memory 中一份 dispatch token 临时包大小，包含 mbarrier。  
  
combine\_token\_layout.get\_num\_bytes\<true>()  
combine kernel 也要复用同一套资源模型，所以 channels\_per\_sm 要同时满足 combine。  
  
/ 2  
hybrid dispatch 中一个 channel 需要两类数据 warp：scaleout warp 和 forward warp。  
  
kNumMaxChannelsPerSM  
源码中是 8。

所以可以粗略记成：

num\_channels\_per\_sm ~= floor(可用 shared memory / token package size / 2)  
再被 8 这个上限截断。

## 5\. TokenLayout: hidden/top-k 怎么变成 token package bytes

dispatch 的 TokenLayout：

TokenLayout(hidden \* elem\_size,  
num\_sf\_packs \* sizeof(sf\_pack\_t),  
num\_topk,  
true)

TokenLayout 的大小：

align(num\_hidden\_bytes, 32)  
\+ align(num\_sf\_bytes, 32)  
\+ align(num\_metadata\_bytes, 32)  
\+ align(kWithMBarrier? sizeof(mbarrier): 0, 32)

metadata 大小：

num\_metadata\_bytes =  
num\_topk \* (sizeof(int) + sizeof(float))  
\+ (with\_metadata? (1 + num\_topk) \* sizeof(int): 0)

可以理解成：

hidden 区:  
x 的一行，也就是 hidden vector。  
  
sf 区:  
FP8 dispatch 的 scale factor。BF16 模式为 0。  
  
metadata 区:  
topk\_idx\[num\_topk\]  
topk\_weights\[num\_topk\]  
src\_token\_global\_idx  
linked\_list\_idx\[num\_topk\]  
  
mbarrier:  
只在 shared memory 的 tma\_buffer 中占空间。global buffer 的 token package 不带 mbarrier。

结论：

hidden 越大:  
token package 越大  
TMA/RDMA/NVLink 每次搬运的 bytes 越大  
每个 SM 能放下的 tma\_buffer 越少  
num\_channels\_per\_sm 可能下降  
  
num\_topk 越大:  
metadata 变大  
更重要的是命中的 rank / scaleout group 期望数量变大  
RDMA put 次数和 NVLink 转发次数可能增加

## 6\. channel 和 num\_tokens 的关系

kernel 里：

kNumChannelsPerSM = kNumScaleoutWarps  
kNumChannels = kNumScaleoutWarps \* kNumSMs

也就是：

num\_channels = num\_sms \* num\_channels\_per\_sm

scaleout warp 按 channel 切 token：

for (int token\_idx = channel\_idx; token\_idx < num\_tokens; token\_idx += kNumChannels)

例如 num\_channels = 8：

channel 0: token 0, 8, 16,...  
channel 1: token 1, 9, 17,...  
channel 2: token 2, 10, 18,...  
...  
channel 7: token 7, 15, 23,...

每个 channel 平均处理：

num\_tokens / num\_channels

如果 num\_tokens 小于 num\_channels，会有很多 channel 没活干。它们仍然会启动、参与 barrier、发送 finish tail，所以固定开销占比很高。

buffer 容量按 num\_max\_tokens\_per\_rank 预留：

num\_max\_tokens\_per\_channel = ceil\_div(num\_max\_tokens\_per\_rank, num\_channels)

注意这里用的是最大 token 数，不是本次实际 num\_tokens。

## 7\. SM 内 warp 分配

hybrid dispatch 非 cached 模式：

notify warps = 4  
scaleout warps = num\_channels\_per\_sm  
forward warps = num\_channels\_per\_sm  
  
total warps = 4 + 2 \* num\_channels\_per\_sm

cached mode 下：

notify warps = 0  
total warps = 2 \* num\_channels\_per\_sm

由于 kNumMaxChannelsPerSM = 8，所以：

非 cached 最大: 4 + 8 + 8 = 20 warps = 640 threads  
cached 最大: 0 + 8 + 8 = 16 warps = 512 threads

不会超过常见 CUDA block 的 1024 threads / 32 warps 上限。

看起来没有把 SM 的 resident warps 塞满，但这是有意设计。DeepEP 通信 kernel 主要瓶颈不是算术吞吐，而是：

TMA load/store  
HBM read/write  
RDMA/NIC 带宽  
NCCL Gin request/QP  
NVLink/LSA store  
tail/signal/barrier 同步

更多 warp 不一定更快，可能增加 tail、doorbell、QP 和 shared memory 压力。DeepEP 更关注用少量 SM 和少量 warp 把网络/HBM 喂满，同时给 compute kernel 留 SM 做 overlap。

## 8\. TMA/RDMA/NVLink 和这些参数的关系

hybrid dispatch 的数据搬运路径：

source rank:  
x\[token\] hidden  
\-> TMA load  
\-> tma\_buffer.hidden  
  
tma\_buffer + topk metadata  
\-> TMA store  
\-> local scaleout\_send\_buffer\[token\_idx\] 如果有远端 scaleout 目标  
  
local scaleout\_send\_buffer\[token\_idx\]  
\-> GIN/RDMA put  
\-> remote scaleout\_recv\_buffer\[source\_scaleout\_rank\]\[channel\]\[slot\]  
  
remote/current scaleout rank:  
scaleout\_recv\_buffer\[source\]\[channel\]\[slot\]  
\-> TMA load  
\-> tma\_buffer  
  
tma\_buffer  
\-> LSA/NVLink TMA store 或 local store  
\-> target scaleup\_buffer\[scaleup\_rank\]\[slot\]  
  
epilogue:  
scaleup\_buffer  
\-> recv\_x / recv\_topk\_idx / recv\_topk\_weights / recv\_src\_metadata

各阶段 bytes：

| 阶段 | 搬运内容 | bytes 和参数关系 |
| --- | --- | --- |
| x -> tma\_buffer | 只搬 hidden。 | hidden \* elem\_size。 |
| tma\_buffer -> scaleout\_send\_buffer | 搬完整 token package。 | hidden + sf + metadata，按 32B 对齐。 |
| GIN/RDMA put | 搬完整 token package。 | 同上，不包含 mbarrier。 |
| scaleout\_recv\_buffer -> tma\_buffer | 搬完整 token package。 | 同上。 |
| tma\_buffer -> scaleup\_buffer | 搬完整 token package。 | 同上。 |
| scaleup\_buffer -> recv\_x | 最终用户 tensor。 | hidden \* elem\_size，expand 模式可能一份 token 对多个 expert 展开成多行。 |

top-k 对 RDMA 次数的影响：

RDMA put 次数不是 num\_topk 次。  
它约等于一个 token 命中的 unique remote scaleout group 数。  
  
如果 topk=8，但 8 个 expert 都在同一个远端 node:  
RDMA put 1 次  
  
如果 8 个 expert 分布在 3 个远端 node:  
RDMA put 3 次  
  
如果 expert 都在本地 scaleout group:  
RDMA put 0 次，走 local bypass

## 9\. 可控参数和环境变量

直接参数：

| 参数 | 位置 | 作用 | 性能影响 |
| --- | --- | --- | --- |
| num\_sms | dispatch/combine 参数 | 通信 kernel 使用多少个 SM。0 表示自动估算。 | 太小喂不满 RDMA/NVLink；太大会抢 compute overlap。 |
| num\_qps | dispatch/combine 参数 | RDMA QP 数。0 表示自动估算。 | hybrid 倾向更多 QP，减少 channel 间共享。 |
| num\_max\_tokens\_per\_rank | ElasticBuffer/dispatch | buffer 预留 token 上限。 | 影响 buffer 大小和 num\_max\_tokens\_per\_channel。 |
| num\_experts | dispatch | 全局 expert 数。 | 影响 expected\_topk、rank/expert count。 |
| num\_topk | topk\_idx shape | 每个 token 的 expert 选择数。 | 影响 metadata、expected rank/group 命中数、RDMA/NVLink 扇出。 |
| prefer\_overlap\_with\_compute | ElasticBuffer 构造 | 是否偏向和 compute overlap。 | 为 false 时 num\_sms 至少 64，channels\_per\_sm 最多 4。 |
| allow\_hybrid\_mode | ElasticBuffer 构造 | 是否允许 hybrid scaleout/scaleup 分层路径。 | 多 node 下影响 GIN connection type 和通信路径。 |
| use\_fp8\_dispatch | ElasticBuffer 构造 | dispatch 是否用 FP8 x + sf。 | 减少 hidden payload，但增加 sf；可能提高 channels\_per\_sm。 |
| do\_expand | dispatch 参数 | 是否把 token->expert 展开成一行一个 expert assignment。 | 方便 expert GEMM，但可能增加 recv\_x 行数和 epilogue 写量。 |
| expert\_alignment | dispatch 参数 | 每个 local expert 接收 token 数对齐。 | 改善后续 expert GEMM 对齐，可能增加 padding。 |
| handle/cached mode | dispatch 参数 | 复用上次 layout。 | notify warps 可为 0，减少 count/slot 计算开销。 |

环境变量：

| 环境变量 | 作用 | 备注 |
| --- | --- | --- |
| EP\_BUFFER\_DEBUG | 打印 buffer 初始化、SM approximation、channels\_per\_sm、后端信息。 | 调性能首选打开。 |
| EP\_NIC\_NAME | 自动检测 RDMA 带宽时使用的 NIC 名，默认 mlx5\_0。 | 影响 get\_rdma\_gbs 和 fast atomic 检查。 |
| EP\_OVERRIDE\_RDMA\_SL | 覆盖 RDMA service level。 | 用于流量隔离或指定网络 SL。 |
| EP\_DISABLE\_GIN | 禁用 NCCL Gin 后端。 | 多 rank V2 性能路径一般依赖 Gin，不建议随意开。 |
| NCCL\_GIN\_CROSS\_NIC | 当为 0 时，DeepEP 会设置 NCCL\_SYM\_REUSE\_SYSMEM\_HANDLES=1。 | 和多平面/跨 NIC 对称内存处理有关。 |
| EP\_NUM\_MAX\_LOCAL\_RANKS | CPU buffer 场景下估算 NCCL window stride 的 local rank 上限。 | 极大 buffer 或 CPU segment 相关。 |
| NCCL\_WIN\_STRIDE | DeepEP 在极大 buffer 场景可能自动设置。 | 用于扩大 NCCL VA window stride。 |
| EP\_REUSE\_NCCL\_COMM | 是否复用 PyTorch ProcessGroup 的 NCCL comm，默认 1。 | 关掉后会重新建 NCCL communicator。 |
| EP\_AVOID\_RECORD\_STREAM | 异步 overlap 场景是否避免 record\_stream。 | 影响 tensor 生命周期记录方式。 |
| EP\_JIT\_DEBUG | 打印 JIT 生成代码、launch 参数等。 | 排查 JIT/launch 很有用。 |
| EP\_JIT\_CACHE\_DIR | JIT 编译缓存目录，默认 $HOME/.deep\_ep。 | 第一次编译后复用缓存。 |
| EP\_JIT\_NVCC\_COMPILER | 指定 NVCC 路径。 | 编译环境控制。 |
| EP\_JIT\_CPP\_STANDARD | 指定 JIT 编译 C++ 标准，默认 20。 | 一般不改。 |
| EP\_JIT\_PRINT\_COMPILER\_COMMAND | 打印编译命令。 | 定位编译参数。 |
| EP\_JIT\_PTXAS\_VERBOSE | 显示 ptxas 详细输出。 | 看寄存器、spill 等。 |
| EP\_JIT\_PTXAS\_CHECK | 检查编译 kernel 是否使用 local memory。 | 排查 spill/local memory。 |
| EP\_JIT\_WITH\_LINEINFO | JIT 编译时带 lineinfo。 | Nsight profiling 友好。 |
| EP\_JIT\_DUMP\_PTX / EP\_JIT\_DUMP\_SASS / EP\_JIT\_DUMP\_ASM | dump PTX/SASS/汇编。 | 精读 kernel 性能时使用。 |
| EP\_GIN\_GDAKI\_DEBUG | 启用 NCCL Gin GDAKI debug 宏。 | 底层 Gin 调试。 |
| EP\_NUM\_TOPK\_IDX\_BITS | 控制 topk\_idx\_t 的 bit 数。 | 构建/安装时会持久化；影响 topk\_idx 类型大小。 |

## 10\. 举例

下面用一个假设环境说明趋势：

num\_smem\_bytes ~= 228 KiB  
num\_ranks = 32  
num\_experts = 256  
num\_topk = 8  
BF16 dispatch  
notify\_smem = align(32 + 256, 128) \* 4 = 1536 bytes

示例 1：hidden=4096

hidden bytes = 4096 \* 2 = 8192  
metadata ~= align(8 \* (4 + 4) + (1 + 8) \* 4, 32) = 128  
mbarrier ~= 32  
dispatch token shared size ~= 8192 + 128 + 32 = 8352  
  
channels\_per\_sm ~= floor((228 KiB - 1536) / 8352 / 2)  
结果会被 kNumMaxChannelsPerSM=8 截断，所以大概率是 8。

示例 2：hidden=7168

hidden bytes = 7168 \* 2 = 14336  
dispatch token shared size ~= 14336 + 128 + 32 = 14496  
  
channels\_per\_sm ~= floor((228 KiB - 1536) / 14496 / 2)  
大约是 7。

示例 3：hidden=16384

hidden bytes = 32768  
dispatch token shared size ~= 32768 + 128 + 32 = 32928  
  
channels\_per\_sm 大约下降到 3。

这说明 hidden 变大以后，单 token 搬运字节变大，同时 shared memory 中能放的 tma\_buffer 变少，channel 并行度下降。

再看 num\_tokens：

num\_sms = 24  
channels\_per\_sm = 7  
num\_channels = 168

如果：

num\_tokens = 128

那么：

num\_tokens < num\_channels  
很多 channel 没有 token，启动、barrier、tail、finish 的固定开销占比很高。

如果：

num\_tokens = 4096

那么：

每个 channel 平均处理 4096 / 168 ~= 24 个 token。  
更容易形成 scaleout/forward/RDMA/NVLink 流水。

再看 top-k：

num\_experts = 256  
num\_topk = 8  
num\_scaleout\_ranks = 4  
num\_scaleup\_ranks = 8  
num\_ranks = 32

均匀 gate 假设下：

expected\_scaleout\_topk ~= 3.61  
expected\_rank\_topk ~= 7.27

意思是：

每个 token 平均命中约 3.61 个 scaleout group。  
其中本地 group 约占 1 / 4，远端 group 约占 3 / 4。  
所以 RDMA put 压力主要来自 unique remote scaleout group 数，而不是 num\_topk 本身。

## 11\. 性能判断

| 现象 | 可能原因 | 优先检查 |
| --- | --- | --- |
| num\_tokens 很小但 num\_sms 很大，性能不高 | channel 太多，token 不够喂满。 | num\_channels = num\_sms \* num\_channels\_per\_sm；看 num\_tokens / num\_channels。 |
| hidden 很大时吞吐下降 | token package 大，channels\_per\_sm 降低，TMA/RDMA/NVLink bytes 增加。 | 打开 EP\_BUFFER\_DEBUG 看 channels\_per\_sm。 |
| top-k 增大后 RDMA 压力上升 | 命中的 unique remote scaleout group 数增加。 | 看 expert 分布、num\_scaleout\_ranks、expected\_scaleout\_topk。 |
| 通信影响 compute overlap | num\_sms 太大或 prefer\_overlap\_with\_compute=false。 | 手动传较小 num\_sms；确认 prefer\_overlap\_with\_compute。 |
| 第一次运行慢 | JIT 编译 kernel。 | 看 EP\_JIT\_CACHE\_DIR、EP\_JIT\_DEBUG。 |
| RDMA 没跑出预期 | RDMA 带宽检测、NIC、SL、Gin/QP 配置问题。 | EP\_NIC\_NAME、EP\_OVERRIDE\_RDMA\_SL、EP\_BUFFER\_DEBUG、num\_qps。 |
| profiling 看不到源码行 | JIT 没带 lineinfo。 | EP\_JIT\_WITH\_LINEINFO=1。 |

## 12\. 总结

num\_sms 决定通信占多少 SM。  
num\_channels\_per\_sm 决定每个 SM 有多少条通信流水线。  
hidden 决定单 token 搬运字节和 shared memory 压力。  
num\_tokens 决定这些流水线能不能被喂满。  
top-k 决定 token 会扇出到多少 rank / scaleout group / scaleup rank。  
TMA 搬本地 global/shared/global，RDMA 搬跨 scaleout group，NVLink/LSA 搬同 scaleout group 内的 scaleup 转发。