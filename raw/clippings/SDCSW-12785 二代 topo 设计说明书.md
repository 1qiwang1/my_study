---
title: "SDCSW-12785 二代 topo 设计说明书"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP%20SDC200(%E5%BE%85%E5%AE%9A)%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-12785%20%E4%BA%8C%E4%BB%A3%20topo%20%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6/#"
author:
  - "[[zhaoruocong]]"
published:
created: 2026-08-26
description: "SDCSW-12785 二代 topo 设计说明书"
tags:
  - "clippings"
ingested: true
---
## 一. NCCL Topo 建立与 MLOPart 特性

nccl topo 原生实现：XML 建立、XML 转 topo graph、path/search 中 GPU 和 DEV 、MLOPart split=0/1 对路径和 NVLink 带宽的影响。

## 1\. 核心模型

三层对象：

physical GPU：真实 PCIe 设备，用 busId/BDF 标识。  
logical DEV：NCCL topo 内部的设备资源节点，承载 PCI/NVLink/C2C 等链路。  
logical GPU：NCCL topo 内部的 rank endpoint，一个 active rank 对应一个 GPU node。

普通一张卡一个 rank 时：

physical GPU busId B  
DEV id=B  
GPU rank=r0

multi-rank、MLOPart 会打破这个一一对应。

核心数据结构：

struct ncclTopoNode {  
int type;  
int64\_t id;  
// Type specific data  
union {  
struct {  
int dev; // NVML dev number  
int rank;  
int cudaCompCap;  
int gdrSupport;  
int mloPart; // MLOPart partition index, or NCCL\_TOPO\_UNDEF if not MLOPart  
struct ncclTopoNode\* parent; // parent DEV node  
} gpu;  
struct {  
uint64\_t device; // Same as pci.device, a combination of vendor, device, subsystem\_vendor and subsystem\_device  
int dev; // NVML dev number  
int cudaCompCap;  
int nGpus; // number of GPU partitions attached to this DEV node  
} dev;  
};  
  
node.type == DEV 表示 topo 里的 DEV 节点  
node->gpu.dev GPU node 里记录的 NVML dev number  
node->dev.dev DEV node 里记录的 NVML dev number

MLOPart 是 NCCL 用来描述同一个 physical GPU 下多个 logical GPU/partition 的字段。记录在 \`gpu.mloPart\` 中，并会写入 topo XML 的 \`\<gpu mlopart="...">\` 属性。普通 GPU 的 \`mloPart\` 为 \`NCCL\_TOPO\_UNDEF\`，MLOPart GPU 的 \`mloPart\` 为具体 partition index。

## 2\. Topo 初始化流程

整体流程：

CUDA/NVML/sysfs 信息  
\-> 每个 rank 建自己的 XML  
\-> 本机 rank 做 XML fusion  
\-> XML 转 ncclTopoSystem  
\-> 计算节点间 path  
\-> 搜索 ring/tree/nvls/collnet graph

每个 rank 先填 ncclPeerInfo，重要字段：

| 字段 | 含义 |
| --- | --- |
| rank | NCCL rank |
| cudaDev | 当前进程里的 CUDA device ordinal，受 CUDA\_VISIBLE\_DEVICES 影响 |
| nvmlDev | NVML device number |
| busId | PCI busId/BDF，表示物理位置 |
| gpuUuid | CUDA device UUID |
| cudaCompCap | compute capability |
| gdrSupport | GPU Direct RDMA 支持 |
| mloPart | MLOPart partition index；没有则为 NCCL\_TOPO\_UNDEF |

mloPart 的识别方式：

const char\* mlopartStr = strstr(prop.name, "MLOPart");  
info->mloPart = mlopartStr? atoi(mlopartStr + strlen("MLOPart")): NCCL\_TOPO\_UNDEF;

## 3\. XML 建立与 fusion

ncclTopoGetSystem() 中，每个 rank 只探测自己正在使用的 GPU：

当前 rank 的 busId  
\-> ncclTopoFillGpu()  
\-> 找到/创建 \<pci class="0x03">  
\-> 找到/创建 \<gpu>  
\-> 探测 NVLink/C2C

给当前 rank 的 \<gpu> 写入：

keep=1  
rank=\<comm rank>  
gdr=\<GDR support>  
mlopart=\<mloPart or -1>

本机 rank 之间会做 XML allgather/fusion。fusion 比较节点名、类型和所有属性，两个 \<gpu> 如果 rank 或 mlopart 不同，会同时保留。

MLOPart 场景下，fusion 后 XML 为：

\<pci busid="B" class="0x03"...>  
\<gpu dev="x" sm="..." rank="0" gdr="..." mlopart="0">  
\<nvlink target="C" count="4" tclass="0x03"/>  
\</gpu>  
\<gpu dev="x" sm="..." rank="1" gdr="..." mlopart="1">  
\<nvlink target="C" count="4" tclass="0x03"/>  
\</gpu>  
\</pci>

\<nvlink target="C" count="4"/>：

physical GPU B 到 physical target C 有 4 条 active NVLink。

不是 MLOPart(0) 独占 4 条、MLOPart(1) 也独占 4 条。MLOPart 下每个 \<gpu> 都有一份相同 physical NVLink 描述；真正的去重和分摊发生在 ncclTopoAddNvLinks()。

## 4\. XML 到 topo graph：DEV 和 GPU 两层

XML 转内部图时，GPU-class PCI 会被拆成两层：

DEV node：设备资源节点  
GPU node：rank endpoint

ncclTopoNode 里的关键字段：

| 节点 | 字段 | 含义 |
| --- | --- | --- |
| GPU | gpu.rank | NCCL rank |
| GPU | gpu.dev | NVML dev number |
| GPU | gpu.mloPart | MLOPart index |
| GPU | gpu.parent | 所属 DEV node |
| DEV | dev.dev | NVML dev number |
| DEV | dev.nGpus | 该 DEV 下挂了几个 GPU node |

两层节点的职责：

| 节点 | 代表 | 主要影响 |
| --- | --- | --- |
| GPU node | rank endpoint | graph 里的 rank 顺序、P2P/GDR 判断 |
| DEV node | 底层设备资源 | PCI/NVLink/C2C/local link 带宽建模和扣减 |

dev.nGpus=2 不等于有两张物理 GPU，只表示这个 DEV 下面挂了两个 NCCL GPU endpoint。

## 5\. 常见 topo 形态

### 一卡一 rank

physical GPU B  
DEV id=B, nGpus=1  
GPU rank=0

### 多 rank 共用同一 GPU/partition

NCCL 默认不允许同一 host 上多个 rank 使用相同 GPU/Partition UUID，开启需要设置环境变量：

NCCL\_MULTI\_RANK\_GPU\_ENABLE=1

topo：

physical GPU B  
DEV id=B, nGpus=2  
GPU rank=0  
GPU rank=1

rank0 到 rank1：

GPU0 -> DEV(B) -> GPU1  
type = PATH\_LOC  
bw = LOC\_BW = 5000.0

### MLOPart split=1

默认：

NCCL\_TOPO\_SPLIT\_MLOPART=1

topo：

physical GPU B  
DEV id=B|MLOPart(0)  
GPU rank=0, mloPart=0  
DEV id=B|MLOPart(1)  
GPU rank=1, mloPart=1

两个 MLOPart DEV 是 sibling DEV，定义是：

(DEV id & ~NCCL\_TOPO\_MLOPART\_MASK) 相同

rank0 到 rank1：

GPU0 -> DEV B.mlo0 -> DEV B.mlo1 -> GPU1  
type = PATH\_LOC  
bw = min(5000.0, 2618.0, 5000.0) = 2618.0

2618.0 来自 sibling DEV link：

DEV B.mlo0 <-> DEV B.mlo1  
LINK\_LOC  
bw = MLOPART\_LOC\_BW = 2618.0

### MLOPart split=0

NCCL\_TOPO\_SPLIT\_MLOPART=0

topo：

physical GPU B  
DEV id=B, nGpus=2  
GPU rank=0, mloPart=0  
GPU rank=1, mloPart=1

rank0 到 rank1：

GPU0 -> DEV(B) -> GPU1  
type = PATH\_LOC  
bw = LOC\_BW = 5000.0

这里会弱化 MLOPart 资源隔离建模：split=1 时 topo 显式看到两个 DEV 和中间 2618.0 的 sibling link；split=0 时两个 MLOPart 合到同一个 DEV，topo 不再显式表达 partition 间瓶颈。硬件隔离没有消失，只是 NCCL topo graph 没把这个边界建出来。

NCCL\_TOPO\_SPLIT\_MLOPART=0/1 不改变 XML。  
split 只影响 XML -> topo graph 的转换。

## 6\. MLOPart 编码方式

MLOPart 用 busId 低 2 bit 编码，相关宏：NCCL\_TOPO\_MLOPART\_MASK=0x3，NCCL\_TOPO\_MLOPART\_DEV\_MAX=2。bit0 表示启用 MLOPart 编码，bit1 表示 partition index。

MLOPart(0) -> low bits 01  
MLOPart(1) -> low bits 11

当前最多支持两个 MLOPart DEV。如果原始 busId 低 2 bit 不是 0，NCCL 会报错，避免编码冲突。

## 7\. NVLink 添加与 split 分摊

假设：

B <-> C 有 4 条 NVLink  
每条 200 GB/s  
full = 4 \* 200 = 800 GB/s

XML 里每个 \<gpu> 下都会建立：

\<nvlink target="C" count="4" tclass="0x03"/>

添加到 topo graph 时用：

localDev = 当前 \<gpu> 对应的 DEV  
localDevsCount = 当前 physical GPU 下有几个 DEV  
remDevsCount = target physical GPU 下有几个 DEV  
  
每条 DEV->DEV NVLink bw = count \* nvlBw / localDevsCount / remDevsCount

### split=0

physical GPU B -> DEV B  
physical GPU C -> DEV C

B.mlo0 和 B.mlo1 都映射到 DEV B。同一个 DEV 下只让第一个 \<gpu> 作为 primary 加 NVLink，第二个跳过，避免重复累加带宽。

localDevsCount = 1  
remDevsCount = 1  
  
DEV B -> DEV C = 800 / 1 / 1 = 800 GB/s  
DEV C -> DEV B = 800 / 1 / 1 = 800 GB/s

path：

GPU on B -> DEV B -> DEV C -> GPU on C  
type = PATH\_NVL  
bw = min(5000.0, 800, 5000.0) = 800 GB/s

### split=1，两端各两个 MLOPart DEV

physical GPU B -> DEV B.mlo0, DEV B.mlo1  
physical GPU C -> DEV C.mlo0, DEV C.mlo1

此时：

localDevsCount = 2  
remDevsCount = 2  
每条 DEV->DEV NVLink = 800 / 2 / 2 = 200 GB/s

最终添加：

B.mlo0 -> C.mlo0: 200  
B.mlo0 -> C.mlo1: 200  
B.mlo1 -> C.mlo0: 200  
B.mlo1 -> C.mlo1: 200

反方向处理 C 的 XML 时会对称建 C.mlo\* -> B.mlo\*。

rank path ：

GPU B.mlo0 -> DEV B.mlo0 -> DEV C.mlo0 -> GPU C.mlo0  
type = PATH\_NVL  
bw = min(5000.0, 200, 5000.0) = 200 GB/s

总结：

split=0：一条 DEV B -> DEV C 的大链路，800 GB/s。  
split=1：拆成多条 MLOPart DEV -> MLOPart DEV 的小链路。

分摊影响的是跨 physical GPU 的 DEV->DEV LINK\_NVL 带宽，不影响 GPU<->DEV 的 5000.0，也不影响同 physical GPU 内 sibling DEV 之间的 2618.0。

## 8\. primary GPU 去重

同一个 physical GPU 的 XML 里有多个 \<gpu>，下面的 NVLink/C2C 是同一份 physical device 拓扑，每个都添加一次，带宽会被重复累加。

ncclTopoXmlIsPrimaryGpuForDev() ：同一个 DEV 下，只让第一个 GPU sibling 负责添加共享 DEV 链路。

split=0：B.mlo0 和 B.mlo1 属于同一个 DEV B，只处理第一个 \<gpu> 的 NVLink。  
split=1：B.mlo0 和 B.mlo1 属于不同 DEV，两个都是各自 DEV 的 primary，都会处理自己的 \<nvlink>，但带宽按 DEV 数分摊。

## 9\. Path 和 graph search

ncclTopoComputePaths() 会对 CPU、DEV、GPU、NET、GIN、RMA、NVS 等节点跑 BFS。path 记录 link list、hop 数、瓶颈带宽和路径类型；path.bw = min(已有 path bw, 新 link bw)。更新优先级是：更低的 path type 更好，同 type 下 bw 更高更好，同 type/bw 下 hop 更少更好。

常见 path type：PATH\_LOC 本地，PATH\_NVL NVLink，PATH\_C2C C2C，PATH\_PIX/PXB/PHB/SYS 表示不同 PCI/NUMA 距离，PATH\_NET 跨网络。

graph search 中：

GPU node 决定 rank endpoint 和 graph->intra\[\] 顺序。  
DEV node 表示设备资源，follow path 时扣减 PCI/NVLink/C2C/local link 带宽。

## 10\. P2P / GDR / NVLS / MIG

P2P：ncclTopoCheckP2p() 先看两个 rank 的 path type 是否满足 NCCL\_P2P\_LEVEL。如果两个 GPU node 的 gpu.parent 相同，会当作 multi-rank-per-GPU，跳过 NVML P2P pair 检查；MLOPart split=1 时 parent DEV 不同，不走这个捷径。

GDR：如果 gpu.mloPart!= UNDEF 且 NCCL\_NET\_GDR\_MLOPART 没打开，GDR 默认关闭。

NVLS：hasMultiRankNvml 是“多个 rank 使用同一个 NVML device”。ncclNvlsInit() 看到该标记会禁用 NVLS；强制 NCCL\_NVLS\_ENABLE=1 会报 invalid usage。

## 11\. MIG/MLOPart/multi rank

| 概念 | 是什么 | NCCL 识别 | 和另外两个的关系 |
| --- | --- | --- | --- |
| MIG | NVIDIA 原生 GPU 切分能力 | 通常表现为 **不同的 GPU/partition UUID** | 不等于 MLOPart；NCCL 不会因为 MIG 自动设置 gpu.mloPart |
| MLOPart | NCCL 2.30 里新增的一套 partition 建模 | 从 CUDA device name 里解析 "MLOPart"，写入 peerInfo.mloPart / gpu.mloPart | 类似 MIG 的“物理 GPU 内部分区”语义，但实现路径不同 |
| multi rank | 多个 NCCL rank 使用同一个 GPU/partition | 同 host 上 **gpuUuid 相同** 就认为是同一个 GPU/Partition | 和 MIG/MLOPart 都可能同时出现，但它描述的是 rank 放置关系，不是硬件形态 |

MIG/MLOPart 描述“一个物理 GPU 被拆成多个可见设备”；multi rank 描述“多个 rank 是否落到了同一个可见设备上”。

## 二. 8GPU 4Die SCCL Topo 适配方案

服务器架构：

8 个 physical GPU  
每个 physical GPU 内部 4 个 die  
底软向上暴露 32 个 CUDA device  
NCCL 侧对应 32 个 rank endpoint

![1787608788820-959.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP%20SDC200%28%E5%BE%85%E5%AE%9A%29%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-12785%20%E4%BA%8C%E4%BB%A3%20topo%20%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E%E4%B9%A6/WebHome/1787608788820-959.png?rev=1.1)

两版方案：

方案一：4 个 die 暴露为 4 个不同 BDF  
方案二：4 个 die 共享同一个 BDF

两版都使用 gpu.mloPart 表示 die id：

mloPart = 0..3

## 1\. 公共节点模型

### 1.1 physical GPU

physicalDev = 0..7

表示 GPU (Card) 编号。

### 1.2 logical GPU

NCCL GPU node 表示 rank endpoint。

GPU rank0 -> physicalDev0 / mloPart0  
GPU rank1 -> physicalDev0 / mloPart1  
GPU rank2 -> physicalDev0 / mloPart2  
GPU rank3 -> physicalDev0 / mloPart3  
...  
GPU rank31 -> physicalDev7 / mloPart3

### 1.3 logical DEV

NCCL DEV node 表示链路资源承载点。

GPU node -> DEV node  
DEV node -> PCI / NVLink / C2C / local sibling link

每个 die 需要一个 DEV node。两种方案的 DEV id 生成方式不同。

### 1.4 字段

gpu.mloPart 复用为 die id：

struct {  
int dev;  
int rank;  
int cudaCompCap;  
int gdrSupport;  
int mloPart; // die id: 0..3  
struct ncclTopoNode\* parent;  
} gpu;

方案一 DEV 侧 新增 physical 字段：

struct {  
uint64\_t device;  
int dev;  
int cudaCompCap;  
int nGpus;  
int physicalDev; // physical GPU index: 0..7  
} dev;

方案二不需要 physicalDev，直接复用 MLOPart mask 查 sibling DEV。

## 2\. 方案一：4 die 暴露为 4 个不同 BDF

### 2.1 BDF 形态

physical GPU0 die0 -> 0000:20:00.0  
physical GPU0 die1 -> 0000:20:00.1  
physical GPU0 die2 -> 0000:20:00.2  
physical GPU0 die3 -> 0000:20:00.3

CUDA device 映射：

cudaDev0 -> busId 0000:20:00.0, mloPart=0, physicalDev=0  
cudaDev1 -> busId 0000:20:00.1, mloPart=1, physicalDev=0  
cudaDev2 -> busId 0000:20:00.2, mloPart=2, physicalDev=0  
cudaDev3 -> busId 0000:20:00.3, mloPart=3, physicalDev=0

### 2.2 XML

每个 die 一个 \<pci>：

\<pci busid="0000:20:00.0" class="0x03">  
\<gpu dev="0" rank="0" sm="90" gdr="1" mlopart="0" physicaldev="0"/>  
\</pci>  
\<pci busid="0000:20:00.1" class="0x03">  
\<gpu dev="1" rank="1" sm="90" gdr="1" mlopart="1" physicaldev="0"/>  
\</pci>

字段：

| 字段 | 含义 |
| --- | --- |
| busid | die 自己的 BDF |
| mlopart | die id，0..3 |
| physicaldev | physical GPU index，0..7 |

### 2.3 topo 结构

DEV id 直接使用 die BDF：

physical GPU0  
DEV id=0000:20:00.0  
GPU rank0, mloPart=0  
DEV id=0000:20:00.1  
GPU rank1, mloPart=1  
DEV id=0000:20:00.2  
GPU rank2, mloPart=2  
DEV id=0000:20:00.3  
GPU rank3, mloPart=3

同一 physical GPU 内的 die DEV 通过 dev.physicalDev 归组。

### 2.4 修改点

| 位置 | 修改 |
| --- | --- |
| src/include/transport.h | ncclPeerInfo 增加 physicalDev，保留 mloPart 作为 die id |
| src/init.cc:fillInfo() | busId=die BDF，mloPart=die id，physicalDev=physical GPU index |
| XML 写入 | \<gpu> 写 mlopart 和 physicaldev |
| src/graph/topo.h | ncclTopoNode.dev 增加 physicalDev |
| src/graph/topo.h | 增加 DIE\_LOC\_BW，值复用 MLOPART\_LOC\_BW (或直接复用MLOPART\_LOC\_BW) |
| src/graph/topo.cc | 新增 ncclTopoGetPhysicalDevNodes() |
| ncclTopoAddGpuSub() | DEV id 使用 die BDF |
| ncclTopoAddGpuSub() | 跳过 NCCL\_TOPO\_MLOPART\_BUSID() |
| ncclTopoAddGpuSub() | 跳过 ncclTopoCheckMloPartBusId() |
| ncclTopoAddGpuSub() | gpu.mloPart 写 die id，dev.physicalDev 写 physical id |
| ncclTopoAddGpuSub() | 调用 ncclTopoGetPhysicalDevNodes() 建 sibling LINK\_LOC / DIE\_LOC\_BW |
| ncclTopoXmlIsPrimaryGpuForDev() | 独立 BDF 分支按 die BDF 判断 primary |
| ncclTopoAddNvLinks() | GPU target 按 die BDF 查 DEV |
| ncclTopoAddNvLinks() | 独立 BDF 分支 localDevsCount=1 |
| ncclTopoAddNvLinks() | count 按 die 级链路数计算带宽 |
| ncclTopoAddC2c() | C2C/CXB grouping 改成 physicalDev |

新增函数 ：

ncclResult\_t ncclTopoGetPhysicalDevNodes(  
struct ncclTopoSystem\* system,  
int systemId,  
int physicalDev,  
struct ncclTopoNode\*\* nodes,  
int\* nNodes);

筛选条件：

NCCL\_TOPO\_ID\_SYSTEM\_ID(dev->id) == systemId  
dev->dev.physicalDev == physicalDev

调用位置：

ncclTopoAddGpuSub()  
创建 die DEV  
写 dev.physicalDev  
调用 ncclTopoGetPhysicalDevNodes()  
对同 physicalDev 下已有 die DEV 建 LINK\_LOC / DIE\_LOC\_BW

### 2.5 NVLink

\<nvlink target="..."> 指向 target die BDF 或 NVS。

\<pci busid="0000:20:00.0" class="0x03">  
\<gpu rank="0" mlopart="0" physicaldev="0">  
\<nvlink target="0000:30:00.0" count="1" tclass="0x03"/>  
\</gpu>  
\</pci>

带宽：

linkBw = count \* nvlBw

count 表示该 die 到 target 的链路数，不表示整个 physical GPU 的总链路数。

### 2.6 C2C

同 physical GPU 内部互联按 physicalDev 建共享节点：

physicalDev0 shared fabric  
DEV 0000:20:00.0  
DEV 0000:20:00.1  
DEV 0000:20:00.2  
DEV 0000:20:00.3

链路类型和带宽：

DEV dieX -> shared fabric: LINK\_C2C 或 LINK\_LOC  
shared fabric -> DEV dieX: LINK\_C2C 或 LINK\_LOC

### 2.7 path

同 physical GPU 内 die 间：

GPU rank0 -> DEV 0000:20:00.0 -> DEV 0000:20:00.1 -> GPU rank1  
type = PATH\_LOC  
bw = DIE\_LOC\_BW

跨 physical GPU：

GPU rank0 -> DEV 0000:20:00.0 -> NVLink/NVS/PCI -> DEV 0000:30:00.0 -> GPU rank4  
type = PATH\_NVL / PATH\_PIX / PATH\_PXB / PATH\_PHB / PATH\_SYS  
bw = path 上最小 link bw

### 2.8 影响

topo 中固定 32 个 DEV  
每个 DEV 对应一个 die BDF  
die BDF 低位保留真实 PCI function 含义  
MLOPart busId 低位编码不参与 DEV id 生成  
ncclTopoGetDevNodes() 不负责同 physical GPU die 查找  
ncclTopoXmlIsPrimaryGpuForDev() 按 die BDF 判断  
NVLink count 使用 die 级语义  
gpu.mloPart 非 UNDEF，MLOPart 相关行为会生效

| 影响项 | 触发条件 | 默认行为 | 开关/字段 | 影响 |
| --- | --- | --- | --- | --- |
| comm->hasMloPart | 任意 rank 的 peerInfo\[i\].mloPart!= -1 | communicator 标记为 MLOPart 场景 | comm->hasMloPart | 后续 GDR、RDMA、GIN 判断进入 MLOPart 分支 |
| NET GDR | gpu.mloPart!= NCCL\_TOPO\_UNDEF | MLOPart GPU 默认不启用 NET GDR | NCCL\_NET\_GDR\_MLOPART=0 | ncclTopoCheckGdr() 保持 gdrMode=Disable |
| RDMA buffer capability | comm->hasMloPart == true | MLOPart 场景 buffer 默认不是 RDMA capable | NCCL\_MLOPART\_RDMA\_ENABLE=0 | collective registration 中 RDMA buffer 注册能力受限 |
| global GIN support | comm->hasMloPart == true | 不打开 global GIN | comm->globalGinSupport | comm->globalGinSupport 保持 NCCL\_GIN\_CONNECTION\_NONE |
| symmetric memory | globalGinSupport 未打开 | 开启条件变窄 | comm->symmetricSupport | symmetric memory 可能不可用 |
| host RMA | symmetricSupport 未打开 | 开启条件变窄 | comm->hostRmaSupport | host RMA 可能不可用 |
| NVLS | 多个 rank 使用同一个 nvmlDev | 默认不启用 NVLS | comm->hasMultiRankNvml | ncclNvlsInit() 直接返回；强制 NCCL\_NVLS\_ENABLE=1 会报错 |

## 3\. 方案二：4 die 共享同一个 BDF

### 3.1 BDF 形态

physical GPU0 die0 -> 0000:20:00.0  
physical GPU0 die1 -> 0000:20:00.0  
physical GPU0 die2 -> 0000:20:00.0  
physical GPU0 die3 -> 0000:20:00.0

CUDA device 映射：

cudaDev0 -> busId 0000:20:00.0, mloPart=0  
cudaDev1 -> busId 0000:20:00.0, mloPart=1  
cudaDev2 -> busId 0000:20:00.0, mloPart=2  
cudaDev3 -> busId 0000:20:00.0, mloPart=3

### 3.2 XML

同一个 \<pci> 下挂 4 个 \<gpu>：

\<pci busid="0000:20:00.0" class="0x03">  
\<gpu dev="0" rank="0" sm="90" gdr="1" mlopart="0"/>  
\<gpu dev="1" rank="1" sm="90" gdr="1" mlopart="1"/>  
\<gpu dev="2" rank="2" sm="90" gdr="1" mlopart="2"/>  
\<gpu dev="3" rank="3" sm="90" gdr="1" mlopart="3"/>  
\</pci>

字段：

| 字段 | 含义 |
| --- | --- |
| busid | physical GPU BDF |
| mlopart | die id，0..3 |

### 3.3 topo 结构

NCCL\_TOPO\_SPLIT\_MLOPART=1：

physical GPU busId B  
DEV id=B|MLOPart(0)  
GPU rank0  
DEV id=B|MLOPart(1)  
GPU rank1  
DEV id=B|MLOPart(2)  
GPU rank2  
DEV id=B|MLOPart(3)  
GPU rank3

NCCL\_TOPO\_SPLIT\_MLOPART=0：

physical GPU busId B  
DEV id=B, nGpus=4  
GPU rank0, mloPart=0  
GPU rank1, mloPart=1  
GPU rank2, mloPart=2  
GPU rank3, mloPart=3

### 3.4 修改点

| 位置 | 修改 |
| --- | --- |
| src/init.cc:fillInfo() | busId=physical GPU BDF，mloPart=die id |
| XML 写入 | 同一 \<pci> 下保留 4 个 \<gpu mlopart=...> |
| src/graph/topo.h | NCCL\_TOPO\_MLOPART\_MASK 从 0x3 改成 0x7 |
| src/graph/topo.h | NCCL\_TOPO\_MLOPART\_DEV\_MAX 从 2 改成 4 |
| ncclTopoAddGpuSub() | split=1 使用 NCCL\_TOPO\_MLOPART\_BUSID(busId, mloPart) |
| ncclTopoAddGpuSub() | split=1 检查 mloPart < 4 |
| ncclTopoAddGpuSub() | split=1 通过 ncclTopoGetDevNodes() 建 sibling LINK\_LOC / MLOPART\_LOC\_BW |
| ncclTopoAddGpuSub() | split=0 保持 4 个 GPU 挂同一个 DEV |
| ncclTopoAddNvLinks() | 保留 primary GPU per DEV 去重 |
| ncclTopoAddNvLinks() | target physical BDF 展开为 MLOPart sibling DEV |
| ncclTopoAddNvLinks() | 按 localDevsCount/remDevsCount 分摊带宽 |
| ncclTopoAddC2c() | 复用 MLOPart sibling/CXB 逻辑 |

MLOPart 编码从 2-part 扩到 4-part：

#define NCCL\_TOPO\_MLOPART\_MASK (0x7)  
#define NCCL\_TOPO\_MLOPART\_DEV\_MAX (4)  
#define NCCL\_TOPO\_MLOPART(mloPart) ((((int64\_t)(mloPart) << 1) | 0x1) & NCCL\_TOPO\_MLOPART\_MASK)

编码结果：

mloPart0 -> 001  
mloPart1 -> 011  
mloPart2 -> 101  
mloPart3 -> 111

同步检查点：

sibDevs\[NCCL\_TOPO\_MLOPART\_DEV\_MAX\]  
remDevs\[NCCL\_TOPO\_MLOPART\_DEV\_MAX\]  
mloPart >= NCCL\_TOPO\_MLOPART\_DEV\_MAX  
ncclTopoGetDevNodes()  
ncclTopoCheckMloPartBusId()

### 3.5 NVLink

XML 中的 \<nvlink target="C" count="4"/> 表示：

physical GPU B 到 physical target C 有 4 条 active NVLink，不是每个 die 各自独占 4 条。

xml 结果：

\<pci busid="B" class="0x03">  
\<gpu rank="0" mlopart="0">  
\<nvlink target="C" count="4" tclass="0x03"/>  
\</gpu>  
\<gpu rank="1" mlopart="1">  
\<nvlink target="C" count="4" tclass="0x03"/>  
\</gpu>  
\</pci>

split=1 带宽：

fullBw = count \* nvlBw  
edgeBw = fullBw / localDevsCount / remDevsCount

4 条 NVLink、每条 200 GB/s：

| 拆分 | localDevsCount | remDevsCount | edgeBw |
| --- | --- | --- | --- |
| B/C 都拆 4 DEV | 4 | 4 | 50 GB/s |
| 只拆 B | 4 | 1 | 200 GB/s |
| 都不拆 | 1 | 1 | 800 GB/s |

### 3.6 C2C

split=1：

通过 MLOPart sibling DEV 建共享 CXB  
4 个 MLOPart DEV 表达 4 个 die

split=0：

同一个 physical GPU 下只有 1 个 DEV  
4 个 GPU node 挂在同一个 DEV 下  
C2C/shared fabric 不单独表达 4 个 die DEV 关系

### 3.7 path

split=1，同 physical GPU 内 die 间：

GPU rank0 -> DEV B|MLOPart(0) -> DEV B|MLOPart(1) -> GPU rank1  
type = PATH\_LOC  
bw = MLOPART\_LOC\_BW

split=0，同 physical GPU 内 die 间：

GPU rank0 -> DEV B -> GPU rank1  
type = PATH\_LOC  
bw = LOC\_BW

跨 physical GPU：

GPU rank0 -> DEV B|MLOPart(0) -> NVLink/NVS/PCI -> DEV C|MLOPart(0) -> GPU rank4  
type = PATH\_NVL / PATH\_PIX / PATH\_PXB / PATH\_PHB / PATH\_SYS  
bw = path 上最小 link bw

### 3.8 影响

split=1 时 topo 中有 32 个 DEV  
split=0 时 topo 中有 8 个 DEV，每个 DEV 下挂 4 个 GPU node  
MLOPart 编码占用 busId 低 3 bit  
physical BDF 低位需要满足 ncclTopoCheckMloPartBusId()  
ncclTopoGetDevNodes() 继续负责 sibling DEV 查找  
NVLink count 使用 physical GPU 级语义  
split=1 按 localDevsCount/remDevsCount 分摊 NVLink  
split=0 不表达 die DEV 之间的隔离和 sibling link  
gpu.mloPart 非 UNDEF，MLOPart 相关行为会生效（同 2.8）

## 4\. 两版对比

| 项目 | 方案一：不同 BDF | 方案二：共享 BDF |
| --- | --- | --- |
| rank endpoint | 32 个 GPU node | 32 个 GPU node |
| DEV 数量 | 固定 32 个 DEV | split=1 为 32 个 DEV；split=0 为 8 个 DEV |
| DEV id | die BDF | physical BDF + MLOPart bits |
| die id 字段 | gpu.mloPart | gpu.mloPart |
| physical 归组 | dev.physicalDev | MLOPart mask |
| BDF 低位 | 真实 PCI function | MLOPart 编码 |
| NCCL\_TOPO\_MLOPART\_DEV\_MAX | 不参与独立 BDF DEV id | 改成 4 |
| NCCL\_TOPO\_MLOPART\_MASK | 不参与 DEV id | 从 0x3 改成 0x7 |
| ncclTopoCheckMloPartBusId() | 不走独立 BDF 分支 | 继续使用 |
| sibling 查找 | ncclTopoGetPhysicalDevNodes() | ncclTopoGetDevNodes() |
| die 间本地链路 | LINK\_LOC / DIE\_LOC\_BW | LINK\_LOC / MLOPART\_LOC\_BW |
| NVLink target | die BDF 或 NVS | physical BDF 或 NVS |
| NVLink count | die 级 count | physical GPU 级 count |
| NVLink 分摊 | 不按 4 die 再分摊 | split=1 按 DEV 数分摊 |
| C2C grouping | dev.physicalDev | MLOPart sibling/CXB |
| MLOPart feature gate | 生效 | 生效 |

## 5\. 适配边界

| 底软暴露 | 方案 |
| --- | --- |
| 每个 die 一个真实 BDF | 方案一：不同 BDF |
| 4 个 die 共用 physical BDF | 方案二：共享 BDF |

两版差异集中在：

DEV id 生成  
sibling DEV 查找  
NVLink count 语义  
NVLink 带宽分摊  
C2C grouping  
split=0/1 下的 DEV 数量
