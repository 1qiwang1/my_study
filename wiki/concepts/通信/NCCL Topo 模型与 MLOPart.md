---
title: NCCL Topo 模型与 MLOPart
tags: [AI-Infra, 通信, NCCL]
aliases: [ncclTopoNode, MLOPart, mloPart, topo XML, NVLink split]
status: active
last_reviewed: 2026-09-17
sources:
  - raw/clippings/SDCSW-12785 二代 topo 设计说明书.md
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
---

# NCCL Topo 模型与 MLOPart

一句话定义:NCCL 用"physical GPU / logical DEV / logical GPU"三层对象描述机器拓扑,其中 **MLOPart** 用于表达"同一张物理 GPU 下的多个逻辑 partition";`NCCL_TOPO_SPLIT_MLOPART` 决定这个隔离边界是否被写进 topo graph,从而直接影响链路带宽的建模值。

## 核心要点

- **三层对象模型**:
  - *physical GPU*:真实 PCIe 设备,用 busId/BDF 标识
  - *logical DEV*:topo 内部的设备资源节点,承载 PCI/NVLink/C2C 等链路
  - *logical GPU*:rank endpoint,一个 active rank 对应一个 GPU node
  - 常规"一卡一 rank"时三者一一对应(`DEV id = B`,`GPU rank = r0`);**multi-rank 与 MLOPart 会打破这个对应关系**
- **核心数据结构 `ncclTopoNode`**:`node.type == DEV` 表示 DEV 节点;`node->gpu.dev` 是 GPU node 上记录的 NVML dev number,`node->dev.dev` 是 DEV node 上记录的 NVML dev number(两者不可混用);MLOPart 记录在 `gpu.mloPart`(普通 GPU 为 `NCCL_TOPO_UNDEF`)
- **初始化流程**:

  ```text
  CUDA/NVML/sysfs 信息
   -> 每个 rank 建自己的 XML
   -> 本机 rank 做 XML fusion
   -> XML 转 ncclTopoSystem
   -> 计算节点间 path
   -> 搜索 ring/tree/nvls/collnet graph
  ```

- **topo graph 分 DEV 与 GPU 两层**:GPU node 表达 rank endpoint,DEV node 表达可承载链路的设备资源——这是理解 MLOPart 与多 die 建模的关键抽象
- **MLOPart 语义**:描述"同一个 physical GPU 下多个 logical GPU/partition",写入 topo XML 的 `<gpu mlopart="...">` 属性;编码占用 busId 低 2 bit(`NCCL_TOPO_MLOPART_MASK=0x3`,`NCCL_TOPO_MLOPART_DEV_MAX=2`,bit0 启用编码、bit1 表示 partition index)
- **split=1 vs split=0**(只影响 XML → topo graph 的转换,不改变 XML):

  | | split=1(默认) | split=0 |
  | --- | --- | --- |
  | topo 形态 | 每 partition 一个 sibling DEV(`DEV id = B\|MLOPart(i)`) | 合成同一个 DEV(`nGpus=2`) |
  | partition 间路径 | `GPU0 -> DEV B.mlo0 -> DEV B.mlo1 -> GPU1` | `GPU0 -> DEV(B) -> GPU1` |
  | 带宽 | `min(5000, 2618, 5000) = 2618`(来自 sibling DEV link,`MLOPART_LOC_BW`) | `LOC_BW = 5000` |
  | 隔离建模 | 显式表达 partition 间瓶颈 | **弱化**:硬件隔离仍在,但 topo graph 不建这个边界 |

- **sibling DEV 判定**:`(DEV id & ~NCCL_TOPO_MLOPART_MASK)` 相同
- **NVLink 与 split 的交互**:NVLink count 使用 *physical GPU 级*语义;split=1 时按 `localDevsCount/remDevsCount` 分摊 NVLink 带宽,split=0 则不表达 die DEV 之间的隔离与 sibling link
- **8 GPU / 4 Die SCCL 适配的两套方案**(同一颗物理 GPU 内 4 个 die 各跑一个 rank):

  | 项目 | 方案一:不同 BDF | 方案二:共享 BDF |
  | --- | --- | --- |
  | DEV 数量 | 固定 32 | split=1 → 32;split=0 → 8(每 DEV 挂 4 个 GPU node) |
  | DEV id | die BDF | physical BDF + MLOPart bits |
  | die 间本地链路 | `LINK_LOC` / `DIE_LOC_BW` | `LINK_LOC` / `MLOPART_LOC_BW` |
  | NVLink target | die BDF 或 NVS | physical BDF 或 NVS |
  | NVLink count | die 级 | physical GPU 级 |
  | `NCCL_TOPO_MLOPART_MASK` | 不参与 DEV id | 0x3 → **0x7** |
  | `NCCL_TOPO_MLOPART_DEV_MAX` | 不参与 | 改成 **4** |
  | physical 归组 | `dev.physicalDev` | MLOPart mask |
  | sibling 查找 | `ncclTopoGetPhysicalDevNodes()` | `ncclTopoGetDevNodes()` |

  适配边界由底软暴露方式决定:**每个 die 一个真实 BDF → 方案一;4 die 共用一个 physical BDF → 方案二**

## 与其他概念的关系

- 宿主库:[[NCCL]]、[[NCCL 内部机制与拓扑发现]]
- 路径与带宽:[[PCIe 拓扑与通信性能]]、[[通信层次与硬件互联]]、[[卡间互联与超节点]]
- 对称内存路线:[[Symmetric Memory 与 Symmetric Kernel]](同样依赖 DEV/GPU 两层与 NVLink 建模)
- 多 rank 共存:[[CUDA Stream 的设备归属与 NCCL Rank 映射]]

## 待深挖(知识缺口)

- `ncclTopoCheckMloPartBusId()` 对 physical BDF 低位的完整约束
- split 设置对 ring/tree 搜索结果与最终算法选择的实际影响实测
- MIG 与 MLOPart 同时存在时的优先级与 topo 表达
- 走 P2P/GDR/NVLS 时 MLOPart 边界是否仍被正确建模(原文提到此项待确认,相关机制见 [[GPU P2P 内存访问与跨卡同步]])
