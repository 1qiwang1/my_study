---
title: 摘要 — SDCSW-12785 二代 topo 设计说明书
tags: [AI-Infra, 通信, NCCL, 摘要]
source: raw/clippings/SDCSW-12785 二代 topo 设计说明书.md
author: zhaoruocong
ingested: 2026-09-17
---

# 摘要:SDCSW-12785 二代 topo 设计说明书

## 一句话总结

把 NCCL 的 topo 建立机制拆成"physical GPU / logical DEV / logical GPU"三层对象,并说清 MLOPart 的 `split=0/1` 如何改变 partition 间链路带宽的建模值——再据此给出 8 GPU / 4 Die SCCL 拓扑的两套适配方案。

## 核心要点

- **三层对象**:physical GPU(BDF)、logical DEV(链路承载)、logical GPU(rank endpoint);multi-rank 与 MLOPart 会打破一一对应
- **流程**:各 rank 建 XML → 本机 XML fusion → 转 `ncclTopoSystem` → 算 path → 搜 ring/tree/nvls/collnet graph
- **MLOPart**:`gpu.mloPart` 字段 + XML `<gpu mlopart="...">`;busId 低 2 bit 编码(`MASK=0x3`、`DEV_MAX=2`);sibling DEV 判定为去掉 mask 后 id 相同
- **split 的影响**(只改 XML→graph,不改 XML):

  | | split=1(默认) | split=0 |
  | --- | --- | --- |
  | partition 间路径 | 经过两个 sibling DEV | 同一 DEV 内直连 |
  | 带宽 | `MLOPART_LOC_BW = 2618.0` | `LOC_BW = 5000.0` |
  | 隔离建模 | 显式表达瓶颈 | 弱化(硬件隔离仍在,topo 不建边界) |

- **NVLink**:count 用 physical GPU 级语义;split=1 按 `localDevsCount/remDevsCount` 分摊,split=0 不表达 die DEV 隔离与 sibling link
- **8GPU 4Die 两方案**:每个 die 一个真实 BDF → 方案一(32 个 DEV,BDF 即 DEV id,die 间 `DIE_LOC_BW`);4 die 共用 physical BDF → 方案二(DEV id = physical BDF + MLOPart bits,`MASK` 0x3→0x7、`DEV_MAX`→4,split=1 时 32 DEV / split=0 时 8 DEV)

## 产出概念卡

- [[NCCL Topo 模型与 MLOPart]]
- 相关:[[NCCL 内部机制与拓扑发现]]、[[PCIe 拓扑与通信性能]]、[[卡间互联与超节点]]

## 待深挖

- split 设置对 ring/tree 搜索结果与实际算法选择的实测影响
- MIG 与 MLOPart 并存时的优先级
- `ncclTopoCheckMloPartBusId()` 的完整约束
