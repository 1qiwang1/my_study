---
title: PCIe 拓扑与通信性能
tags: [AI-Infra, 通信, CUDA, 硬件]
aliases: [PCIe Switch 带宽竞争]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/clippings/以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化.md
---

# PCIe 拓扑与通信性能

一句话定义:多 GPU 通信性能不只看 P2P 单链路带宽,更要看 **PCIe Switch 层级与共享链路竞争**。

## 核心要点

- `lstopo` 可导出系统拓扑(CPU/NUMA/PCIe Switch/GPU 挂载位置)
- **同 Switch 内**:XBAR 非阻塞,GPU 间通信无竞争
- **跨 Switch**:流量共享两级 Switch 之间的上行链路(如 PCIe 5.0 x16 单向约 64GB/s),多对多双向时骤降
- 实测(4×RTX 4090):单对单 P2P 约 26GB/s;跨 Switch 多对多双向仅约 22GB/s,与 TP4 2-Stage AllReduce 实测带宽吻合
- 推论:4 卡挂同一 Switch 时带宽竞争消失,自定义全互联算法可恢复满带宽
- 影响:vLLM 默认在非 NVLink 多卡环境关闭 Custom AllReduce(PCIe 拓扑缺文档、易出现跨 CPU 节点)

## 图示

![[Assets/PCIe-系统拓扑.jpg]]

*lstopo 导出的系统拓扑:4 卡均挂 NUMA0(图源:剪藏文章)*

![[Assets/PCIe-Switch拓扑.jpg]]

*两级 PCIe Switch:GPU0/1 与 GPU2/3 分挂两个 Switch(图源:剪藏文章)*

![[Assets/PCIe-带宽实测.jpg]]

*多对多双向时跨 Switch 链路带宽骤降(图源:剪藏文章)*

## 与其他概念的关系

- 案例:[[Custom AllReduce (vLLM)]] 的实测瓶颈
- 硬件基础:[[GPU P2P 内存访问与跨卡同步]]
- 关联:[[NCCL]](拓扑感知选路)

## 待深挖(知识缺口)

- NVLink 域拓扑(NVSwitch)与 PCIe 域的带宽差异量化
