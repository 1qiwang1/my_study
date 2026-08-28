---
type: source
id: SRC-ai-infra-015
status: active
created: 2026-08-29
updated: 2026-08-29
owner: topic:ai-infra
source_type: article
sub_area: foundation
source_title: "NCCL 技术文档"
authors: []
published: null
url: "https://zcno7tebsuja.feishu.cn/wiki/JABiwjdFbizdDSkioTecu3Crncc"
raw_path: "Topics/ai-infra/raw/articles/NCCL 技术文档.md"
accessed: 2026-08-29
confidence: medium
tags: [ai-infra, nccl, source-code]
---

# NCCL 技术文档

## 来源摘要

NCCL 源码导读：7 种通信算法（TREE/RING/COLLNET/NVLS/PAT）、3 种协议（LL/LL128/SIMPLE）、4 种传输层（P2P/SHM/NET/COLLNET）、目录结构、核心数据结构（Communicator/Channel/PeerInfo）、初始化流程、Proxy 机制、设备内核、拓扑系统与网络插件接口（ncclNet/ncclCollNet）。

## 关键主张

- NCCL 是独立的 GPU 通信原语库，针对 PCIe/NVLink/NVSwitch/InfiniBand/TCP 优化，支持单机多卡与多节点。
- LL 协议：8B 数据 + 8B 标志位打包成 16B，小消息低延迟；SIMPLE 为默认最优协议。
- 初始化分两层：库级一次 + 通信域级每次；`ncclCommInitRankFunc` 完成 device 内核初始化、commAlloc、bootstrap、initTransportsRank（拓扑发现、channel 建立、transport 连接、tuner 初始化）。
- 设备代码由 Python 脚本生成（prims_simple/ll/ll128）。

## 证据 / 数据

- 源码文件与行号索引（init.cc、comm.h、transport.h、graph.h、nccl_net.h 等）。

## 局限

- 面向某版源码的结构梳理，行号可能随版本漂移。

## 与知识的链接

- [[KNO-002 集合通信与 NCCL 机制]]

## Provenance 说明

由 `my_study/raw` 迁移的学习笔记，原链接为飞书文档。
