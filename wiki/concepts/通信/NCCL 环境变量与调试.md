---
title: NCCL 环境变量与调试
tags: [AI-Infra, 通信, NCCL]
aliases: [NCCL_DEBUG, NCCL_TOPO_FILE]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/ai-infra/集合通信库（CCL）/NCCL 技术文档.md
---

# NCCL 环境变量与调试

一句话定义:通过环境变量控制 NCCL 的调试、拓扑、协议与通道配置,以及典型故障排查入口。

## 核心要点

- 调试类:
  - `NCCL_DEBUG=INFO/TRACE`:连接与通信日志(排查卡死/报错首选)
  - `NCCL_DEBUG_SUBSYS=ALL`:子系统级日志
  - `NCCL_CHECK_POINTERS`、`NCCL_DUMP_ON_FAIL`
- 拓扑类:`NCCL_TOPO_FILE`(手动拓扑)、`NCCL_GRAPH_FILE`、`NCCL_GRAPH_ENABLE`
- 通信类:`NCCL_COMM_ID`(bootstrap 地址)、`NCCL_GDRCOPY_ENABLE`、`NCCL_P2P_NET_ENABLE`、`NCCL_NVLS_ENABLE`、`NCCL_MIN/MAX_NCHANNELS`
- 排查流程:先 `NCCL_DEBUG=INFO` 看初始化与连接,再按错误码(hint/console_url)处理权限与 scope;rate_limit 类错误退避重试

## 与其他概念的关系

- 配置对象:[[wiki/concepts/通信/NCCL 内部机制与拓扑发现]]
- 选型:[[wiki/concepts/通信/NCCL 算法与协议]]

## 待深挖(知识缺口)

- GDRCOPY 与 GPUDirect RDMA 的启用条件
