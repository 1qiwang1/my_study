---
title: GIN 设备发起网络通信
tags: [AI-Infra, 通信, 论文]
aliases: [GPU-Initiated Networking, Device API, GDAKI]
status: active
last_reviewed: 2026-08-23
sources:
  - raw/ai-infra/论文/GPU-Initiated Networking for NCCL.md
  - 本机 NCCL 2.30.7-1 源码（~/Code/nccl）
---

# GIN(设备发起网络通信)

一句话定义:NCCL 2.28 引入的设备端通信 API,让 GPU 直接从 CUDA 内核发起 RDMA 网络操作(put/signal),无需 CPU 干预。

## 核心要点

- 三种模式:LSA(节点内 P2P)、Multimem(节点内硬件组播)、**GIN**(跨节点网络,重点)
- 三层架构:NCCL Core 主机端 API + 设备端 API + 可插拔网络后端
- 单边语义:`put` / `put with signal`,无需接收方参与,适合 MoE 动态路由
- 对称窗口内存:集体注册,所有进程持有对等方远程访问密钥,零拷贝
- 双后端:
  - **GDAKI**:GPU 直接写 WQE 到 NIC 门铃,零 CPU,小消息往返 16.7µs;需 ConnectX-6 Dx+ / CUDA 12.2+ / 同 PCIe 根复合体
  - **Proxy**:GPU 写 64B 描述符,CPU 线程提交;兼容任意 RDMA 网卡,约 30µs
- **2.30.7 起是三后端**:新增 **GPI**(`src/include/nccl_device/gin/gpi/`,DOCA Verbs 系,sm90+ 用 TMA 路径,自有描述符/信号格式)——注意 2.28 论文口径是双后端,按版本区分
- 异步完成:计数器(本地)/ 信号(远程);默认无序,同对等方 put+signal 保序
- 性能:消息率比传统 NCCL 高 106 倍;DeepEP 集成后 HT 内核略胜 NVSHMEM(185 vs 182 GB/s)
- 应用:MoE 训练/推理 token 路由、编译器融合内核、细粒度动态通信
- 落地案例:[[NCCL EP]](LL/HT 全部走 GIN RDMA,计数器协调用 `ncclGin_SignalAdd`;HT 内核把 Hybrid-EP 的 IBGDA 换成 GIN,换取 NCCL 拓扑发现与跨网络可移植)
- 节点内对应:[[LSA 与 Multimem 寻址与同步]](GIN 管跨节点,window 里同时存 LSA 与 GIN 两套信息)

## 图示

![[Assets/GIN对比.svg]]

*传统 CPU 发起 vs GIN GPU 直接发起(自绘)*

## 与其他概念的关系

- 生态:[[NCCL]]
- 应用:[[MoE 通信]](DeepEP)
- 对比:NVSHMEM(独立生态,不集成 NCCL)

## 待深挖(知识缺口)

- GIN 与 Copy Engine collectives 的关系
- NCCL EP 的 GIN window 寻址与流控信号的具体用法
- GPI 后端的硬件依赖与部署矩阵
