---
title: mKernel 融合计算与两级通信
tags: [AI-Infra, 通信, 算子]
aliases: [mKernel, fused compute-communication kernel]
status: active
last_reviewed: 2026-10-09
sources:
  - raw/笔记同步助手/2026-10-02/mKernel- 把计算、NVLink与跨节点RDMA融进一个内核.md
---

# mKernel 融合计算与两级通信

一句话定义:把计算、节点内 NVLink 传输与跨节点 RDMA 放进同一个持久内核、按 tile 粒度统一调度重叠的融合内核(arXiv:2609.13585),将计算-通信融合从单机 NVLink 域推进到跨节点/机架级。

## 核心要点

- 动机:MoE 生产训练通信占前向 43.6%、端到端 32%;算力涨速快于网络(GB300 NVL72 = 720 PFLOP/s FP8 vs 每卡 400–800 Gb/s 对外网卡)
- 三级层次与 SM 角色:HBM3e 4.8 TB/s(计算,load/store/TMA)、NVLink+NVSwitch 450 GB/s(本地通信)、IB CX7 / EFA SRD 各 50 GB/s(发送与接收 SM,网卡 RDMA)——跨节点约为 NVLink 的 1/9,两级不能一视同仁
- SM 分配核心权衡:$T_{fused} \approx \max(T_{compute}·S/(S−S_c),\, T_{NVLink},\, T_{network}) + T_{fill/drain} + T_{sync}$;多给通信 SM 缩短通信但拖慢计算
- 自适应控制器:按累计周期计数估计各角色单任务开销,目标 $n_s^* = B·(R_sC_s)/(R_pC_p + R_sC_s)$(令两角色预测完成时间相等);线程块在任务边界换角色;单节点最佳通信 SM 数在 2–64 间浮动 → 静态扫描无出路
- 五约束:C1 带宽不对称(rail-optimized 拓扑下与本地同序号 GPU=rail peer 交换跨节点数据);C2 粒度不对称(节点内=对等端内存语义,跨节点=显式消息语义;tile 与 network chunk 独立定尺寸,GEMM+AllReduce 4 tile=256 KiB chunk,Dispatch+GEMM 按 512 KiB chunk 字节范围检查就绪);C3 顺序语义(IB RC 保序→先数据写后标志写;EFA SRD 不保序→带 immediate 的 RDMA 写、接收端代理完成后再发标志);C4 跨设备同步(就绪检查+内存序,不引入全局同步);C5 SM 分配随形状/负载变化
- 分层搬运:NVSwitch 先本地归约/广播,负责 tile 的 GPU 再与 rail peer 交换部分和并广播回节点——把冗余跨节点流量压到最小;AllGather+GEMM 每分片每目标节点只发一次
- 跨节点提交:发送块在主机 pinned 环形缓冲区发布 48B 命令(对端/源目标偏移/字节数/chunk 标识),GPU 先写体再提交头;CPU 代理(libibverbs,沿用 UEP 的 GPU 命令+CPU 代理设计)同连接最多 8 条批量提交、允许部分批次;网卡直接从注册 GPU 显存读数据
- 反直觉结论:ConnectX-7 上 IBGDA(GPUDirect Async)相对主机代理几乎无收益——代理可把提交与计算重叠并批量化,IBGDA 每 chunk 需昂贵系统级 GPU fence+doorbell;IBGDA 更适合小消息、延迟敏感负载
- 实测:2 节点 ×8 H200(IB 与 EFA 两集群),GEMM+AllReduce 最高 1.72×、Ring Attention 1.88×
- 与既有工作:FLUX(通信进 GEMM epilogue)、Comet/MegaScale-MoE(MoE 细粒度重叠)、TileLink/Triton-distributed/Mercury(编译器原语)多限单节点或只融合部分段;mKernel 三段全融

## 与其他概念的关系

- 同脉络:[[GIN 设备发起网络通信]](UEP 的 GPU 命令+CPU 代理)、[[NCCL Device API]]、[[Symmetric Memory 与 Symmetric Kernel]]
- MoE 通信:[[NCCL EP]]、[[DeepEP 通信内核]]、[[MoE 通信]]
- 硬件层次:[[通信层次与硬件互联]]、[[卡间互联与超节点]]

## 待深挖(知识缺口)

- mKernel 与 NCCL Device API/symmetric kernel 的选型边界(融合内核 vs 集合通信库)
- EFA/MRC 等不保序传输的完成路径矩阵与回退策略;rail peer 映射在非 rail 拓扑下的退化
