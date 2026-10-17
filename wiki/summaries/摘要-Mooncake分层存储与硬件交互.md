---
title: 摘要 — Mooncake 分层存储与硬件交互
tags: [AI-Infra, 通信, 推理, 存储, 摘要]
source: raw/笔记同步助手/2026-09-08/Mooncake 硬件交互：KV Cache 如何在 GPU、DRAM 与 SSD 之间-搬家-.md
ingested: 2026-09-08
---

# 摘要:Mooncake 分层存储与硬件交互

## 一句话总结

Mooncake 在存储器"不可能三角"(快/大/便宜不可兼得)上把 KV Cache 分层,用零拷贝搬家工具(Pinned DMA/io_uring/RDMA/SPDK)连接 HBM→DRAM→SSD→远程 SSD,核心是"用延迟换容量、用容量换吞吐"。

## 核心要点

- **层级**:HBM ~100ns/2TB/s/$20、DRAM ~100ns/50GB/s/$5、NVMe ~10µs/7GB/s/$0.3、NVMe-oF ~20µs/6GB/s/$0.1
- **搬家工具**:D2H Pinned 25GB/s(vs pageable 1GB/s,25x)、io_uring+O_DIRECT 7GB/s、RDMA 50GB/s、SPDK NVMe-oF 6GB/s
- **DRAM 管理**:memfd_create+mmap 跨进程零拷贝共享 + 2MB 大页(减页表/加速 RDMA 注册,已成标配);registerLocalMemory 让 DRAM 可被 RDMA 访问
- **PinnedBufferPool**:池化复用,D2H 少一次中间拷贝,失败回退
- **SSD 路径**:POSIX(2 拷贝)vs io_uring+O_DIRECT(1 拷贝批量、4096 对齐);Bucket 存储(256MB/500key)
- **NVMe-oF/SPDK**:用户态驱动绕过内核,RDMA 直连远程 SSD,中间环节 6 步→2 步
- **三原则**:能直传就不拷贝、能复用就不新建、能降级就不崩溃

## 产出概念卡

- 新建 [[Mooncake 分层存储与硬件交互]]
- 更新 [[Mooncake 解耦推理架构]]、[[wiki/concepts/推理/KV Cache]]

## 待深挖

- uring+大页对 SSD 带宽(+30-50%)实测;Bucket 大小与命中率权衡
