---
title: Mooncake 分层存储与硬件交互
tags: [AI-Infra, 通信, 推理, 存储]
aliases: [Mooncake Storage, 分层存储, io_uring]
status: active
last_reviewed: 2026-09-08
sources:
  - raw/笔记同步助手/2026-09-08/Mooncake 硬件交互：KV Cache 如何在 GPU、DRAM 与 SSD 之间-搬家-.md
---

# Mooncake 分层存储与硬件交互

一句话定义:Mooncake 把 KV Cache 按"热/温/冷"分层放在 GPU 显存、DRAM、SSD、远程 SSD,本质是在存储器"不可能三角"(快/大/便宜不可兼得)上做"用延迟换容量、用容量换吞吐"的经济学,通过零拷贝搬家工具连接各层。

## 核心要点

- **存储器不可能三角**:快的一定小、大的一定慢、便宜的一定慢;HBM ~100ns/2TB/s/$20,DRAM ~100ns/50GB/s/$5,NVMe ~10µs/7GB/s/$0.3,NVMe-oF ~20µs/6GB/s/$0.1(每下移一层:延迟×100、带宽÷10、容量×10、成本÷10)
- **搬家工具**(选错工具,搬家时间可能超过加工时间):
  - cudaMemcpy D2H:~25GB/s(PCIe 4.0),Pinned 比 Pageable(1GB/s)快约 25 倍——"叉车直接变手推车"
  - io_uring+O_DIRECT:~7GB/s,绕过页缓存直写 SSD
  - RDMA Transfer Engine:~50GB/s,远程 DRAM 直达
  - SPDK NVMe-oF:~6GB/s,绕过远程主机 CPU+OS
- **DRAM 管理**:
  - `memfd_create`(匿名共享内存 fd)+`mmap` 跨进程零拷贝共享,fd 经 Unix Socket 传递→同一物理内存
  - **大页(2MB/1GB)**:减少地址翻译页表项(1GB 内存从 26 万项降到 512 项),加速 RDMA 内存注册——已成为 KV Cache 系统标配
  - `registerLocalMemory` 调 `ibv_reg_mr()` 注册到网卡、发布到元数据服务,远程节点得以 RDMA 直读(网卡拿到 LKey/RKey"门牌号")
- **Pinned Memory + PinnedBufferPool**:页锁定内存可被 GPU DMA 直接访问(D2H 少一次中间拷贝);池化复用避免反复 cudaMallocHost;失败回退普通内存
- **SSD 路径**:POSIX(preadv/pwritev,2 次拷贝、页缓存中转)vs io_uring+O_DIRECT(1 次拷贝直传、批量提交/完成、需 4096 对齐);Bucket 存储把多个 key 合并写入桶文件(每桶最大 256MB/500 key),读取用指针调整跳过对齐填充实现零拷贝
- **NVMe-oF/SPDK**:SPDK 把 NVMe 驱动从内核搬用户态、轮询代替中断、无锁队列;NVMe-oF 默认 RDMA 传输,访问远程 SSD 中间环节从 6 步(local→net→remote kernel→SSD...)减到 2 步(SPDK→RDMA→SSD)
- **多硬件适配**:`AcceleratorDevice` 抽象(`AllocatePinnedHost`/`Copy`)自动检测 NVIDIA/AMD/昇腾/摩尔线程;昇腾用 `ascend_allocate_vmm_memory_direct` 直接分配 fabric memory
- **三大设计原则**:能直传就不拷贝(Pinned DMA/O_DIRECT/RDMA)、能复用就不新建(PinnedBufferPool/SharedUringRing)、能降级就不崩溃(Pinned 失败→普通内存、io_uring→POSIX、大页→普通页)

## 与其他概念的关系

- 宿主:[[Mooncake 解耦推理架构]]、[[wiki/concepts/推理/KV Cache]]
- 硬件:[[NUMA 与 NUMA 亲和性]]
- 相关:[[PD 分离]](KV 跨节点传输)

## 待深挖(知识缺口)

- `MOONCAKE_OFFLOAD_USE_URING` + 大页对 SSD 读写带宽(声称 +30-50%)的实测
- Bucket 大小(256MB/500 key)与 KV 复用率/驱逐命中率的权衡
