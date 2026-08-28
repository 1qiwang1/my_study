---
title: CUDA 编程
source: https://zcno7tebsuja.feishu.cn/wiki/Aa0uw5peWioMsfkrQfmchtninKd
tags:
  - AI-Infra
type: raw
topic: ai-infra
source_type: article
sub_area: foundation
compile_status: compiled
routing_confidence: 1.0
routing_reason: my_study/raw 迁移
migrated_from: ai-infra/CUDA编程与GPU架构/CUDA 编程.md
owner: topic:ai-infra
---
# CUDA 编程

<figure view-type="Card"><source name="7.CUDA C编程权威指南.pdf" href="https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=NWVmNGI5ZmUzYjYzYTM4ZWFiOTg0MzNlNTIwYTlmYmZfNDI2OGY3OGUwYmVmMzgxNjA5MDRiM2M0NTljY2U2NzlfSUQ6NzYyMDQ4Nzg1NDM5Mjc0MDc5NF8xNzg3MjQxODcxOjE3ODcyNDU0NzFfVjM" mime="application/pdf" size="13854432" token="CT4SbFW2boBm1MxOMCfcX6F9ncf"/></figure>

1. 正常的矩阵是（行，列），CUDA中Grid是（列，行），x代表水平方向（列），y代表垂直方向（行），所以看起来会有不同，其实是因为CUDA继承了图形学的坐标轴命名习惯。CUDA也是按照行优先来的。
2. 确保全局内存访问的正确合并是编写高性能 CUDA 内核最重要的性能考量之一。应用程序必须尽可能高效地使用内存系统。
3. 避免 bank 冲突是编写使用共享内存的高性能 CUDA 内核时一个重要的性能考量因素。
4. 为了使涉及 CPU 内存的内存复制能够异步执行，主机缓冲区必须是固定的（pinned）和页锁定的（page-locked）。如果使用未固定和页锁定的主机内存，`cudaMemcpyAsync()` 仍能正常工作，但会退化为同步行为，无法与其他工作重叠。这可能会抑制使用异步内存传输带来的性能优势。建议程序使用 `cudaMallocHost()` 来分配用于向 GPU 发送或从 GPU 接收数据的缓冲区。
