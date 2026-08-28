---
title: 共享内存与 Bank 冲突
tags: [AI-Infra, CUDA, 性能]
aliases: [Bank 冲突, shared memory banks, padding 33]
status: active
last_reviewed: 2026-08-24
sources:
  - Codex 对话：2026-08-23 Bank 冲突详解
  - raw/clippings/【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置.md
  - raw/clippings/GPU 算子优化之 Bank Conflict详解.md
  - raw/clippings/【CUDA编程概念】一、什么是bank conflict？.md
  - raw/clippings/大模型面试题87：CUDA出现bank conflict，应该怎么解决？_如何解决bank conflict-CSDN博.md
---

# 共享内存与 Bank 冲突

一句话定义:共享内存是 block 内共享、SM 私有的片上 SRAM,物理上分成 32 个 bank(每 bank 4B/周期);同一 warp 在同一指令里多个线程命中同一 bank 时访问被串行化,称为 bank 冲突。

## 核心要点

- **组织**:32 banks × 4B = 每周期 128B 吞吐;`bank = (byte_address / 4) % 32`;一个 warp 恰好 32 线程,理想是"一线程一 bank 一拍完成"
- **第一性原理**:bank 是空间并行(Space Parallelism)——图书馆 32 个借书窗口 vs 1 个窗口;GPU 是吞吐量机器,若所有线程排队同一内存端口必然成瓶颈
- **冲突定义**:k 个线程命中同一 bank → 该指令被重放 k 次;k 路冲突;k=32 最糟慢 32 倍
- **不算冲突**:多线程读同一地址(广播/多播);多线程访问同一 32 位字内不同字节;注意"同一 bank 不同地址"才算冲突
- **广播/多播细节**:CC 2.0+ 支持共享内存多播;读同一地址 = 一个线程读后广播给其余线程;写同一地址 = 只有一个线程写成功、哪个成功未定义(数据竞争,勿依赖)
- **BankSize 配置语义**:`cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeFourByte/EightByte)` 改的是"连续多少字节映射到同一 bank"(4B 或 8B),**不是 bank 的实际容量**;8B 模式服务 64 位访问、可能给 32 位访问引入新冲突
- **冲突公式**:thread t 访问 `base + t·stride`,`bank(t) = (t·stride)%32`,冲突度 = gcd(stride,32);stride=32 的倍数 → 32 路冲突,奇数 stride → 无冲突
- **经典场景**:32×32 tile 按列访问 `tile[t][j]` → bank(t)=j 固定 → 32 路冲突;修复 `tile[TILE_DIM][TILE_DIM+1]`(COLS=33)→ bank(t)=(t+j)%32 覆盖全部 bank
- **更多场景**:Reduce 步长 32 的跨步读 → N 路冲突;FlashAttention 的 Q/K/V tile 当 head_dim 是 32 倍数时跨行同列撞 bank(padding +1 列);GEMM 的 `As[ty][i]` 跨行同列访问 → padding;Triton/CUTLASS 用 swizzle(LinearLayout)自动规避
- **64 位访问**:横跨两 bank,硬件拆两个 32 位相位;连续 64 位值天然无冲突;可配 `cudaSharedMemBankSizeEightByte`(8B bank)优化,但可能给 32 位访问引入新冲突
- **原子操作**:共享内存原子同样受 bank 限制,热点计数器会串行化
- **排查**:Nsight Compute(`shared_load_bank_conflict`/`shared_store_bank_conflict`、`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld/st.sum`、`smsp__sass_average_data_bins_per_request.pct`);自查公式数 warp 内 32 个线程的 bank 是否有重复
- **解决手段**(按性价比):padding(N 是 32 倍数就 N+1,适合 90% 场景)→ 访问模式重设计 → swizzle(XOR 混淆,如 `col ^ (row & 0x1F)`)→ 广播利用 → 向量化加载(float4)→ warp shuffle(规约场景绕开共享内存)
- **硬件注意**:H20/Hopper 每 SM 256KB 统一 L1+共享内存(可配 0~228KB shared);共享内存只在本 SM 内 block 间可见,不跨 SM

## 来源纠错(2026-08-24 核对,防止错误传播)

- CSDN《大模型面试题87》称"CUDA 默认 Bank 大小是 32 字节"——**错**:现代 NVIDIA GPU bank 宽度是 4B(可配 8B),32 是 bank 数量不是字节数
- 该文称"33 列导致冲突、改成 32 列无冲突"——**方向反了**:列数=32(32 的倍数)按列访问才冲突,padding 到 33 才是修复
- 该文称 `#pragma unroll` 让编译器自动处理 bank conflict、`__attribute__((bank_width(16)))` 可调 bank——**不成立**:unroll 是循环展开与 bank 无关;`bank_width` 不是 CUDA 支持的属性
- 该文"交换矩阵行列、列优先变行优先"表述混乱,实际关键是 warp 内线程访问的 bank 分布,不是行/列优先本身
- 知乎详解中"共享内存 ~5 cycles"等层次延迟为粗略示意值;本机精确参考见 [[H20 与远端 GPU GMEM 延迟]](L1 32cy、L2 258/414cy、HBM 555/744cy)

## 图示

![[Assets/共享内存-Bank冲突.svg]]

*32 bank 布局、冲突模式表与 padding 修复(自绘)*

## 与其他概念的关系

- 宿主:[[GPGPU 编程模型与架构]](SM/warp/存储层次)、[[CUDA 编程要点]](内存合并与 bank 冲突并列)
- 应用:矩阵转置/分块矩阵乘(见 [[SIMT 与 SIMD]] 的向量化背景)
- 延迟标定:[[H20 与远端 GPU GMEM 延迟]]
- 全局对应物:[[合并访存 Coalescing]](共享内存怕 bank 冲突,全局内存怕不合并)

## 应用/示例

```cpp
__shared__ float tile[TILE_DIM][TILE_DIM + 1];  // padding 一列防列访问冲突
// 按列读 tile[tx][ty] 时 bank(t)=(t*33+j)%32=(t+j)%32 → 无冲突
```

## 待深挖(知识缺口)

- H20 上 8B/16B 访问(ld.v2/v4)的 bank 行为与 4B 访问的差异实测
- padding 与 swizzle(XOR 重排)在 tensor core 内联场景的取舍
- Triton LinearLayout 自动 swizzle 在 H20 上的实际效果与 padding 方案对比
