---
title: "GPU 算子优化之 Bank Conflict详解"
source: "https://zhuanlan.zhihu.com/p/2030967664059872782"
author:
  - "[[小力龙虾​]]"
published:
created: 2026-08-23
description: "1. 问题的起点：为什么 GPU 内存要分 Bank？1.1 第一性原理：并行访问的物理约束要理解 bank conflict，我们必须先回到一个更根本的问题： 如何让多个处理单元同时读取内存？在 CPU 世界中，我们有多级缓存（L1/L2…"
tags:
  - "clippings"
ingested: true
---
[收录于 · AI编译（triton）](https://www.zhihu.com/column/c_2002509650197759976)

41 人赞同了该文章

目录

## 1\. 问题的起点：为什么 GPU 内存要分 Bank？

### 1.1 第一性原理：并行访问的物理约束

要理解 [bank conflict](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=bank+conflict&zhida_source=entity) ，我们必须先回到一个更根本的问题： **如何让多个 [处理单元](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%A4%84%E7%90%86%E5%8D%95%E5%85%83&zhida_source=entity) 同时读取内存？**

在 CPU 世界中，我们有 [多级缓存](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%A4%9A%E7%BA%A7%E7%BC%93%E5%AD%98&zhida_source=entity) （L1/L2/L3）来隐藏 [内存延迟](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%86%85%E5%AD%98%E5%BB%B6%E8%BF%9F&zhida_source=entity) 。但 GPU 的设计哲学完全不同——GPU 是一个 **吞吐量机器** ，它需要在每个时钟周期内为成百上千个 [线程](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E7%BA%BF%E7%A8%8B&zhida_source=entity) 提供数据。如果所有线程都排队访问同一个 [内存端口](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%86%85%E5%AD%98%E7%AB%AF%E5%8F%A3&zhida_source=entity) ，那么无论这个内存有多快，它都会成为整个系统的瓶颈。

**Bank 的本质是一种空间并行（Space Parallelism）技术。**

想象一个图书馆（ [Shared Memory](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=Shared+Memory&zhida_source=entity) ）：

- 如果图书馆只有一个借书窗口（Single Port），所有读者必须排队，这就是 **[串行访问](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E4%B8%B2%E8%A1%8C%E8%AE%BF%E9%97%AE&zhida_source=entity)** 。
- 如果图书馆有 32 个借书窗口（32 Banks），每个窗口负责一类特定的书籍，那么 32 个读者可以同时借书，这就是 **并行访问** 。

GPU 的 Shared Memory 正是这样组织的： **它被物理上分割成 32 个独立的存储模块（bank），每个 bank 每个 [时钟周期](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=2&q=%E6%97%B6%E9%92%9F%E5%91%A8%E6%9C%9F&zhida_source=entity) 可以服务一个 4 字节的访问请求。**

### 1.2 Shared Memory 的物理组织

GPU 的内存体系是一个典型的层次结构，从快到慢、从小到大：

```
寄存器 (Register)          → ~1 cycle,  ~KB 级
共享内存 (Shared Memory)    → ~5 cycle,  ~KB 级 (如 A100: 164KB/SM)
L1 缓存 (L1 Cache)         → ~30 cycle, ~MB 级
L2 缓存 (L2 Cache)         → ~200 cycle, ~MB 级
全局内存 (Global Memory)    → ~400 cycle, ~GB 级
```

写 CUDA 算子时， **共享内存（Shared Memory）是程序员可控的最快存储** 。它位于芯片内部，延迟极低，是 GPU kernel 优化的核心战场。而 **[Bank Conflict](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=Bank+Conflict&zhida_source=entity) 就是 Shared Memory 的核心性能杀手** 。

Shared Memory 并非一块简单的 [线性](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E7%BA%BF%E6%80%A7&zhida_source=entity) RAM。它的物理实现是 **一组独立的存储模块（Bank）** ，类似于银行的多个柜台：

![](https://pic2.zhimg.com/v2-cb77a9a6df10bd4beed2d707288256c9_1440w.jpg)

**关键规则** ：

- 现代 [NVIDIA](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=NVIDIA&zhida_source=entity) GPU 的 Shared Memory 被划分为 **32 个 Bank** （对应一个 [Warp](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=Warp&zhida_source=entity) 中的 32 个线程）
- 每个 Bank 的宽度为 **4 字节（32-bit）**
- 地址到 Bank 的映射关系： **`Bank ID = (字节地址 / 4) % 32`**

现代 NVIDIA GPU（从 [Fermi](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=Fermi&zhida_source=entity) 架构开始）的 Shared Memory 组织如下：

| 属性 | 值 |
| --- | --- |
| Bank 数量 | 32 个 |
| 每个 Bank 宽度 | 4 字节（32 bit） |
| 一个 "Bank Group" 大小 | 128 字节（32 banks × 4 bytes） |
| 地址到 Bank 的 [映射](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=2&q=%E6%98%A0%E5%B0%84&zhida_source=entity) | bank(addr) = (addr / 4) % 32 |

这意味着：

- 地址 0-3 映射到 Bank 0
- 地址 4-7 映射到 Bank 1
- ...
- 地址 124-127 映射到 Bank 31
- 地址 128-131 又映射回 Bank 0（循环）

### 1.3 为什么 Warp 是 32 个线程？

**这绝非巧合。** GPU 的 [SIMT](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=SIMT&zhida_source=entity) （Single Instruction, Multiple Threads）执行模型中，一个 Warp 恰好包含 32 个线程。而 Shared Memory 恰好有 32 个 bank。 **这个设计的目的就是：当 Warp 中的 32 个线程各自访问一个不同的 bank 时，所有 32 个访问可以在一个时钟周期内同时完成。**

这是 GPU 内存系统设计的一个核心假设—— **理想情况下，一个 Warp 的一次内存访问应该被 32 个 bank 同时服务。**

## 2\. 什么是 Bank Conflict？

### 2.1 定义与产生条件

**Bank Conflict 发生在：同一个 Warp 中的多个线程，在同一个 [指令周期](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E6%8C%87%E4%BB%A4%E5%91%A8%E6%9C%9F&zhida_source=entity) 内试图访问同一个 Bank 的不同地址。**

由于每个 bank 每个周期只能服务一个请求，这些冲突的访问必须被 **[序列化](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%BA%8F%E5%88%97%E5%8C%96&zhida_source=entity)** （serialized）——硬件会把它们拆分成多个无冲突的请求，分别在不同的周期执行。

因为每个 Bank 每个周期只能服务一个访问请求，多个请求必须 **[串行化](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E4%B8%B2%E8%A1%8C%E5%8C%96&zhida_source=entity)** ：

```
Thread  0 → Bank  0 (地址 0x00)  ─┐
Thread  1 → Bank  0 (地址 0x80)  ─┤ 冲突！串行执行
Thread  2 → Bank  2  ✅ 并行
...
Thread 31 → Bank 31  ✅ 并行

总耗时：2 个内存事务（~10 cycles）→ 这就是 2-way bank conflict
```

**关键理解点：**

- Bank conflict **只发生在同一个 Warp 内部** 的不同线程之间。不同 Warp 之间的访问不会导致 bank conflict（因为它们通常在不同的周期执行）。
- 如果多个线程访问 **同一个地址** ，这不叫 conflict，这叫 **Broadcast（广播）** ——硬件会只读取一次数据，然后广播给所有线程，这是高效的。
- Bank conflict 只影响 **Shared Memory** 的访问，Global Memory 没有 bank conflict 的概念（但有 coalesced access 的问题）。

**分类** ：

| 冲突类型 | 含义 | 性能影响 |
| --- | --- | --- |
| 无冲突 | 32 个线程访问 32 个不同 Bank | 1 次事务，最优 |
| 2-way conflict | 2 个线程访问同一 Bank | 2 次事务，速度减半 |
| N-way conflict | N 个线程访问同一 Bank | N 次事务，速度降为 1/N |
| 广播（Broadcast） | [多线程](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%A4%9A%E7%BA%BF%E7%A8%8B&zhida_source=entity) 读同一 Bank 的同一地址 | 1 次事务（硬件广播），无冲突 |

> ⚠️ **关键区分** ：如果多个线程读取的是同一个 Bank 的 **同一个地址** （同一个 4-byte word），这 **不是** bank conflict，硬件会自动广播数据。只有访问 **同一 Bank 的不同地址** 时才产生冲突。

## 3\. 典型 Bank Conflict 场景与用例

```
__shared__ float data[1024];  // 4 字节元素

// 情况 1：无冲突（理想情况）
// Warp 中线程 i 访问 data[i]
// 线程 0 访问地址 0 (Bank 0)，线程 1 访问地址 4 (Bank 1)，...
// 所有 32 个线程访问 32 个不同的 bank
float value = data[threadIdx.x];  // ✅ 无冲突，1 个周期完成
```

case2：

```
// 情况 2：32-way Bank Conflict（最坏情况）
// 假设 TILE_DIM = 32，线程 (row, col) 访问 tile[row][col]
// 当 row = 0 时，线程 col 访问 tile[0][col]
// 但注意：tile[0][0] 在 Bank 0，tile[0][1] 在 Bank 1，... 这没问题
// 问题出在**列访问**时：
__shared__ float tile[32][32];

// 线程 (row, col) 要读取第 col 列的所有行
// 即 tile[row][col]，row 从 0 到 31
// 当 col = 0 时，所有线程都在访问 tile[row][0]
// 这些地址是：0, 128, 256, ... （间隔 32×4 = 128 字节）
// 128 / 4 = 32，32 % 32 = 0，所以全部映射到 Bank 0！
float value = tile[threadIdx.x][0];  // ❌ 32-way 冲突，需要 32 个周期
```

### 3.1 场景一：矩阵转置（最经典的例子）

矩阵转置是理解 Bank Conflict 的最佳用例。假设我们要将一个 32×32 的矩阵进行转置：

```
__shared__ float tile[32][33];  // 注意：第二维是 33，不是 32！

// 读取（按行读）—— 无冲突
// 每行连续 32 个 float，刚好映射到 32 个不同的 Bank
for (int i = 0; i < 32; i++) {
    for (int j = 0; j < 32; j++) {
        // Thread(j) reads tile[i][j]
        // tile[i][j] 的地址 = (i*32 + j) * 4
        // Bank = (i*32 + j) % 32 = j  → 每个线程访问不同 Bank ✅
    }
}

// 写入（按列写）—— 如果用 tile[32][32] 则产生冲突！
for (int j = 0; j < 32; j++) {
    for (int i = 0; i < 32; i++) {
        // Thread(j) writes tile[i][j]
        // tile[i][j] 的地址 = (i*32 + j) * 4
        // Bank = (i*32 + j) % 32 = j  → 所有线程访问同一 Bank ❌
        // 32-way bank conflict！
    }
}
```

**为什么列写会冲突？** 因为同一列的元素在内存中相隔 32 个元素（即 32×4=128 字节），而 128 / 4 = 32，32 % 32 = 0，所以同一列的所有元素都映射到同一个 Bank！

行步长（stride）= 32 个 float = 128 字节。从一行跳到下一行的同一列，地址增加 128 字节，而 128 / 4 = 32， `32 % 32 = 0` ，所以 Bank 编号不变。

```
内存地址:    0    4    8   12  ...  124  128  132  136  ...  252  256  260  ...
            ─── 第0行 ──────────────  ─── 第1行 ──────────────  ─── 第2行 ──
元素:      [0,0][0,1][0,2][0,3]...[0,31] [1,0][1,1][1,2]...[1,31] [2,0][2,1]...
Bank:       0    1    2    3  ...  31    0    1    2  ...  31    0    1  ...

同一列的 Bank:
tile[0][5] → Bank 5
tile[1][5] → Bank 5    ← 跳了 32 个元素，32%32=0，Bank 不变！
tile[2][5] → Bank 5    ← 同理
...
```

### 3.2 场景二：Reduce 操作（规约求和）

```
__shared__ float sdata[256];

// 朴素 reduce：步长为 1 的交叉访问
// 第 1 轮：thread 0 读 sdata[0] 和 sdata[1]
//          thread 2 读 sdata[2] 和 sdata[3]
//          ...
//          Bank(sdata[0]) = 0, Bank(sdata[1]) = 1 → 无冲突 ✅

// 第 2 轮：thread 0 读 sdata[0] 和 sdata[2]
//          Bank(sdata[0]) = 0, Bank(sdata[2]) = 2 → 无冲突 ✅

// 但如果步长选择不当（如步长=32），就会产生 32-way conflict
```

错误用例：

```
// ❌ 8 个线程读步长为 32 的 8 个元素
// Thread 0 读 sdata[  0], Thread 1 读 sdata[ 32], ..., Thread 7 读 sdata[224]
__syncthreads();
if (tid < 8) {
    float val = sdata[tid * 32];  // tid=0→idx=0, tid=1→idx=32, tid=2→idx=64, ...
}
```

Bank 分析：

```
Thread 0: sdata[  0] → Bank( 0) = 0
Thread 1: sdata[ 32] → Bank(32) = 0
Thread 2: sdata[ 64] → Bank(64) = 0
Thread 3: sdata[ 96] → Bank(96) = 0
Thread 4: sdata[128] → Bank(128) = 0
Thread 5: sdata[160] → Bank(160) = 0
Thread 6: sdata[192] → Bank(192) = 0
Thread 7: sdata[224] → Bank(224) = 0
```

❌ **8-way bank conflict！** 8 个线程全部访问 Bank 0 的不同地址，串行执行 8 次事务。

### 3.3 场景三：Flash Attention 中的 QKV 访问

在 Flash Attention 算子中，Q、K、V 矩阵被分块加载到 Shared Memory。如果 head\_dim 恰好是 32 的倍数，那么同一 Warp 内不同线程在读取 K 的不同行时，可能映射到相同的 Bank：

```
__shared__ float K_tile[BLOCK_SIZE][HEAD_DIM];  // HEAD_DIM = 64

// Warp 中 thread i 读取 K_tile[row][i]
// 地址 = (row * 64 + i) * 4
// Bank = (row * 64 + i) % 32 = (row * 0 + i) % 32 = i % 32
// → 看似无冲突？

// 但如果多个线程读取不同行的同一列：
// thread i 读 K_tile[row0][i], thread i+32 读 K_tile[row1][i]
// Bank = (row0*64 + i) % 32 = i % 32
// Bank = (row1*64 + i) % 32 = i % 32  → 同一 Bank！
```

## 4\. 解决方案

### 4.1方案一：Padding（填充）—— 最简单有效

**原理** ：通过在 Shared Memory 数组的行末添加额外的元素，改变 [地址映射](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%9C%B0%E5%9D%80%E6%98%A0%E5%B0%84&zhida_source=entity) ，使同一列的元素分布到不同的 Bank。

```
// ❌ 有冲突：32 列
__shared__ float tile[32][32];

// ✅ 无冲突：33 列（加 1 列 padding）
__shared__ float tile[32][33];
```

**为什么 33 列就能解决？**

```
tile[i][j] 的地址 = (i * 33 + j) * 4
Bank = (i * 33 + j) % 32

当 j 相同（同一列），i 不同时：
Bank_i0 = (0 * 33 + j) % 32 = j % 32
Bank_i1 = (1 * 33 + j) % 32 = (33 + j) % 32 = (1 + j) % 32
Bank_i2 = (2 * 33 + j) % 32 = (66 + j) % 32 = (2 + j) % 32
...

→ 不同行的同一列元素，Bank 编号各不相同！✅
```

**代价** ：多用了 `(32 × 1 × 4) = 128 字节` 的 Shared Memory，换来了从 32-way conflict 到无冲突的巨大性能提升。

**通用公式** ：对于 `float sdata[M][N]` ，如果 N 是 32 的倍数，则将 N 改为 `N + 1` （或任何非 32 倍数的值）即可消除列访问的 bank conflict。

### 4.2 方案二：访问模式重设计

**原理** ：重新组织线程与数据的映射关系，使同一 Warp 的线程天然访问不同的 Bank。

**示例：Transpose 中的 [读写分离](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E8%AF%BB%E5%86%99%E5%88%86%E7%A6%BB&zhida_source=entity)**

```
// 方案：先按行读、按行写（到转置位置），避免按列写
__shared__ float tile[32][33];

// Step 1: 从 global memory 按行读到 shared memory（无冲突）
tile[ty][tx] = input[row * WIDTH + col];

__syncthreads();

// Step 2: 从 shared memory 按行读（转置后的行=原来的列，但加了 padding 所以无冲突）写到 global memory
output[col * WIDTH + row] = tile[tx][ty];
// 读取时 tx 变化 → 访问不同 Bank ✅
```

### 4.3 方案三：数据布局变换（Swizzling）

**核心思想：不通过 padding 改变存储布局，而是通过自定义的地址计算函数，在访问时动态地将逻辑地址映射到 [物理地址](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E7%89%A9%E7%90%86%E5%9C%B0%E5%9D%80&zhida_source=entity) ，使得并行访问分散到不同 bank。**

**原理** ：通过 XOR 运算对 Bank 索引进行混淆，使原本映射到同一 Bank 的地址分散到不同 Bank。这是硬件级别也采用的技巧（如纹理缓存的 [swizzle](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=swizzle&zhida_source=entity) ）。XOR 操作确保了当 row 变化时，col 的映射会"跳"到不同的 bank，从而避免冲突。

这是 [CUTLASS](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=CUTLASS&zhida_source=entity) （NVIDIA 的官方 [GEMM](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=GEMM&zhida_source=entity) 模板库）和 [Triton](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=Triton&zhida_source=entity) 中常用的技术。

```
// 假设我们有一个 8×8 的 tile（简化示例）
// 逻辑索引 (row, col) 映射到物理地址时使用 XOR
__device__ inline int swizzle(int row, int col, int bankWidth) {
    // 将 row 的低几位与 col 的低几位做 XOR
    return (col ^ (row & 0x3)) + (row << bankWidth);
}

// 访问时：
float value = tile[swizzle(row, col, 4)];  // 4 = log2(16 banks in some cases)
```

Swizzled 地址计算

```
// Swizzled 地址计算
// 原始 Bank = (addr / 4) % 32
// Swizzled Bank = ((addr / 4) ^ ((addr / 4) >> 5)) % 32
//                或者更一般地：bank_id ^ (bank_id >> log2(stride))

// 实际代码示例：在 Shared Memory 中使用 XOR swizzle
__shared__ float smem[32 * 33];  // 展平为一维

// 朴素访问
int naive_idx = row * 33 + col;

// Swizzled 访问
int swizzled_idx = row * 33 + (col ^ (row & 0x1F));
// 这样不同行同一列的元素会被 XOR 打散到不同 Bank
```

### 4.4 方案五：利用广播特性

**原理** ：当多个线程需要读取同一地址时，利用硬件广播机制，这不是 bank conflict。

```
__shared__ float scale[1];  // 只有一个元素

// 所有 32 个线程读 scale[0]
// → 硬件广播，1 次事务，无冲突 ✅
float s = scale[0];

// 但如果这样写就会冲突：
__shared__ float vals[32];
// Thread 0 读 vals[0], Thread 1 读 vals[32]（如果数组更大）
// → 两个地址映射到 Bank 0，冲突 ❌
```

**实际应用** ：在 Softmax 算子中，所有线程需要读取最大值和求和结果来做 [归一化](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%BD%92%E4%B8%80%E5%8C%96&zhida_source=entity) ，此时利用广播特性是正确的做法。

## 5、实战用例：

### 5.1 Flash Attention 中的 Bank Conflict 优化

Flash Attention 是近年来最重要的算子优化之一，其中 Shared Memory 的 bank conflict 处理是关键：

```
// Flash Attention V1 中的 Shared Memory 声明
// Q: [Br, d], K: [Bc, d], V: [Bc, d], O: [Br, d]
// d (head_dim) 通常是 64 或 128

// ❌ 朴素声明（d=64 时有严重 bank conflict）
__shared__ float Q_smem[Br][64];   // 64 是 32 的倍数！
__shared__ float K_smem[Bc][64];
__shared__ float V_smem[Bc][64];

// 当 Br 或 Bc >= 32 时，同一 Warp 读取不同行的同一列
// 地址 = row * 64 + col
// Bank = (row * 64 + col) % 32 = col % 32
// → 不同行同一列 → 同一 Bank → N-way conflict！

// ✅ 优化后声明
__shared__ float Q_smem[Br][64 + 1];   // Padding 1 列
__shared__ float K_smem[Bc][64 + 1];
__shared__ float V_smem[Bc][64 + 1];

// 地址 = row * 65 + col
// Bank = (row * 65 + col) % 32 = (row + col) % 32
// → 不同行同一列 → Bank 不同 ✅
```

### 5.2 矩阵乘法（GEMM）中的 Bank Conflict 优化

考虑一个经典的 Shared Memory GEMM kernel：

```
__global__ void gemm(float* C, float* A, float* B, int M, int N, int K) {
    __shared__ float As[TILE_DIM][TILE_DIM];  // A 的 tile
    __shared__ float Bs[TILE_DIM][TILE_DIM];  // B 的 tile
    
    int row = blockIdx.y * TILE_DIM + threadIdx.y;
    int col = blockIdx.x * TILE_DIM + threadIdx.x;
    
    float sum = 0.0f;
    
    for (int t = 0; t < K / TILE_DIM; ++t) {
        // 从 Global Memory 加载 A 和 B 到 Shared Memory
        As[threadIdx.y][threadIdx.x] = A[row * K + t * TILE_DIM + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE_DIM + threadIdx.y) * N + col];
        __syncthreads();
        
        // 计算
        #pragma unroll
        for (int i = 0; i < TILE_DIM; ++i) {
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];  // 这里可能有冲突！
        }
        __syncthreads();
    }
    
    C[row * N + col] = sum;
}
```

**[冲突分析](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%86%B2%E7%AA%81%E5%88%86%E6%9E%90&zhida_source=entity) ：**

- 访问 `As[threadIdx.y][i]` ：所有线程的 `threadIdx.y` 相同，但 `i` 相同 → **所有线程访问 As 的同一行** ！这取决于行内的布局。
- 实际上，当固定 `threadIdx.y` 和 `i` 时，所有线程访问 `As[ty][i]` 是同一个地址 → 这是 **Broadcast** ，不是 conflict。
- 但 `Bs[i][threadIdx.x]` 是连续的 → 无冲突。
- **真正的问题** 在 `As[threadIdx.y][i]` ：如果 `threadIdx.y` 不同，但 `i` 相同，那么 Warp 内的线程访问 `As[0][i]`, `As[1][i]`,... 这些地址间隔是 `TILE_DIM * 4 = 128` 字节，全部映射到同一个 bank！

优化后的代码:

```
__global__ void gemm_optimized(float* C, float* A, float* B, int M, int N, int K) {
    // 关键：增加 PAD 避免 bank conflict
    __shared__ float As[TILE_DIM][TILE_DIM + 1];  // +1 padding！
    __shared__ float Bs[TILE_DIM][TILE_DIM + 1];  // +1 padding！
    
    int row = blockIdx.y * TILE_DIM + threadIdx.y;
    int col = blockIdx.x * TILE_DIM + threadIdx.x;
    
    float sum = 0.0f;
    
    for (int t = 0; t < K / TILE_DIM; ++t) {
        As[threadIdx.y][threadIdx.x] = A[row * K + t * TILE_DIM + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE_DIM + threadIdx.y) * N + col];
        __syncthreads();
        
        #pragma unroll
        for (int i = 0; i < TILE_DIM; ++i) {
            // 现在 As[ty][i] 的地址是 ty * (TILE_DIM + 1) * 4 + i * 4
            // 间隔是 (TILE_DIM + 1) * 4 = 132 字节
            // 132 / 4 = 33，33 % 32 = 1
            // 所以相邻行的访问错开了 1 个 bank！
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }
        __syncthreads();
    }
    
    C[row * N + col] = sum;
}
```

### 5.3 Triton 中的 Bank Conflict 处理

在 Triton 算子编写中，你通常不直接操作 Shared Memory，但 Triton 的编译器会在底层生成 Shared Memory 访问。 **理解 bank conflict 有助于你写出更高效的 Triton 代码。**

Triton 编译器会自动进行 **swizzling** 来避免 bank conflict。例如，当你在 Triton 中使用 `tl.load` 和 `tl.dot` 时，编译器会自动对 Shared Memory 中的数据布局进行重排。

```
import triton
import triton.language as tl

@triton.jit
def kernel(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    
    # Triton 会自动处理 bank conflict
    # 通过内部的 swizzling 机制
    x = tl.load(X + offsets)
    y = x * 2
    tl.store(Y + offsets, y)
```

Triton 的关键优势在于：它通过 **[LinearLayout](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=LinearLayout&zhida_source=entity)** 类抽象了内存布局，使得 [transpose](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=transpose&zhida_source=entity) 、swizzle 等操作可以被统一表示，编译器可以自动选择最优的布局来避免 bank conflict。

## 6\. 诊断 Bank Conflict：工具与方法

### 6.1 使用 NCU (Nsight Compute) 检测

NVIDIA 的 Nsight Compute 是诊断 bank conflict 的最强大工具：

```
ncu --metrics shared_load_bank_conflict,shared_store_bank_conflict ./your_kernel
```

关键指标：

- `smsp__sass_average_data_bins_per_request.pct` ：反映 bank conflict 的程度（100% 表示无冲突，越高越好）
- `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` ：Shared Memory load 的 bank conflict 次数
- `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` ：Shared Memory store 的 bank conflict 次数

### 6.2 经验法则

1. **如果 Shared Memory 数组的某一维是 32 的倍数，几乎一定有 bank conflict** ，加 padding
2. **Padding 的大小不一定是 1** ，取决于访问模式。对于 2D 数组 `sdata[M][N]` ，如果 N 是 32 的倍数， `N+1` 通常就够
3. **8-byte 访问（double）** 时，每个访问跨 2 个 Bank， [冲突模式](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=%E5%86%B2%E7%AA%81%E6%A8%A1%E5%BC%8F&zhida_source=entity) 更复杂，需要更仔细地分析
4. **[Kepler](https://zhida.zhihu.com/search?content_id=273694237&content_type=Article&match_order=1&q=Kepler&zhida_source=entity) 及以后架构** 支持每个 Bank 每周期服务 2 个访问（如果地址在同一个 8-byte 对齐的段内），部分缓解了冲突

## 7\. 总结：Bank Conflict 的核心要

| 要点 | 内容 |
| --- | --- |
| 根本原因 | Shared Memory 被分为 32 个 bank，同一 bank 同一周期只能服务一个请求 |
| 触发条件 | 同一个 Warp 的多个线程同时访问同一个 bank 的不同地址 |
| 性能影响 | 访问被序列化，最坏情况下速度下降 32 倍 |
| 核心解决思路 | 让 Warp 中的 32 个线程访问 32 个不同的 bank |
| Padding | 在数组列维度加 1，错开相邻行的 bank 映射 |
| Swizzling | 通过 XOR 等函数动态重排地址映射 |
| Vectorized Load | 使用 float4 等宽指令，天然访问多个 bank |
| Broadcast 不是 Conflict | 多个线程访问同一个地址是高效的 |

**最重要的原则：** 写 GPU 算子时，永远要思考—— **这 32 个线程的 32 次内存访问，是落到了 32 个不同的 bank 上，还是撞到了同一个 bank 里？**

具体手段包括：

1. **Padding** ：最简单，改一行声明即可，适合 90% 的场景
2. **访问模式重设计** ：从算法层面避免冲突访问
3. **Swizzling** ：XOR 混淆地址，通用但复杂
4. **Warp Shuffle** ：绕过 Shared Memory，适合规约操作
5. **广播利用** ：读同一地址天然无冲突

在实际算子开发中， **Padding 是第一选择** ，因为它几乎零成本、零风险。只有当 Padding 导致 Shared Memory 不足时，才需要考虑更复杂的方案。

编辑于 2026-04-24 15:50・浙江[豆包AI工作任务模式-自动化办公助手多场景任务一键运行](http://www.doubao.com/download/desktop?ug_apk_token=NNyLj&ad_platform_id=zhihu_feed_lead&ug_callback_url=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3D094a2198-f170-4b33-9ec2-c8b0ca0c81bb%26os%3D3%26zid%3D1629%26zaid%3D3785715%26zcid%3D3805666%26cid%3D3805666%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fXwSalYDZn4HX2NVPwVxbXh_F2RVBmRqQh4sBH8AJWgmLUFnSgYzdAVGcQpzAG44cnsTf1IENX0EXHwKKA10a1ft5LJJRX4i&cb=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3D094a2198-f170-4b33-9ec2-c8b0ca0c81bb%26os%3D3%26zid%3D1629%26zaid%3D3785715%26zcid%3D3805666%26cid%3D3805666%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fXwSalYDZn4HX2NVPwVxbXh_F2RVBmRqQh4sBH8AJWgmLUFnSgYzdAVGcQpzAG44cnsTf1IENX0EXHwKKA10a1ft5LJJRX4i&ug_semver=v1.0.0&spu=biz%3D0%26ci%3D3805666%26si%3D58f2fcd5-7c85-4398-b256-55e14793b571%26ts%3D1787471961%26zid%3D1629)

[

下达指令设置定时任务，即可按预设流程自动执行，浏览器操作、代码执行、文件生成一句话启动，助力高效办公。

](http://www.doubao.com/download/desktop?ug_apk_token=NNyLj&ad_platform_id=zhihu_feed_lead&ug_callback_url=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3D094a2198-f170-4b33-9ec2-c8b0ca0c81bb%26os%3D3%26zid%3D1629%26zaid%3D3785715%26zcid%3D3805666%26cid%3D3805666%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fXwSalYDZn4HX2NVPwVxbXh_F2RVBmRqQh4sBH8AJWgmLUFnSgYzdAVGcQpzAG44cnsTf1IENX0EXHwKKA10a1ft5LJJRX4i&cb=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3D094a2198-f170-4b33-9ec2-c8b0ca0c81bb%26os%3D3%26zid%3D1629%26zaid%3D3785715%26zcid%3D3805666%26cid%3D3805666%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fXwSalYDZn4HX2NVPwVxbXh_F2RVBmRqQh4sBH8AJWgmLUFnSgYzdAVGcQpzAG44cnsTf1IENX0EXHwKKA10a1ft5LJJRX4i&ug_semver=v1.0.0&spu=biz%3D0%26ci%3D3805666%26si%3D58f2fcd5-7c85-4398-b256-55e14793b571%26ts%3D1787471961%26zid%3D1629)

赞同 41