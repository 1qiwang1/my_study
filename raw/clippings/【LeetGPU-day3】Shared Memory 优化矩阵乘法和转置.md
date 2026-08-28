---
title: "【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置"
source: "https://zhuanlan.zhihu.com/p/1960835102989875021"
author:
  - "[[都都涨知识​]]"
published:
created: 2026-08-23
description: "本文是笔者在刷 LeetGPU CUDA 题目时的学习记录与思考，希望能帮助同样刚入门 CUDA 的朋友更好地理解 GPU 并行计算的核心思想。 题目来源：LeetGPU 难度：Easy 语言：C++&CUDA前序博客 【LeetGPU-day1】从 Vec…"
tags:
  - "clippings"
ingested: false
---
[收录于 · LeetGPU速通](https://www.zhihu.com/column/c_1937263861582533845)

24 人赞同了该文章

目录

收起

前序博客

为什么要用 shared memory 优化？

朴素向量加法中每个线程是如何访问内存？

为什么有时候还需要 shared memory 优化？

什么是 shared memory？

第二题：Matrix Multiplication（矩阵乘法）

优化思路

代码实现和结果

第三题：Matrix Transpose（矩阵转置）

优化思路

代码实现和结果

思考

本文是笔者在刷 LeetGPU CUDA 题目时的学习记录与思考，希望能帮助同样刚入门 CUDA 的朋友更好地理解 GPU 并行计算的核心思想。

> 题目来源： [LeetGPU](https://link.zhihu.com/?target=https%3A//leetgpu.com/challenges)  
> 难度：Easy  
> 语言：C++&CUDA

## 前序博客

[【LeetGPU-day1】从 Vector Addition 到 Matrix Multiplication](https://zhuanlan.zhihu.com/p/1959649958966833650)

[【LeetGPU-day2】Matrix Transpose](https://zhuanlan.zhihu.com/p/1960050659698123601)

前三题笔者采用了朴素解题的方法，并未考虑性能相关的优化。因此从运行性能上来看还没有达到一个较优的状态。

![](https://pica.zhimg.com/v2-6c0522ae630f4950496c5893f55c4c3c_1440w.jpg)

第一题：Vector Addition（向量加法）

![](https://pic1.zhimg.com/v2-e22f31baedd7c8466b5ff5cd372c6e5e_1440w.jpg)

第二题：Matrix Multiplication（矩阵乘法）

![](https://pic4.zhimg.com/v2-af1433337c430292098582bdbadde38d_1440w.jpg)

第三题：Matrix Transpose（矩阵转置）

今天来专题学习一下 CUDA 编程中的 [shared memory](https://zhida.zhihu.com/search?content_id=264110825&content_type=Article&match_order=1&q=shared+memory&zhida_source=entity) 概念，来进行优化，以期在后面的题目中也能举一反三。

## 为什么要用 shared memory 优化？

### 朴素向量加法中每个线程是如何访问内存？

在前面我们 AC 的向量加法中，每个线程执行的核心是：

```cpp
C[i] = A[i] + B[i];
```

这表示：

- 线程 0 访问：A\[0\], B\[0\], C\[0\]
- 线程 1 访问：A\[1\], B\[1\], C\[1\]
- 线程 2 访问：A\[2\], B\[2\], C\[2\]
- ...
- 线程 255 访问：A\[255\], B\[255\], C\[255\]

而又因为 GPU 的显存访问机制是：同一个 warp（线程束，一般是 32 个线程）如果访问连续的内存地址，GPU 会自动合并为一次大批量访问操作。

所以在上面的过程中，每 32 个线程（一个 warp）会连续访问 32 个 float（128 字节，4×32）。  
  
实际上这是一种 **完美的内存访问模式** ，即 memory coalescing（内存访问合并）！

**内存访问合并的条件可以总结为以下几点：**

1. 每个线程访问连续地址；
2. 所有线程访问方向一致。

### 为什么有时候还需要 shared memory 优化？

其原因在于 shared memory 优化不是为了每次只访问一次的数据，而是为了优化一些能 **重复使用的数据！**  
  
**以 Vector Addition 为例：**  
每个线程访问自己的一对 A\[i\], B\[i\]，且是连续的，用完即弃。  
➡️ 这种情况下 shared memory 没有意义，因为加载进来也只用一次。  
  
**以 Matrix Multiplication 为例：**

```cpp
C[row][col] = sum(A[row][k] * B[k][col])
```

这里每个 `A[row][k]` 会被处理同一行的多个线程重复访问， 每个 `B[k][col]` 也会被处理同一列的多个线程重复访问。  
➡️ 如果重复读取的数据，每次都用完即弃，会非常浪费带宽！  
➡️ 因此，可以先把 A 的一小块（tile）和 B 的一小块加载到 shared memory 中，让所有线程在 block 内重复使用。这就引入了 **shared memory 优化！**

### 什么是 shared memory？

在 CUDA 中， **GPU 有不同层级的内存** ，它们访问速度差异非常大。下面是常见的几种类型：

| 内存类型 | 作用范围 | 访问速度 | 典型用途 |
| --- | --- | --- | --- |
| Global Memory | 所有线程都可访问 | 慢（~400-800 cycles） | 存放大规模数据（A、B、C 等） |
| Shared Memory | 同一个 Block 内的线程共享 | 快（~几十 cycles） | 临时存放计算中间结果，加速访问 |
| Registers | 每个线程独占 | 非常快 | 存放局部变量 |
| Constant / Texture Memory | 所有线程共享（只读） | 中等 | 缓存常量或纹理数据 |

简单来说：Shared Memory 是每个 Block 自带的 **高速缓存区** ，能被该 Block 内所有线程读写。这块内存在 GPU 上的每个 SM（Streaming Multiprocessor）中物理存在，速度接近寄存器，比访问 Global Memory 快几个数量级。

## 第二题：Matrix Multiplication（矩阵乘法）

### 优化思路

采用 shared memory 优化的核心思想是： **分块（tiling）。** 其思路在于：

1. 把矩阵 A 和 B 按小块分成 tiles（比如 16×16）
2. 每个 block 负责计算 C 的一个 tile
3. 在每个 tile 内，把 A 和 B 的对应块加载进 shared memory
4. 所有线程共享这些数据，进行局部计算

分块后运算的示意图如下：

![](https://pica.zhimg.com/v2-fec41b267eb348c31d95c6d9f34fbba8_1440w.jpg)

我们期望每个 block 计算一个 `C_tile` ，计算过程中要用到的 `A_tile` （左边）和 `B_tile` （中间）都从 global memory 拷贝进 shared memory。这样，线程在共享内存中进行乘加运算，然后同步，加载下一块 `C_tile` 。

### 代码实现和结果

从代码实现的角度，要采用 shared memory 优化一般分为以下几个步骤：

- **Step 1：定义 tile 大小** ，用于控制共享内存块
- **Step 2：使用 shared memory** ，在块内缓存数据
- **Step 3：分块加载** ，避免重复 global 读
- **Step 4：局部计算** ，在 shared memory 内加速
- **Step 5：同步线程** ，确保数据一致性
- **Step 6：写回结果**

完整代码如下：

```cpp
#include <cuda_runtime.h>
#include <stdio.h>

// Step 1：定义 tile 大小
#define TILE_SIZE 16
// 解释：表示一个 tile 的边长，也是线程块的二维尺寸：threadsPerBlock = (16, 16)，每个 block 有 256 个线程。
//      把 A、B 的一小块搬到 shared memory 复用，多次乘加时就不再反复访问全局显存，显著降低带宽压力。

__global__ void matrix_multiplication_tiled(const float* A, const float* B, float* C,
                                            int M, int N, int K) {
    // Step 2: 声明 shared memory
    __shared__ float sharedA[TILE_SIZE][TILE_SIZE];
    __shared__ float sharedB[TILE_SIZE][TILE_SIZE];
    // 解释：声明两个 TILE_SIZE×TILE_SIZE 的共享内存 tile，分别缓存 A 的一块与 B 的一块。

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    // 解释：网格把 C 同样划分为若干 TILE_SIZE×TILE_SIZE 的小块，每个线程计算 C 中 一个元素 C[row, col]。

    float sum = 0.0f;

    // Step 3：分块循环加载
    for (int t = 0; t < (N + TILE_SIZE - 1) / TILE_SIZE; t++) {
    // 解释：沿着 N 维（内积维）分块循环
    //      因为计算 C[row, col] 需做 A[row, :] 与 B[:, col] 的点积，维度分别是 1xN, Nx1。
    //      把这条长度 N 的内积切成若干 tile，每次处理 TILE_SIZE 个元素：
    //      numTiles = ceil(N / TILE_SIZE) = (N + TILE_SIZE - 1)/TILE_SIZE。

        if (row < M && t * TILE_SIZE + threadIdx.x < N) {
            sharedA[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
            // 解释：把 A 的第 row 行中，从 t*TILE_SIZE 开始的第 threadIdx.x 列元素搬到 sharedA[ty][tx]
        } else {
            sharedA[threadIdx.y][threadIdx.x] = 0.0f;
            // 解释：边界保护，避免脏数据
        }

        if (col < K && t * TILE_SIZE + threadIdx.y < N) {
            sharedB[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * K + col];
            // 解释：把 B 的第 t*TILE_SIZE + threadIdx.y 行、第 col 列元素到 sharedB[ty][tx]
        } else {
            sharedB[threadIdx.y][threadIdx.x] = 0.0f;
            // 解释：边界保护，避免脏数据
        }

        __syncthreads();
        // 解释：确保所有线程都把本轮 A、B 的 tile 装进 shared memory 后，再开始计算。否则某些线程可能读到未写完的数据。

        // Step 4：局部计算，计算当前 tile 的乘积
        for (int i = 0; i < TILE_SIZE; i++) {
            sum += sharedA[threadIdx.y][i] * sharedB[i][threadIdx.x];
        }

        // Step 5：同步线程
        __syncthreads();
        // 解释：确保所有线程都完成了对当前 sharedA 和 sharedB 的使用。
    }

    // Step 6：写回结果
    if (row < M && col < K) {
        C[row * K + col] = sum;
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((K + TILE_SIZE - 1) / TILE_SIZE,
                       (M + TILE_SIZE - 1) / TILE_SIZE);

    matrix_multiplication_tiled<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

这个版本的运行结果如下：

![](https://pic1.zhimg.com/v2-078c007a4094ed834ea966c39ad62ff4_1440w.jpg)

进步了约 200ms。

再尝试加大 TILE\_SIZE 为 32，即一个 warp 宽，尝试更加有效的利用吞吐，其运行结果如下：

![](https://pic1.zhimg.com/v2-b17df11c8be4827afc1f92ed57130c24_1440w.jpg)

进一步优化了约 120ms。

题目的讨论区有的大佬能优化到 100ms 以下...目前还看不懂，后面再进一步研究下...

## 第三题：Matrix Transpose（矩阵转置）

### 优化思路

上一版朴素转置方法的瓶颈在于： **读是连续的，但写是跨步的** 。

```cpp
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int c = threadIdx.x + blockDim.x * blockIdx.x;  // 处理output的行
    int r = threadIdx.y + blockDim.y * blockIdx.y;  // 处理output的列
    if (r < rows && c < cols) {
        output[c * rows + r] = input[r * cols + c];
    }
}
```
- **读取过程：** 在每个线程块里， `threadIdx.x` 连续变化、 `r` 固定 → 所以读取 `input[r * cols + c]` 是 **合并访存(coalesced read)** 。
- **写入过程：** 但写 `output[c * rows + r]` 时， `c` 固定、 `r` 在一个 warp 内变化 → 地址间隔是 `rows` 的大步长 → **非合并写** ，吞吐被全局内存事务拆碎，所以会导致性能掉得厉害！

为了解决这个问题，改进思路是：

1. 把 `input` 的一小块（tile）搬进 shared memory
2. 在片上做转置
3. 再从共享内存连续地写回 `output` 。

**这样读、写两端都能合并。**

---

**关键点1：** 但这里还可能存在一个坑： **共享内存 [bank 冲突](https://zhida.zhihu.com/search?content_id=264110825&content_type=Article&match_order=1&q=bank+%E5%86%B2%E7%AA%81&zhida_source=entity) ！**

**bank 是什么呢？** 共享内存有 32 个通道，称为 bank。一个 warp 的 32 个线程如果在同一拍里都撞到同一个 bank，访问会串行化，速度就会掉下去。

所以在共享内存分块优化时，还要注意避免 bank 冲突问题。可以尝试修改 shared tile 为：

```cpp
__shared__ float tile[TILE_DIM][TILE_DIM + 1];
```

**为什么这样改是有效的？**

首先，对于 32 位浮点数的某个元素，它在共享内存的 **bank 号** 可以看成：

```cpp
bank = (线性下标) % 32
```

严格的通式是 `bank = (byte_address / bank_width) % 32` ，但对 float 刚好等价于“线性下标 % 32”。

其次，一个行优先存储的二维数组 `tile[ROWS][COLS]` 为例，它的线性下标是：

```cpp
index(row, col) = row * COLS + col
```

矩阵转置的共享内存阶段常常存在 **按列访问** 共享内存的场景，此时：不同线程 `t=0..31` 需要访问同一列 `j` 的 32 个元素：

```cpp
index(t, j) = t * COLS + j
bank(t) = (t * COLS + j) % 32
```

此时，如果 `COLS = 32` （即这组线程的 TILE\_DIM 是 32）：

```cpp
bank(t) = (t * 32 + j) % 32 = j % 32 = j     // 与 t 无关
// 如果是按行访问，行不变，列会变，所以 j 就代表了 bank 号，不会引起 bank 冲突
```

所以 32 个线程会全部落在 **同一个 bank（= j）中，按列访问时 j 是固定，出现 32 路 bank 冲突** ，最糟！  
  
此时，如果改成 `COLS = 32+1` （即这组线程的 TILE\_DIM 是 33）：

```cpp
bank(t) = (t * 33 + j) % 32 = (t + j) % 32 = t + j
```

当 `t` 从 0 到 31 变化时， `(t + j) % 32` 会 **轮流命中 32 个不同的 bank。所以能实现无冲突，** 完美并行！

---

**关键点2：转置如何按行合并写？**

转置时我们可以是把整个 **tile（即 block）的位置在网格层面上进行转置** ，如下图所示：

![](https://pic3.zhimg.com/v2-2ae1c7e5e443bf29c7e8f023ba85a95c_1440w.jpg)

这张图左边的每个小块代表一个输入 tile（一个 CUDA block 处理的区域）。右边的 tile 排布方式相当于把这些小块的行列互换。

每个 tile 内的箭头表示：

- 在输入时，线程沿着行方向（x方向）连续读取；
- 在输出时，经过块坐标交换后，线程仍然可以沿着行方向（x方向）连续写出。

在代码中，这个 tile 级的转置是通过交换 block 坐标实现的：

```cpp
int x2 = blockIdx.y * TILE_DIM + threadIdx.x; // ← block 行列互换，线程仍然按照线程的维度
int y2 = blockIdx.x * TILE_DIM + threadIdx.y;
```

理清这几个关键点之后，就可以得到完整的代码实现。

### 代码实现和结果

```cpp
#include <cuda_runtime.h>

// Step 1：定义 tile 大小
#define TILE_DIM 32
#define BLOCK_ROWS 32    // 对比实验改成 8

// in:  rows x cols  (row-major)
// out: cols x rows  (row-major), out[c * rows + r] = in[r * cols + c]
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    // Step 2: 声明 shared memory(防止 bank 冲突)
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = threadIdx.x + blockIdx.x * TILE_DIM;  // 读取 input 的列
    int y = threadIdx.y + blockIdx.y * TILE_DIM;  // 读取 input 的行

    // Step3: 合并读：按行把 input -> shared，且用条带循环覆盖 32 行
    #pragma unroll  // 编译优化指令，在编译阶段就把这个 for 循环展开 unroll 成多条重复语句，不要真的在运行时循环
    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
        int yy = y + i;
        if (x < cols && yy < rows) {
            tile[threadIdx.y + i][threadIdx.x] = input[yy * cols + x];
        }
    }

    // Step4: 确保线程同步
    __syncthreads();

    // 交换块坐标：写回 output 时实现转置后依然按行合并写
    int x2 = blockIdx.y * TILE_DIM + threadIdx.x; // output 的列（= input 的行）
    int y2 = blockIdx.x * TILE_DIM + threadIdx.y; // output 的行（= input 的列）

    // Step5: 合并写：从 shared 转置后按行写回 output（仍用条带循环）
    #pragma unroll
    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
        int yy2 = y2 + i;
        if (x2 < rows && yy2 < cols) {
            output[yy2 * rows + x2] = tile[threadIdx.x][threadIdx.y + i];   // rows 对应于 output 的列维度
        }
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(TILE_DIM, BLOCK_ROWS);
    dim3 blocksPerGrid((cols + TILE_DIM - 1) / TILE_DIM,
                       (rows + TILE_DIM - 1) / TILE_DIM);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```
![](https://pic2.zhimg.com/v2-42bf5d3c29e16ae81185892a9d0ee4dd_1440w.jpg)

耗时进步了约 1.4ms，排名进步的比较多。看了下评论区大佬还是比较多，值得再学习下...

### 思考

**如何进一步提高带宽？**

在第二题中我们已经有尝试 `(32,32)` 能进一步提高带宽和吞吐，但是这个设计理论上个还有个问题，调度不灵活！

这是由于 GPU 的每个 SM（Streaming Multiprocessor）中，最多调度 2048 个线程，如果用 32\*32 的 block，一个 SM 中就最多放 **2 个 block** ，甚至如果 kernel 里又需要很多寄存器或共享内存，就可能只能放 **1 个 block。一旦有线程在等待内存，SM 里没别的 warp 可调度，→ 吞吐下降。**

➡️ `(32,32)` 可能会导致一个 SM 里放不下几个 block，调度不灵活。  
  
如果我们对 block 再进行分块，改用 `(32,8)` 呢？此时每个 block = 256 线程，一个 SM 可同时放 **8 个 block（8×256=2048），当一个 warp 在等待内存时，调度器有更多 warp 可以切换。** 同时每个 block 占用的共享内存、寄存器也更少，更易达到高占用率。

➡️ `(32,8)` 相比 `(32,32)` 更能让 GPU 保持多车道并发运行而不是一个大块占满共用的道路。  
  
接下来的问题就是：那怎么用 `(32,8)` 的线程去覆盖 32×32 的共享内存块 tile？

➡️通过条带（strip）循环实现：

```cpp
int x = threadIdx.x + blockDim.x * TILE_DIM;  // 读取 input 的列，处理 output 的行
int y = threadIdx.y + blockDim.y * TILE_DIM;  // 读取 input 的行，处理 output 的列

for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
    int yy = y + i;
    if (x < cols && yy < rows) {
        tile[threadIdx.y + i][threadIdx.x] = in[yy * cols + x];
    }
}
```

最终按照 BLOCK\_ROWS 为 8 的实验结果如下：

![](https://pic3.zhimg.com/v2-aada545bbbc6d15577b7ad21328fbeb8_1440w.jpg)

试了几回合都是 2ms+。应该能说明在当前的实验环境（平台、GPU、编译器等等）下相差不大？没有理论上该体现的优势？可能需要 [Nsight Compute](https://zhida.zhihu.com/search?content_id=264110825&content_type=Article&match_order=1&q=Nsight+Compute&zhida_source=entity) 等工具来进一步分析。后面再看吧...  
  
另外，尝试了一下给 tile 去掉 padding：

```cpp
__shared__ float tile[TILE_DIM][TILE_DIM];
```
![](https://pica.zhimg.com/v2-ba910010d370c7e549af1dac88855474_1440w.jpg)

其耗时如预期，会更多一些。

还没有人送礼物，鼓励一下作者吧

发布于 2025-10-12 22:46・上海

赞同 24