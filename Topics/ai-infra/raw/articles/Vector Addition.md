---
title: Vector Addition
source: https://zcno7tebsuja.feishu.cn/wiki/Ji5owp6xWi9MxmkjGqHcrKDHnqb
tags:
  - AI-Infra
type: raw
topic: ai-infra
source_type: article
sub_area: foundation
compile_status: compiled
routing_confidence: 1.0
routing_reason: my_study/raw 迁移
migrated_from: ai-infra/算子/计算算子/Vector Addition.md
owner: topic:ai-infra
---
# Vector Addition

## Vector Addition

在 GPU 上对两个包含 32 位浮点数的向量进行逐元素相加。程序应接收两个长度相等的输入向量，并输出一个包含它们之和的输出向量。

```C++
#include <cuda_runtime.h>

__global__ void vector_add(const float* A, const float* B, float* C, int N)
{    
    // tid：当前线程所属的线程网格中全局线程 idx
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // stride: 共有多少个线程，控制每个线程的步长
    int stride = blockDim.x * gridDim.x;      
    
    // 控制每个线程在单次循环中能处理多少数据
    const int STEP = 32;
    
    // 控制每个线程每次循环都从哪些数据开始处理
    for (int base = tid * STEP; base < N; base += stride * STEP)
    {
        // valid：防止超过计算边界
        int valid = min(STEP, N - base);
        
        // #pragma unroll 完全展开内层循环
        // C[base+0]  = A[base+0]  + B[base+0];
        // C[base+1]  = A[base+1]  + B[base+1];
        // ...
        // C[base+31] = A[base+31] + B[base+31];
        #pragma unroll
        // 控制单次循环中，处理多少个数据
        for (int i = 0; i < STEP; ++i)
        {
            if (i < valid)
                C[base + i] = A[base + i] + B[base + i];
        }
    }
}
// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    // 每个线程块有多少个线程
    int threadsPerBlock = 256;
    // 线程网格有多少个线程块
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    
    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}

```

1. 代码解释：

   1. threadsPerBlock：每个线程块里面有多少个线程
   2. blocksPerGrid：线程网格中有多少个线程块，ceiling = （a + b - 1） / b，向上取整，防止末尾元素没有被计算到

<whiteboard token="P5iLwGf2ghjv8xb7OgtcizRMnce"></whiteboard>
