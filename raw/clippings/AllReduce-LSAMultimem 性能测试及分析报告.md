---
title: "AllReduce-LSA/Multimem 性能测试及分析报告"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/"
author:
  - "[[weicheng]]"
published:
created: 2026-08-24
description: "AllReduce-LSA/Multimem 性能测试及分析报告"
tags:
  - "clippings"
ingested: true
---
## 1\. 核心结论

- **8 B～16 KB：D0\_R2 最快。** 低时延 symmetric AGxLL\_R 路径胜出；8B 为 6.59 us，比 D0\_R0 的 12.91 us 缩短 48.95%。
- **32 KB～2 MB：D3 最快。** 标量 Multimem 避免显式遍历 8 个 peer；2 MB 为 15.89 us。
- **4 MB～64 MB：D0\_R2 + NCCL\_NVLS\_ENABLE=1 最快。** integrated symmetric planner 选择带 MC 的 multicast/multimem kernel；64 MB 为 254.9 us，较原 D0\_R2 缩短 37.70%，并快于 D4。
- **D2 没有形成性能优势。** 在本次 16 CTA × 512 thread × 8 rank 的 launch 形状下，向量完整主循环门槛恰为 8 MB；8 MB 以下主要落入 partial-predicate 路径，同时 66 registers/thread 压低 occupancy，因此全区间均未胜出。

## 2\. 测试目标与方法

### 2.1 测试目标

参数说明：

- D0：NCCL 源码内部；
- D1-D4：NCCL-tests 直接调写好的 kernel；
- R0：未注册 symmetric window；
- R2：注册 symmetric window；
- NCCL\_NVLS\_ENABLE：是否开启 multimem；

| 配置 | 运行参数 | 实现/定位 | 主要通信语义 |
| --- | --- | --- | --- |
| D0\_R0 | \-D 0 -R 0 | ncclAllReduce，常规 NCCL planner baseline | Ring LL reduce-scatter + all-gather |
| D0\_R2 | \-D 0 -R 2，NCCL\_NVLS\_ENABLE=0 | 仍调用 ncclAllReduce，但使用 symmetric registered window，使 NCCL integrated symmetric scheduler/cost model 可以选核 | 小消息 AGxLL\_R；32 KB 起 RSxLD\_AGxST |
| D0\_R2\_NVLS1 | \-D 0 -R 2，NCCL\_NVLS\_ENABLE=1 | 同一 NCCL integrated symmetric planner，开放 multicast/multimem candidates | 小消息 AGxLLMC\_R；32 KB 起 RSxLDMC\_AGxSTMC |
| D1 | \-D 1 -R 2 | allReduceLsaKernel\<float> | 标量 LSA，显式读 8 个 peer、软件求和、写 8 个 peer |
| D2 | \-D 2 -R 2 | allReduceLsaVectorizedKernel\<float> | float4 × 8 展开的向量 LSA |
| D3 | \-D 3 -R 2 | allReduceMultimemKernel\<float> | 标量 multimemLoadSum + multimemStore |
| D4 | \-D 4 -R 2 | allReduceMultimemVectorizedKernel\<float> | 128-bit 向量 Multimem + 展开循环 |

### 2.2 D1-D4 简要解释

|  | 标量 | 向量 |
| --- | --- | --- |
| LSA 显式 peer | D1 | D2 |
| Multimem 硬件规约 | D3 | D4 |

#### 2.2.1 D1-D4 共同流程

- rank 间 acquire barrier
- 每个线程处理自己负责的元素
- rank 间 release barrier

#### 2.2.2 D1

在 8 rank 下，每个被处理的 float 元素对应：

- 8 次 load
- 7 次加法
- 8 次 store

#### 2.2.3 D2

D2 把数据划分成四部分：

- 标量前缀
- 完整向量块
- 最后一个不完整向量块
- 标量尾部

#### 2.2.4 D3

对于一个元素，源码层面只有：

- 1 次 multimemLoadSum
- 1 次 multimemStore

其含义为：

- multimemLoadSum：从 multimem 映射对应的多个 backing memory 读取并完成 sum reduction。
- multimemStore：向 multimem 映射写入，使结果写到绑定的目标存储。

因此，D3 把 D1 中显式的：

- peer load -> 软件加法 -> peer store

换成了：

- multimem reduction load → multimem store

#### 2.2.5 D4

D4 和 D2 相同的是，也将数据分为四个部分，区别是每个部分都使用 multimem 操作。

### 2.3 测试方法

nccl-tests 仓库中，直接带对应参数及必要配置跑编译好的可执行文件。在正式测试之前，先 warm-up 5 次，正式测试 10 次，循环跑 5 轮，CTA 指定为 16 个，每个数据取 5 轮里最好的一次。

3\. 性能曲线

1. OOP 与 IP 的走势基本一致。
2. D0\_R2/NVLS=0 主导 8 B～16 KB，D3 主导 32 KB～2 MB，D0\_R2/NVLS=1 主导 4 MB～64 MB。

注：

- OOP（out-of-place）：sendbuffs 和 recvbuffs 是两份独立的缓冲区；
- IP（in-place）：sendbuffs 和 recvbuffs 复用同一份缓冲区；

![1786420248403-289.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786420248403-289.png?width=719&height=757&rev=1.1)

## 4\. 最终性能数据（每个 size 的五轮最短时间）

### 4.1 OOP 全量数据

| 数据量 | D0\_R0（us） | D0\_R2 / NVLS=0（us） | D0\_R2 / NVLS=1（us） | D1（us） | D2（us） | D3（us） | D4（us） | 最快配置 | 最快时间（us） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 B | 12.91 | 6.59 | 6.91 | 8.39 | 13.01 | 6.81 | 7.57 | **D0\_R2** | **6.59** |
| 16 B | 12.79 | 6.48 | 6.68 | 8.45 | 15.84 | 6.96 | 7.22 | **D0\_R2** | **6.48** |
| 32 B | 13.43 | 6.47 | 6.76 | 8.53 | 15.78 | 6.82 | 7.24 | **D0\_R2** | **6.47** |
| 64 B | 14.78 | 6.53 | 6.90 | 8.36 | 15.84 | 6.87 | 7.30 | **D0\_R2** | **6.53** |
| 128 B | 15.65 | 6.50 | 6.79 | 8.48 | 15.98 | 6.91 | 7.35 | **D0\_R2** | **6.50** |
| 256 B | 15.90 | 6.51 | 6.76 | 8.53 | 16.02 | 6.83 | 7.32 | **D0\_R2** | **6.51** |
| 512 B | 16.35 | 6.53 | 6.84 | 8.45 | 16.03 | 6.83 | 7.34 | **D0\_R2** | **6.53** |
| 1 KB | 16.42 | 6.54 | 6.77 | 8.51 | 22.09 | 6.90 | 7.51 | **D0\_R2** | **6.54** |
| 2 KB | 16.73 | 6.66 | 6.99 | 8.08 | 34.21 | 6.98 | 7.41 | **D0\_R2** | **6.66** |
| 4 KB | 16.69 | 6.89 | 7.16 | 8.23 | 46.78 | 7.10 | 7.62 | **D0\_R2** | **6.89** |
| 8 KB | 16.95 | 6.92 | 7.36 | 8.56 | 46.62 | 7.19 | 7.75 | **D0\_R2** | **6.92** |
| **16 KB** | 17.70 | **7.13** | 7.51 | 8.77 | 47.13 | 7.26 | 7.77 | **D0\_R2** | **7.13** |
| **32 KB** | 19.02 | **11.66** | 8.27 | 9.00 | 49.62 | 7.32 | 8.11 | **D3** | **7.32** |
| 64 KB | 19.21 | 11.94 | 8.42 | 9.30 | 54.67 | 7.33 | 8.83 | **D3** | **7.33** |
| 128 KB | 19.46 | 12.14 | 8.51 | 9.62 | 54.83 | 7.43 | 9.08 | **D3** | **7.43** |
| 256 KB | 19.68 | 13.81 | 9.16 | 9.91 | 55.92 | 7.92 | 9.38 | **D3** | **7.92** |
| 512 KB | 20.11 | 19.02 | 10.34 | 11.78 | 56.18 | 9.15 | 9.69 | **D3** | **9.15** |
| 1 MB | 26.03 | 21.01 | 13.14 | 15.24 | 56.83 | 11.39 | 11.45 | **D3** | **11.39** |
| 2 MB | 33.81 | 25.14 | 18.00 | 22.15 | 58.72 | 15.89 | 16.35 | **D3** | **15.89** |
| 4 MB | 49.98 | 37.78 | 24.56 | 35.22 | 71.76 | 24.71 | 27.55 | **D0\_R2\_NVLS1** | **24.56** |
| 8 MB | 75.97 | 65.39 | 39.85 | 61.77 | 105.35 | 42.42 | 44.23 | **D0\_R2\_NVLS1** | **39.85** |
| 16 MB | 114.00 | 113.07 | 70.65 | 115.48 | 168.78 | 88.42 | 82.28 | **D0\_R2\_NVLS1** | **70.65** |
| 32 MB | 207.27 | 212.23 | 133.17 | 230.91 | 315.65 | 174.71 | 142.93 | **D0\_R2\_NVLS1** | **133.17** |
| 64 MB | 362.86 | 409.25 | 254.97 | 457.07 | 594.67 | 342.36 | 266.19 | **D0\_R2\_NVLS1** | **254.97** |

### 4.2 IP 全量数据

| 数据量 | D0\_R0（us） | D0\_R2 / NVLS=0（us） | D0\_R2 / NVLS=1（us） | D1（us） | D2（us） | D3（us） | D4（us） | 最快配置 | 最快时间（us） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 B | 12.79 | 6.57 | 6.84 | 8.27 | 12.76 | 6.91 | 7.42 | **D0\_R2** | **6.57** |
| 16 B | 12.76 | 6.66 | 6.72 | 8.34 | 15.57 | 7.01 | 7.16 | **D0\_R2** | **6.66** |
| 32 B | 13.31 | 6.53 | 6.77 | 8.31 | 15.53 | 6.88 | 7.18 | **D0\_R2** | **6.53** |
| 64 B | 14.60 | 6.49 | 6.89 | 8.24 | 15.54 | 6.81 | 7.15 | **D0\_R2** | **6.49** |
| 128 B | 15.30 | 6.47 | 6.72 | 8.36 | 15.67 | 6.86 | 7.22 | **D0\_R2** | **6.47** |
| 256 B | 15.38 | 6.51 | 6.74 | 8.30 | 15.73 | 6.91 | 7.24 | **D0\_R2** | **6.51** |
| 512 B | 15.59 | 6.47 | 6.87 | 8.32 | 15.91 | 6.93 | 7.21 | **D0\_R2** | **6.47** |
| 1 KB | 15.68 | 6.51 | 6.80 | 8.42 | 21.94 | 6.80 | 7.45 | **D0\_R2** | **6.51** |
| 2 KB | 15.91 | 6.59 | 6.90 | 8.44 | 34.13 | 6.92 | 7.49 | **D0\_R2** | **6.59** |
| 4 KB | 16.13 | 6.78 | 7.09 | 8.45 | 46.69 | 6.99 | 7.57 | **D0\_R2** | **6.78** |
| 8 KB | 16.40 | 6.83 | 7.33 | 8.70 | 46.74 | 7.16 | 7.75 | **D0\_R2** | **6.83** |
| 16 KB | 16.97 | **7.01** | **7.39** | 8.91 | 47.48 | 7.25 | 7.78 | **D0\_R2** | **7.01** |
| 32 KB | 18.35 | **11.03** | **8.63** | 9.07 | 50.06 | 7.37 | 8.01 | **D3** | **7.37** |
| 64 KB | 18.56 | 11.43 | 8.07 | 9.16 | 54.89 | 7.30 | 8.88 | **D3** | **7.30** |
| 128 KB | 18.71 | 11.65 | 8.43 | 9.38 | 55.03 | 7.38 | 9.05 | **D3** | **7.38** |
| 256 KB | 18.94 | 13.09 | 8.93 | 9.77 | 56.28 | 7.88 | 9.40 | **D3** | **7.88** |
| 512 KB | 19.36 | 17.89 | 10.27 | 11.82 | 56.40 | 9.13 | 9.79 | **D3** | **9.13** |
| 1 MB | 24.39 | 19.83 | 12.58 | 14.96 | 57.18 | 11.39 | 11.48 | **D3** | **11.39** |
| 2 MB | 33.48 | 24.06 | 17.15 | 21.57 | 59.33 | 15.83 | 16.63 | **D3** | **15.83** |
| 4 MB | 49.56 | 38.29 | 24.01 | 34.50 | 72.19 | 24.77 | 28.00 | **D0\_R2\_NVLS1** | **24.01** |
| 8 MB | 75.07 | 64.84 | 39.91 | 60.16 | 104.90 | 42.40 | 44.74 | **D0\_R2\_NVLS1** | **39.91** |
| 16 MB | 112.61 | 113.17 | 70.46 | 110.70 | 168.51 | 77.42 | 82.32 | **D0\_R2\_NVLS1** | **70.46** |
| 32 MB | 208.49 | 211.48 | 132.55 | 211.70 | 288.86 | 147.30 | 143.07 | **D0\_R2\_NVLS1** | **132.55** |
| 64 MB | 360.69 | 409.45 | 254.46 | 439.86 | 578.96 | 333.15 | 266.20 | **D0\_R2\_NVLS1** | **254.46** |

## 5\. D0\_R0 与 D0\_R2：NCCL integrated symmetric 选核机制

![1786420728983-142.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786420728983-142.png?width=657&height=356&rev=1.1)

### 5.1 两者的本质区别

D0\_R0 与 D0\_R2 都从 nccl-tests 调用 ncclAllReduce。区别不在 API，而在缓冲区注册与内部可选计划：R0 走常规注册/规划条件；R2 提供 symmetric registered window。

### 5.2 D0 都执行了哪些 kernel

#### D0\_R0

轻量 TUNING trace 确认：D0\_R0 没有进入 symmetric kernel，全程选择传统 NCCL Ring 算法。

| 数据量 | 实际 kernel | channels |
| --- | --- | --- |
| 8B–32KB | ncclDevKernel\_AllReduce\_Sum\_f32\_RING\_LL | 1 |
| 64KB | ncclDevKernel\_AllReduce\_Sum\_f32\_RING\_LL | 2 |
| 128KB | ncclDevKernel\_AllReduce\_Sum\_f32\_RING\_LL | 4 |
| 256KB | ncclDevKernel\_AllReduce\_Sum\_f32\_RING\_LL | 8 |
| 512KB | ncclDevKernel\_AllReduce\_Sum\_f32\_RING\_LL | 16 |
| 1–2MB | ncclDevKernel\_AllReduce\_Sum\_f32\_RING\_LL | 24 |
| 4–32MB | ncclDevKernel\_AllReduce\_Sum\_f32\_RING\_LL128 | 24 |
| 64MB | ncclDevKernel\_AllReduce\_Sum\_f32\_RING\_SIMPLE | 24 |

#### D0\_R2 NVLS = 0

轻量 TUNING trace 确认：数据量从 16KB 上涨到 32KB 时，会切换 Kernel；

| 数据量 | 实际 symmetric kernel | channels |
| --- | --- | --- |
| 8 B～1 KB | ncclSymkDevKernel\_AllReduce\_AGxLL\_R\_sum\_f32 | 1 |
| 2 KB | ncclSymkDevKernel\_AllReduce\_AGxLL\_R\_sum\_f32 | 2 |
| 4 KB～8 KB | ncclSymkDevKernel\_AllReduce\_AGxLL\_R\_sum\_f32 | 4 |
| **16 KB** | **ncclSymkDevKernel\_AllReduce\_AGxLL\_R\_sum\_f32** | **6** |
| **32 KB～64 KB** | **ncclSymkDevKernel\_AllReduce\_RSxLD\_AGxST\_sum\_f32** | **2** |
| 128 KB | ncclSymkDevKernel\_AllReduce\_RSxLD\_AGxST\_sum\_f32 | 4 |
| 256 KB | ncclSymkDevKernel\_AllReduce\_RSxLD\_AGxST\_sum\_f32 | 5 |
| 512 KB | ncclSymkDevKernel\_AllReduce\_RSxLD\_AGxST\_sum\_f32 | 6 |
| 1 MB～64 MB | ncclSymkDevKernel\_AllReduce\_RSxLD\_AGxST\_sum\_f32 | 7 |

因此 16 KB 到 32 KB 的时延跳变不是随机噪声，而是从低固定延迟、高复制流量的 AGxLL\_R 切换到较高固定延迟、低总流量的 RSxLD\_AGxST。

#### D0\_R2 NVLS = 1

轻量 TUNING trace 确认：数据量从 16KB 上涨到 32KB 时，会切换 kernel；

| 数据量 | 实际 symmetric kernel | channels |
| --- | --- | --- |
| 8 B～1 KB | ncclSymkDevKernel\_AllReduce\_AGxLLMC\_R\_sum\_f32 | 1 |
| 2 KB | ncclSymkDevKernel\_AllReduce\_AGxLLMC\_R\_sum\_f32 | 2 |
| 4 KB～8 KB | ncclSymkDevKernel\_AllReduce\_AGxLLMC\_R\_sum\_f32 | 4 |
| **16 KB** | **ncclSymkDevKernel\_AllReduce\_AGxLLMC\_R\_sum\_f32** | **6** |
| **32 KB～2 MB** | **ncclSymkDevKernel\_AllReduce\_RSxLDMC\_AGxSTMC\_sum\_f32** | **1** |
| 4 MB～64 MB | ncclSymkDevKernel\_AllReduce\_RSxLDMC\_AGxSTMC\_sum\_f32 | 2 |

小消息开启 MC 后固定成本略增，因此 8 B～16 KB 仍由原 D0\_R2/NVLS = 0 胜出。32 KB 后 RSxLDMC\_AGxSTMC 明显降低 integrated symmetric 路径的中大消息时间；4 MB 起成为七组配置中 OOP/IP 的共同最优。

### 5.3 “最优 kernel”是如何预估的

#### 5.3.1 整体步骤

1. 根据 collective 类型、数据类型、规约操作、内存注册状态、NVLS 能力等条件，筛出当前可用的 symmetric Kernel。
2. 对每个候选 Kernel 建立性能模型。
3. 根据消息量估算每个候选 Kernel 的处理时间。
4. 为每个候选 Kernel 选择一个模型 CTA 数量。
5. 对估算时间增加 CTA 资源占用惩罚，得到最终评分。
6. 选择最终评分最低的 Kernel。
7. scheduler 再根据消息切分情况确定实际启动的 channel/CTA 数量。

总体选择公式是：

![1786506784312-809.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786506784312-809.png?width=270&height=36&rev=1.1)

其中：

![1786506812750-892.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786506812750-892.png?width=247&height=35&rev=1.1)

![1786506834272-750.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786506834272-750.png?width=407&height=144&rev=1.1)

Kernel 选择的直接依据不是消息量阈值，而是最终评分。

#### 5.3.2 确定候选 Kernel

评分之前，NCCL 会先确定哪些 Kernel 有资格参与比较，不能运行的 Kernel 不会进入 cost model。

AllReduce 的 symmetric 候选主要包括：

1. ```
	AllReduce_AGxLL_R
	```
2. ```
	AllReduce_AGxLLMC_R
	```
3. ```
	AllReduce_RSxTmaLD_AGxTmaST
	```
4. ```
	AllReduce_RSxLD_AGxST
	```
5. ```
	AllReduce_RSxLDMC_AGxSTMC
	```

其中：

- MC 表示使用 Multimem 相关路径；
- LDMC/STM C表示 Multimem Load/Store；
- R 表示最终规约；
- RS+AG 表示 Reduce Scatter 和 All Gather 两个阶段。

候选条件：

1. 对称注册：
	- send 和 recv 均完成 symmetric registration：LL 类和 RS+AG 类均可参与；
		- 未全部完成 symmetric registration：只允许 LL 类 Kernel；
2. NCCL\_NVLS\_ENABLE=1：
	- NVLS 初始化成功后，Multimem 候选（2 & 5）可以参与比较；

#### 5.3.3 模型输入消息量

NCCL 传给 cost model 的消息量不一定等于用户传入的原始字节数，按照 symmetric cell 进行对齐，再进行一系列处理后，可以理解为：

| 用户消息量 | 模型使用的消息量 |
| --- | --- |
| 8 B | 1 KB |
| 512 B | 1 KB |
| 1 KB | 1 KB |
| 16 KB | 16 KB |
| 32 KB | 32 KB |

#### 5.3.4 Kernel 模型时间

对于每个候选 Kernel，NCCL 会计算：

其中：

![1786514719074-441.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786514719074-441.png?width=328&height=82&rev=1.1)

根据源码，上述公式可以理解为：

![1786514897590-282.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786514897590-282.png?width=370&height=46&rev=1.1)

其中：

因此，模型时间由四个主要部分决定：

1. 基础延迟 baseLat；
2. 等效处理量 busBytes；
3. 有效带宽 effectiveBw；
4. 模型 CTA 数量 B。

**1\. 基础延迟 baseLat**

基础延迟代表不随消息量线性增长的固定成本。

| Kernel类型 | baseLat |
| --- | --- |
| LL 类 | 4.5 us |
| RS+AG 类 | 7.8 us |

因此，LL 类 Kernel 在小消息阶段具有约3.3 μs的固定延迟优势。

**2\. 等效处理量 busBytes**

busBytes 不是实际物理链路计数器测出的字节数，而是 cost model 用于表示不同 Kernel 工作复杂度的等效数据量。

它由以下因素决定：

- 消息量 N；
- rank 数量；
- Kernel 算法结构；
- 是否使用 Multimem；
- 源码中的经验修正系数。

本次为 8 rank AllReduce。

| Kernel | 8-rank下的busBytes | busMultiplier |
| --- | --- | --- |
| AGxLL\_R | 72N | 1 |
| AGxLLMC\_R | 72N | 1.1 |
| RSxLD\_AGxST | 1.75N | 1 |
| RSxLDMC\_AGxSTMC | 1.125N | 8 |

这解释了模型曲线的基本形状：

- LL 基础延迟低，但 busBytes 增长快；
- RS+AG 基础延迟高，但 busBytes 增长慢；
- 消息量增大后，RS+AG 会逐渐反超 LL。

**3\. 有效带宽 effectiveBw**

有效带宽由以下三项决定：

其中：

![1786515564609-163.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786515564609-163.png?width=267&height=89&rev=1.1)

但有效带宽不能无限随 CTA 数量增长，因此还要受到峰值限制：

直观上：

- CTA数量少时，有效带宽近似随 CTA 数量增加；
- 接近峰值后，增加 CTA 带来的收益逐渐减小；
- 饱和后，有效带宽趋近 peakBw。

| Kernel 类型 | 单 CTA 经验带宽 | 模型峰值 |
| --- | --- | --- |
| LL/LLMC | 65 GB/s | 320 GB/s |
| 普通 RS+AG | 65 GB/s | 320 GB/s |
| Multimem RS+AG | 65 GB/s | 480 GB/s |

这些都是NCCL源码里的经验参数，不是每次 collective 开始前动态测速得到的。

**4\. CTA 数量 B**

1. 先计算最大 CTA 下的时间；
2. 搜索接近峰值性能的最少 CTA 数。

#### 5.3.5 本次 Kernel 切换

**NVLS 关闭**

候选 Kernel 包括：

1. AllReduce\_AGxLL\_R
2. AllReduce\_RSxLD\_AGxST

| 消息量 | Kernel | 模型预估时间（us） | 实测时间（us） | 模型预估 kBlocks | 最终评分 | 实际 nchannels |
| --- | --- | --- | --- | --- | --- | --- |
| 16 KB | AGxLL\_R | ≈7.09 | 7.13 | 7 | ≈8.34 | 6 |
| 16 KB | RSxLD\_AGxST | ≈8.24 | 未运行 | 1 | ≈8.45 | 未运行 |
| 32 KB | AGxLL\_R | ≈10.54 | 未运行 | 7 | ≈12.38 | 未运行 |
| 32 KB | RSxLD\_AGxST | ≈8.24 | **11.66** | 2 | ≈8.66 | 2 |

**NVLS 开启**

候选 Kernel 包括：

1. ```
	AllReduce_AGxLLMC_R
	```
2. ```
	AllReduce_RSxLDMC_AGxSTMC
	```

| 消息量 | Kernel | 模型预估时间（us） | 实测时间（us） | 模型kBlocks | 最终评分 | 实际 nchannels |
| --- | --- | --- | --- | --- | --- | --- |
| 16 KB | AGxLLMC\_R | ≈7.13 | 7.51 | 6 | ≈8.20 | 6 |
| 16 KB | RSxLDMC\_AGxSTMC | ≈8.12 | 未运行 | 1 | ≈8.33 | 未运行 |
| 32 KB | AGxLLMC\_R | ≈10.61 | 未运行 | 6 | ≈12.21 | 未运行 |
| 32 KB | RSxLDMC\_AGxSTMC | ≈8.13 | 8.27 | 1 | ≈8.34 | 1 |

### 5.4 Kernel 理论耗时 vs 实测耗时

#### 5.4.1 结论

1. 整体趋势基本相同；
2. 16KB vs 32KB 拐点近似；

注：理论延迟仅根据基础延迟 baseLat 和 busBytes 估算带宽得到的数据，没有考虑：

- Kernel launch 开销
- rank 之间到达时间差
- CTA 初始化和退出
- barrier、epoch 切换和同步等待
- LLA2A session 初始化
- multicast memory 操作的实际等待
- 指令执行与循环控制开销
- 数据对齐和尾部处理
- GPU 时钟与系统噪声
- nccl-tests 计时边界中的其他固定成本

![1786518990856-730.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786518990856-730.png?width=648&height=334&rev=1.1)

![1786420728983-142.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786420728983-142.png?width=657&height=356&rev=1.1)

#### 5.4.2 关键数据对比

**NVLS 关闭**

<table><tbody><tr><th>数据量</th><th>Kernel</th><th>理论耗时（us）</th><th>实测耗时（us）</th></tr><tr><td colspan="1">8B</td><td>AGxLL_R</td><td>4.81</td><td>6.59</td></tr><tr><td colspan="1">16KB</td><td>AGxLL_R</td><td>7.09</td><td>7.13</td></tr><tr><td colspan="1" rowspan="1">32KB</td><td>RSxLD_AGxST</td><td>8.24</td><td>11.66</td></tr><tr><td colspan="1">2MB</td><td>RSxLD_AGxST</td><td>17.74</td><td>25.14</td></tr><tr><td colspan="1">64MB</td><td>RSxLD_AGxST</td><td>356.94</td><td>409.25</td></tr></tbody></table>

**NVLS 开启**

<table><tbody><tr><th>数据量</th><th>Kernel</th><th>理论耗时（us）</th><th>实测耗时（us）</th></tr><tr><td colspan="1">8B</td><td>AGxLLMC_R</td><td>4.81</td><td>6.91</td></tr><tr><td colspan="1">16KB</td><td>AGxLLMC_R</td><td>7.13</td><td>7.51</td></tr><tr><td colspan="1" rowspan="1">32KB</td><td>RSxLDMC_AGxSTMC</td><td>8.13</td><td>8.27</td></tr><tr><td colspan="1">2MB</td><td>RSxLDMC_AGxSTMC</td><td>11.68</td><td>18.00</td></tr><tr><td colspan="1">64MB</td><td>RSxLDMC_AGxSTMC</td><td>153.29</td><td>254.97</td></tr></tbody></table>

#### 5.4.3 曲线总结

把 x 轴（数据量）等分后，可以得到如下曲线，该曲线可以近似表示为：

![1786522696373-599.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786522696373-599.png?width=133&height=56&rev=1.1)

其中：

![1786522727658-324.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786522727658-324.png?width=209&height=97&rev=1.1)

![1786522653282-496.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786522653282-496.png?width=788&height=247&rev=1.1)

### 5.5 补测数据

**补测说明** ：

在 D0\_R0 中，可以指定以下两个参数来跑指定算法和协议：

- NCCL\_ALGO=Ring
- NCCL\_PROTO=Simple

**现象** ：

1. 使用 Ring\_LL 在数据量 <= 16 MB 时，延迟都会低于使用 Ring\_Simple，在数据量 > 16 MB 时，Ring\_Simple 的延迟会低于 Ring\_LL。

**推论** ：

1. 在不强制指定协议时，NCCL 在小数据量会内部优选使用 LL 协议，说明 LL 在小数据量有优势。
2. 延迟拐点基本在 16 MB ~ 32 MB。

![1786600162306-710.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786600162306-710.png?width=873&height=407&rev=1.1)

| 数据量 | Ring\_Simple（us） | Ring\_LL（us） |
| --- | --- | --- |
| 8 B | 46.90 | 12.91 |
| 16 B | 46.05 | 12.79 |
| 32 B | 46.88 | 13.43 |
| 64 B | 48.50 | 14.78 |
| 128 B | 50.44 | 15.65 |
| 256 B | 50.87 | 15.90 |
| 512 B | 51.00 | 16.35 |
| 1 KB | 51.20 | 16.42 |
| 2 KB | 51.49 | 16.73 |
| 4 KB | 51.50 | 16.69 |
| 8 KB | 52.14 | 16.95 |
| 16 KB | 54.27 | 17.70 |
| 32 KB | 60.77 | 19.02 |
| 64 KB | 62.40 | 19.21 |
| 128 KB | 64.59 | 19.46 |
| 256 KB | 66.69 | 19.68 |
| 512 KB | 67.63 | 20.11 |
| 1 MB | 70.95 | 26.03 |
| 2 MB | 70.78 | 33.81 |
| 4 MB | 83.43 | 49.98 |
| 8 MB | 106.46 | 75.97 |
| **16 MB** | **132.75** | **114.00** |
| **32 MB** | **198.78** | **207.27** |
| 64 MB | 364.10 | 362.86 |

## 6\. D1-D4 kernel 打点分析

### 6.1 结论

1. kernel 打点对 kernel 耗时的影响基本控制在 10us 内；
2. D1-D4 刚进 kernel 执行同步（bar.sync()）的耗时基本在 10us 左右，要退出 kernel 前的同步（bar.sync()）在数据量 <= 2MB 时，基本控制在 2-5 us，数据量 > 2MB 时，会逐步上涨，但不会成为 kernel 耗时的主要瓶颈；
3. D1-D4 在第一次同步的耗时基本一样，不会随着数据量增大而增大；第二次同步的耗时（除 D2 外）也基本一致，仅在数据量 >= 2MB 时，会增加同步时间，但不会成为主要的耗时占比；
4. D1-D2 随着数据量的增加，主要耗时在 Load\_Reduce，且 D2 仅在数据量 >= 8MB 时，才会启用向量化；
5. D3-D4 随着数据量的增加，主要耗时在 Store，且 D3 仅在数据量 >= 8MB 时，才会启用向量化；

注：目前打点方式不能准确体现 kernel 内部各阶段的耗时，主要是分析随着数据量增加， kernel 内部各个阶段的耗时 **变化趋势** ，故上述结论并不完全正确。

![1786433989335-809.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786433989335-809.png?width=659&height=310&rev=1.1)

| 数据量 | D1 | D2 | D3 | D4 |
| --- | --- | --- | --- | --- |
| 8 B | 8.39→15.78（+7.39） | 13.01→18.98（+5.97） | 6.81→12.44（+5.63） | 7.57→12.93（+5.36） |
| 16 B | 8.45→15.41（+6.96） | 15.84→19.16（+3.32） | 6.96→15.08（+8.12） | 7.22→11.04（+3.82） |
| 32 B | 8.53→16.33（+7.80） | 15.78→20.01（+4.23） | 6.82→13.14（+6.32） | 7.24→11.46（+4.22） |
| 64 B | 8.36→13.80（+5.44） | 15.84→21.93（+6.09） | 6.87→12.35（+5.48） | 7.30→15.65（+8.35） |
| 128 B | 8.48→15.95（+7.47） | 15.98→20.78（+4.80） | 6.91→13.00（+6.09） | 7.35→12.43（+5.08） |
| 256 B | 8.53→14.24（+5.71） | 16.02→19.78（+3.76） | 6.83→13.92（+7.09） | 7.32→12.04（+4.72） |
| 512 B | 8.45→14.50（+6.05） | 16.03→20.62（+4.59） | 6.83→16.84（+10.01） | 7.34→13.65（+6.31） |
| 1 KB | 8.51→14.62（+6.11） | 22.09→28.23（+6.14） | 6.90→15.09（+8.19） | 7.51→10.70（+3.19） |
| 2 KB | 8.08→15.00（+6.92） | 34.21→34.91（+0.70） | 6.98→13.97（+6.99） | 7.41→11.95（+4.54） |
| 4 KB | 8.23→16.54（+8.31） | 46.78→46.41（−0.37） | 7.10→11.69（+4.59） | 7.62→13.40（+5.78） |
| 8 KB | 8.56→16.76（+8.20） | 46.62→46.21（−0.41） | 7.19→12.05（+4.86） | 7.75→14.10（+6.35） |
| 16 KB | 8.77→16.34（+7.57） | 47.13→47.17（+0.04） | 7.26→12.85（+5.59） | 7.77→12.29（+4.52） |
| 32 KB | 9.00→15.88（+6.88） | 49.62→52.29（+2.67） | 7.32→11.60（+4.28） | 8.11→14.61（+6.50） |
| 64 KB | 9.30→15.57（+6.27） | 54.67→55.57（+0.90） | 7.33→13.68（+6.35） | 8.83→13.81（+4.98） |
| 128 KB | 9.62→14.73（+5.11） | 54.83→56.81（+1.98） | 7.43→15.62（+8.19） | 9.08→15.33（+6.25） |
| 256 KB | 9.91→17.60（+7.69） | 55.92→53.98（−1.94） | 7.92→13.66（+5.74） | 9.38→15.50（+6.12） |
| 512 KB | 11.78→18.68（+6.90） | 56.18→54.40（−1.78） | 9.15→16.98（+7.83） | 9.69→14.26（+4.57） |
| 1 MB | 15.24→24.97（+9.73） | 56.83→56.36（−0.47） | 11.39→17.28（+5.89） | 11.45→17.93（+6.48） |
| 2 MB | 22.15→29.21（+7.06） | 58.72→59.71（+0.99） | 15.89→23.54（+7.65） | 16.35→22.81（+6.46） |
| 4 MB | 35.22→41.60（+6.38） | 71.76→71.10（−0.66） | 24.71→31.12（+6.41） | 27.55→33.62（+6.07） |
| 8 MB | 61.77→68.98（+7.21） | 105.35→94.21（−11.14） | 42.42→51.00（+8.58） | 44.23→56.47（+12.24） |
| 16 MB | 115.48→117.97（+2.49） | 168.78→141.08（−27.70） | 88.42→99.57（+11.15） | 82.28→87.37（+5.09） |
| 32 MB | 230.91→238.03（+7.12） | 315.65→248.14（−67.51） | 174.71→183.54（+8.83） | 142.93→145.04（+2.11） |
| 64 MB | 457.07→459.28（+2.21） | 594.67→442.85（−151.82） | 342.36→356.38（+14.02） | 266.19→268.52（+2.33） |

### 6.2 数据展示

#### D1

| 数据量 | Acquire | Load+Reduce | Store | Release | Kernel total |
| --- | --- | --- | --- | --- | --- |
| 8B | 11.12 | 1.19 | 0.28 | 4.64 | 15.78 |
| 16B | 10.79 | 1.18 | 0.28 | 4.57 | 15.41 |
| 32B | 11.78 | 1.18 | 0.27 | 4.65 | 16.33 |
| 64B | 9.09 | 1.18 | 0.28 | 4.69 | 13.80 |
| 128B | 11.32 | 1.21 | 0.27 | 4.64 | 15.95 |
| 256B | 9.51 | 1.11 | 0.24 | 4.71 | 14.24 |
| 512B | 9.84 | 1.12 | 0.24 | 4.67 | 14.50 |
| 1KB | 9.84 | 1.10 | 0.26 | 4.76 | 14.62 |
| 2KB | 10.18 | 1.14 | 0.30 | 4.76 | 15.00 |
| 4KB | 11.56 | 1.14 | 0.34 | 4.84 | 16.54 |
| 8KB | 11.76 | 1.15 | 0.34 | 4.68 | 16.76 |
| 16KB | 11.37 | 1.15 | 0.37 | 3.34 | 16.34 |
| 32KB | 10.80 | 1.16 | 0.34 | 3.40 | 15.88 |
| 64KB | 10.34 | 1.18 | 0.33 | 3.63 | 15.57 |
| 128KB | 9.40 | 1.36 | 0.32 | 3.67 | 14.73 |
| 256KB | 11.82 | 1.59 | 0.29 | 4.04 | 17.60 |
| 512KB | 10.76 | 3.35 | 0.46 | 4.41 | 18.68 |
| 1MB | 13.81 | 6.32 | 0.76 | 4.65 | 24.97 |
| 2MB | 11.45 | 11.82 | 1.35 | 5.05 | 29.21 |
| 4MB | 10.57 | 23.18 | 2.52 | 6.00 | 41.60 |
| 8MB | 12.12 | 45.11 | 4.84 | 6.67 | 68.98 |
| 16MB | 9.57 | 88.52 | 9.39 | 8.93 | 117.97 |
| 32MB | 9.88 | **193.91** | 18.59 | 12.97 | 238.03 |
| 64MB | 10.39 | **384.58** | 36.69 | 16.65 | 459.28 |

#### D1

可以看到几个现象：

1. kernel 内部打点计时并没有对测试结果产生较大影响；
2. 第一次 bar 同步时间基本在 1.2 us - 1.6 us，不会随数据量增大而增大；
3. 第二次 bar 同步时间基线在 2.9 us 左右，会随着数据量增大而增大，但不会成为整个 kernel 耗时的主导时间；
4. 大概在 1MB 左右，kernel 内部耗时由 **同步时间主导** 变为 **计算/通信时间主导** 。

#### D2

| 数据量 | Acquire | Full L | Full S | Partial L | Partial S | Tail L/S | Release | Kernel total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8B | 9.86 | 0 | 0 | 2.38 | 1.68 | 1.14/0.27 | 4.47 | 18.98 |
| 16B | 7.52 | 0 | 0 | 7.72 | 1.66 | 0/0 | 7.03 | 19.16 |
| 32B | 8.21 | 0 | 0 | 7.71 | 1.67 | 0/0 | 7.10 | 20.01 |
| 64B | 10.12 | 0 | 0 | 7.75 | 1.68 | 0/0 | 7.16 | 21.93 |
| 128B | 8.83 | 0 | 0 | 7.83 | 1.68 | 0/0 | 7.30 | 20.78 |
| 256B | 7.83 | 0 | 0 | 7.87 | 1.66 | 0/0 | 7.30 | 19.78 |
| 512B | 8.57 | 0 | 0 | 7.95 | 1.67 | 0/0 | 7.40 | 20.62 |
| 1KB | 10.46 | 0 | 0 | 13.67 | 1.67 | 0/0 | 13.20 | 28.23 |
| 2KB | 11.18 | 0 | 0 | 19.61 | 1.68 | 0/0 | 19.07 | 34.91 |
| 4KB | 10.72 | 0 | 0 | 31.61 | 1.67 | 0/0 | 31.16 | 46.41 |
| 8KB | 9.97 | 0 | 0 | 31.52 | 1.67 | 0/0 | 31.60 | 46.21 |
| 16KB | 10.01 | 0 | 0 | 31.54 | 1.84 | 0/0 | 32.59 | 47.17 |
| 32KB | 12.78 | 0 | 0 | 31.54 | 3.91 | 0/0 | 34.88 | 52.29 |
| 64KB | 11.22 | 0 | 0 | 31.56 | 8.60 | 0/0 | 39.76 | 55.57 |
| 128KB | 11.97 | 0 | 0 | 31.91 | 9.45 | 0/0 | 40.30 | 56.81 |
| 256KB | 9.05 | 0 | 0 | 32.19 | 9.40 | 0/0 | 40.25 | 53.98 |
| 512KB | 9.23 | 0 | 0 | 32.86 | 9.50 | 0/0 | 4.38 | 54.40 |
| 1MB | 10.41 | 0 | 0 | 33.20 | 9.51 | 0/0 | 4.55 | 56.36 |
| 2MB | 10.78 | 0 | 0 | 35.32 | 9.04 | 0/0 | 7.35 | 59.71 |
| 4MB | 10.25 | 0 | 0 | 50.84 | 9.62 | 0/0 | 19.71 | 71.10 |
| 8MB | 9.50 | 65.53 | 20.22 | 8.22 | 2.42 | 0/0 | 38.58 | 94.21 |
| 16MB | 6.87 | 111.23 | 25.84 | 4.47 | 2.03 | 0/0 | 44.38 | 141.08 |
| 32MB | 9.28 | **214.54** | 23.46 | 2.11 | 1.28 | 0/0 | 54.38 | 248.14 |
| 64MB | 9.48 | **404.10** | 33.09 | 2.77 | 1.47 | 0/0 | 69.21 | 442.85 |

#### D3

| 数据量 | Acquire | Load+Reduce | Store | Release | Kernel total |
| --- | --- | --- | --- | --- | --- |
| 8B | 9.16 | 0.00 | 0.87 | 2.90 | 12.44 |
| 16B | 11.76 | 0.01 | 0.87 | 2.90 | 15.08 |
| 32B | 9.88 | 0.01 | 0.87 | 2.92 | 13.14 |
| 64B | 9.04 | 0.01 | 0.88 | 2.94 | 12.35 |
| 128B | 9.62 | 0.00 | 0.89 | 2.96 | 13.00 |
| 256B | 10.53 | 0.01 | 0.91 | 2.92 | 13.92 |
| 512B | 13.43 | 0.00 | 0.91 | 2.98 | 16.84 |
| 1KB | 11.71 | 0.01 | 0.91 | 2.93 | 15.09 |
| 2KB | 10.58 | 0.01 | 0.96 | 2.98 | 13.97 |
| 4KB | 8.27 | 0.01 | 0.96 | 3.00 | 11.69 |
| 8KB | 8.64 | 0.01 | 0.99 | 2.98 | 12.05 |
| 16KB | 9.31 | 0.02 | 0.99 | 2.12 | 12.85 |
| 32KB | 8.11 | 0.02 | 1.00 | 2.11 | 11.60 |
| 64KB | 10.17 | 0.02 | 1.03 | 2.10 | 13.68 |
| 128KB | 11.93 | 0.03 | 1.15 | 2.19 | 15.62 |
| 256KB | 9.52 | 0.03 | 1.50 | 2.60 | 13.66 |
| 512KB | 11.37 | 0.04 | 2.70 | 3.02 | 16.98 |
| 1MB | 9.43 | 0.05 | 4.68 | 3.00 | 17.28 |
| 2MB | 11.03 | 0.08 | 8.82 | 3.32 | 23.54 |
| 4MB | 9.65 | 0.15 | 17.11 | 3.55 | 31.12 |
| 8MB | 11.53 | 0.24 | 33.53 | 4.64 | 51.00 |
| 16MB | 12.76 | 0.47 | 77.97 | 6.88 | 99.57 |
| 32MB | 8.72 | 0.81 | **160.18** | 11.40 | 183.54 |
| 64MB | 9.92 | 1.42 | **320.07** | 18.92 | 356.38 |

#### D4

| 数据量 | Acquire | Full L | Full S | Partial L | Partial S | Tail L/S | Release | Kernel total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8B | 8.82 | 0 | 0 | 0.32 | 0.04 | 0/0.86 | 3.01 | 12.93 |
| 16B | 7.56 | 0 | 0 | 0.32 | 0.05 | 0/0 | 2.40 | 11.04 |
| 32B | 7.88 | 0 | 0 | 0.31 | 0.05 | 0/0 | 2.50 | 11.46 |
| 64B | 12.05 | 0 | 0 | 0.31 | 0.05 | 0/0 | 2.54 | 15.65 |
| 128B | 8.81 | 0 | 0 | 0.30 | 0.05 | 0/0 | 2.54 | 12.43 |
| 256B | 8.40 | 0 | 0 | 0.32 | 0.05 | 0/0 | 2.56 | 12.04 |
| 512B | 10.00 | 0 | 0 | 0.31 | 0.05 | 0/0 | 2.57 | 13.65 |
| 1KB | 7.08 | 0 | 0 | 0.32 | 0.05 | 0/0 | 2.53 | 10.70 |
| 2KB | 8.29 | 0 | 0 | 0.32 | 0.05 | 0/0 | 2.58 | 11.95 |
| 4KB | 9.65 | 0 | 0 | 0.33 | 0.06 | 0/0 | 2.60 | 13.40 |
| 8KB | 10.29 | 0 | 0 | 0.32 | 0.06 | 0/0 | 2.68 | 14.10 |
| 16KB | 8.29 | 0 | 0 | 0.32 | 0.06 | 0/0 | 2.95 | 12.29 |
| 32KB | 9.61 | 0 | 0 | 0.31 | 0.06 | 0/0 | 3.87 | 14.61 |
| 64KB | 8.27 | 0 | 0 | 0.35 | 0.09 | 0/0 | 4.42 | 13.81 |
| 128KB | 9.69 | 0 | 0 | 0.36 | 0.11 | 0/0 | 4.53 | 15.33 |
| 256KB | 9.94 | 0 | 0 | 0.38 | 0.12 | 0/0 | 4.48 | 15.50 |
| 512KB | 8.24 | 0 | 0 | 0.39 | 0.14 | 0/0 | 2.73 | 14.26 |
| 1MB | 10.20 | 0 | 0 | 0.38 | 0.07 | 0/0 | 3.56 | 17.93 |
| 2MB | 10.27 | 0 | 0 | 0.39 | 0.06 | 0/0 | 5.45 | 22.81 |
| 4MB | 9.61 | 0 | 0 | 0.39 | 0.06 | 0/0 | 13.84 | 33.62 |
| 8MB | 9.94 | 0.14 | 4.76 | 0.61 | 0.05 | 0/0 | 29.98 | 56.47 |
| 16MB | 9.94 | 17.14 | 13.84 | 0.22 | 0.05 | 0/0 | 35.57 | 87.37 |
| 32MB | 7.40 | 18.47 | **29.55** | 0.15 | 0.05 | 0/0 | 54.06 | 145.04 |
| 64MB | 8.89 | 17.15 | **66.96** | 0.14 | 0.06 | 0/0 | 94.62 | 268.52 |

## 7\. D1-D4 kernel 比较

### 7.1 D1 与 D2：为什么向量 LSA 没有优势

![1786420769646-820.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786420769646-820.png?width=695&height=381&rev=1.1)

1. D1 采用简单的标量 owner-thread 分工。每个元素由一个逻辑全局线程负责，先从 8 个 rank 的 send window 各读一次并求和，再向 8 个 recv window 各写一次；kernel 前后各有一次 LSA barrier。当前 float kernel 为约 32 registers/thread，理论 occupancy 100%。
2. D2 把 float 映射为 float4，UNROLL\_FACTOR=8，每线程临时持有 8 个 float4，即 128 B。当前 launch 下：
	- globalNthreads = 512 threads × 16 CTAs × 8 ranks = 65,536
		- 完整向量块 = 65,536 × 8 × sizeof(float4) = 8 MB
3. 所以 8 MB 以下不会进入无条件的 full-vector 主循环，而是直接执行带 offset < vector\_count 谓词的 partial block；大量线程和展开槽位没有有效元素，却仍承担控制和地址计算。D2 还使用约 66 registers/thread，理论 occupancy 约 25%，显著低于 D1。即使到 8 MB 后主循环启动，代码仍处理一个条件化 partial block，再叠加固定 16 CTA 和显式 8 peer 读写，向量化收益不足以抵消这些开销。因此 D2 在所有 size 都没有胜出，是六组中最慢。

### 7.2 D3 与 D4：Multimem 标量/向量的交叉点

![1786420791122-565.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786420791122-565.png?width=709&height=385&rev=1.1)

#### 7.2.1 D3 为什么主导中等消息

D3 对 multicast mapping 执行一次标量 multimemLoadSum<T,T> 和一次 multimemStore<T,T>。从 SM 指令视角，不再显式循环读取 8 个 peer 并写回 8 份；归约 fan-in 与 multicast fan-out 由 Multimem/NVSwitch 路径承担。

D3 没有 D4 的向量对齐、分块、展开数组和 partial-tail 固定工作，因此在 32 KB～8 MB 区间最直接。

#### 7.2.2 D4 为什么大消息反超

D4（all\_reduce.cu:395-497）在相同 Multimem 语义上加入 float4/128-bit 访问、warp-coalesced 布局和展开循环，同时处理未对齐前缀、完整向量块、partial block 与标量尾部。小中消息时这些准备和分支是固定成本，因此略慢于 D3；大消息时更宽的访问和展开循环被充分摊薄，在 16 MB 反超。

### 7.3 D1 与 D3：为什么 D3 全区间更快

![1786420838382-854.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786420838382-854.png?width=726&height=397&rev=1.1)

D1 和 D3 都是标量、固定 CTA 的直接 kernel，差异主要集中在归约原语。D1 每个 owner thread 显式完成 8 次 peer load、7 次加法和 8 次 peer store；D3 只发出 Multimem reduce-load 与 multicast store。D3 因而保留了 D1 简单控制流的优势，又把 8-way fan-in/fan-out 下沉到硬件语义。本次 OOP 各 size 上 D3 均快于 D1。

### 7.4 D2 与 D4：为什么差距很大

![1786420864668-941.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/Device%20API/%E6%80%A7%E8%83%BD%E6%95%B0%E6%8D%AE%E6%94%B6%E9%9B%86%E4%B8%8E%E5%88%86%E6%9E%90/AllReduce-LSAMultimem%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E6%8A%A5%E5%91%8A/WebHome/1786420864668-941.png?width=710&height=383&rev=1.1)

两者都使用向量分块框架，因此差距更能隔离“显式 LSA peer loop”和“Multimem 原语”的影响。D2 对每个向量槽显式遍历 8 个 peers 做 load/add/store；D4 对同一向量槽使用一次 vector Multimem reduce-load/store。D2 的 partial-path 和寄存器压力进一步放大了差距。