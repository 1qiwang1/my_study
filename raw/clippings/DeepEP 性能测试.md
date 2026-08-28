---
title: "DeepEP 性能测试"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/deepep%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95/"
author:
  - "[[qianbinbinzd]]"
published:
created: 2026-08-24
description: "DeepEP 性能测试"
tags:
  - "clippings"
ingested: true
---
## 一、传统 DeepEP/V1 中有两套相对独立的实现

1.Normal/High-Throughput Kernel：

- 面向训练和 Prefill；
- token/message 较大；
- 追求持续带宽和总吞吐；
- 可以接受更多调度、同步和元数据处理开销；
- 使用 dispatch() / combine()。

2.Low-Latency Kernel：

- 面向 Decode、小 batch；
- 每次通信的数据较少；
- 追求单次操作的最低启动时延；
- 使用预分配 RDMA buffer、固定布局、较少同步；
- 使用 low\_latency\_dispatch() / low\_latency\_combine()。

## 二、DeepEP V2变化

High-throughput 和 Low-latency 统一到 ElasticBuffer。

DeepEP V2统一调用ElasticBuffer.dispatch() 和ElasticBuffer.combine()

## 2.1 场景一 prefer-overlap-with-compute=0，async=1/0

附件： [20260806\_token4096\_hidden7168\_topk8\_nums-sms \_折线图.xlsx](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/deepep%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95/WebHome/20260806_token4096_hidden7168_topk8_nums-sms%28x%29_%E6%8A%98%E7%BA%BF%E5%9B%BE.xlsx?rev=1.1) <sup><a href="https://wiki.ecosda.com/bin/viewattachrev/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/deepep%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95/WebHome/20260806_token4096_hidden7168_topk8_nums-sms%28x%29_%E6%8A%98%E7%BA%BF%E5%9B%BE.xlsx">1</a></sup>

附件里测量的SU带宽是test\_ep.py中按“逻辑处理字节数 / 测得时延”计算出的算法带宽。是指一次 dispatch 或 combine 在单位时间内完成了多少逻辑数据工作。它不是某一条 NVLink 的链路计数器，也不能直接等同于线缆上的有效载荷带宽。

### 名词解释

| **名词** | **本报告中的含义** | **本次量化值** |
| --- | --- | --- |
| SM | GPU 内执行线程块的计算单元 | H20 每卡 78 个 |
| CUDA block | 一组共同驻留并共享 shared memory 的线程 | DeepEP 每个通信 block 基本独占 1 个 SM |
| warp | GPU 同步调度的 32 个线程 | 1 个 data channel = 1 个 warp |
| data channel | 持续搬运一部分 token 的数据工作队列 | 每 SM 15 条 |
| notify warp | 处理控制通知、同步和元数据的 warp | 每 SM 4 个，即 128 线程 |
| QP | 通信队列对；在本路径中主要影响通知和同步映射 | 128 个 data QP + 1 个 notify QP |

### 关键参数

token4096，hidden7168，topk8，--prefer-overlap-with-compute=0

### 变量

nums-sms

### 命令

EP\_DISABLE\_GIN=0 \\  
EP\_BUFFER\_DEBUG=0 \\  
NCCL\_NVLS\_ENABLE=0 \\  
CUDA\_VISIBLE\_DEVICES=0,1 \\  
python tests/elastic/test\_ep.py \\  
\--num-processes 2 \\  
\--num-tokens 4096 \\  
\--hidden 7168 \\  
\--num-experts 16 \\  
\--num-topk 8 \\  
\--num-sms x \\  
\--num-qps 0 \\  
\--num-allocated-qps 0 \\  
\--unbalanced-ratio 1.0 \\  
\--masked-ratio 0.0 \\  
\--do-cpu-sync 0 \\  
\--allow-hybrid-mode 1 \\  
\--allow-multiple-reduction 1 \\  
\--prefer-overlap-with-compute 0 \\  
\--skip-check

注：只改变了nums-sms值，async\_with\_compute\_stream=0和1时，--prefer-overlap-with-compute 参数值都是0。

- async\_with\_compute\_stream：控制一次 Dispatch/Combine 调用是否异步返回，属于运行时执行与流同步机制。
- \--prefer-overlap-with-compute：控制 DeepEP 是否为计算让出更多 GPU SM 资源，属于通信内核的资源/性能策略。（设置为 1：倾向于使用计算出的较少 SM，让更多 SM 留给 GEMM 等计算；设置为 0：倾向于至少使用 64 个 SM（不超过 GPU 总 SM 数），优先获得更高的纯通信性能。）

### 结论

这里测量的SU带宽是普通dispatch/combine 算子的逻辑有效带宽，通过“有效通信数据量 / 通信时延”得到的。带宽与 num-sms 不是单调关系。当前数据呈现四段式变化：低并行度快速增长 → 16–20 的首个高效率窗口 → 22–32 的过渡低效区 → 34 以上重新饱和；64 以后出现轻度回落。

- async=0 的突变最明显：dispatch 在 20→22 SM 从 634 降至 531 GB/s（−16.2%），combine 从 600 降至 522 GB/s（−13.0%）。
- 22→34 SM 又恢复：dispatch 从 531 升至 633 GB/s（+19.2%），combine 从 522 升至 609 GB/s（+16.7%）。
- 34–62 SM 基本处于约 600–635 GB/s 的饱和平台；继续增加 SM 的边际收益很小。
- 64–68 SM 的轻度回落说明链路已饱和，额外 worker 主要增加同步、轮询、缓存和调度竞争

### 分析

非线性来自两股力量的竞争：增加 SM 能提高在途请求数、隐藏访存与同步等待；但固定数据量被切得更细后，每个 worker 的有效工作减少，而元数据处理、队列轮询、barrier、完成标志和尾部等待等固定成本不会同比下降。不同区间由不同因素占主导，因此出现平台、突降和恢复

数据现象与分段特征

![1786347975950-541.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/deepep%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95/WebHome/1786347975950-541.png?rev=1.1)

*上图为num-sms 扫描结果。绿色为 16–20，橙色为 22–32，竖线为 34 SM。带宽越高越好，时延越低越好。*

| **区间** | **带宽表现** | **时延表现** | **阶段判断** |
| --- | --- | --- | --- |
| 1–14 | 快速增长 | 快速下降 | 并行度不足 |
| 16–20 | async=0 首个高位窗口 | 接近局部最低 | 高单-worker效率 |
| 22–32 | 先突降、后恢复 | 先升高、后下降 | 过渡低效区 |
| 34–62 | 约600–635 GB/s平台 | 约187–198 μs | 链路/内存饱和 |
| 64–68 | 部分指标回落 | 部分指标上升 | 过度并行 |

量化拐点

- async=0 dispatch：20=634，22=531，34=633 GB/s。
- async=0 combine：20=600，22=522，34=609 GB/s。
- async=1 的 16–32 区间更平滑，34 以后逐渐接近 async=0，说明同步路径会改变最佳并行度。

nums-sms 和 data channel 的对应关系：

| num-sms数据 | data channel 数 |
| --- | --- |
| 1 | 15 |
| 16 | 240 |
| 20 | 300 |
| 22 | 330 |
| 40 | 600 |
| 64 | 960 |

### 每个 SM 的 channel 是 15 的原因

H20 的 opt-in 单 block shared memory 上限是 232,448 bytes（227 KiB），DeepEP dispatch block 的 notify 区固定占 512 bytes；每条 data channel 占 14,592 bytes， **计算式** ：每 SM channel 数 = floor((232,448 - 512) / 14,592) = floor(15.895...) = 15。num-sms=N 时，核心数量关系是：data channels=15N；data warps=15N；notify warps=4N；常驻通信 blocks=N。一个 block 共 19 个 warp，即 608 个线程。

### 1–16 SM：几乎线性，但仍有 10.8% 并行损失

在SM从 1 - 16 时， data channel从 15 增至 240，正好是 16 倍；每条 channel 平均负责的 token 从 4096/15=273.067 降到 4096/240=17.067，下降 93.75%。

dispatch async=0 的时延从 2692.000 us 降到 188.309 us，速度提升 14.30 倍；SU 带宽从 44 GB/s 升至 628 GB/s，提升 14.27 倍。相对理想的并行效率是 16 倍，实际并行效率是 14.27/16=89.2%。

缺失了 10.8% 的并行效率不是凭空消失：每个新增 block 都带来 4 个 notify warp、同步和 TMA 启动；同时多条 channel 会共享 L2/HBM/TMA/NVLink 端点。不过，仅凭 SU 总带宽不能把这 10.8% 精确分摊到某一个硬件单元。

### 16–20 SM：第一个效率窗口

在SM从 16 - 20 时， data channel 从 240 增至 300（+25%）；每个 channel 上的 token 数 从 17.067 降至 13.653（-20%）。但 async=0 时的 dispatch 仅从 628 增至 634 GB/s（+0.96%），时延只从 188.309 降到 186.322 us（-1.06%）。

平均 channel 贡献带宽从 628/240=2.617 GB/s 降到 634/300=2.113 GB/s（-19.3%）。data channel增加25%，但平均channel贡献下降19.3%，使总SU带宽最终只增加0.96%。

### 20 -> 22 SM：为什么会突然下降

SM 是 20 和 22 的时候处理的逻辑数据量相同，async=0 时 dispatch 的时延却从 186.322 增至 222.371 us，多出 36.049 us（+19.35%）；因此 SU 带宽从 634 GB/s 降到 531 GB/s（-16.25%）。data channel 虽从 300 增到 330（+10%），但 channel 的平均贡献带宽却从 2.113 GB/s 降到 1.609 GB/s（-23.85%）。

| **离散变化** | **20 SM** | **22 SM** | **量化影响** |
| --- | --- | --- | --- |
| data channels | 300 | 330 | +10% |
| notify warps | 80 | 88 | +10% |
| QP/SM 分配 | 8 个 SM x 7；12 个 x 6（20 个 SM 中 8 个 SM 管理 7 个QP，12 个 SM 管理 6 个 QP ） | 18 个 SM x 6；4 个 x 5（22 个 SM 中 18 个 SM 管理 6 个QP，4 个 SM 管理 5 个 QP ） | 映射发生整数跳变 |
| 固定128 个 QP ，每个 data QP 服务 channel | 44 个 QP 服务3条；84个服务2条（128个 data QP 中，有 44 个 QP 关联 3 条 channel ，另外 84 个 QP 关联 2 条 channel ） | 74 个服务3条；54个服务2条（128个 data QP 中，有 74 个 QP 关联 3 条 channel ，另外 54 个 QP 关联 2 条 channel ） | 三 channel QP 增加30个 |
| async=0 dispatch 额外时延 | 基准 | +36.049 us | +19.35% |
| async=1 dispatch 额外时延 | 基准 | +6.038 us | +2.84% |

**严格结论**

QP/SM 整数映射、notify/barrier 参与者和 JIT 的 kNumSMs 都在 20 -> 22 时变化，它们能解释“22 不是 20 的平滑延伸”。但 async=0 多出的 36.049 us 比 async=1 多出的 6.038 us 大 30.011 us，所以不能把全部下降归咎于 QP。现有数据只能确认额外等待与 stream/event/相邻 kernel 调度强相关；要确认等待发生在 L2、TMA、NVLink 还是 barrier，必须采集 Nsight Compute 计数器。

### 22-40 SM：单 channel 更慢，总带宽反而上升

22-40 SM, data channel 从 330 增到 600，增加 270 条，数量倍数为 600/330=1.818；平均 token/channel 从 12.412 降到 6.827。async=0 时的 dispatch 时延从 222.371 us 降到 186.017 us（-16.35%），带宽从 531 GB/s 回升至 635 GB/s（+19.59%）。

平均 channel 贡献从 531/330=1.609 降到 635/600=1.058 GB/s（-34.25%），即只保留 65.75%。但是 channel 数变成 1.818 倍，所以 1.818 x 0.6575=1.196，恰好等于 635/531=1.196。

**这一段为什么与 20 -> 22 方向相反**

20 -> 22 只新增 30 条 channel，数量收益 10%，不足以抵消单 channel 23.85% 的下降；22 -> 40 新增 270 条 channel，数量收益 81.8%，虽然单 channel 又下降 34.25%，净结果仍为 +19.6%。两段都发生“单 channel 效率下降”，不同的是新增并行度的量级：+10% 对 +81.8%。

在22到40 SM区间，QP平均负担、notify数量和同步参与者均未减少，因此它们不是带宽回升的正向变化。唯一明确增加的数据执行资源是18个通信SM及其270条data channel/data warp。channel数量增加81.8%，超过平均channel贡献下降34.25%造成的损失，使dispatch async=0总SU带宽最终上升19.6%。

### 64 SM 以后：过度并行

链路已经饱和时，更多 worker 不再增加物理吞吐，却会增加状态轮询、cache line 争用、barrier 尾部和调度压力。因此曲线出现约 3%–5% 的轻度回落。

### async=0 与 async=1 的差异

两种模式的有效通信字节数相同，差异主要来自 stream/event 的同步与依赖路径，而不是消息规模。async=0 更容易在 16–20 SM 形成早期高效率窗口；async=1 在 22–32 SM 的恢复更平滑，并在 34 以后逐渐接近 async=0。当前测试没有真实计算负载与通信重叠，因此 async=1 的差异主要反映 event、stream 依赖及 tensor 生命周期路径的额外开销，不能直接等价为端到端训练收益。

4\. 配置结论

| **目标** | **建议 num-sms** | **依据** | **注意** |
| --- | --- | --- | --- |
| async=0 峰值吞吐 | 34–62 | 稳定在约620–635 GB/s | 会占用较多 SM |
| async=0 节省计算资源 | 16–20 | 较少 SM 已接近峰值 | 避开 22 附近 |
| async=1 稳定吞吐 | 40–62 | 接近饱和且波动小 | 需用真实重叠验证 |
| 不推荐区间 | 22–28 | 低于两侧窗口 | 除非端到端收益更好 |

### 最终结论

**num-sms 的最优值不是最大值，而是“足以饱和链路、又不过度增加控制与竞争成本”的平衡点。当前配置有两个可用窗口：16–20 SM 以较少资源获得高吞吐（主要适用于 async=0）；34–62 SM 获得更稳定的饱和带宽。22–32 SM 是任务粒度、同步开销和并发覆盖不足共同形成的过渡低效区。**