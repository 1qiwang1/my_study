---
title: "DeepEP 典型场景性能分析"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/"
author:
  - "[[zhaoruocong]]"
published:
created: 2026-08-24
description: "DeepEP 典型场景性能分析"
tags:
  - "clippings"
ingested: true
---
## Stage 0 性能数据分析

性能数据路径： [DeepEP性能测试 - XWiki](https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/deepep%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95/)

## 结论

H20 单机 EP2 下，DeepEP 已经在约 500–530 GB/s 附近进入平台期；继续增加 SM、QP 或 Top-k 不会线性提升性能。当前更值得优化的是资源配置、调度同步和大 EP 下的控制/路由开销。

1. 最合适的 SM 数在 16–48 之间，不是越多越快

固定 EP2、tokens=1024、hidden=7168、top-k=6 时：

- Dispatch 最低延迟：SM16，54.566 μs。
- Combine 最低延迟：SM48，55.137 μs。
- 若要 dispatch/combine 均衡，SM48 最稳：约 55.2/55.1 μs。
- SM64 反而退化到约 57.9/56.5 μs。
- SM1→SM8 提升很大，但 SM16 之后基本进入带宽平台区。

代码中 num\_sms 直接决定 kernel grid 数量；每个 SM 内 warp 数又受共享内存中的 token layout 限制，因此增加 SM 后会逐渐从并行度不足转为同步、调度和共享内存开销主导。

疑点：

![1785986422069-783.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1785986422069-783.png?rev=1.1)

这里 token 数量翻倍，数据量是 4.56 倍，是否引入了其他参数的变动？

本文后续内容针对典型场景 tokens = 4096, hidden = 7168，topk = 8，iters = 10, EP = 2 的 trace 进行分析

## Stage 1 使用默认测试脚本——没有真实 expert MLP GEMM

trace 路径：

[deepep - profiler - XWiki](https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/deepep%20-%20profiler/) ：

- deepep\_ep2\_tokens4096\_hidden7168\_topk8\_async0\_nvtx\_steady
- deepep\_ep2\_tokens4096\_hidden7168\_topk8\_async1\_nvtx\_steady

## 调用流程

每次 iteration 都是固定的五阶段：

dispatch->expended dispatch->cached dispatch->combine->reduce combine

每个阶段对应两个 kernel：

DeepEP API  
├─ 主通信 kernel // 跨 GPU 搬运数据、同步 rank、推进通信协议  
└─ epilogue kernel // 等待主 kernel 产出，然后在本 GPU 整理、复制或归约最终输出

因此，一次 iter 中的调用为：

1\. dispatch\_impl  
2\. dispatch\_copy\_epilogue\_impl  
  
3\. dispatch\_impl ← expanded dispatch  
4\. dispatch\_copy\_epilogue\_impl  
  
5\. dispatch\_impl ← cached dispatch  
6\. dispatch\_copy\_epilogue\_impl  
  
7\. combine\_impl  
8\. combine\_reduce\_epilogue\_impl  
  
9\. combine\_impl ← reduced combine  
10\. combine\_reduce\_epilogue\_impl

![1785917680992-541.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1785917680992-541.png?rev=1.1)

## 流水排布

### ASYNC=0

流水排布紧密，kernel 执行耗时较为均匀：

![1785921693104-486.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1785921693104-486.png?rev=1.1)

### ASYNC=1

流水排布有较多空泡，体现在相同 iters 的不同 rank 开始执行时间不同；以及 iter之间切换时存在较长耗时。

![1785921921666-303.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1785921921666-303.png?rev=1.1)

## 结论

- 在这两份 trace 中，async=0 方案：约 883 iter/s、GPU 忙碌率 97–98%。async=1 的主 kernel 中位数几乎不变，却因跨阶段空洞、rank 到达偏斜和长尾使吞吐降到约 453 iter/s（-48.7%），主要由于没有真实计算，但还是会调用一些同步的 cuda API 导致。
- iter 间的 cudaEventRecord 和 cudaEventQuery 频繁调用是否合理。
- 需要带上真实计算场景复测。

## Stage 2 带真实计算场景

trace 路径：

[DeepEP - profiler - XWiki](https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/deepep%20-%20profiler/#Attachments)

deepep\_ep2\_tokens4096\_hidden7168\_topk8\_async0\_nvtx\_GEMM

deepep\_ep2\_tokens4096\_hidden7168\_topk8\_async1\_nvtx\_GEMM

## 流水排布

### ASYNC=0

流水排布紧密，kernel 执行耗时较为均匀：

![1785986470802-507.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1785986470802-507.png?rev=1.1)

### ASYNC=1

计算和通信可以并行，但kernel耗时更长：

![1785986547250-338.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1785986547250-338.png?rev=1.1)

## 阶段耗时对比

| **NVTX steady stage** | **async0 avg** | **async0 p95** | **async1 avg** | **async1 p95** |
| --- | --- | --- | --- | --- |
| dispatch | 410 us | 496 us | 921 us | 1762 us |
| expanded\_dispatch | 357 us | 413 us | 1774 us | 4685 us |
| cached\_dispatch | 342 us | 388 us | 857 us | 1784 us |
| combine | 262 us | 333 us | 409 us | 463 us |
| reduced\_combine | 244 us | 285 us | 380 us | 429 us |

## GPU kernel 级重叠

| **设备** | **版本** | **comm union** | **GEMM union** | **overlap** | **overlap/comm** | **overlap/GEMM** |
| --- | --- | --- | --- | --- | --- | --- |
| device0 | async0 | 30.43 ms | 103.50 ms | 0.00 ms | 0.0% | 0.0% |
| device1 | async0 | 31.05 ms | 103.72 ms | 0.00 ms | 0.0% | 0.0% |
| device0 | async1 | 101.50 ms | 143.10 ms | 81.85 ms | 80.6% | 57.2% |
| device1 | async1 | 96.29 ms | 141.61 ms | 73.58 ms | 76.4% | 52.0% |
| total | async1 | 197.79 ms | 284.71 ms | 155.43 ms | 78.6% | 54.6% |

## 为什么 async1 重叠很好但总时间更长

aysnc 能看到 overlap, 也能看到同类 kernel 的执行时间变化; 但暂不清楚具体瓶颈是 SM、HBM、L2 还是 Tensor Core

<table><tbody><tr><td><strong>kernel 类别</strong></td><td><strong>async0 p50</strong></td><td><strong>async1 p50</strong></td><td><strong>变化</strong></td><td colspan="2"><strong>结论</strong></td></tr><tr><td>GEMM</td><td>1035 us</td><td>1427 us</td><td>+38%</td><td colspan="2">GEMM 与 EP 并发后单核变慢</td></tr><tr><td>dispatch_impl</td><td>196 us</td><td>580 us</td><td>+196%</td><td colspan="2">EP 主通信 kernel 在 overlap 模式下显著拉长</td></tr><tr><td>combine_impl</td><td>218 us</td><td>789 us</td><td>+262%</td><td colspan="2">combine 主通信 kernel 也被拉长</td></tr><tr><td>dispatch_epi</td><td>83 us</td><td>263 us</td><td>+218%</td><td colspan="2">copy/epilogue 也受到影响</td></tr><tr><td>combine_epi</td><td>61 us</td><td>72 us</td><td>+18%</td><td colspan="2">reduce/writeback 收尾增长较小</td></tr></tbody></table>

## 结论

**async1 成功把 EP 通信和 GEMM 并发起来, 但并发执行带来资源切分/竞争成本, 使 GEMM 和 EP kernel 都变长。最终被隐藏的通信时间没有完全抵消 kernel 变慢带来的代价。**

- async0 的 EP kernel 中可见 num\_sms=64; async1 中 dispatch 显示 num\_sms=22, 说明 overlap 模式下 DeepEP 对通信 SM 使用做了不同分配。
- async1 的 comm/GEMM overlap 高达 155.43 ms, 但 EP 通信 kernel 总时从 62.11 ms 增至 207.06 ms。
- GEMM kernel 数量仍为 200, 但总时从 207.22 ms 增至 284.71 ms。

## SMs = 22时带宽骤降分析

## nranks = 2，4，8 带宽走势图

[@qianbinbinzd](https://wiki.ecosda.com/bin/view/XWiki/qianbinbinzd)

### nranks = 2

<table><tbody><tr><td colspan="11">--num-processes 2：普通 dispatch / combine 随 SM 变化</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SM</td><td>dispatch async=0</td><td>dispatch async=1</td><td>combine async=0</td><td>combine async=1</td><td></td><td>SM</td><td>dispatch async=0</td><td>dispatch async=1</td><td>combine async=0</td><td>combine async=1</td></tr><tr><td>16</td><td>628.000</td><td>534.000</td><td>578.000</td><td>475.000</td><td></td><td>16</td><td>188.309</td><td>221.334</td><td>203.612</td><td>247.705</td></tr><tr><td>20</td><td>634.000</td><td>555.000</td><td>600.000</td><td>505.000</td><td></td><td>20</td><td>186.322</td><td>212.759</td><td>196.244</td><td>232.818</td></tr><tr><td>22</td><td>531.000</td><td>540.000</td><td>522.000</td><td>489.000</td><td></td><td>22</td><td>222.371</td><td>218.797</td><td>225.642</td><td>240.627</td></tr><tr><td>34</td><td>633.000</td><td>612.000</td><td>609.000</td><td>595.000</td><td></td><td>34</td><td>186.611</td><td>193.156</td><td>193.185</td><td>197.677</td></tr></tbody></table>

![1787299575535-211.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1787299575535-211.png?rev=1.1)

![1787299583827-800.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1787299583827-800.png?rev=1.1)

### nranks = 4

<table><tbody><tr><td colspan="11">Rank=4：dispatch / combine 随 SM 变化趋势</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SM</td><td>dispatch async=0</td><td>dispatch async=1</td><td>combine async=0</td><td>combine async=1</td><td>　</td><td>SM</td><td>dispatch async=0</td><td>dispatch async=1</td><td>combine async=0</td><td>combine async=1</td></tr><tr><td>16</td><td>397.608</td><td>371.886</td><td>396.306</td><td>364.271</td><td>　</td><td>16</td><td>570.880</td><td>610.366</td><td>570.216</td><td>620.362</td></tr><tr><td>20</td><td>404.681</td><td>383.593</td><td>410.590</td><td>379.329</td><td>　</td><td>20</td><td>526.060</td><td>554.980</td><td>516.470</td><td>558.730</td></tr><tr><td>22</td><td>363.546</td><td>366.242</td><td>358.796</td><td>360.401</td><td>　</td><td>22</td><td>585.583</td><td>581.272</td><td>590.705</td><td>588.392</td></tr><tr><td>34</td><td>405.870</td><td>402.139</td><td>412.872</td><td>409.283</td><td>　</td><td>34</td><td>524.519</td><td>529.385</td><td>513.337</td><td>517.838</td></tr></tbody></table>

![1787299486538-581.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1787299486538-581.png?rev=1.1)

![1787299498277-723.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1787299498277-723.png?rev=1.1)

### nranks = 8

<table><tbody><tr><td colspan="11">--num-processes 8：普通 dispatch / combine 随 SM 变化</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SM</td><td>dispatch async=0</td><td>dispatch async=1</td><td>combine async=0</td><td>combine async=1</td><td>　</td><td>SM</td><td>dispatch async=0</td><td>dispatch async=1</td><td>combine async=0</td><td>combine async=1</td></tr><tr><td>16</td><td>333.134</td><td>309.489</td><td>344.431</td><td>305.377</td><td>　</td><td>16</td><td>931.811</td><td>1003.000</td><td>897.251</td><td>1012.000</td></tr><tr><td>20</td><td>329.811</td><td>315.126</td><td>346.813</td><td>317.803</td><td>　</td><td>20</td><td>941.198</td><td>985.061</td><td>891.089</td><td>972.429</td></tr><tr><td>22</td><td>304.630</td><td>308.260</td><td>309.439</td><td>310.389</td><td>　</td><td>22</td><td>1019.000</td><td>1007.000</td><td>998.714</td><td>995.657</td></tr><tr><td>34</td><td>327.893</td><td>326.473</td><td>348.808</td><td>341.922</td><td>　</td><td>34</td><td>946.704</td><td>950.823</td><td>885.993</td><td>903.837</td></tr></tbody></table>

![1787299525014-426.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1787299525014-426.png?rev=1.1)

![1787299533421-858.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1787299533421-858.png?rev=1.1)

## 数据量及grid/cluster 组合对带宽的影响分析

[@zhaoruocong](https://wiki.ecosda.com/bin/view/XWiki/zhaoruocong)

1.num\_tokens 分析：把 token 数从 4096 增到 8192、16384 后，SM=22 仍然稳定比 SM=20/34 慢，而且慢的比例几乎不变。

| tokens | SM=20 dispatch | SM=22 dispatch | SM=34 dispatch | SM22 相对 SM20 |
| --- | --- | --- | --- | --- |
| 4096 | 186.264 us / 634.5 GB/s | 222.501 us / 531.2 GB/s | 186.268 us / 634.5 GB/s | 慢 19.5% |
| 8192 | 361.896 us / 653.3 GB/s | 435.538 us / 542.8 GB/s | 362.562 us / 652.1 GB/s | 慢 20.4% |
| 16384 | 711.752 us / 664.4 GB/s | 861.581 us / 548.8 GB/s | 712.438 us / 663.7 GB/s | 慢 21.1% |

如果是“数据量太小”或者 kernel 固定开销导致的，token 变大以后差距应该被摊薄；但现在 4096 -> 8192 -> 16384 后，SM=22 仍然稳定损失大约 20% 带宽，所以基本可以排除“数据量不足”这个解释。还有一个更强的指标：SM=34 在相同数据量下恢复到了 SM=20 的水平。

2.grid/cluster 组合分析：num\_sms=22 这个 grid/cluster 组合刚好落在一个低效点

| 配置 | SM=20 dispatch | SM=22 dispatch | SM=34 dispatch |
| --- | --- | --- | --- |
| clusterDim=2 | 186.264 us | 222.501 us | 186.268 us |
| clusterDim=1 | 215.432 us | 207.582 us | 187.130 us |

clusterDim=1 能让 SM=22 从 222.5 us 改善到 207.6 us，但会让 SM=20 从 186.3 us 变差到 215.4 us。更像是 **Hopper CTA cluster 调度 / 物理 placement / NVLink+DRAM datapath 利用率** 的问题。

## ncu 分析

SMs = 20：

![1787295772097-369.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1787295772097-369.png?rev=1.1)

SMs = 22：

![1787295853188-160.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E5%85%B8%E5%9E%8B%E5%9C%BA%E6%99%AF%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90/WebHome/1787295853188-160.png?rev=1.1)

结论： kernel 耗时主要在 barrier，需进一步打点将耗时落实。

## V1 vs V2性能数据对比

[@qianbinbinzd](https://wiki.ecosda.com/bin/view/XWiki/qianbinbinzd)