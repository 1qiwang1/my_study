---
author: Zack.
source: AI整理 - 小红书
url: https://www.xiaohongshu.com/discovery/item/6aca52220000000015008be3?app_platform=ios&app_version=9.49.1&share_from_user_hidden=true&xsec_source=app_share&type=normal&xsec_token=CBA6HdUs52aO1-f-B7Uc37DMBIO08pt9KBy1AT6p_divc=&author_share=1&xhsshare=WeixinSession&shareRedId=N0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8&apptime=1792472202&share_id=9e5c023aec534d4389c1de454d7a8419&track_code=9Q4hJjGxp7E
saved: 2026-10-20 13:00:17
tags:
  - 笔记同步助手
id: 43a21de3-3dee-4c25-b295-f841f20bba44
---

# AI Infra之GPU篇（5）｜性能分析方法介绍

### 二、计时：别把 CPU 提交时间当成 GPU 时间

CUDA Kernel Launch 通常相对主机异步。如果用 CPU 时钟包住一次 Launch，却没有等待 GPU 完成，测到的主要可能是提交开销。

测单个 Stream 上的设备执行区间，可以使用 CUDA Event。下面假设事件已创建，输入已准备好，并完成预热；`run_kernel` 向同一 Stream 提交待测工作。

```
cudaEventRecord(begin, stream);
for (int i = 0; i < repeats; ++i) {
    run_kernel(stream);
}
cudaEventRecord(end, stream);
cudaEventSynchronize(end);
cudaEventElapsedTime(&elapsed_ms, begin, end);
float mean_ms = elapsed_ms / repeats;
```

示例省略了事件创建、销毁和错误检查；`repeats` 必须大于零。区间内若出现主机供给不及时或其他 GPU 工作干扰，测得的时间也会反映这些影响。

#### 重复运行不等于消除所有误差

预热可以避开部分初始化、JIT 和首次分配成本；但重复使用同一批数据，也可能让缓存状态不同于真实请求。测试前要说明自己测的是冷启动、稳定状态，还是端到端响应。

重复多组测量，报告中位数与波动，比只选最好的一次更可信。循环总时间除次数得到平均值，不能拿它当单次延迟的 P99。多 Stream 的区间计时，还需要正确汇合相关依赖。

参考：CUDA — GPU Timers。

### 三、先用 Nsight Systems 看整个时间线

如果 GPU 大部分时间在等 CPU 提交工作，那么先调整 Kernel 内部的 Shared Memory 布局，通常不会解决主要问题。应该先看应用怎样把任务送到 GPU。

一个基本的命令行入口是：

```
nsys profile --trace=cuda,nvtx \
-o timeline ./app
```

这里的 `./app` 是待测程序。可以用 NVTX 标记预处理、Prefill、Decode 或某次请求，使 CPU 活动与 GPU 工作更容易对应。命令与支持的平台以本机版本为准。

#### 沿着一次请求追踪四段时间

第一段是 CPU 准备和提交；第二段是 H2D 等数据搬运；第三段是 GPU Kernel 执行；第四段是同步、回传和结果处理。

时间线中出现空洞时，先确认它是不是目标请求关键路径上的等待，再检查 CPU 线程、同步调用和数据依赖。GPU 没有工作，可能来自供给不足，也可能是应用正在执行必须完成的其他阶段。

不同 Stream 中的时间条发生重叠，只说明时间范围重叠，还需要验证对目标延迟或吞吐量是否有帮助。资源争用可能让每个任务都变慢。

Systems 负责帮助定位“哪段值得深入”；确定热点之后，再进入单个 Kernel 的硬件分析。

参考：NVIDIA — Nsight Systems User Guide。

### 四、再用 Nsight Compute 缩小到一个 Kernel

Nsight Compute 可以采集单个 Kernel 的启动配置、资源占用、访存与执行指标。第一次分析时，先收集较小的指标集合，再根据问题扩展。

```
ncu --set basic \
--kernel-name regex:my_kernel \
--launch-skip 10 --launch-count 1 \
-o kernel_report ./app
```

`my_kernel` 要替换成真实匹配规则。这里跳过的是符合 Kernel 过滤条件的前 10 次 Launch，不是任意 10 个 GPU 操作，也不自动等同于应用已经完成预热。

```
ncu --list-sections
ncu --query-metrics
```

用本机工具列出可用 Section 和指标，避免把另一块 GPU、另一版本中的指标名直接照搬。进一步可按需查看 Launch、Occupancy、Memory、Scheduler 或 Roofline 等分析区块。

#### 报告不是无扰动的现场录像

计数器数量有限，完整采集可能需要多次 Replay；缓存控制、执行序列和时钟策略也可能影响观测。Profile 时的耗时不能直接当成线上端到端延迟。

先在正常执行条件下建立时间基线，再用 Profile 解释原因。改动后回到相同基线重新计时，才能证明收益确实存在。

参考：Nsight Compute CLI、Metric Collection。

### 五、Roofline：给性能画出一个理想上界

Roofline 把计算能力和数据搬运能力放到同一个模型里。先定义计算量 F、某层内存传输字节数 B，以及执行时间 t。

算术强度 I = F / B 实测吞吐 P = F / t 模型上界：

P ≤ min(Ppeak, BW × I)

Ppeak 是与当前计算路径匹配的峰值计算吞吐，BW 是对应内存层级的带宽。在常见的双对数图中，`BW × I` 是向上的斜线，Ppeak 是水平线。

两条线相交处的算术强度为：

Iridge = Ppeak / BW

当算术强度很低时，模型指出数据搬运可能先成为限制；强度很高时，则有机会走到计算上界附近。一个点落在拐点左侧，不等于已经证明实际程序把带宽跑满。

**上界不负责解释所有低性能**

线程不足、长依赖链、启动开销、同步或执行管线限制，都可能让实测点远低于两条上界。此时继续读其他指标，才能知道为什么没接近模型上界。

Roofline 的价值，是给优化方向提供约束，而不是用一个位置替代全部诊断。

> 参考：NVIDIA — Roofline Analysis。

### 六、带着单位算一次，避免误读 Roofline

假设一块教学用 GPU，在某个确定的计算路径下有 100 TFLOP/s 峰值、2 TB/s 的 DRAM 带宽。这里全部使用十进制单位，不对应具体产品。

拐点强度 = 100 TFLOP/s ÷ 2 TB/s = 50 FLOPs/Byte

某 Kernel 做 40 GFLOPs 的计算，实际 DRAM 流量为 4 GB，耗时 4 ms：

-   I = 40 GFLOPs / 4 GB = 10 FLOPs/Byte
-   带宽上界 = 2 TB/s × 10 = 20 TFLOP/s
-   实测吞吐 = 40 GFLOPs / 4 ms = 10 TFLOP/s
-   实际 DRAM 吞吐 = 4 GB / 4 ms = 1 TB/s

它在这个模型下尚未接近 20 TFLOP/s 的上界。仅凭算术强度低，不能把剩余差距全部归因于"带宽已经饱和"。还要检查并行请求、访问模式和供给能力。

**减少流量会怎样？**

如果计算量不变，把 DRAM 流量从 4 GB 降到 2 GB，强度升到 20 FLOPs/Byte，模型上界提高到 40 TFLOP/s。但这仍然只是上界变化，不是已经获得了 2 倍加速。

若改动还增加了寄存器、同步或索引开销，实际时间甚至可能变长。模型帮我们提出值得验证的假设，计时才负责给出结果。

### 七、算术强度的分母，到底是哪一层流量？

同一个 Kernel，在 Global 请求、L2 和 DRAM 层看到的字节数可能不同。缓存命中和跨线程复用，会改变数据需要向下层请求多少次。

| 字节口径 | 主要回答的问题 |
| --- | --- |
| 算法必要字节 | 数学上至少要读写什么 |
| 线程请求字节 | 程序发出了多少有效数据请求 |
| L2/DRAM 实际流量 | 相应层级实际传输了多少数据 |

用 DRAM 字节计算的强度，要和 DRAM 带宽比较；用 L2 字节计算的强度，则需要对应的 L2 上界。把不同层级的口径混在一起，会得到看似漂亮、实际没有意义的效率。

**用向量加法建立一个基准**

对于 FP32 的 `C[i] = A[i] + B[i]`，在每个元素各读写一次的算法模型中，需要读取 A、B 共 8 字节，写入 C 4 字节，执行一次加法。

算法强度 = 1 FLOP / 12 Byte ≈ 0.083 FLOPs/Byte

这不是保证每个元素一定带来 12 字节 DRAM 流量。缓存、事务粒度和具体访问条件会影响实测值。用算法字节除耗时算出的有效带宽，也要与实际 DRAM 吞吐分别标注。

> 参考：CUDA — Effective Bandwidth、Nsight — Hierarchical Roofline。

### 八、Occupancy：驻留多少，不等于干了多少

Occupancy 通常指一个 SM 上活跃 Warp 数，相对于该架构最大活跃 Warp 数的比例。这里的 Active 是驻留意义上的活跃，不保证 Warp 此刻能发射指令。

理论 Occupancy 受到每个 Block 的线程数、寄存器、Shared Memory，以及架构的 Block/Warp 上限等因素共同限制。

教学配置：

-   某 SM 最大允许 64 个活跃 Warp
-   每个 Block 有 256 个线程，即 8 个 Warp
-   资源只允许驻留 4 个这样的 Block

理论 Occupancy = 4 × 8 / 64 = 50%

实际 GPU 的最大 Warp 数和资源分配粒度不同，不能把示例里的 64 当成所有型号的固定值。最终应使用目标架构的属性与 Occupancy Calculator。

**追求 100% 可能付出额外代价**

减少每线程寄存器，可能增加可驻留 Warp；但如果引发 Spill，就会引入 Local Memory 访问。缩小 Tile 可能提高驻留数量，却降低数据复用。

达到足够的延迟隐藏后，继续增加 Occupancy 未必更快。低 Occupancy 是需要解释的现象；是否值得提高，要看当前是否缺少可发射工作，以及资源交换的实际代价。

> 参考：NVIDIA — Occupancy Calculator。

### 九、延迟隐藏：关键是有没有就绪工作

把一个 Warp 的状态简化成三层，可以避免把"驻留"误认为"执行"：

-   **Active**：驻留在调度器管理范围内
-   ↓ 依赖和资源条件满足
-   **Eligible**：下一条指令已经可以发射
-   ↓ 调度器选择
-   **Issued**：实际发出了指令

即使 Active Warp 很多，如果它们都在等待加载结果，就可能没有 Eligible Warp。此时高 Occupancy 也救不了发射空档。

增加独立 Warp 是一种办法；增加单个线程或 Warp 内的独立指令，也可能隐藏延迟，这就是 ILP 的作用。多个互不依赖的累加器，可以比一条很长的串行累加链提供更多调度机会。

**吞吐与延迟不是同一个量**

假设某简化管线每周期能接受一次操作，单次结果延迟为 8 周期。若后一个操作必须依赖前一个结果，一条依赖链无法每周期提交一次；足够多的独立工作才可能填满管线。

这个模型只说明为什么需要并行性，不是对某条 GPU 指令给出固定延迟。真实调度还受到管线吞吐、寄存器、分区和指令混合的约束。

上一篇的预取与多阶段流水线，也是给未来工作提前创造就绪条件。TLP、ILP 与预取可以配合，但都要付出资源成本。

> 参考：NVIDIA — Analysis-Driven Optimization, Part 2。

十、Stall 是症状，要追到依赖与源代码

Stall 指标说明 Warp 为什么暂时不能发射某条指令。它通常不是可以直接相加的"Kernel 总时间分解"，也不是说所有硬件在这段时间都闲着。

常见线索：

-   **Long Scoreboard**：L1TEX 路径相关的数据依赖
-   **Barrier 等待**：线程到达是否不均衡、同步频率
-   **执行依赖等待**：累加链、独立指令与调度空间
-   **管线节流**：对应指令单元的发射或处理压力

Long Scoreboard 常涉及 Global、Local 或 Texture 等访问结果的依赖，不能直接翻译成"HBM 带宽满了"。缓存命中、访问延迟和请求并行度都值得继续检查。

先判断调度器是否有明显的发射空档，再把相关依赖映射到源码与 SASS。一个 Warp 在等待，其他 Warp 仍可能有效执行；降低某项 Stall 百分比，不保证总时间随之降低。

**给每条解释配一个可以推翻它的实验**

如果怀疑独立请求不足，可以调整预取或展开，观察 Eligible Warp、相关流量和时间是否按预期变化。如果时间没改善，就要重新审视假设，不能只挑一项变好看的指标。

指标名称、单位和统计归一化可能随版本与架构变化，阅读当前工具的说明比记住某个百分比阈值更可靠。

参考：NVIDIA — Compute Triage Guide。

### 十一、计算瓶颈：先选对比较的峰值

GPU 的最高 TFLOPs 往往对应特定精度、矩阵路径和可能的稀疏条件。不能把普通 FP32 标量 Kernel 的吞吐，直接除以某个低精度稀疏 Tensor Core 峰值。

比较之前，先对齐输入类型、累加类型、Dense/Sparse、是否使用 Tensor Core，以及 FLOPs 的计数方法。矩阵乘加通常按乘法与加法合计 2 FLOPs，但这不表示每次都对应两条机器指令。

> GEMM 主体工作量约为 $2 \\times M \\times N \\times K$

报告"有效吞吐"时：

$$\\text{有效 FLOPs} / \\text{整个 Kernel 耗时}$$

边界 Tile 可能执行额外的填充工作，Epilogue 也会花时间。以有效问题规模计算的吞吐，和硬件实际执行操作量的统计，应分别解释。

**没有跑满，先看计算链是否被持续供给**

即使使用了 Tensor Core，也可能受制于 Shared Memory 供数、布局转换、地址指令、同步、输出写回或 Tile 数量不足。某一个执行单元忙，不代表所有计算资源都忙。

形状变化也很重要：相同 FLOPs 的两个矩阵，可能拥有不同的 Tile 覆盖率和并行度。基准应覆盖真实的 M/N/K 分布，而不是只挑一个最容易达到峰值的大方阵。

参考：NVIDIA — GPU Performance Background、Matrix Multiplication Background。

### 十二、把优化变成可复现的实验

一个有用的优化记录，可以压缩成"现象、假设、改动、预期、结果"五项。例如：热点耗时高，怀疑重复读取过多，调整 Tile 复用，预期实际流量下降，最后用测量判断是否成立。

-   **现象**：目标耗时与相关指标
-   **假设**：哪一种机制限制了性能
-   **改动**：本轮只改变什么
-   **预期**：哪些数据应该一起变化
-   **结果**：正确性、时间、资源与流量

把因果关系写在实验之前，能减少事后挑选指标的倾向。尽量一次改变一个主要因素；必须组合修改时，也要说明各项变化为何不可分开。

**一个最小但有用的对照表**

| 项目 | 基线与改动后都记录 |
| --- | --- |
| 正确性 | 误差、边界形状、重复运行 |
| 时间 | 相同条件下的中位数和波动 |
| 工作量 | 计算量与所选层级字节数 |
| 资源 | 寄存器、Shared、Launch 配置 |
| 应用收益 | 目标请求延迟或吞吐量 |

如果只是 1% 的差异，却有相近甚至更大的运行波动，就不能急着宣称优化成功。检查频率、温度、后台任务、缓存状态和样本数量，再决定结论能支持到什么程度。

最终保留能提高目标表现、又没有破坏正确性的改动。某个指标更漂亮，本身不是保留代码的理由。

### 十三、走一遍排查：流量降了，为什么仍然慢？

下面是一组人为构造的诊断练习，计算量均为 40 GFLOPs，字节数均采用 DRAM 实际流量口径。它们不是实测结果。

| 版本 | DRAM 流量 | 耗时 | 有效计算吞吐 |
| --- | --- | --- | --- |
| 基线 | 4 GB | 4 ms | 10 TFLOP/s |
| 改动 A | 2 GB | 3 ms | 13.33 TFLOP/s |
| 改动 B | 2 GB | 5 ms | 8 TFLOP/s |

A 与 B 都把流量减半，但性能方向不同。仅看流量变化，无法解释 B 为什么变慢；仅看 B 的带宽数值变低，也不能反过来证明它需要更多带宽。

假设检查发现，B 增加了每个 Block 的 Shared Memory，驻留 Block 数减少，同时出现更多发射空档。这给出了一个候选解释：复用收益可能被并行度损失抵消。

下一步可以在保持数据复用思路的前提下，减小资源占用或调整 Block/Tile，检查发射状态和耗时能否恢复。还要排除 Spill、同步与工作分布等其他变化，不能只凭两个指标相关就确定因果。

**最后回到请求总时间**

若基线请求串行耗时 20 ms，其中目标 Kernel 占 4 ms，采用 A 后变为 19 ms，整体加速约 1.053 倍。Kernel 自身的 1.33 倍加速，不会原样变成请求的加速比。

![[Assets/92d37bb259c7ed3835f586fd77e57ad4_MD5.jpg|Image]]![[Assets/cd861af57e6e790a27825223345b6cdd_MD5.jpg|Image]]![[Assets/f8e764784a0b162cc603b5a47b8845c6_MD5.jpg|Image]]![[Assets/95ad2914926860955af562b596919aa0_MD5.jpg|Image]]![[Assets/a01b756249191c65b6e27bbd7c3f02ee_MD5.jpg|Image]]![[Assets/2fd5e69443ebea8abe3c275e23b2d1d1_MD5.jpg|Image]]![[Assets/518abaadd7449191db81581d488c181c_MD5.jpg|Image]]![[Assets/418b4129b8d231c7ddc7a385fcb4c2d4_MD5.jpg|Image]]![[Assets/bfa0371aa2dce0db9dc861d0d9fda3cb_MD5.jpg|Image]]![[Assets/0cb1d180ade4ef105c4a3979431ce704_MD5.jpg|Image]]![[Assets/7cfc06d4cfaeba96b609172091e81ae0_MD5.jpg|Image]]![[Assets/f8ac19db669c1eb57ddeb4f3fbbce7da_MD5.jpg|Image]]![[Assets/179a6780f03e89ac8d33a7d651a23540_MD5.jpg|Image]]![[Assets/83c402a78aa8e5e362c6edd56f7dc121_MD5.jpg|Image]]

\[红书R\]上一篇主要介绍了 GPU 的异步执行与流水线，包括双缓冲、cp.async、Hopper TMA、mbarrier 和 Warp Specialization，以及数据就绪与缓冲区复用之间的依赖关系。  
  
\[彩虹R\]这一篇继续介绍 GPU 性能分析方法：当一个 Kernel 跑得慢，怎样判断它在等数据、等依赖，还是根本没有足够的工作？  
  
🌟本篇主要介绍：  
  
▪️ 为什么先定义优化目标，再看硬件指标  
▪️ CUDA Event 怎样测量 GPU 执行时间  
▪️ Nsight Systems 与 Nsight Compute 怎样配合  
▪️ Roofline 的计算上界、带宽上界与拐点  
▪️ 算术强度为什么必须说明字节口径  
▪️ Occupancy 为什么不是越高越好  
▪️ Active、Eligible 与 Issued Warp 的区别  
▪️ 怎样从 Stall 追踪到依赖与代码  
▪️ 为什么 Tensor Core 峰值不能随便比较  
▪️ 如何设计可复现的对照实验  
  
\[草莓R\]文中用教学算例说明了两个容易误读的现象：算术强度低，不代表带宽已经跑满；DRAM 流量减少，也不保证总时间变短。寄存器、Shared Memory、并行度和同步成本，都可能改变最终结果。  
  
性能优化不能只看一个百分比。先用时间线找到值得优化的热点，再用模型和指标提出假设，最后回到相同条件下计时，验证 Kernel 和整个应用是否真的变快。  
  
\[葡萄R\]下一篇是 GPU 体系结构系列的最后一章：多 GPU 与 AI Infra。我们会介绍 PCIe、NVLink、NVSwitch 与拓扑，再看并行推理中的通信、同步与计算配合。  
  
欢迎大家一起学习、交流，也欢迎指出内容中的问题。  
  
#GPU #CUDA #GPU体系结构 #AIInfra #大模型推理 #性能优化 #Nsight #Roofline #TensorCore #推理优化

---

### 评论

-   **A**: 催更
    -   **B**: 好 我努力\[捂脸R\]

识别 7,945 字 · 本次未扣积分 · 积分余额 1200

AI整理设置可以[点此调整](https://my.bijitongbu.site/settings)

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/400c88cb-9b7e-4ecc-bbca-fa689c0b14f4?u=https%3A%2F%2Fwww.xiaohongshu.com%2Fdiscovery%2Fitem%2F6aca52220000000015008be3%3Fapp_platform%3Dios%26app_version%3D9.49.1%26share_from_user_hidden%3Dtrue%26xsec_source%3Dapp_share%26type%3Dnormal%26xsec_token%3DCBA6HdUs52aO1-f-B7Uc37DMBIO08pt9KBy1AT6p_divc%3D%26author_share%3D1%26xhsshare%3DWeixinSession%26shareRedId%3DN0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8%26apptime%3D1792472202%26share_id%3D9e5c023aec534d4389c1de454d7a8419%26track_code%3D9Q4hJjGxp7E&s=vtoa)