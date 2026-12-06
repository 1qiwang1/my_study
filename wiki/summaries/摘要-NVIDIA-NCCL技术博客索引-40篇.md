---
title: "摘要 — NVIDIA NCCL 技术博客标签页（40 篇索引）"
doc_type: summary
directions: [通信]
tags: [AI-Infra, 通信, NCCL, 摘要]
status: active
source_version: "NVIDIA Technical Blog · /blog/tag/nccl/ · 抓取 2026-12-06"
last_verified: 2026-12-06
sources:
  - https://developer.nvidia.com/blog/tag/nccl/
---

# 摘要:NVIDIA NCCL 技术博客标签页（40 篇索引）

## 1. 资料身份与实际处理范围

- **来源**：NVIDIA 开发者博客的 NCCL 标签归档页 <https://developer.nvidia.com/blog/tag/nccl/>（英文，官方技术博客，非 NCCL 官方文档）。
- **页面形态**：首屏服务端渲染 16 条，之后靠「Load more」追加，实际走 `/blog/wp-admin/admin-ajax.php?action=get_more_posts&network_id=1&tag=nccl&page=N`，共 3 批 16/16/8，**去重后 40 篇**（2016-04-07 至 2026-11-06）。
- **本次处理深度：索引级 + 每篇一句话概要**。逐篇读取的是标题、发布日期、标注阅读时长、官方 `AI-Generated Summary` 段落和二级标题结构，**没有通读任何一篇正文**，也没有保存原图、没有跑 GPU。
- **日期口径**：页面显示日期（含 2026 年内日期），本库未与官方发布公告二次核对；正文技术结论未核对。
- 页面自报的 WordPress 标签计数为 20 篇（`/wp-json/wp/v2/tags?slug=nccl` 返回 `count: 20`），与实际 40 篇不一致，属于迁移后索引未同步；**以页面上可枚举的 40 篇为准**，这个矛盾本身也说明该归档页不能当权威清单用。

## 2. 核心问题与结论

这份材料要回答的不是「NCCL 怎么工作」，而是**「NVIDIA 官方博客在 NCCL 主题上写了什么、按什么顺序写的、哪些值得精读」**，用途是给通信方向建一个外部索引，替代「想到才搜」的散点阅读。

- **它是一份时间切片，不是一套教程**：40 篇跨越 10 年，早期是库设计说明（ring、双二叉树），近三年变成版本发布文 + 单一机制深挖 + 网络/集群基础设施三条线并行。
- **真正讲 NCCL 本体的约 24 篇**，其余约 16 篇是网络底座（Spectrum-X、AI fabric、RoCE/PIC）、算力周边（cuOpt、金融聚类、Dynamo）或平台版本（CUDA、NVSHMEM），只是正文提到了 NCCL 就被收进标签——按 tag 阅读会把信噪比稀释。
- **版本线是唯一连续的主线**：2.22（2024-09）→ 2.23 → 2.24 → 2.26 → 2.27 → 2.28（2025-11），每篇都是「新特性 + 收益口径 + 调参入口」的结构，串起来读等于一部近两年的 NCCL 演进史。
- **两个高频主题值得单独成路**：小消息延迟（对称内存、one-shot/多播、decode 侧 TP all-reduce）与运行期可观测性（Inspector 两代、Prometheus Mode、NVbandwidth、RAS）。

## 3. 核心阅读链路（按问题，而非按时间）

材料本身不是机制讲解，因此本节组织的是**阅读顺序**；每条线给出入口文章，机制细节仍回本库概念卡。

| 问题 | 该读哪几篇 | 落到本库的主卡 |
| --- | --- | --- |
| NCCL 为什么这样设计 | 2016 Fast Multi-GPU Collectives（ring + 拓扑感知 + 单 kernel）、2018 Scaling DL Training（自动调优、操作聚合）、2019 NCCL 2.4（双二叉树） | [[wiki/concepts/通信/NCCL 算法与协议]]、[[wiki/concepts/通信/Ring AllReduce]] |
| 算法/协议换代 | 2.23 PAT（对数扩展）、2.26 PAT 优化 + 隐式 launch order、2.27 对称内存低延迟内核、2.28 device API + copy engine | [[wiki/concepts/通信/NCCL Device API]]、[[wiki/concepts/通信/GPU DMA 引擎与 Copy Engine Collectives]] |
| 为什么性能不达预期 | 2025-07-22 Understanding NCCL Tuning（代价模型、过度调优反例、tuner plugin）、2.22 代价模型 API、NVbandwidth | [[wiki/concepts/通信/NCCL 代价模型]]、[[wiki/concepts/通信/NCCL 环境变量与调试]] |
| 训练跑着跑着变慢/挂了 | 2.24 RAS、2.27 CommShrink、2025-11-10 可扩展+容错应用、Inspector 两篇、Prometheus Mode | [[wiki/concepts/通信/NCCL 环境变量与调试]] |
| 跨机/跨 DC 怎么通信 | 2025-07-14 Cross-DC Deep Dive（fabric ID、ncclNet、SCATTER_XDC）、Scale-Across、Spectrum-X 遥测 | [[wiki/concepts/通信/卡间互联与超节点]]、[[wiki/concepts/通信/通信层次与硬件互联]] |
| 推理侧通信怎么优化 | 2026-06-25 TensorRT 多卡、2025-07-18 JAX 低延迟 all-reduce、2026-02-03 JAX/XLA 长上下文 | [[wiki/concepts/推理/MoE 通信]] |

## 4. 值得记住的数字（均为作者报告，本库未复现）

| 主张 | 材料给的机制/条件 | 出处 | 边界 |
| --- | --- | --- | --- |
| NVSHMEM 比 NCCL 快 36% | XLA 编译器按启发式把 CollectivePermute/小消息 AllReduce 换成 NVSHMEM，context parallel | 2026-02-03 JAX/XLA 长上下文 | Llama 3 8B、256K、GB200 NVL72，单一模型与形状 |
| 故障恢复 7.3 s（冷启动 283 s） | 影子引擎常驻 + GPU Memory Service 共享权重，不额外占 HBM | 2026-08-25 Dynamo Shadow Engine | GLM-5.2、2 worker、B200，依赖 DRA/K8s 1.34+ |
| 小消息延迟最高 9× | 对称内存 + 低延迟 kernel，NVL8 域 | 2025-07-14 NCCL 2.27 | 消息尺寸与拓扑受限，跨机不适用 |
| 多卡 LP 求解 11.4× | min-cut 划分 + SpMV 共享依赖，DGX B200 | 2026-10-07 mPDLP in cuOpt | 非零元 >10⁷ 才明显，问题规模相关 |
| 24,576 GPU 上延迟改善 180× | 双二叉树 allreduce 对比 ring，Summit 实测 | 2019-02-04 NCCL 2.4 | 极大规模型；层次化 ring 的扩展性差异需另算 |
| 定位到 13% 算力下降 | Inspector Prometheus Mode 的 job/node/GPU/communicator 标签 | 2026-05-07 Real-Time Monitoring | 案例归因，非通用收益 |

读这些数字时的统一提醒：博客口径多为「新特性 vs 该文基线」，硬件、消息尺寸、并行配置各不相同，**不可横向比较、不可直接当本库实测**。

## 5. 与已有知识的关系及提炼产物

- **未新建概念卡、未回补任何主卡**：本次只停留在索引与一句话概要，正文机制未读，按本库规则不得把索引当作已提炼。
- 已有关联主卡（后续精读时的落点）：[[wiki/concepts/通信/NCCL 算法与协议]]、[[wiki/concepts/通信/NCCL 代价模型]]、[[wiki/concepts/通信/NCCL Device API]]、[[wiki/concepts/通信/GPU DMA 引擎与 Copy Engine Collectives]]、[[wiki/concepts/通信/卡间互联与超节点]]、[[wiki/concepts/通信/NCCL 环境变量与调试]]。
- **潜在重复**：本库既有 [[wiki/summaries/摘要-NCCL技术文档]]（官方文档视角）与 [[wiki/summaries/摘要-第91篇-NCCL-Symmetric-Kernel深度分析]]（第三方深度分析）；本卡与它们不重叠——它给的是官方博客的**目录与分工**，遇到具体版本特性再回这两张卡或原文。
- 与 [[wiki/concepts/论文/NCCLX 大规模集合通信]]、[[wiki/concepts/论文/GIN 设备发起网络通信]] 的关系：博客是工程实践口径，论文是机制口径，同一结论两处出现时以论文/源码为准。

## 6. 限制、未解问题与回溯

- **只到摘要层**：一句话概要来自官方 AI 摘要段 + 章节标题，可能继承模型生成的偏差；任何数字要引用前必须回原文核对。
- **无 GPU 验证**：本文不含任何本库实测，也没有复现文中基准。
- **索引不稳**：页面靠 ajax 分批加载，且标签计数与实际条目矛盾（20 vs 40），未来增量、删改都不会反映在本卡；重抓时以页面为准并更新 `sources`。
- **未分类的归属模糊**：约 16 篇周边文章是否该留在本库索引里，取决于后续是否真的按「NCCL 视角」去读；若只想要本体，可按第 3 节五条线走。
- 完整 40 篇清单一节较长，若后续精读其中若干篇，应把概要替换为「已精读」标记并链到新的摘要/精读卡，避免本卡与精读结论重复。

## 7. 摄入登记边界

- 已按索引级登记 `wiki/.ingested.json`：`external/nvidia-blog/tag-nccl`，深度为「索引 + 逐篇一句话概要」，未提炼概念卡。
- 本卡不等于任何一篇博客已掌握；status=active 只表示索引可用，不代表技术结论已核验。

## 附:40 篇清单（按时间倒序，括注为该文性质）

### 2026（11 篇）

| 日期 | 文章 | 这篇是干嘛的 |
| --- | --- | --- |
| 2026-11-06 | [Accelerating Reinforcement Learning Weight Refit with the Reshard Collective](https://developer.nvidia.com/blog/accelerating-reinforcement-learning-weight-refit-with-the-reshard-collective/) | RL 后训练里训练卡→推理卡的权重重分片：把 refit 表述成 DTensor→DTensor 传输只搬最小数据，替代 gather+broadcast；NCCL M2N Reshard 实现，单次 refit 可达 10TB |
| 2026-10-07 | [Scaling Decision Optimization to 100M Variables with mPDLP in cuOpt](https://developer.nvidia.com/blog/scaling-decision-optimization-to-100-million-variables-and-beyond-with-mpdlp-in-nvidia-cuopt/) | 多 GPU 线性规划求解器：min-cut 图划分 + 连续 SpMV 共享依赖，单卡峰值内存降 6×，非零元 >10⁷ 后最高 11.4×（周边，非 NCCL 本体） |
| 2026-10-06 | [How DOCA GPUNetIO Unifies GPU-Initiated Networking](https://developer.nvidia.com/blog/doca-gpunetio-gda-ki-unified-gpu-networking/) | GPU 发起网络（GDA-KI）统一底座：kernel 直接驱动以太/RDMA/Verbs，CPU 退出关键路径；NCCL GIN 自 2.27 起用其开源 Verbs 路径当后端 |
| 2026-09-23 | [Validate GPU Cluster Readiness Before AI Workloads Land](https://developer.nvidia.com/blog/validate-gpu-cluster-readiness-before-ai-workloads-land/) | 上线前用真实分布式负载证明集群可跑：开源 K8s 控制器 NVCRE，三层 API 把故障归到节点与类别（如 NCCL 通信），自适应二分缩小嫌疑 |
| 2026-08-25 | [Restore LLM Inference Capacity in Seconds with Shadow Engine Recovery](https://developer.nvidia.com/blog/restore-llm-inference-capacity-in-seconds-with-shadow-engine-recovery-in-nvidia-dynamo/) | 推理进程崩溃后秒级接管：同卡常驻已初始化的影子引擎，GPU Memory Service 共享权重，7.3 s 恢复 vs 冷启动 283 s（周边） |
| 2026-08-21 | [GPU-Accelerated Clustering for Financial Instruments at Scale](https://developer.nvidia.com/blog/gpu-accelerated-clustering-for-financial-instruments-at-scale/) | GPU 对称非负矩阵分解做标的聚类：单 GB200 约 10 万标的，64 卡经 NCCL 扩到 100 万（周边，NCCL 仅作通信底座） |
| 2026-08-12 | [How to Choose Full-Stack Observability for NVIDIA AI Factories](https://developer.nvidia.com/blog/how-to-choose-full-stack-observability-for-nvidia-ai-factories/) | 「失效域 → 工具」对照：DCGM/NVSM/UFM/NetQ/NMX/BCM/Run:ai 各管哪层，并给 InfiniBand 集群的 Prometheus+Grafana 配方 |
| 2026-06-25 | [Scaling AI Inference Across Multiple GPUs Using TensorRT Multi-Device](https://developer.nvidia.com/blog/scaling-ai-inference-across-multiple-gpus-using-nvidia-tensorrt-with-multi-device-inference-support/) | TensorRT 11.0 原生多卡推理：集成 NCCL 给 AllReduce/AllGather/AlltoAll/Ring Attention，比较 AllGather-KV、Ring Attention、Ulysses 三种上下文并行 |
| 2026-05-07 | [Real-Time Monitoring and Faster Debugging with NCCL Inspector and Prometheus](https://developer.nvidia.com/blog/real-time-performance-monitoring-and-faster-debugging-with-nccl-inspector-and-prometheus/) | NCCL 2.30 的 Prometheus Mode：指标按 job/node/GPU/communicator 打标签流进 Grafana，取代 JSON 离线大存储；演示定位一次 13% 算力下降 |
| 2026-04-14 | [NVIDIA NVbandwidth: Measuring GPU Interconnect and Memory Performance](https://developer.nvidia.com/blog/nvidia-nvbandwidth-your-essential-tool-for-measuring-gpu-interconnect-and-memory-performance/) | 互连带宽/延迟测量工具：CPU↔GPU、GPU↔GPU、NVLink/PCIe、多机 MPI，用 spin kernel + event 计时剔除入队开销 |
| 2026-02-03 | [Accelerating Long-Context Model Training in JAX and XLA](https://developer.nvidia.com/blog/accelerating-long-context-model-training-in-jax-and-xla/) | 把 NVSHMEM 接进 XLA 做 context parallel：编译器按启发式自动替换 CollectivePermute/小消息 AllReduce，Llama 3 8B 256K 上比 NCCL 快 36%，JAX 零改动 |

### 2025（15 篇）

| 日期 | 文章 | 这篇是干嘛的 |
| --- | --- | --- |
| 2025-12-11 | [Next-Generation AI Factory Telemetry with Spectrum-X Ethernet](https://developer.nvidia.com/blog/next-generation-ai-factory-telemetry-with-nvidia-spectrum-x-ethernet/) | 高频流式遥测替代轮询，抓微秒级丢包与拥塞；NetQ 汇总交换机/SuperNIC/GPU/作业指标，支持 OpenTelemetry/gNMI |
| 2025-12-10 | [Enhancing Communication Observability with NCCL Inspector](https://developer.nvidia.com/blog/enhancing-communication-observability-of-ai-workloads-with-nccl-inspector/) | Inspector 入门篇：两阶段（环境变量采集 + Python 导出分析），按 communicator 给算法带宽/总线带宽/微秒耗时，跨 RoCE/IB/EFA |
| 2025-12-04 | [NVIDIA CUDA 13.1 with CUDA Tile and Performance Gains](https://developer.nvidia.com/blog/nvidia-cuda-13-1-powers-next-gen-gpu-programming-with-nvidia-cuda-tile-and-performance-gains/) | 平台大版本：CUDA Tile 编程模型（Tile IR + cuTile Python）、green context 做 SM 细粒度划分、MPS 分区、Nsight 更新（周边） |
| 2025-11-10 | [Fusing Communication and Compute with Device API and Copy Engine Collectives in NCCL 2.28](https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/) | 通信计算融合两条抓手：device API（LSA/Multimem/GIN）让 kernel 自己发起搬运；copy-engine 集合通信把 NVLink 传输从 SM 卸载，AlltoAll/AllGather 可零 SM |
| 2025-11-10 | [Building Scalable and Fault-Tolerant NCCL Applications](https://developer.nvidia.com/blog/building-scalable-and-fault-tolerant-nccl-applications/) | 运行期动态扩缩：ncclCommInit 后台非阻塞扩容、ncclCommShrink + NCCL_SHRINK_ABORT 踢故障 rank，配 Application Monitor 决策 |
| 2025-10-20 | [Scaling Large MoE Models with Wide Expert Parallelism on NVL72](https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems/) | 大 MoE 怎么摆：TensorRT-LLM 把 256 专家分到 8+ 卡，NVL72 的 130TB/s NVLink 域抵消通信，自定义 NCCL kernel + EPLB 重分布冷热专家 |
| 2025-09-09 | [Connecting Distributed Data Centers with Scale-Across Networking](https://developer.nvidia.com/blog/how-to-connect-distributed-data-centers-into-large-ai-factories-with-scale-across-networking/) | 多个地理数据中心连成一个 AI 工厂：Spectrum-XGS + 距离感知拥塞控制/自适应路由，10 km 场景 all-reduce 带宽达普通以太 1.9× |
| 2025-07-22 | [Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/) | 讲清内部代价模型与调度如何选协议/算法/CTA/chunk，为什么过度调优有害，怎么用 tuner plugin 覆盖（含 S 曲线生成 CSV 案例） |
| 2025-07-18 | [Optimizing Low-Latency Communication in Inference with JAX and XLA](https://developer.nvidia.com/blog/optimizing-for-low-latency-communication-in-inference-workloads-with-jax-and-xla/) | decode 侧 TP 小消息优化：自写单步 all-reduce kernel（H100 双向 NVLink 同时交换）+ 融合 RMSNorm，JAX FFI + 单 CUDA Graph，Gemma2 8 卡 decode 降 27% |
| 2025-07-14 | [Enabling Fast Inference and Resilient Training with NCCL 2.27](https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27/) | 版本特性：对称内存低延迟内核（小消息最高 9×）、CX8 直连 GPU 打满 800Gb/s、SHARP 扩到 AllGather/ReduceScatter、CommShrink |
| 2025-07-14 | [NCCL Deep Dive: Cross Data Center Communication and Topology Awareness](https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/) | 多 DC 硬核篇：fabric ID + 新 ncclNet API 让 NCCL 查询链路拓扑，ring/tree 最小化跨 DC 连接，含 NCCL_SCATTER_XDC 等调参 |
| 2025-06-18 | [Improved Performance and Monitoring with NCCL 2.26](https://developer.nvidia.com/blog/improved-performance-and-monitoring-capabilities-with-nvidia-collective-communications-library-2-26/) | PAT 优化把计算与执行拆到不同 warp；隐式 launch order 防多 communicator 死锁；profiler 新增 kernel/网络事件、QoS |
| 2025-05-14 | [AI Fabric Resiliency and Why Network Convergence Matters](https://developer.nvidia.com/blog/ai-fabric-resiliency-and-why-network-convergence-matters/) | 解释链路抖动为何特别伤 NCCL（假设近零丢包、无重传兜底），用 BGP PIC 预计算备份路径让收敛时间与前缀数无关 |
| 2025-03-13 | [Networking Reliability and Observability at Scale with NCCL 2.24](https://developer.nvidia.com/blog/networking-reliability-and-observability-at-scale-with-nccl-2-24/) | RAS 子系统上线：大规模监控作业健康、找无响应节点；buffer 注册扩到多机与 SHARP；NIC Fusion 取代 Port Fusion |
| 2025-01-31 | [New Scaling Algorithm and Initialization with NCCL 2.23](https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/) | 引入 PAT 让 RS/AG 在中小消息下对数扩展；ncclCommInitRankScalable 多 uniqueId 消除 all-to-one 瓶颈；初始化提速 |

### 2024 及更早（14 篇）

| 日期 | 文章 | 这篇是干嘛的 |
| --- | --- | --- |
| 2024-10-25 | [Advancing Performance with NVIDIA SHARP In-Network Computing](https://developer.nvidia.com/blog/advancing-performance-with-nvidia-sharp-in-network-computing/) | 把 all-reduce 从服务器卸载到交换机：SHARPv1（EDR，Frontera 上 MPI AllReduce 5×）→ v2 大消息 → v4，数据量减半 |
| 2024-09-16 | [Memory Efficiency, Faster Initialization, Cost Estimation with NCCL 2.22](https://developer.nvidia.com/blog/memory-efficiency-faster-initialization-and-cost-estimation-with-nvidia-collective-communications-library-2-22/) | 惰性建链把显存开销降 3.5×；ncclGroupSimulateEnd 不真跑也能估完成时间；初始化快约 90%（6.7 s→0.7 s） |
| 2024-09-06 | [Application Portability with Magnum IO NVSHMEM 3.0](https://developer.nvidia.com/blog/enhancing-application-portability-and-compatibility-across-new-platforms-using-nvidia-magnum-io-nvshmem-3-0/) | 多机多互连：机架内 NVLink、跨机架 RDMA；host-device ABI 向后兼容；CPU 辅助 IBGDA；对称堆改面向对象 |
| 2024-04-26 | [Perception Model Training for Autonomous Vehicles with Tensor Parallelism](https://developer.nvidia.com/blog/perception-model-training-for-autonomous-vehicles-with-tensor-parallelism/) | 用 PyTorch DTensor 切激活、复制权重训练多摄像头 CNN（ConvNeXt-XL），显存降且可叠加 checkpointing，给 2/4/8 卡扩展性（NVIDIA×蔚来） |
| 2024-03-06 | [CUDA Toolkit 12.4: Grace Hopper and Confidential Computing](https://developer.nvidia.com/blog/cuda-toolkit-12-4-enhances-support-for-nvidia-grace-hopper-and-confidential-computing/) | Grace Hopper 的 access-counter 页迁移算法、Hopper 机密计算 GA、CUDA Graphs 条件节点等版本更新（周边） |
| 2023-10-12 | [Networking for Data Centers and the Era of AI](https://developer.nvidia.com/blog/networking-for-data-centers-and-the-era-of-ai/) | 概念/选型文：AI factory 与 AI cloud 两类新型数据中心，InfiniBand 与 Spectrum-X 各自解决什么 |
| 2023-07-19 | [OCI Accelerates HPC, AI, DB Using RoCE and ConnectX](https://developer.nvidia.com/blog/oci-accelerates-hpc-ai-and-database-using-roce-and-nvidia-connectx/) | 云厂商案例：Oracle 自建 RoCE，用 DC-QCN（ECN + 边缘最小 PFC）三套 profile 同时服务 HPC/GPU/数据库 |
| 2023-05-29 | [Turbocharging Generative AI with Spectrum-X Networking Platform](https://developer.nvidia.com/blog/turbocharging-ai-workloads-with-nvidia-spectrum-x-networking-platform/) | 产品文：Spectrum-4 + BlueField-3 的端到端 AI 以太，自适应路由做到 95% 有效带宽，加拥塞控制与性能隔离 |
| 2023-05-25 | [Navigating Generative AI for Network Admins](https://developer.nvidia.com/blog/navigating-generative-ai-for-network-admins/) | 面向网络运维：AI 集群流量由 NCCL 原语决定，网络必须无损、rail-optimized、带隔离，按参考架构落地 |
| 2020-10-20 | [Accelerating IO in the Modern Data Center: Network IO](https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/) | Magnum IO 全栈综述：ASAP2 卸载、HPC-X/UCX 的 GPUDirect RDMA、NCCL、NVSHMEM，Selene 上 3.4 µs / 192 GB/s |
| 2019-02-04 | [Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/) | 双二叉树 allreduce：Summit 24,576 GPU 上延迟改善最高 180×；新增异步错误查询/中止 API |
| 2018-09-26 | [Scaling Deep Learning Training with NCCL](https://developer.nvidia.com/blog/scaling-deep-learning-training-nccl/) | NCCL 2.3 介绍：低延迟算法改善小消息、自动调优、操作聚合把 64 个 op 压到单次 <1 µs |
| 2017-08-08 | [NVIDIA Deep Learning SDK Update for Volta](https://developer.nvidia.com/blog/nvidia-deep-learning-sdk-update-for-volta-now-available/) | 2 分钟发布通告：cuDNN 7 + NCCL 2，V100 上多机扩展效率 90%+，无技术细节（可跳过） |
| 2016-04-07 | [Fast Multi-GPU collectives with NCCL](https://developer.nvidia.com/blog/fast-multi-gpu-collectives-nccl/) | 设计原点：拓扑感知 ring 算法、GPUDirect P2P、单个 CUDA kernel 跑完集合通信 |

## 附:只读五篇的最小路线

1. [Fast Multi-GPU Collectives](https://developer.nvidia.com/blog/fast-multi-gpu-collectives-nccl/) — ring + 拓扑感知的设计原点
2. [Understanding NCCL Tuning](https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/) — 性能问题最常落在这里
3. [NCCL 2.23](https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/) / [2.27](https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27/) / [2.28](https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/) — PAT → 对称内存 → device API 的架构级变化
4. [Building Scalable and Fault-Tolerant NCCL Applications](https://developer.nvidia.com/blog/building-scalable-and-fault-tolerant-nccl-applications/) — 大规模训练的容错实践
5. [NCCL Inspector + Prometheus](https://developer.nvidia.com/blog/real-time-performance-monitoring-and-faster-debugging-with-nccl-inspector-and-prometheus/) — 线上排障手段
