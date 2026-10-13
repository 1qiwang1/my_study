---
title: 知识库总导航
tags: [AI-Infra, 索引]
---

# 知识库总导航

这是知识库的导航地图:先按主题进 MOC,再深入概念卡;溯源时回到 raw 原始资料。

## 主题地图(MOC)

- [[wiki/MOCs/通信]] — NCCL、AllReduce、拓扑优化
- [[wiki/MOCs/训练]] — Megatron、TP/SP/DP
- [[wiki/MOCs/推理]] — KV Cache、DeepEP、Mooncake、低延迟通信
- [[wiki/MOCs/算子]] — 计算算子、通信算子
- [[wiki/MOCs/CUDA与GPU]] — CUDA 编程、GPU 架构、P2P 与同步
- [[wiki/MOCs/论文]] — 论文精读
- [[wiki/MOCs/Transformer 模型]] — Transformer 架构、模型压缩

## 最新摄入

- 2026-10-13：生成 [[output/技术报告/H100与B200单机8卡互联拓扑对比]]，附 H100/B200 交互式拓扑图；依据 NVIDIA Fabric Manager 官方拓扑表更正 [[wiki/concepts/通信/卡间互联与超节点]] 中 H100 的链路数、`4+5+5+4` 分组、GPU pair 带宽误解，并补充 B200 `9+9`、NVLink 4/5 单链路带宽与 PCIe Gen5 x16 口径
- 2026-10-09：摄入 `raw/笔记同步助手/` 4 篇（异步 H2D 预取、DeepSeek V4 多卡并行选型、mKernel 融合内核、CUDA Stream 与 Event）+ 1 篇重复剪藏（zero-to-sglang 第 5 章 GitHub 页快照，与 09-27 已摄入内容重复，仅标记登记）。新建 [[wiki/concepts/训练/异步 H2D 预取与双缓冲]]、[[wiki/concepts/通信/mKernel 融合计算与两级通信]]、[[wiki/concepts/CUDA与GPU/CUDA Stream 与 Event 异步组织]] 与 4 篇摘要；更新 [[wiki/concepts/训练/张量并行]]（KV head=1 切不开、推理侧 all-reduce 数据量）、[[wiki/concepts/训练/专家并行 EP]]（EPLB/DBO/DWDP）、[[wiki/concepts/推理/PD 分离]]（vLLM connector 与传输量）、[[wiki/concepts/论文/DeepSeek-V4]]（8×B200 部署视图）、[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]（计时陷阱补例）
- 2026-10-01：论文精读 [[output/论文精读/HOCCL-论文精读-2026-10-01]]（arXiv:2609.34334v1，中科大 + 中国移动苏州 + 鹏城实验室，15 页，已投稿 IEEE；**把集合通信从 SM 上摘下来**——用 CPU 驱动的 DMA/copy engine 承载跨节点通信，实现零 SM。**问题侧新账本**：式 (1) 定义争用率 $I_{\text{sum}}$，实测 32×H800 上 PP+DP 平均占 11.2 个 SM ≈ 全卡 10%（表 1），$I_{\text{sum}}\approx10\%$ 时前向慢 8.5%、反向慢 7.7%（图 2b），TP/EP 争用率为 0（属前台流量不与计算重叠）。**方法**：Stream Manager 用 `cuStreamWriteValue32/WaitValue32` + flag pool + 三态状态机（idle→DMA copying→RNIC）重建 stream 顺序语义；P2P 执行器把 staging buffer 放在**同 PCIe switch、到 RNIC 等距的对称 GPU** 上，配 chunk 流水与多 QP 掩盖 5× DMA 启动延迟；调度器把用户集合 $C$ 按式 (2) 放大成 $T$（RDMA 流诱发 NVLink 转发流量）再做 Birkhoff-like 阶段分解（式 6–11）。**结果**：节点内 1 GB P2P 192.2 GB/s（比 NCCL-8SM 高 23%），跨节点 48.8 GB/s ≈ CX-5 线速；端到端 6.7B +2.4%、32B +5.1%，VCCL 因注册抖动（尖峰 20–30 ms）反而比 NCCL 慢 9.0%；**All-to-All 16 GPU 上 NCCL-8SM 仍快 17%**，适用条件是「SM 越稀缺越值钱」。归约类算子（AllReduce/ReduceScatter）明确出界、回退 NCCL。原文 12 图 2 表全部截取入 `Assets/`，11 条公式 + Listing 1 落实；新建 [[wiki/concepts/通信/GPU DMA 引擎与 Copy Engine Collectives]]，登记进 [[output/论文精读/论文精读-索引]]
- 2026-10-01：补录 [[output/论文精读/NCCLZ-论文精读-2026-09-23]]（arXiv:2605.12396v2，Stevens Institute of Technology，12 页）——该精读 2026-09-23 已写完，但**既未登记 `output/论文精读/论文精读-索引.md`、也未提交 git**，会导致按索引去重时被误判为未读，本轮补齐状态：索引新增一行、把原先只用文字指针的图 5（第 V-D 节视觉质量对比）与图 7（第 V-E 节 AllToAll）改为真实嵌入（`Assets/` 内 10 张原图现全部入文），并新增图文核验记录一节。核心内容：量化放 NCCL 接口边界、无损熵编码放设备原语内，REA 以式 (1) 的暴露关键路径时间 $\widehat{T}_c$ 在 Raw/FixedLen/GPU Huffman 间做 break-even 选择，8-slot（4 MiB）批帧对齐 Simple 协议 slot 账本且不改主机 proxy；压缩率 QMCPack 3.05→4.63→8.25×、CESM-ATM 至 9.65×（表 I），端到端 AllReduce 最高 3.13×、跨 8–32 节点最高 6.56×（正文口径，图 7 标注 6.93×）
- 2026-09-30：生成 [[output/技术报告/CUDA-RDC与Unity编译流程说明]]（用两张 Mermaid 流程图区分 RDC 分离编译与 Unity 非分离编译，明确 CUDA 编译单元、`nvlink` Device Link、Host Link、`-rdc=true` 与 `-fPIC` 的边界，并补充 `.so` 构建、常见错误和 NCCL Unity Build 判定清单）
- 2026-09-28：存量论文精读 [[output/论文精读/SLAI-T-Rex-论文精读-2026-09-28]]（arXiv:2607.20145v3，SLAI 深圳循环区研究院 65 位作者，75 页；昇腾 CloudMatrix384 + 910C(64 GB) 上对 DeepSeek-V4 家族做全参后训练。**通信侧**：表 1 把单步通信(占总设备时间 52.2%/40.76 s)按并行维度归因——TP+DP 归约 48.4% > PP P2P 36.7%(多为接收侧阻塞) > **EP AllToAllV 仅 14.5%**，与本库「A2A 是 MoE 瓶颈」的推理侧叙事方向相反，差异是「消息尺寸 × 原语频次 × 拓扑域」的场景函数；延迟分解 $T_{\text{step}}=T_{\text{comp}}+T^{\text{non-overlapped}}_{\text{comm}}+T_{\text{bubble}}+T_{\text{idle}}$ 实测 41/38/7/15%，Parallel Folding 让 ETP 的 AG/RS **从拓扑上消失**(图 4 题注)，共享专家前移遮蔽 393 µs 阻塞 D2H 同步(图 5)；**放弃 DualPipeV 改 VPP** 的两条理由(峰值显存已 51.7–54.6 GB + 目标重叠对象只占通信 14.5%)给出 [[wiki/concepts/论文/DualPipe 流水线调度]] 的反例条件；MFU 阶梯 11.67→25.80→27.00→34.22%(+14.13 pp 来自并行编排 > +7.22 pp kernel，**口径论文未定义**)。**算子侧**：稀疏注意力族约占非通信 kernel 时间 1/4，MatMulV3 是操作数加载受限(MTE2 96.3% ≫ MAC 52.5%)；AuraKernel 用 $\min_p\max\{T_{\text{MTE1..scalar}}\}$(式 1) 做 tiling 初值 + K-Search 树 + 技能蒸馏，1.09–11.90×，反直觉发现「静态知识库在非 CUDA 平台限制探索空间」；mHC/SwiGLU/RoPE 融合(表 8，最高 8.86×)靠「哪些张量被物化、哪条边界对 autograd 可见、哪种 dtype 跨全局内存」而非更快算术。原文 11 张图存入 `Assets/`，18 表 16 公式全部落实；新建 [[wiki/concepts/通信/MoE 训练通信瓶颈归因]]、[[wiki/concepts/论文/AuraKernel 运筹引导算子优化]]，更新 [[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]]、[[wiki/concepts/论文/DualPipe 流水线调度]]、[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/通信/卡间互联与超节点]]、[[wiki/concepts/论文/mHC 流形约束超连接]]
- 2026-09-28：存量论文精读 [[output/论文精读/RedKnot-MLA-论文精读-2026-09-28]]（arXiv:2609.07008v1，小红书 + 北大 + 华为云 + 上交 + 北京通明湖；RedKnot-MLA 把 head-aware 复用落到 MLA 上：**packed latent 永不切分**，改在逻辑头输出贡献上分解——因 $W_a$ 无偏置且头通道不交叉可切片，$z=z_{\text{off}}+z_{\text{online}}$ 在 $W_b$ 前精确可加(式 1–4)；文档离线在**规范位置 0** 建带证书(含 **TP 几何**)的代际原子 artifact，须**所有 TP rank 验证书后才进任何 reuse 专用集合通信**否则回退；在线靠 RoPE 正交性把查询旋转 $-\Delta_i$(式 5)+ 受保护行集合 $A=Q\cup N\cup D\cup B_{128}\cup I_{\text{top}}\cup T_{32K}$(式 6)+ 自适应 MoE fanout(式 7–8)；Flash-0731 3F–37R–3F、56/8 头上界 75.29%，Pro-0813 3F–55R–3F、112/16 为 78.89%；8×H200 TP8 实测热 artifact TTFT 2.91/3.20/2.02/3.84×，256K 三数据集配对 F1 0.5723→0.6047、EM 0.4167→0.4583、物理 token 行省 78.3%，MultiFieldQA-en **−0.0281**；≈2.0× QPS 为作者报告初步证据(无并发 trace)，冷启动/算力曲线/质量保留三组数字分别是模型投影、解析外推与设计目标；**四个不可互换账本**(逻辑头行/物理 token 行/主算子/实测 wall-clock)与其对 TP barrier 消除的诉求直接对接 [[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]]；更新 [[wiki/concepts/论文/RedKnot-MLA 离线在线复用]] 把摘要级转述升级为一手公式/算法/逐数据集表格并部分清偿其「Local/Global 划分如何确定」待深挖，原文 5 张图存入 `Assets/`)
- 2026-09-28：原文复刻 zero-to-sglang part2 第 1 章《mini-sglang：推理引擎长什么样》至 [[output/教程指南/mini-sglang-推理引擎长什么样]]（逐字节保留正文/代码块/图片引用，原文 4 张插图下载至 `output/images/`；原文存档 [[raw/clippings/zero-to-sglang-part2第1章-mini-sglang推理引擎长什么样]]，更新 [[wiki/concepts/推理/SGLang 推理框架]] 来源）
- 2026-09-27：原文复刻 zero-to-sglang 第 4 章《推理的核心数据结构：KV Cache》至 [[output/教程指南/推理的核心数据结构入门-KVCache]]（正文/公式/图片引用逐行保留，原文 3 张插图下载至 `output/images/`；在 §2.2/§3.1/§3.2/§4 的 Prefill-Decode 计算处插入「讲解·参数说明」块逐符号解释 $B,T,l,L,n_{kv},d_h,s$ 与公式因子；原文存档 [[raw/clippings/zero-to-sglang-第4章-推理的核心数据结构入门]]，更新 [[wiki/concepts/推理/KV Cache]] 来源）
- 2026-09-27：原文复刻 zero-to-sglang 第 5 章《Benchmark 入门》至 [[output/教程指南/LLM推理Benchmark实战指南]]（逐字节保留正文/公式/图片引用，原文 8 张插图下载至 `output/images/`；原文存档 [[raw/clippings/zero-to-sglang-第5章-Benchmark入门]]；清偿 [[wiki/concepts/推理/LLM 推理延迟指标]]「TTFT/TPOT 的量化测量方法」待深挖）
- 2026-09-26：存量论文精读 [[output/论文精读/FlashMemory-DeepSeek-V4-论文精读-2026-09-26]]（arXiv:2606.09079v3，Independent Researchers + Tencent + 港科大广州 + 清华；LSA 前瞻稀疏注意力：Memory Indexer（双编码器、第 10/12/20 三层 OR 并集、τ=64、Sigmoid 阈值 0.5）每窗口预测未来需求并从 CPU cold mirror 召回关键 CSA 块，解耦训练 1 GPU·小时收敛；平均 KV 驻留 13.5% 精度 +0.6（76.9→77.5），1M 上下文 0.30× FLOPs、3.73→0.37 GB、8×H20 PD 分离吞吐 2.8×/并发 2.7×；三条硬边界（无上下文不 O(1)、MRCR 76→48、2× 长度泛化天花板）与 NCCL 关联（此 LSA 非 NCCL LSA、驻留稀疏改变传输量模型）；更新 [[wiki/concepts/论文/FlashMemory LSA 前瞻稀疏注意力]] 补一手公式/表格/系统细节并清偿其「待深挖」首项，原文 4 张图存入 `Assets/`）
- 2026-09-26：存量论文精读 [[output/论文精读/CLSA-论文精读-2026-09-26]]（arXiv:2606.06467v1，Microsoft Research + 清华；YOIO/CLSA：在 YOCO 的 KV 共享之上把共享延伸到路由——单个 indexer 全网只算一次 token 级 top-$k$、16 个 cross-decoder 层复用，解码路由项从 DSA 的逐层 $\eta LN$ 降为全局一次 $\eta N$；两阶段蒸馏（共识目标 $\bar A$、$\lambda=0.1$）；4B/B200+vLLM 实测 $W_2=2048$（1:16）覆盖约 80% 注意力打分、CE 差 ≤0.006 近无损，128K 解码 7.6×、端到端 17.1×、逐层延迟 2.28→0.31ms；新建 [[wiki/concepts/论文/CLSA 跨层稀疏注意力]]，更新 [[wiki/concepts/论文/YOCO 解码器-解码器架构]] 与 [[wiki/concepts/论文/跨层 KV 复用与索引复用]] 补一手数据并部分回应「共享索引是否成瓶颈」，原文 7 张图存入 `Assets/`）
- 2026-09-22：存量论文精读 [[output/论文精读/YOCO-U-论文精读-2026-09-22]]（arXiv:2604.01220v1，Microsoft Research + 清华；YOCO decoder-decoder + 浅层 Self-Decoder 递归（USD，默认 $T=3$/$2\times$ FLOPs）：全局 KV Cache $O(ND)$ 与 $T$ 无关、prefill 线性；等 FLOPs 下游平均 +4.45、省 62% tokens、数学 Thinking SFT +24.4%；H100+Nano-vLLM 实测 prefill ~$10\times$ Transformer/~$20\times$ RINS、KV 显存相对 RINS 省 ~$38\times$、decode 仅让 5%；更新 [[wiki/concepts/论文/YOCO 解码器-解码器架构]] 补一手公式/实验/消融并部分清偿其「递归步数最优点」待深挖，原文 10 张图存入 `Assets/`）
- 2026-09-21：存量论文精读 [[output/论文精读/mHC残差流剖析-论文精读-2026-09-21]]（arXiv:2609.05309v1，Huawei；对 DeepSeek-V4-Flash 0731 checkpoint 四流 mHC 做真前向剖析：$n_{\mathrm{eff}}$ 读 1.998/写 1.775、主导流按深度重组、层 22–42 混合器 $\delta=0.009$ 近恒等；干预实测后段换 $\bm I_4$ 仅 PPL +1.9% 而浅层 +41.4%、浅层换成 Token mean 仅 +0.2%；新建 [[wiki/concepts/Transformer 模型/残差流利用率诊断与干预]]，更新 [[wiki/concepts/论文/mHC 流形约束超连接]] 把其「实证」小节从二手转述升级为一手数据并否定「四流可收缩为 2 流」，论文 15 个图元存入 `Assets/`）
- 2026-09-20：存量论文精读 [[output/论文精读/mHC-论文精读-2026-09-20]]（arXiv:2512.24880v2，DeepSeek-AI；Birkhoff 双随机流形约束 + Sinkhorn-Knopp 20 迭代 + TileLang kernel 融合 + DualPipe 扩展，n=4 开销 6.7%；更新 [[wiki/concepts/论文/mHC 流形约束超连接]] 补一手公式/消融/系统细节并清偿其「待深挖」首项，原文 8 张图存入 Assets/）
- 2026-09-20：生成 [[output/教程指南/Roofline-性能分析使用指南]]（基于 [[wiki/concepts/算子/Roofline 模型]] 与两份摘要原创整合：公式与脊点、读图三细节、四步实战流程、Prefill/Decode 落点、CPU/GPU 工具链、三误判与速查清单，附来源追溯）
- 2026-09-20：摄入 [[raw/clippings/Roofline 性能分析模型：完整介绍与使用指南-CSDN博客]]（CPU/HPC 视角通用教程），更新 [[wiki/concepts/算子/Roofline 模型]]（OI 术语对照、CPU 峰值手算、点在屋顶之下的解读、垂直/水平移动策略、多层 roofline、ERT/LIKWID/Intel Advisor 工具链），新增 [[wiki/summaries/摘要-Roofline-CSDN完整介绍与使用指南]]
- 2026-09-19：存量论文精读 [[output/论文精读/DeepSeek-V3.2-论文精读-2026-09-19]]（arXiv:2512.02556v1，DSA + Scaling GRPO + Agentic 任务合成；新建 [[wiki/concepts/论文/GRPO 大规模 RL 稳定性技术]]，更新 [[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]] 补一手结构/训练配方细节并清偿部分「待深挖」，原文 9 张图存入 Assets/）
- 2026-09-18：存量论文精读 [[output/论文精读/Mooncake-论文精读-2026-09-18]]（arXiv:2407.00079v4，FAST'25 Best Paper；新建精读文档与 [[output/论文精读/论文精读-索引]]，更新 [[wiki/concepts/论文/Mooncake 解耦推理架构]] 补 §9 相关系统对比并清偿其「待深挖」）
- 2026-09-17：摄入 **DeepSeek-V4 家族与长上下文 KV 压缩** 一批（2 篇笔记同步助手 + 10 篇 arXiv + 3 篇剪藏 + 补录 1 篇 PDF）。新建 [[wiki/concepts/论文/DeepSeek-V4.1-Flash]]、[[wiki/concepts/论文/DeepSeek-V4]]、[[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]]、[[wiki/concepts/论文/跨层 KV 复用与索引复用]]、[[wiki/concepts/论文/YOCO 解码器-解码器架构]]、[[wiki/concepts/论文/mHC 流形约束超连接]]、[[wiki/concepts/论文/FlashMemory LSA 前瞻稀疏注意力]]、[[wiki/concepts/论文/RedKnot-MLA 离线在线复用]]、[[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]]、[[wiki/concepts/推理/长上下文 KV Cache 压缩]]、[[wiki/concepts/通信/NCCL Topo 模型与 MLOPart]]、[[wiki/concepts/CUDA与GPU/共享内存分块 Tiling 优化]]；更新 [[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
- 2026-09-17：摄入 [[raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构]]（CED + CSA2 + FP4 → 890 B/token）与 [[raw/笔记同步助手/2026-09-11/DeepSeek V4.1 也转向了采用YOCO]]；新建 [[wiki/summaries/摘要-DeepSeek-V4.1-Flash-模型结构]]、[[wiki/summaries/摘要-YOCO与跨层稀疏注意力]]、[[wiki/summaries/摘要-DeepSeek-V4家族论文群]]、[[wiki/summaries/摘要-长上下文推理优化-FlashMemory与RedKnot]]、[[wiki/summaries/摘要-SLAI-T-Rex-Ascend后训练]]
- 2026-09-17：摄入 [[raw/clippings/第91篇 - NCCL Symmetric Kernel （对称内核）深度分析文档]]、[[raw/clippings/SDCSW-12785 二代 topo 设计说明书]]、[[raw/clippings/【LeetGPU-day3】Shared Memory 优化矩阵乘法和转置]]，并补录 [[raw/PDFs/2607.02043v1.pdf]]（Kairos）
- 2026-09-14：更新 [[output/技术报告/Device-API-LSA与Symmetric-AllReduce-报告]]，增补 AGxLL_R/RSxLD_AGxST 有效 Warp 与路径带宽模型、部署验证，并嵌入三份交互式 HTML 图表
- 2026-09-14：摄入 [[raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new]]，新增 [[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]] 与 [[wiki/summaries/摘要-AGxLL_R与RSxLD_AGxST专题分析-new]]；更新 [[wiki/concepts/通信/NCCL 代价模型]]、[[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]、[[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]
- 2026-09-08：摄入 `raw/笔记同步助手/2026-09-08/`（3 篇）。新建 [[wiki/concepts/算子/Grouped GEMM]]、[[wiki/concepts/通信/卡间互联与超节点]]、[[wiki/concepts/通信/Mooncake 分层存储与硬件交互]]；更新 [[wiki/concepts/论文/Mooncake 解耦推理架构]]、[[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/通信/通信层次与硬件互联]]
- 2026-09-08：摄入 zero-to-sglang 第2章 推理入门（Datawhale 课程，[原文](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.md)；原剪藏文件已丢失），更新 [[wiki/concepts/推理/Prefill 与 Decode]]（步间串行/步内并行、训练 vs 推理成本、Prefill/Decode FLOPs 与内存流量）、[[wiki/concepts/算子/Roofline 模型]]（GEMM AI 推导 + LLaMA-7B@A100 实例），新增 [[wiki/summaries/摘要-zero-to-sglang-推理入门]]
- 2026-09-07：摄入 `raw/笔记同步助手/`（14 篇,推理并行 TP/PP/DP/EP/CP、PD 分离、AF 分离、KV Cache、NUMA、Roofline、CUDA Reduce、2026 AI Infra 研究方向）。新建 [[wiki/concepts/训练/上下文并行 CP]]、[[wiki/concepts/训练/专家并行 EP]]、[[wiki/concepts/推理/PD 分离]]、[[wiki/concepts/推理/AF 分离]]、[[wiki/concepts/CUDA与GPU/NUMA 与 NUMA 亲和性]]、[[wiki/concepts/算子/Roofline 模型]]、[[wiki/concepts/算子/规约 Reduce 算子]]；更新 KV Cache、Prefill 与 Decode、计算访存比、MoE 通信、Mooncake
- 2026-09-03：生成 [[output/技术报告/单机8卡-AllReduce-从Host到Device完整流程]]（串通 nccl-tests、NCCL Host planner、kernel launch、Ring channel/chunk 数据搬运、AGxLL_R 分支与完成语义）
- 2026-09-03：摄入 [[raw/clippings/nccl-tests AllReduce 端到端测试流程]]，新增 [[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]] 与 [[wiki/summaries/摘要-2026-09-03-nccl-tests-AllReduce端到端流程]]
- 2026-09-03：摄入 [[raw/clippings/CUDA Stream 与 NCCL 每 GPU Rank 映射]]，新增 [[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]] 与 [[wiki/summaries/摘要-2026-09-03-CUDA-Stream与NCCL-Rank映射]]
- 2026-09-01：新增 [[output/技术报告/GIN-设备发起网络通信-深度分析]]（GPU-Initiated Networking for NCCL 深度分析，链接 [[raw/PDFs/2511.15076v2.pdf]]）
- 2026-09-01：新增 [[output/技术报告/DeepSeek-V3技术报告-深度分析]]（DeepSeek-V3 技术报告深度分析，链接 [[raw/PDFs/2412.19437v2.pdf]]）
- 2026-09-01：摄入剪藏 [[raw/clippings/【NCCL】Ring Allreduce]]（ring 理论分析：通信下界/冗余=通信/延迟主导换 tree），新增 [[wiki/summaries/摘要-NCCL-Ring-Allreduce-剪藏]]，更新 [[wiki/concepts/通信/Ring AllReduce]]
- 2026-09-01：摄入 raw/PDFs/（3 篇 arXiv 论文 + 6 本五道口沈腾「源码深度解读」：NCCL/DeepEP/vLLM/SGLang/Mooncake/Megatron-LM），新增 [[wiki/summaries/摘要-2026-09-01-Codex对话-NCCL-Ring-AllReduce-源码深读]]，更新 [[wiki/concepts/通信/Ring AllReduce]]、[[wiki/concepts/通信/NCCL 算法与协议]]、[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]，新建 [[wiki/concepts/推理/SGLang 推理框架]]
- 2026-08-25：[[wiki/summaries/摘要-2026-08-25-AGxLL_R固定与动态CTA分阶段对照]]（219固定1 CTA vs 211动态CTA，新增[[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]）
- 2026-08-24:[[wiki/summaries/摘要-2026-08-24-Codex对话-合并访存Coalescing]](合并访存,新建 [[wiki/concepts/CUDA与GPU/合并访存 Coalescing]])
- 2026-08-24:[[wiki/summaries/摘要-Bank-Conflict-剪藏合集]](bank conflict 三篇,含来源纠错,更新 [[wiki/concepts/CUDA与GPU/共享内存与 Bank 冲突]])
- 2026-08-24:[[wiki/summaries/摘要-AllReduce-LSA-Multimem性能测试]]、[[wiki/summaries/摘要-DeepEP-V2架构与混合通信]]、[[wiki/summaries/摘要-DeepEP性能测试与参数模型]]
- 2026-08-24:[[wiki/summaries/摘要-2026-08-24-AGxLL_R分阶段计时与8卡实测]](L2/GMEM、分阶段插桩、polling 计数与 8-rank 实测)
- 2026-08-23:[[wiki/summaries/摘要-2026-08-23-Codex对话-DeviceAPI与AGxLLR深读]](Device API 全景、AGxLL_R、LSA/Multimem、共享内存、SIMT/SIMD、H20 规格)
- 2026-08-23:[[wiki/summaries/摘要-NCCL-EP]](NCCL EP 论文,含 [[wiki/concepts/论文/NCCL EP]]、[[wiki/concepts/论文/DeepEP 通信内核]])
- 2026-08-21:[[wiki/summaries/NCCL-RSxLD_AGxST-Kernel-源码流程]]
- 2026-08-21:[[wiki/summaries/AGxLL_R-Kernel-阶段完成时间测量方案]]
- 2026-08-21:[[wiki/summaries/本机-Codex-NCCL与H20工作汇总]]
- 2026-08-21:[[wiki/summaries/vLLM-Custom-AllReduce-多卡通信与拓扑优化]]
- 2026-08-21:[[wiki/summaries/NCCL-Symmetric-Kernel-拆解]]
- 2026-08-21:批量摄入 AI Infra 26 篇文档(详见 `wiki/.ingested.json`)

## 概念卡

概念卡按模块分文件夹存放(`wiki/concepts/<模块>/`):

通信:

- [[wiki/concepts/通信/NCCL]]、[[wiki/concepts/通信/集合通信原语]]、[[wiki/concepts/通信/AllReduce]]、[[wiki/concepts/通信/Ring AllReduce]]
- [[wiki/concepts/通信/NCCL 算法与协议]]、[[wiki/concepts/通信/NCCL 内部机制与拓扑发现]]
- [[wiki/concepts/通信/Custom AllReduce (vLLM)]]、[[wiki/concepts/通信/NVLink SHARP (NVLS)]]、[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
- [[wiki/concepts/通信/PCIe 拓扑与通信性能]]、[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]
- [[wiki/concepts/通信/通信层次与硬件互联]]、[[wiki/concepts/通信/NCCL 代价模型]]、[[wiki/concepts/通信/NCCL 环境变量与调试]]
- [[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]]
- [[wiki/concepts/通信/卡间互联与超节点]]、[[wiki/concepts/通信/Mooncake 分层存储与硬件交互]]
- [[wiki/concepts/通信/MoE 训练通信瓶颈归因]]
- [[wiki/concepts/通信/NCCL Topo 模型与 MLOPart]]
- [[wiki/concepts/通信/NCCL Device API]]、[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]、[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]、[[wiki/concepts/通信/NCCL 实验能力前置检查]]
- [[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]]
- [[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
- [[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]
- [[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]
- [[wiki/concepts/通信/AGxLL_R 内核数据流]]、[[wiki/concepts/通信/LSA 与 Multimem 寻址与同步]]
- [[wiki/concepts/通信/NCCL LL recvReduce polling 计数]]
- [[wiki/concepts/通信/AllReduce LSA 与 Multimem 性能分区]]、[[wiki/concepts/通信/DeepEP ElasticBuffer 与混合通信路径]]、[[wiki/concepts/通信/DeepEP Token Layout 与 Warp Scheduling]]、[[wiki/concepts/通信/DeepEP 性能参数与拐点]]、[[wiki/concepts/通信/mKernel 融合计算与两级通信]]

训练:

- [[wiki/concepts/训练/张量并行]]、[[wiki/concepts/训练/序列并行]]、[[wiki/concepts/训练/数据并行]]、[[wiki/concepts/训练/流水线并行]]、[[wiki/concepts/训练/分布式训练进程组]]
- [[wiki/concepts/训练/上下文并行 CP]]、[[wiki/concepts/训练/专家并行 EP]]
- [[wiki/concepts/训练/激活重计算]]、[[wiki/concepts/训练/计算访存比]]、[[wiki/concepts/训练/异步 H2D 预取与双缓冲]]

推理:

- [[wiki/concepts/推理/LLM 推理延迟指标]]、[[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/推理/FlashAttention]]、[[wiki/concepts/推理/Prefill 与 Decode]]、[[wiki/concepts/推理/SGLang 推理框架]]
- [[wiki/concepts/推理/PD 分离]]、[[wiki/concepts/推理/AF 分离]]
- [[wiki/concepts/推理/长上下文 KV Cache 压缩]]
- [[wiki/concepts/论文/NCCL EP]]、[[wiki/concepts/论文/DeepEP 通信内核]](MoE 设备发起通信)

论文(跨模块视图,卡片归入各主题模块):

- [[wiki/concepts/论文/NCCLX 大规模集合通信]]、[[wiki/concepts/论文/GIN 设备发起网络通信]]、[[wiki/concepts/论文/DeepSeek-V3]]、[[wiki/concepts/论文/Mooncake 解耦推理架构]]、[[wiki/concepts/论文/MLA 多头潜在注意力]]、[[wiki/concepts/论文/MTP 多 token 预测]]、[[wiki/concepts/论文/DualPipe 流水线调度]]、[[wiki/concepts/论文/NCCL EP]]、[[wiki/concepts/论文/DeepEP 通信内核]]
- **DeepSeek-V4 家族与长上下文(2026-09-17 摄入)**：[[wiki/concepts/论文/DeepSeek-V4]]、[[wiki/concepts/论文/DeepSeek-V4.1-Flash]]、[[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]]、[[wiki/concepts/论文/GRPO 大规模 RL 稳定性技术]]
- 架构路线：[[wiki/concepts/论文/YOCO 解码器-解码器架构]]、[[wiki/concepts/论文/CLSA 跨层稀疏注意力]]、[[wiki/concepts/论文/跨层 KV 复用与索引复用]]、[[wiki/concepts/论文/mHC 流形约束超连接]]
- 推理与服务：[[wiki/concepts/论文/FlashMemory LSA 前瞻稀疏注意力]]、[[wiki/concepts/论文/RedKnot-MLA 离线在线复用]]
- 训练平台：[[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]]、[[wiki/concepts/论文/AuraKernel 运筹引导算子优化]]

CUDA / 基础:

- [[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]、[[wiki/concepts/CUDA与GPU/CUDA 编程要点]]
- [[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]]
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]、[[wiki/concepts/CUDA与GPU/H20 与远端 GPU GMEM 延迟]]
- [[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]
- [[wiki/concepts/CUDA与GPU/共享内存与 Bank 冲突]]、[[wiki/concepts/CUDA与GPU/合并访存 Coalescing]]、[[wiki/concepts/CUDA与GPU/SIMT 与 SIMD]]
- [[wiki/concepts/CUDA与GPU/共享内存分块 Tiling 优化]]
- [[wiki/concepts/CUDA与GPU/NUMA 与 NUMA 亲和性]]、[[wiki/concepts/算子/Roofline 模型]]、[[wiki/concepts/算子/规约 Reduce 算子]]
- [[wiki/concepts/CUDA与GPU/CUDA Stream 与 Event 异步组织]]
- [[wiki/concepts/算子/Grouped GEMM]]
- [[wiki/concepts/Transformer 模型/Transformer 架构]]、[[wiki/concepts/Transformer 模型/模型量化与剪枝]]、[[wiki/concepts/Transformer 模型/残差流利用率诊断与干预]]

## 标签聚合

- `AI-Infra` — 全部知识库内容
- `通信` — NCCL、AllReduce、拓扑
- `训练` — 分布式训练、Megatron
- `推理` — LLM 推理框架、KV Cache
- `算子` — 计算 / 通信算子
- `CUDA` — CUDA 编程与 GPU 架构
- `论文` — 论文精读
- `模型` — Transformer、量化剪枝

## 待办与知识缺口

- [x] 摄入 AI Infra 26 篇文档(含 8 篇空壳占位,已标记)
- [x] 补 NCCL Device API 概念卡
- [x] 补 NCCL Copy Engine collectives 概念卡（→ [[wiki/concepts/通信/GPU DMA 引擎与 Copy Engine Collectives]]）
- [ ] NCCL EP HT 模式性能数据补充(论文发布时未公开,等后续版本)
- [ ] GPI 后端能力/依赖矩阵、GDAKI vs GPI 实测对比
- [ ] 补 ZeRO 数据并行优化概念卡
- [ ] 每周跑一次 Lint 和复习队列
- [ ] GPU 侧 Roofline 自动化工具(Nsight Compute/ncu)多层 roofline 实测;本机 ERT/LIKWID 经验脊点对照理论值
- [ ] DeepSeek-V4.1-Flash 的 HSI 后训练损失形式(报告未公开)
- [ ] Reuse 模式"仅改 Q"的表达缺口在真实任务上的定位
- [ ] HSI 候选池大小(2048 块 × 8 位置)与质量/成本的敏感度扫描
- [ ] Ascend 与 NVIDIA 同规模 MoE 后训练的 MFU 横向对比
- [ ] `NCCL_SYM_KERNEL` / `NCCL_SYM_CTAS` 在 H20 8-rank 的取值扫描
- [ ] 补 Sinkhorn–Knopp 归一化概念卡(算法/收敛性/Jacobian 结构/GPU kernel 化;mHC 与残差流剖析两篇都依赖)
- [ ] 补 Birkhoff 多面体与双随机矩阵概念卡(谱范数 1、对乘法封闭、置换矩阵凸包三条性质)
- [ ] 补 Hyper-Connections(HC, arXiv:2409.19606)本体概念卡(静态+动态分量组合、Res/Pre/Post 原始参数化)
- [ ] 获取并精读 stream collapse 分析(arXiv:2606.03483, 120M/360M nanoGPT HC 模型)——arXiv:2609.05309v1 的直接对话对象,库内无 PDF
- [ ] 残差流利用率:后段混合器可省的结论能否从推理侧外推到训练侧(需训练时 routing margins 与 mixer 轨迹)

各概念卡「待深挖」缺口汇总(2026-08-29,摄入/归档时持续更新):

**通信 / NCCL**
- [[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]] — 补当前 checkout 的 harness 行号、blocking/nonblocking 与 `agg_iters` 计时差异
- [[wiki/concepts/通信/NCCL Device API]] — GIN backend 的 CPU progress 与硬件依赖矩阵;GPI vs GDAKI 能力对比
- [[wiki/concepts/通信/NCCL]] — 多机 GIN / PXN 细节
- [[wiki/concepts/通信/GPU DMA 引擎与 Copy Engine Collectives]] — 单卡 DMA 引擎数量与并发度、`cudaMemcpyAsync` 何时派发到 CE 而非 SM kernel、跨 NVLink 的 CE 实测带宽曲线
- [[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]] — 多机 GIN 路径的 symmetric kernel
- [[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]] — H20 远端 load/store 链路方向与带宽差异实测
- [[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]] — 固定 vs 动态 CTA 同机回测;未插桩 baseline 量化真实收益
- [[wiki/concepts/通信/AllReduce LSA 与 Multimem 性能分区]] — 同一 CUDA Event 边界复测分区交叉点
- [[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]] — 跨 GPU/rank/数据类型泛化；自动回归实际 CTA、活跃 Warp 与路径占比

**推理**
- [[wiki/concepts/推理/KV Cache]] — PagedAttention 与 RadixAttention 实现细节
- [[wiki/concepts/推理/MoE 通信]] — EP + Prefill/Decode 分离后的通信预算实测
- [[wiki/concepts/推理/FlashAttention]] — FlashAttention-2/3 与分页注意力差异
- [[wiki/concepts/推理/LLM 推理延迟指标]] — TTFT/TPOT 的量化测量方法

**训练**
- [[wiki/concepts/训练/流水线并行]] — 1F1B、ZB1P、virtual PP 调度细节
- [[wiki/concepts/训练/数据并行]] — ZeRO 1/2/3 与 DP 的关系
- [[wiki/concepts/训练/计算访存比]] — Roofline 模型在具体 GPU 上的量化应用

**CUDA / GPU**
- [[wiki/concepts/CUDA与GPU/CUDA Stream 的设备归属与 NCCL Rank 映射]] — 对照当前 nccl-tests checkout 补 stream 创建、`startColl/completeColl` 与 Event 行号
- [[wiki/concepts/CUDA与GPU/共享内存与 Bank 冲突]] — H20 上 8B/16B 访问的 bank 行为实测;padding/swizzle 取舍
- [[wiki/concepts/CUDA与GPU/合并访存 Coalescing]] — H20 扇区/缓存行粒度事务合并实测
- [[wiki/concepts/CUDA与GPU/H20 与远端 GPU GMEM 延迟]] — H20 P2P 确认与 pointer-chasing 实测
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]] — 统一报告模板(event boundary、warmup、iterations)

**论文**
- [[wiki/concepts/论文/NCCL EP]] — HT 模式多节点性能;LL combine 落后 DeepEP 5-12% 的原因
- [[wiki/concepts/论文/DeepEP 通信内核]] — normal(HT) warp pipeline;NVSHMEM/IBGDA vs GIN 性能矩阵
- [[wiki/concepts/论文/GIN 设备发起网络通信]] — GIN window 寻址与流控;GPI 部署矩阵
- [[wiki/concepts/论文/Mooncake 解耦推理架构]] — Splitwise/DistServe 与 Mooncake 的差异

**模型 / Transformer**
- [[wiki/concepts/Transformer 模型/残差流利用率诊断与干预]] — 训练侧外推;$n=3$ 重训练对照;Token mean 的跨语料鲁棒性;层 22 attention 侧尖峰的成因
- [[wiki/concepts/论文/mHC 流形约束超连接]] — Sinkhorn 迭代次数与投影精度/开销权衡曲线;Single-Pass 近似误差 vs 融合 kernel 收益的定量对照;与 V4.1-Flash 实现的差异

## 复习队列

> 由 Review 操作生成,按 `last_reviewed` 最久优先。
