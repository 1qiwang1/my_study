---
title: 知识库总导航
tags: [AI-Infra, 索引]
---

# 知识库总导航

这是知识库的导航地图:先按主题进 MOC,再深入概念卡;溯源时回到 raw 原始资料。

## 四个学习方向

1. [[wiki/MOCs/模型]] — 最小Decoder-only基础→完整学习DeepSeek V4→再学GLM-5.3，逐阶段理解架构、组成机制与设计取舍；产物统一归入`output/模型/`。
2. [[wiki/MOCs/CUDA算子开发]] — CUDA基础、计算算子、单机通信算子、测量与融合；计算/通信统归算子开发。
3. [[wiki/MOCs/推理]] — 请求生命周期、KV与调度、执行与并行、SLO与性能归因。
4. [[wiki/MOCs/训练]] — 前反向与状态、数据/模型并行、重计算、数据流水线与恢复。

机间通信暂缓；原有目录保留，专题入口仍可使用：[[wiki/MOCs/CUDA与GPU]]、[[wiki/MOCs/算子]]、[[wiki/MOCs/通信]]、[[wiki/MOCs/Transformer 模型]]、[[wiki/MOCs/论文]]。

管理入口：[[任务管理]]（唯一任务状态）、[[知识库迭代机制方案]]（流程与模板）；术语检索见 [[wiki/MOCs/通信#术语与检索入口]]。

模板统一在现有wiki/维护目录，按 [[知识库迭代机制方案#3. 文档分类、模板与落点]] 选择；完整产物导航：[[output/README]]。

## 最新摄入

- 2026-12-06：登记 `raw/笔记同步助手/2026-10-20/` 两篇（小红书笔记存档，此前未入台账）：① [[wiki/summaries/摘要-GPU性能分析方法-从计时到Roofline]]（计时→Nsight Systems/Compute→Roofline→Occupancy/Active-Eligible-Issued→Stall→峰值口径→对照实验；9 组可复算算例，全部标为构造示例）；② [[wiki/summaries/摘要-推理框架对比-vLLM-SGLang-TensorFold-Strata]]（按容量/延迟/吞吐三诉求的选型导览，无版本与实测，不足以构成 I09 验收）。回补 [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]（NSYS/NCU 分工、`--launch-skip` 语义、回基线复测）与 [[wiki/concepts/算子/Roofline 模型]]（字节层级对齐、流量减半≠加速），并更新 [[wiki/MOCs/CUDA算子开发]]、[[wiki/MOCs/CUDA与GPU]]、[[wiki/MOCs/推理]] 与 [[wiki/concepts/推理/SGLang 推理框架]] 入口；未建 Occupancy/Stall 新卡、未跑 nsys/ncu、未核验 TensorFold/Strata 项目。

- 2026-12-06：登记外部索引 [NVIDIA 技术博客 · NCCL 标签页](https://developer.nvidia.com/blog/tag/nccl/)，新增 [[wiki/summaries/摘要-NVIDIA-NCCL技术博客索引-40篇]]（页面 ajax 分批加载，实为 40 篇而非 WP 标签计数 20 篇；覆盖 2016→2026，附五条问题式阅读线与只读五篇路线）。处理深度仅索引 + 每篇官方摘要段与章节标题的一句话概要，未通读正文、未回补概念卡；关联 [[wiki/MOCs/通信#原始资料]]。

- 2026-11-09：生成 [[output/技术报告/NCCL-Symmetric-Kernel全链路源码分析与nccl-tests-D0-R2]]；固定NCCL73cf1122与tests afd59aba，窗口注册/Host选择/设备18算法全链及D0/R2切入；执行源码生成器，未跑GPU，运行核验见任务入口。

- 2026-11-04：生成 [[output/技术报告/NCCL-Host与Device调用链-分层与P2P集合通信]]，固定 NCCL v2.30.7-1/73cf1122，补齐 Host/Device 分层、P2P 与 collective 对照、离线交互回顾；静态源码核对与构造追踪，无 GPU 实测。
- 2026-10-30：摄入最新版 [[raw/clippings/SDCSW-1198 Window Register 方案 1]]，新增 [[wiki/summaries/摘要-SDCSW-1198-Window-Register方案]] 与 [[wiki/concepts/通信/NCCL Window 注册与生命周期]]；围绕USER/RESOURCE、IPC peer表、元数据发布及回收条件回补现有卡，并校订“免IPC注册”表述。作者模拟器报告与未运行硬件性能分开，任务边界见 [[任务管理]] K12。


- 2026-10-19：输出 [[output/技术报告/NCCL-Group-Planner源码分析-从API到Kernel执行计划]]，固定官方 v2.30.7-1/73cf1122，源码比对与 A/B/C 静态追踪；回补 Group Planner 主卡，未运行 GPU。

- 2026-10-19：摄入 [[raw/clippings/SDCSW-744 SDC200 group planner 方案]]，新增 [[wiki/summaries/摘要-SDCSW-744-SDC200-group-planner方案]]、[[wiki/concepts/通信/NCCL Group 与 Kernel Planner]]；区分原生链路描述、适配设计与未验证实现。

- 2026-10-18：基于官方同步语义和既有论文生成 [[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]；主卡按 [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]] → [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]] → [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]] 阅读。包含原创机制图、LL-NCCL原图、正反例及有限生命周期模型；不是新raw摄入或GPU实测，任务边界见 [[任务管理]] K01/K01-1。

- 2026-10-13：生成 [[output/技术报告/H100与B200单机8卡互联拓扑对比]]，附 H100/B200 交互式拓扑图；依据 NVIDIA Fabric Manager 官方拓扑表更正 [[wiki/concepts/通信/卡间互联与超节点]] 中 H100 的链路数、`4+5+5+4` 分组、GPU pair 带宽误解，并补充 B200 `9+9`、NVLink 4/5 单链路带宽与 PCIe Gen5 x16 口径
- 2026-10-09：摄入 `raw/笔记同步助手/` 4 篇（异步 H2D 预取、DeepSeek V4 多卡并行选型、mKernel 融合内核、CUDA Stream 与 Event）+ 1 篇重复剪藏（zero-to-sglang 第 5 章 GitHub 页快照，与 09-27 已摄入内容重复，仅标记登记）。新建 [[wiki/concepts/训练/异步 H2D 预取与双缓冲]]、[[wiki/concepts/通信/mKernel 融合计算与两级通信]]、[[wiki/concepts/CUDA与GPU/CUDA Stream 与 Event 异步组织]] 与 4 篇摘要；更新 [[wiki/concepts/训练/张量并行]]（KV head=1 切不开、推理侧 all-reduce 数据量）、[[wiki/concepts/训练/专家并行 EP]]（EPLB/DBO/DWDP）、[[wiki/concepts/推理/PD 分离]]（vLLM connector 与传输量）、[[wiki/concepts/论文/DeepSeek-V4]]（8×B200 部署视图）、[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]（计时陷阱补例）
- 2026-10-01：论文精读 [[output/论文精读/HOCCL-论文精读-2026-10-01]]（arXiv:2609.34334v1，中科大 + 中国移动苏州 + 鹏城实验室，15 页，已投稿 IEEE；**把集合通信从 SM 上摘下来**——用 CPU 驱动的 DMA/copy engine 承载跨节点通信，实现零 SM。**问题侧新账本**：式 (1) 定义争用率 $I_{\text{sum}}$，实测 32×H800 上 PP+DP 平均占 11.2 个 SM ≈ 全卡 10%（表 1），$I_{\text{sum}}\approx10\%$ 时前向慢 8.5%、反向慢 7.7%（图 2b），TP/EP 争用率为 0（属前台流量不与计算重叠）。**方法**：Stream Manager 用 `cuStreamWriteValue32/WaitValue32` + flag pool + 三态状态机（idle→DMA copying→RNIC）重建 stream 顺序语义；P2P 执行器把 staging buffer 放在**同 PCIe switch、到 RNIC 等距的对称 GPU** 上，配 chunk 流水与多 QP 掩盖 5× DMA 启动延迟；调度器把用户集合 $C$ 按式 (2) 放大成 $T$（RDMA 流诱发 NVLink 转发流量）再做 Birkhoff-like 阶段分解（式 6–11）。**结果**：节点内 1 GB P2P 192.2 GB/s（比 NCCL-8SM 高 23%），跨节点 48.8 GB/s ≈ CX-5 线速；端到端 6.7B +2.4%、32B +5.1%，VCCL 因注册抖动（尖峰 20–30 ms）反而比 NCCL 慢 9.0%；**All-to-All 16 GPU 上 NCCL-8SM 仍快 17%**，适用条件是「SM 越稀缺越值钱」。归约类算子（AllReduce/ReduceScatter）明确出界、回退 NCCL。原文 12 图 2 表全部截取入 `Assets/`，11 条公式 + Listing 1 落实；新建 [[wiki/concepts/通信/GPU DMA 引擎与 Copy Engine Collectives]]，登记进 [[output/论文精读/论文精读-索引]]
- 2026-10-01：补录 [[output/论文精读/NCCLZ-论文精读-2026-09-23]]（arXiv:2605.12396v2，Stevens Institute of Technology，12 页）——该精读 2026-09-23 已写完，但**既未登记 `output/论文精读/论文精读-索引.md`、也未提交 git**，会导致按索引去重时被误判为未读，本轮补齐状态：索引新增一行、把原先只用文字指针的图 5（第 V-D 节视觉质量对比）与图 7（第 V-E 节 AllToAll）改为真实嵌入（`Assets/` 内 10 张原图现全部入文），并新增图文核验记录一节。核心内容：量化放 NCCL 接口边界、无损熵编码放设备原语内，REA 以式 (1) 的暴露关键路径时间 $\widehat{T}_c$ 在 Raw/FixedLen/GPU Huffman 间做 break-even 选择，8-slot（4 MiB）批帧对齐 Simple 协议 slot 账本且不改主机 proxy；压缩率 QMCPack 3.05→4.63→8.25×、CESM-ATM 至 9.65×（表 I），端到端 AllReduce 最高 3.13×、跨 8–32 节点最高 6.56×（正文口径，图 7 标注 6.93×）
- 2026-09-30：生成 [[output/技术报告/CUDA-RDC与Unity编译流程说明]]（用两张 Mermaid 流程图区分 RDC 分离编译与 Unity 非分离编译，明确 CUDA 编译单元、`nvlink` Device Link、Host Link、`-rdc=true` 与 `-fPIC` 的边界，并补充 `.so` 构建、常见错误和 NCCL Unity Build 判定清单）
- 2026-09-28：存量论文精读 [[output/论文精读/SLAI-T-Rex-论文精读-2026-09-28]]（arXiv:2607.20145v3，SLAI 深圳循环区研究院 65 位作者，75 页；昇腾 CloudMatrix384 + 910C(64 GB) 上对 DeepSeek-V4 家族做全参后训练。**通信侧**：表 1 把单步通信(占总设备时间 52.2%/40.76 s)按并行维度归因——TP+DP 归约 48.4% > PP P2P 36.7%(多为接收侧阻塞) > **EP AllToAllV 仅 14.5%**，与本库「A2A 是 MoE 瓶颈」的推理侧叙事方向相反，差异是「消息尺寸 × 原语频次 × 拓扑域」的场景函数；延迟分解 $T_{\text{step}}=T_{\text{comp}}+T^{\text{non-overlapped}}_{\text{comm}}+T_{\text{bubble}}+T_{\text{idle}}$ 实测 41/38/7/15%，Parallel Folding 让 ETP 的 AG/RS **从拓扑上消失**(图 4 题注)，共享专家前移遮蔽 393 µs 阻塞 D2H 同步(图 5)；**放弃 DualPipeV 改 VPP** 的两条理由(峰值显存已 51.7–54.6 GB + 目标重叠对象只占通信 14.5%)给出 [[wiki/concepts/论文/DualPipe 流水线调度]] 的反例条件；MFU 阶梯 11.67→25.80→27.00→34.22%(+14.13 pp 来自并行编排 > +7.22 pp kernel，**口径论文未定义**)。**算子侧**：稀疏注意力族约占非通信 kernel 时间 1/4，MatMulV3 是操作数加载受限(MTE2 96.3% ≫ MAC 52.5%)；AuraKernel 用 $\min_p\max\{T_{\text{MTE1..scalar}}\}$(式 1) 做 tiling 初值 + K-Search 树 + 技能蒸馏，1.09–11.90×，反直觉发现「静态知识库在非 CUDA 平台限制探索空间」；mHC/SwiGLU/RoPE 融合(表 8，最高 8.86×)靠「哪些张量被物化、哪条边界对 autograd 可见、哪种 dtype 跨全局内存」而非更快算术。原文 11 张图存入 `Assets/`，18 表 16 公式全部落实；新建 [[wiki/concepts/通信/MoE 训练通信瓶颈归因]]、[[wiki/concepts/论文/AuraKernel 运筹引导算子优化]]，更新 [[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]]、[[wiki/concepts/论文/DualPipe 流水线调度]]、[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/通信/卡间互联与超节点]]、[[wiki/concepts/论文/mHC 流形约束超连接]]
- 2026-09-28：存量论文精读 [[output/模型/RedKnot-MLA-论文精读-2026-09-28]]（arXiv:2609.07008v1，小红书 + 北大 + 华为云 + 上交 + 北京通明湖；RedKnot-MLA 把 head-aware 复用落到 MLA 上：**packed latent 永不切分**，改在逻辑头输出贡献上分解——因 $W_a$ 无偏置且头通道不交叉可切片，$z=z_{\text{off}}+z_{\text{online}}$ 在 $W_b$ 前精确可加(式 1–4)；文档离线在**规范位置 0** 建带证书(含 **TP 几何**)的代际原子 artifact，须**所有 TP rank 验证书后才进任何 reuse 专用集合通信**否则回退；在线靠 RoPE 正交性把查询旋转 $-\Delta_i$(式 5)+ 受保护行集合 $A=Q\cup N\cup D\cup B_{128}\cup I_{\text{top}}\cup T_{32K}$(式 6)+ 自适应 MoE fanout(式 7–8)；Flash-0731 3F–37R–3F、56/8 头上界 75.29%，Pro-0813 3F–55R–3F、112/16 为 78.89%；8×H200 TP8 实测热 artifact TTFT 2.91/3.20/2.02/3.84×，256K 三数据集配对 F1 0.5723→0.6047、EM 0.4167→0.4583、物理 token 行省 78.3%，MultiFieldQA-en **−0.0281**；≈2.0× QPS 为作者报告初步证据(无并发 trace)，冷启动/算力曲线/质量保留三组数字分别是模型投影、解析外推与设计目标；**四个不可互换账本**(逻辑头行/物理 token 行/主算子/实测 wall-clock)与其对 TP barrier 消除的诉求直接对接 [[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]]；更新 [[wiki/concepts/论文/RedKnot-MLA 离线在线复用]] 把摘要级转述升级为一手公式/算法/逐数据集表格并部分清偿其「Local/Global 划分如何确定」待深挖，原文 5 张图存入 `Assets/`)
- 2026-09-28：原文复刻 zero-to-sglang part2 第 1 章《mini-sglang：推理引擎长什么样》至 [[output/教程指南/mini-sglang-推理引擎长什么样]]（逐字节保留正文/代码块/图片引用，原文 4 张插图下载至 `output/images/`；原文存档 [[raw/clippings/zero-to-sglang-part2第1章-mini-sglang推理引擎长什么样]]，更新 [[wiki/concepts/推理/SGLang 推理框架]] 来源）
- 2026-09-27：原文复刻 zero-to-sglang 第 4 章《推理的核心数据结构：KV Cache》至 [[output/教程指南/推理的核心数据结构入门-KVCache]]（正文/公式/图片引用逐行保留，原文 3 张插图下载至 `output/images/`；在 §2.2/§3.1/§3.2/§4 的 Prefill-Decode 计算处插入「讲解·参数说明」块逐符号解释 $B,T,l,L,n_{kv},d_h,s$ 与公式因子；原文存档 [[raw/clippings/zero-to-sglang-第4章-推理的核心数据结构入门]]，更新 [[wiki/concepts/推理/KV Cache]] 来源）
- 2026-09-27：原文复刻 zero-to-sglang 第 5 章《Benchmark 入门》至 [[output/教程指南/LLM推理Benchmark实战指南]]（逐字节保留正文/公式/图片引用，原文 8 张插图下载至 `output/images/`；原文存档 [[raw/clippings/zero-to-sglang-第5章-Benchmark入门]]；清偿 [[wiki/concepts/推理/LLM 推理延迟指标]]「TTFT/TPOT 的量化测量方法」待深挖）
- 2026-09-26：存量论文精读 [[output/模型/FlashMemory-DeepSeek-V4-论文精读-2026-09-26]]（arXiv:2606.09079v3，Independent Researchers + Tencent + 港科大广州 + 清华；LSA 前瞻稀疏注意力：Memory Indexer（双编码器、第 10/12/20 三层 OR 并集、τ=64、Sigmoid 阈值 0.5）每窗口预测未来需求并从 CPU cold mirror 召回关键 CSA 块，解耦训练 1 GPU·小时收敛；平均 KV 驻留 13.5% 精度 +0.6（76.9→77.5），1M 上下文 0.30× FLOPs、3.73→0.37 GB、8×H20 PD 分离吞吐 2.8×/并发 2.7×；三条硬边界（无上下文不 O(1)、MRCR 76→48、2× 长度泛化天花板）与 NCCL 关联（此 LSA 非 NCCL LSA、驻留稀疏改变传输量模型）；更新 [[wiki/concepts/论文/FlashMemory LSA 前瞻稀疏注意力]] 补一手公式/表格/系统细节并清偿其「待深挖」首项，原文 4 张图存入 `Assets/`）
- 2026-09-26：存量论文精读 [[output/模型/CLSA-论文精读-2026-09-26]]（arXiv:2606.06467v1，Microsoft Research + 清华；YOIO/CLSA：在 YOCO 的 KV 共享之上把共享延伸到路由——单个 indexer 全网只算一次 token 级 top-$k$、16 个 cross-decoder 层复用，解码路由项从 DSA 的逐层 $\eta LN$ 降为全局一次 $\eta N$；两阶段蒸馏（共识目标 $\bar A$、$\lambda=0.1$）；4B/B200+vLLM 实测 $W_2=2048$（1:16）覆盖约 80% 注意力打分、CE 差 ≤0.006 近无损，128K 解码 7.6×、端到端 17.1×、逐层延迟 2.28→0.31ms；新建 [[wiki/concepts/论文/CLSA 跨层稀疏注意力]]，更新 [[wiki/concepts/论文/YOCO 解码器-解码器架构]] 与 [[wiki/concepts/论文/跨层 KV 复用与索引复用]] 补一手数据并部分回应「共享索引是否成瓶颈」，原文 7 张图存入 `Assets/`）
- 2026-09-22：存量论文精读 [[output/模型/YOCO-U-论文精读-2026-09-22]]（arXiv:2604.01220v1，Microsoft Research + 清华；YOCO decoder-decoder + 浅层 Self-Decoder 递归（USD，默认 $T=3$/$2\times$ FLOPs）：全局 KV Cache $O(ND)$ 与 $T$ 无关、prefill 线性；等 FLOPs 下游平均 +4.45、省 62% tokens、数学 Thinking SFT +24.4%；H100+Nano-vLLM 实测 prefill ~$10\times$ Transformer/~$20\times$ RINS、KV 显存相对 RINS 省 ~$38\times$、decode 仅让 5%；更新 [[wiki/concepts/论文/YOCO 解码器-解码器架构]] 补一手公式/实验/消融并部分清偿其「递归步数最优点」待深挖，原文 10 张图存入 `Assets/`）
- 2026-09-21：存量论文精读 [[output/模型/mHC残差流剖析-论文精读-2026-09-21]]（arXiv:2609.05309v1，Huawei；对 DeepSeek-V4-Flash 0731 checkpoint 四流 mHC 做真前向剖析：$n_{\mathrm{eff}}$ 读 1.998/写 1.775、主导流按深度重组、层 22–42 混合器 $\delta=0.009$ 近恒等；干预实测后段换 $\bm I_4$ 仅 PPL +1.9% 而浅层 +41.4%、浅层换成 Token mean 仅 +0.2%；新建 [[wiki/concepts/Transformer 模型/残差流利用率诊断与干预]]，更新 [[wiki/concepts/论文/mHC 流形约束超连接]] 把其「实证」小节从二手转述升级为一手数据并否定「四流可收缩为 2 流」，论文 15 个图元存入 `Assets/`）
- 2026-09-20：存量论文精读 [[output/模型/mHC-论文精读-2026-09-20]]（arXiv:2512.24880v2，DeepSeek-AI；Birkhoff 双随机流形约束 + Sinkhorn-Knopp 20 迭代 + TileLang kernel 融合 + DualPipe 扩展，n=4 开销 6.7%；更新 [[wiki/concepts/论文/mHC 流形约束超连接]] 补一手公式/消融/系统细节并清偿其「待深挖」首项，原文 8 张图存入 Assets/）
- 2026-09-20：生成 [[output/教程指南/Roofline-性能分析使用指南]]（基于 [[wiki/concepts/算子/Roofline 模型]] 与两份摘要原创整合：公式与脊点、读图三细节、四步实战流程、Prefill/Decode 落点、CPU/GPU 工具链、三误判与速查清单，附来源追溯）
- 2026-09-20：摄入 [[raw/clippings/Roofline 性能分析模型：完整介绍与使用指南-CSDN博客]]（CPU/HPC 视角通用教程），更新 [[wiki/concepts/算子/Roofline 模型]]（OI 术语对照、CPU 峰值手算、点在屋顶之下的解读、垂直/水平移动策略、多层 roofline、ERT/LIKWID/Intel Advisor 工具链），新增 [[wiki/summaries/摘要-Roofline-CSDN完整介绍与使用指南]]
- 2026-09-19：存量论文精读 [[output/模型/DeepSeek-V3.2-论文精读-2026-09-19]]（arXiv:2512.02556v1，DSA + Scaling GRPO + Agentic 任务合成；新建 [[wiki/concepts/论文/GRPO 大规模 RL 稳定性技术]]，更新 [[wiki/concepts/论文/DeepSeek Sparse Attention (DSA)]] 补一手结构/训练配方细节并清偿部分「待深挖」，原文 9 张图存入 Assets/）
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
- 2026-09-01：新增 [[output/模型/DeepSeek-V3技术报告-深度分析]]（DeepSeek-V3 技术报告深度分析，链接 [[raw/PDFs/2412.19437v2.pdf]]）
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

- [[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]] → [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]] → [[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]]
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
- `模型` — 完整模型架构、Attention/FFN/MoE、残差与跨层共享

## 待办与知识缺口

统一查 [[任务管理]]：A系列=模型，K系列=CUDA算子开发，I系列=推理，T系列=训练，D系列=暂缓的机间/非主线事项，C系列=已有产物清偿的旧待办。本页不再复制任务状态。

TTFT/TPOT测量方法已有 [[output/教程指南/LLM推理Benchmark实战指南]]；真实负载下的验证仍待进行，不能把“方法已写”与“实验完成”混同。

## 复习队列

Review按 `human_reviewed_at` 生成：有效日期超过30天为到期；缺失/null为人工复习记录未知。AI编辑只记录 `last_verified`，历史 `last_reviewed` 不自动视为人工复习证据。

2026-10-17迁移口径：94张历史卡的人工复习记录均未知；旧 `last_reviewed` 中58张超过30天，仅是历史内容日期统计，不等于58张已确认遗忘。人工复习和掌握程度待用户逐项确认。
