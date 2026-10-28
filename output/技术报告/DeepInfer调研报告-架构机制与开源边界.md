---
title: "DeepInfer调研报告：架构、关键机制与开源边界"
doc_type: technical-report
subtype: mechanism
directions: [推理, CUDA算子开发]
tags: [AI-Infra, DeepInfer, DeepSeek, 推理引擎, MoE]
status: active
provenance: original
source_version: "deepseek-ai/DeepInfer@553741557a57df44a46fb3ab72b6aafeaf945337"
last_verified: 2026-10-28
human_reviewed_at: null
sources:
  - https://github.com/deepseek-ai/DeepInfer/tree/553741557a57df44a46fb3ab72b6aafeaf945337
  - https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/doc/inference_deployment_qa.md
  - https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/examples/README.md
  - https://github.com/deepseek-ai/deepseek-recipe
---

# DeepInfer调研报告：架构、关键机制与开源边界

> 调研日期：2026-10-28。套用本库「机制讲解」模板，围绕“它是什么→一次请求如何执行→为什么有效→证据支持到哪里→当前是否适合使用”展开。本文研究对象是 **DeepSeek-AI 的 DeepInfer 推理引擎**，不是其他同名论文或产品。
>
> 实际范围：阅读固定提交的官方文档、Python/C++ 调度与运行时关键代码、基准绘图脚本和测试说明；没有构建引擎、下载模型权重、访问远程实验环境或运行 GPU/NPU。官方生产架构与离线开源代码分开解释，源码阅读不等于运行验证。另有[静态阅读版](../../Assets/DeepInfer-55374155-reader.html)。

## 1. 核心答案与学习目标

**DeepInfer 是围绕 DeepSeek 模型与特定硬件协同优化的推理引擎。当前公开版本提供 DeepSeek-V4.1-Flash 的离线推理及规模化服务需要的核心执行能力，并未交付完整线上服务栈。** 它将模型执行、算子、MoE 并行、负载均衡、推测解码和 CPU/GPU 调度放在同一套运行时内优化。[S1]

它最值得学习的不是一个孤立的“更快 kernel”，而是三组配合关系：

1. **Attention DP + MoE EP + EPLB**：Attention 按请求分担，专家计算跨设备汇聚，热点专家再复制、重排。扩大 EP 的收益依赖通信域、实际 batch 和专家负载。
2. **模型状态复用 + SWA bounded replay**：压缩/共享的 block KV 与每层滑动窗口状态分开管理；只重放受限后缀减少 prefill 工作，同时明确引入近似及状态恢复边界。
3. **DSpark + 异步调度**：让有限验证预算倾向于更可能被接受的草稿前缀，并将 CPU 调度、上一轮结果处理与当前设备计算重叠。

对当前知识库，结论是：**适合作为推理引擎与算子协作的源码案例；当前不能把它当成既有 H20 环境的直接部署方案。** 官方支持清单为 NVIDIA SM100 与 Huawei Ascend 950，没有列出 H20。本文不将“未列出支持”扩大成“理论上无法移植”，也不外推 SM100 图表到 H20。[S1]

读完应能回答：为什么“未公开 KV cache 系统”不等于“引擎没有 KV cache”？为什么支持 CP 却不代表生产在用 CP？为什么 Decode 图中的 tok/s 不能脱离接受率解释？为什么 mask/compact 等价不代表截断与完整重算等价？

## 2. 背景、基线与适用范围

### 2.1 基线问题：单步变快，服务未必同比变快

朴素自回归循环是：CPU 选请求和 batch，GPU 前向与采样，CPU 等结果、更新序列，再调度下一步。Decode 计算粒度较小，CPU 的结果处理和下一轮准备可能让 GPU 空转。MoE 又会把同一轮时间绑定在最慢的专家 rank 上：平均负载低并不能避免热点卡拖慢整个通信域。长上下文还引入历史 KV 的驻留、命中与恢复成本。[S2、S5]

DeepInfer 的思路是同时减少三类浪费：重复状态计算、专家权重/激活处理成本，以及设备在 CPU 工作期间的等待。收益不能简单相乘，因为优化可能改变另一环的 batch、数据布局和调度依赖；一次请求最终仍受资源不足、通信和尾延迟约束。

### 2.2 版本与硬件清单

| 项目 | 本次核对结果 | 不能推出什么 |
| --- | --- | --- |
| 代码版本 | `553741557a57df44a46fb3ab72b6aafeaf945337`，提交时间 2026-10-25 11:59:27 UTC；本次读取 `main` 后固定 | 不保证以后 main 保持相同行为 |
| 模型 | README 列出 DeepSeek-V4.1-Flash；示例默认 `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 不代表支持 V3、V4、GLM 或任意 Hugging Face 模型 |
| 官方硬件 | NVIDIA SM100 GPU；Huawei Ascend 950 NPU | 不代表所有 Blackwell 型号或其他 NVIDIA/Ascend 代际已验证 |
| 基础环境 | Linux、GCC ≥13、Python 3.12；NVIDIA 使用 CUDA 13，Ascend 使用 CANN 9.2 | Windows 是本文编辑环境，不是官方推理运行环境 |
| 依赖快照 | NVIDIA 锁定 `torch==2.13.0+cu132`、`flash-attn-4==4.0.0b34`；Ascend 为 `torch==2.13.0+cpu`、`torch-npu==2.13.0rc1` | 不能仅满足“CUDA 13”就假定完整依赖兼容 |
| 许可 | DeepInfer 仓库 Apache-2.0；deepseek-recipe 是独立 MIT 项目 | 引擎许可不替代权重与依赖各自的许可 |

依据：[S1、S3、S14、S16]。权重 revision、所有子模块的实际构建产物及编译器细节尚未组成可复现实验清单；源码 zip 不包含完整子模块内容。本次没有执行安装或兼容性验证。

### 2.3 与 vLLM、SGLang 的关系

官方说明 DeepInfer 最初主要基于 vLLM，并受到 SGLang、TensorRT-LLM 启发。这说明其工程来源，不能直接推出“与当前 vLLM 接口完全兼容”“任意模型可无修改迁移”或“全面更快”。本轮没有建立三者的同版本、同模型、同硬件、同 SLO 对照，因此只比较定位，不做性能排名。[S1]

本篇主要问题是引擎如何组织执行，故存入 `output/技术报告/`；它不是 V4/V4.1 完整模型架构学习的替代物，不改变 [[任务管理]] A01→A05→A08 的阶段顺序。

## 3. 总体结构与机制地图

### 3.1 先分清完整系统和开源引擎

![[Assets/DeepInfer-55374155-architecture_overview-original.png]]

**图1｜官方原图引用。** DeepSeek-AI，*DeepSeek V4.1 Flash Inference Deployment Q&A*，“Inference system overview”，提交 `55374155`，原文件 `doc/images/architecture_overview.png`。[S2] 按该仓库 Apache-2.0 许可保留来源；未改图内数据与标注。

**读图：** 从上方 JSON 请求进入 Recipe，再沿黑色箭头看 Entrypoint、各阶段负载均衡与 VE/P/D 服务；蓝色箭头表示 KV cache 路径，底部是独立的 3FS 存储。图中 Prefill 与 Decode 内部各有 EPLB。它支持“生产系统需要计算、路由和缓存协作”的结论。**这是官方完整生产系统参考图，不是当前仓库全部已开源模块的清单。** 图中的数据流也不等于所有请求必经独立 VE，纯文本请求不需要图像编码。

| 层次 | 当前公开能力/描述 | 责任边界 |
| --- | --- | --- |
| 协议与 token | 独立项目 deepseek-recipe，转换协议、渲染 prompt、编解码及流式解析 | 不执行模型、工具或 HTTP 传输；其 server 示例使用 mock inference [S16] |
| 引擎 | 离线请求、调度、状态/缓存缓冲、模型前向、采样、结构化输出 | 本次主要源码阅读对象 [S4–S9] |
| 算子/通信 | FlashMLA、DeepGEMM、DeepEP、DeepSelect、TileKernels、TileLang 等 | 具体硬件路径与依赖版本需分别核验；不能由 README 名字确定每个 batch 的实际 kernel [S1、S14] |
| 完整缓存服务 | Q&A 描述独立存储、元数据匹配、拉取与 swap-in | README 明确完整 KV cache 系统未随本次发布提供 [S1、S2] |
| VE/P/D 分离与跨 DP 路由 | 已有相关引擎能力，Q&A 披露生产设计 | 完整分离服务、Prefill/Decode 跨副本负载均衡未包含在发布中 [S1] |

### 3.2 一次离线调用的源码入口

![[Assets/DeepInfer-55374155-engine-flow-original.svg]]

**图2｜本库原创源码结构示意。** 依据 [S4–S9]，不表示实测时间或设备并发；SVG 为可编辑源。

**读图：** 从 `LLM.generate()` 向右追踪请求入队、C++ scheduler 和 worker，再向下进入设备前向/采样；返回路径处理结果并在结束时排空在途请求。右侧区分运行时已有的 KV/state 缓冲与未完整公开的外部缓存服务。关键结论是“调度、状态与算子连接成引擎”，不能把图中模块顺序直接当 GPU 完成顺序。

| 读代码的问题 | 文件与关键符号 | 本次实际核对内容 |
| --- | --- | --- |
| 离线入口与模型路径 | `examples/offline_inference.py`；`examples/_config.py::resolve_model_path/create_llm` | 默认 checkpoint、本地路径规则、先设设备/env 再导入运行时 [S3] |
| 请求与返回值 | `deepinfer/entrypoints/llm.py::LLM.generate/_add_request/_run_engine` | 拷贝采样参数、生成 request ID、提交请求、循环 step、克隆结果、flush [S4] |
| 引擎的一步 | `deepinfer/engine/llm_engine.py::LLMEngine.step/_execute_model_async_step` | 调度、clone/zero 状态、worker 调用及延迟释放登记 [S5] |
| CPU 调度 | `csrc/engine/scheduler.hpp::Scheduler::_schedule/schedule` | Python 调用的 scheduler 实际在 C++；输出 batch metadata [S6] |
| 前向与采样 | `deepinfer/worker/worker.py::Worker.execute_model_step` | 当前 forward→上一轮 post-process→当前 sample；按 prompt/ZOS 决定当前结果处理时机 [S7] |
| KV/state 缓冲 | `deepinfer/worker/cache_engine.py::CacheEngine` | KV 格式、state cache 与设备缓冲管理确实存在 [S8] |
| 模型主体 | `deepinfer/model_executor/models/deepseek.py::DeepseekModel/DeepseekForCausalLM` | 前向、采样入口和 EPLB 初始化；不是全文逐算子证明 [S9] |

## 4. 关键过程：数据、状态与依赖

### 4.1 Attention DP、MoE EP 与 EPLB

DP（Data Parallelism，数据并行）让不同 rank 处理不同请求/序列；EP（Expert Parallelism，专家并行）把 MoE 专家分布到不同设备。一个 token 在 Attention 阶段属于本请求所在 rank，到 MoE 时按路由送往专家持有者，完成专家计算后再合并回请求的数据流。这是层内不同算子的分工，**不能把 DP64 × EP64 算成 4,096 张 GPU**。同一设备集合可同时承担两个并行角色；示例默认 CP=1 时 `dp_size=ep_size`。[S2、S3]

EPLB（Expert-Parallel Load Balancing）处理专家侧热点，不等于跨引擎的请求负载均衡。公开策略区分 logical expert 与 physical expert：前者是模型语义中的专家，后者是设备上真实存放的专家副本。`rebalance_experts_global()` 先为热点分配冗余副本，再由 `_batch_greedy_indices()` 根据历史逐步负载分配物理槽位；目标涉及各历史 step 的最慢 rank，而不只看所有 step 的平均总量。权重搬移另由 `expert_model_parallel_shuffle_inplace()` 等路径处理。[S10]

官方生产建议 Prefill EP2–8/DP2–8，优先取 HBM 放得下的较小组；Decode EP64–128/DP64–128，倾向较大的 Wide-EP 域；当前生产描述不使用 TP 或 CP。但 README/示例确实提供 balanced CP 与 `--cp`，所以这里是**已实现能力与生产选择的差别**。[S1–S3]

### 4.2 SWA bounded replay：恢复哪份状态，近似发生在哪里

SWA（Sliding Window Attention）只读取局部历史，但多层递推会使高层的历史状态依赖更早 token。不能因为窗口是 128，就断言“精确恢复任意层只需原始最后 128 token”。Q&A 对其 CED 解码器部分指出：精确恢复要让最后 2,560 token 经过 20 个 decoder 层；bounded replay 只重放短后缀，并把可见键限制在重放区间内，得到**近似 SWA 状态**。[S2]

从位置 `s` 开始重放，对位置 `i` 的 query，Q&A 给出的键可见域为 `[max(s, i−127), i]`。缺掉的更早依赖不会因窗口限制自动恢复。其成本与整段上下文长度解耦，但仍与层数、窗口、模型和 batch 有关；不能把“有界”写成所有维度上的零成本。

这里有两种使用场景，不能混在一起：

- **Encoder 缓存恢复**：block KV 命中而 SWA state 缺失时，回退一个 block，重放最后 128 token 以恢复状态；已命中的 block KV 保持复用，不因此全部重算或覆盖。
- **Decoder prefill 截断**：在该模型的 encoder/decoder 状态共享结构下，避免对 decoder 做完整 prefill，只重建必要 SWA 后缀；生成的 decoder SWA 用于后续 decode，不进入 prefix cache。

README 推荐 `compact` 与 `KEEP_TOKENS=140`，Q&A 又出现 128-token 窗口、134-token 保护/存储跨度。它们分别涉及算法窗口、推测回退余量和具体实现保留长度，**不是同一个参数随意取整**；本次不把 140 宣称为已推导出的数学最小值。[S1、S2]

源码中 `YocoMetadataMixin` 区分 `mask` 与 `compact`：mask 保留完整 query 布局而改变可见域，compact 以 gather 索引构造保留 token 的紧凑 metadata。官方 L1 验证可见键、位置和 slot 等元数据，L2 用固定 teacher-forcing 轨迹对照 logprob/top-K。它们检验的是**两种截断实现之间的一致性**，不能证明截断相对完整上下文重算无损。[S11]

### 4.3 DSpark：把验证预算分给更可能有用的前缀

推测解码先生成多个 draft token，再由目标模型验证；只有满足接受规则的前缀能进入真实输出。因此“生成 5 个草稿”不等于“每步多输出 5 个 token”。DSpark 使用 Confidence Head 估计接受概率，结合硬件吞吐曲线确定总验证预算，再为不同请求选择不同长度的草稿前缀。[S2]

其关键依赖是：异步调度下一步时，上一轮置信度可能尚未回到 CPU。Q&A 描述 CPU 先确定预算，GPU 用置信度修正每条请求的验证长度。公开 NVIDIA TileLang 实现 `compute_seqlens_q_by_confidence_rates_tl()` 先算累计概率，再通过 rank counting 决定预算内候选，含相同分数按扁平索引打破平局的规则。文档中的“排序/top-k”是策略概括，不能据此断言实现一定调用通用排序库。[S7、S12]

开关也要分清：`DEEPINFER_USE_NEXTN_DECODE` 控制最大草稿长度（默认 5，置 0 禁用推测解码），`DEEPINFER_ENABLE_MTP_VARLEN=1` 才启用变长验证。README 的 nextn 默认值不等于第7节固定 nextn=3 的绘图配置。[S1、S3]

### 4.4 异步调度：隐藏 CPU 工作，保留完成边界

同步基线的单步近似为 `CPU调度 + GPU前向/采样 + 等结果/CPU后处理`。异步调度尝试把 CPU 工作放进 GPU 计算期间：理想稳态更接近两条流水线较慢者，而非所有耗时相加。但 CPU 工作仍存在，首尾排空、动态 shape、结果依赖和资源不足都可能暴露成本。“zero-overhead”是目标名称，不是任意负载下的零耗时证明。

`Worker.execute_model_step()` 的代码顺序是先提交当前 forward，再处理上一轮结果，再提交当前 sample；prompt 或关闭 ZOS 时当步处理当前结果，ZOS decode 则保留 `prev_step_state` 到下一步。`_correct_seqlens_qk()` 还修正 CPU 落后一轮的序列长度。这里的顺序包含异步设备工作，不能理解成“当前 GPU forward 已完成才处理上一轮”。[S7]

| 阶段 | 数据/状态 | 动作 | 完成或复用约束 |
| --- | --- | --- | --- |
| 提交 | token IDs、采样参数、request ID | `LLM._add_request()` 入队 | 共享的 SamplingParams 在请求入口复制，避免串改 [S4] |
| 调度 | 等待/运行序列、KV/state、token预算 | C++ scheduler 产出本轮 metadata | `step()` 处理需要 clone/zero 的状态，不能在仍被使用时复用 [S5、S6] |
| 执行 | 当前 metadata 与设备 KV | worker 前向、采样；必要时修正长度 | 当前结果可能延后一轮处理，不能把“已提交”当“已返回” [S7] |
| 结果交付 | 池化的 RequestOutput | `_run_engine()` 克隆输出并按请求收集 | 引擎 step 输出在下一步可被回收，跨步持有需要 clone [S4、S5] |
| 结束 | 在途步骤、序列资源 | `flush_inflight_reqs()` 排空并处理剩余结果；引擎 close 关闭实例 | “调度队列看似空”不等于异步在途结果已经排空 [S4、S5] |

### 4.5 算子库怎样接入运行时

算子库不是彼此独立的加速按钮。运行时先确定布局、精度、并行域和本轮shape，再将其交给相应后端；不匹配的scale格式或对齐会在接口处失败。下面是本次核对到的实际接入点，未审计这些库的设备端实现。[S17]

| 工作 | 代码位置/入口 | 为什么影响引擎设计 |
| --- | --- | --- |
| Attention | `layers/attention_backend.py` 导入 `flash_mla_sparse_fwd/flash_mla_with_kvcache` | 该适配层对head数有支持集合和padding逻辑；上层shape不能任意传入 |
| 低精度线性层 | `layers/linear.py` 中 TileKernels量化与 `deep_gemm.fp8_fp4_gemm_nt` | 激活/权重scale dtype、输出stride与布局需要共同满足条件，FP4并非简单替换存储类型 |
| MoE融合 | `models/v4_modules/mlp.py::mega_moe_forward` | `use_mega_moe`同时检查平台/精度和EP组是否在同一NVLink域；Q&A的scale-up范围有对应代码条件 |
| 并行缓冲 | `parallel_utils/userbuffer.py` 使用DeepEP的 `EPBuffer/EngramBuffer` 与DeepGEMM的 `SymmBuffer` | 通信与计算需要共享可解释的缓冲身份、规模和生命周期 |
| 采样候选 | `layers/sampler.py` 导入DeepSelect的 `topk`，并调用结构化输出mask和推测验证辅助逻辑 | top-k选择只是采样器的一环，不等于完整采样或接受规则 |

官方Q&A表示scale-up域内Mega MoE优于未融合路径，这是作者报告。源码能证明分支与接入点存在，不能证明本机选中了它或获得相同收益；尤其不能把NVIDIA接口名称直接当成Ascend实现细节。[S2、S17]

## 5. 为什么这样设计：成本推导与取舍

### 5.1 EP 减少每 rank 专家权重，但扩大通信和故障域

设逻辑路由专家数为 `E`，冗余物理副本数为 `R`，EP 规模为 `P`，每专家权重占 `W` 字节。物理专家均匀分槽后，每 rank 的专家权重预算约为 `ceil((E+R)/P) × W`；这不是总模型显存，还未计入 attention、共享专家、激活、KV、临时缓冲及通信资源。

按官方图中配置：EP8 的 `(384+32)/8=52` 个物理专家/卡，EP64 的 `(384+64)/64=7` 个/卡。后者更少，但 **52/7≈7.43 不能当端到端加速比**：每步实际触达多少专家、GEMM 形状、dispatch/combine 代价和慢 rank 都会改变时间。EPLB 用更多副本换均衡，也增加存储和重排成本。[S2、S10]

Q&A 的 decode 建议是从每 GPU 一个额外专家起步再整除对齐；图中的 Prefill `+32` 不应与 Q&A 的默认推荐混写成唯一配置。文档中的推荐值、示例默认值和图内实际参数必须分别记录。大 EP 还使一个 rank 失败影响整个通信域，官方故障恢复会按健康 GPU 重新确定 EP 规模；不能只计算单位卡吞吐而忽略故障域。[S2、S3]

### 5.2 缓存压缩节省容量，不自动消除恢复与路由成本

完整服务需回答“历史是否可命中、在哪台机器、恢复到哪份状态、何时可被逐层前向消费”。Q&A 将其拆成 metadata 匹配、3FS→主机共享内存的异步拉取，以及主机→HBM 的 swap-in；其中命中长度要在路由前得知，该部分不能被后续计算隐藏。压缩 KV 减少字节，并不自动解决请求路由和状态一致性。[S2]

另一个容易误读的账本是 SWA 存储：官方给出 `20层 × 134 token × 528 B = 1,415,040 B/序列`，约 1.35 MiB。这是需保存的 SWA state 部分，不是整条序列的全部 KV。block KV、indexer KV、运行时暂存和副本要另算；变量名 `state_size_to_disk` 也不能推导实际一定写 SSD，Q&A 明确这份 SWA cache 留在产生它的机器内存中。[S2、S8]

### 5.3 验证更多 token 何时反而不划算

设第 `j` 个候选在前缀均接受条件下的接受概率为 `p_j`，前 `j` 个全部接受的估计概率是 `q_j=∏(p_1…p_j)`。增加验证长度 `k` 的期望草稿收益与 `Σq_j` 有关，验证耗时则由当前 batch、shape 和硬件曲线决定。应比较 `期望输出token数 / 本轮耗时`，而非只最大化接受长度。这是解释 DSpark 动机的简化模型，不替代实际采样/接受规则或实测成本曲线。[S2、S12]

## 6. 完整执行例子：跟踪两个请求与一次验证预算

以下是**构造示例/静态阅读追踪，未运行模型**。假设两个文本请求 A/B、CP=1，目标模型与草稿头兼容，每条最多产生 3 个候选，总草稿验证预算为 4；主模型的基准 token 与必要资源另外计数。为突出 decode，假定两条请求的 prefill 已完成。

| 时点 | 请求/状态变化 | 对应机制与检查点 |
| --- | --- | --- |
| 1. 输入 | A/B token IDs 与各自参数进入 `generate()` | 每条请求创建 ID，参数复制；与其他请求同 batch 不等于共享可变参数 |
| 2. Prefill | scheduler 分配预算，模型填充 block KV 和 SWA state | 只有符合模型/配置的 decoder 才进入截断路径，不能把 140 应用到任意模型 |
| 3. 草稿估计 | A 条件概率 `[0.90,0.80,0.70]`，B 为 `[0.95,0.30,0.20]` | A 累计概率 `[0.90,0.72,0.504]`，B 为 `[0.95,0.285,0.057]` |
| 4. 分配预算 | 选累计收益最高的 4 个候选位置 | 顺序 B1、A1、A2、A3，因此 A 验3个、B验1个；每条保留前缀闭合 |
| 5. 目标验证 | 目标模型与采样器决定真实接受前缀 | 本例没有 logits/随机数，不能从概率断言“本轮必接受4个” |
| 6. 下一轮 | 当前设备前向与上一轮 CPU 后处理重叠 | CPU 提前安排的长度可能需要 GPU 按最新结果修正 |
| 7. 结束 | EOS/长度限制等使请求完成，排空在途输出 | 对池化结果 clone 后再跨 step 保存，最后关闭引擎 |

手算检查：4 个候选预算下，示例期望草稿接受数约为 `0.95+0.90+0.72+0.504=3.074`；若平均分成 A2/B2，则为 `0.90+0.72+0.95+0.285=2.855`。它说明相同预算的分配可能不同，**不证明真实吞吐提升 7.7%**：这里只比较简化期望，未计验证耗时、草稿生成及主模型基准输出。若 B 的第二/三步概率升高，预算也会重新分配。[S12]

## 7. 正确性、性能证据与适用边界

### 7.1 Prefill：非缓存输入吞吐与单步延迟

![[Assets/DeepInfer-55374155-prefill_pareto-original.png]]

**图3｜官方原图引用，作者报告。** [S1] `doc/images/prefill_pareto.png`；DeepSeek-AI，提交 `55374155`。4×SM100、EP4DP4、384+32 experts、context=131,072、decoder bounded replay=140。原图保留轴、单位及标注。

**读图：** 横轴是 `ms/prefill step`，纵轴是 `non-cached input tokens/s/GPU`；点旁 4,096…65,536 是每个 DP rank 的 prefill token batch。batch 增大时吞吐提升后趋缓，但单步耗时继续增长。它支持“吞吐与交互延迟需选工作点”，**不是 TTFT 曲线**：排队、编码、缓存匹配/拉取与多 chunk 累积尚未都进入横轴。图上 65,536 不是每秒吞吐值。

### 7.2 Decode：设备步速测量与接受率折算分开

![[Assets/DeepInfer-55374155-decode_pareto-original.png]]

**图4｜官方原图引用，设备 benchmark 经假设折算。** [S1、S3、S13] `doc/images/decode_pareto.png`；64×SM100、EP64DP64、384+64 experts、context=131,072、固定 nextn=3、per-token acceptance=75%，`τ=3.25`。

**读图：** 横轴是单用户 token/s，纵轴是每 GPU 输出 token/s；点旁 8…256 是每 DP rank 的请求数。请求增多时单位卡吞吐提高，单用户速度降低。图内双轴经过同一接受率因子转换，因此不能当成不含假设的真实用户输出统计，更不能据此给出端到端 p99、在线容量或费用。

绘图代码明确使用：

```text
τ = 1 + nextn × a
单用户速度 = decode_avg_sps × τ
每GPU吞吐 = decode_avg_sps × decode_num_requests × τ / cp
```

这里 `decode_avg_sps` 是测得的 steps/s，`a` 是传给绘图脚本的逐 token 接受率参数；它不是第5节逐前缀条件概率模型。假设测得 100 steps/s、每 DP rank 64 请求、CP=1，满接受记账为 `100×64×4=25,600 tok/s/GPU`；按图中 `a=0.75` 则为 `100×64×3.25=20,800`。这是**口径演算，不是新增实测**。两个数字不能直接比较成框架性能差异。[S3、S13]

脚本还断言变长验证 `mtp_varlen` 数据不能再按此固定长度 `τ` 口径出图，以免重复或错误计入接受率。复现时必须保存 `results.jsonl` 与全配置，不能只复制 sweep 命令而漏掉由环境决定的 EP、CP 和设备数。

### 7.3 Wide-EP：支持特定配置下的收益，不支持无条件扩展

![[Assets/DeepInfer-55374155-wide_ep_decode_pareto-original.png]]

**图5｜官方原图引用，作者对比。** [S2] `doc/images/wide_ep_decode_pareto.png`；蓝线 EP64DP64/384+64，橙线 EP8DP8/384+32；同示出的 context=131,072、nextn=3、接受率75%。其 SM100 benchmark 背景见同提交 README/Q&A。

**读图：** 先看同色线上并发数变化，再对照相同单用户速度附近的单位卡吞吐；蓝线在所示区间更靠右上，支持 Wide-EP 与 EPLB 配合可改善工作点。两组总设备数、专家副本数和通信规模不同，不能把它说成“只有 EP 这一变量变化”的严格消融。单卡归一化也不等于总成本相同；它不证明继续扩大到任意 EP 都有收益。

### 7.4 变长验证存在负收益区间

下表节录 Q&A “Speculative decoding”，均为 **EP64/DP64 benchmark 基础上的作者估计吞吐**，不是本库测量；保留原文 estimated 身份。[S2]

| 并发（seqs/rank） | 固定5：估计 tok/s/rank | 动态长度：估计 tok/s/rank | 作者给出的变化 |
| --- | --- | --- | --- |
| 16 | 4,891 | 4,816 | −1.5% |
| 32 | 8,964 | 9,111 | +1.6% |
| 60 | 13,730 | 14,466 | +5.4% |
| 72 | 14,962 | 15,961 | +6.7% |
| 96 | 16,817 | 18,660 | +11.0% |

**读表：** 先看生产工作点附近的 60/72，再回看低并发16，最后看96。动态验证并非越早开启越好，固定成本和吞吐曲线会改变收益。原文常述的“生产工作点约 +4–7%”有明确并发条件，不能摘取最大11%作为所有工作负载提升。该表与图4的固定 nextn=3 不是同一配置。

### 7.5 正确性与服务能力不能用一条分数替代

| 判断 | 本次证据 | 结论边界 |
| --- | --- | --- |
| Batch invariant | README：NVIDIA，`DEEPINFER_BATCH_INVARIANT=1` | 批组合不变性与随机采样可重复是不同要求；未在本机验证 [S1] |
| 确定性采样 | 同时设置 batch invariant、关闭变长验证，并给固定 `seq_seed` | 不能由“同 prompt”单独推出所有配置输出相同 [S1] |
| mask/compact 一致 | L1 metadata 与 L2 teacher-forcing/logprob/top-K 验证脚本 | 不等于 bounded replay 与完整重算数值等价 [S11] |
| 结构化输出 | regex/JSON Schema/EBNF；运行时合法 token mask | 格式约束不证明事实正确、工具执行正确或任意 schema 都可编译；本次未跑测试 [S1、S3] |
| 质量参考分数 | eval 文档：AIME 2026 99.9%、GPQA Diamond 93.4%、HLE-Full 42.6% Pass@1 | 是特定模型/采样/judge 的作者参考，不是引擎单独带来的能力提升 [S15] |
| 推理能力与服务成熟度 | 有离线回归、PPL、结构化输出、sweep 等入口 | 有脚本不等于本库测试通过；完整线上服务仍需缺失组件 |

eval 还要求 `coverage_complete=true`，并区分生成与评分、规则 judge 与 LLM judge。不能把多样本中的“任一答对”直接改称原文的 Pass@1，也不能把模型质量分数当吞吐评测。[S15]

Q&A 中的超大规模 token 数、GPU-hour 收入、在线达离线均衡性能约80%、开源/内部版本性能差距等均为生产自述；本篇未获得原始账单、工作负载及独立 trace，因此不据此计算自己的 ROI 或部署预算。它们不构成当前开源版本的在线 SLO 证明。[S2]

## 8. 应用、自检与知识关联

### 8.1 当前是否值得使用

| 目标 | 建议与理由 | 进入执行前的必要证据 |
| --- | --- | --- |
| 学习真实引擎组织 | 值得：优先读离线调用→scheduler→worker，再看 KV、EPLB 和变长验证 | 固定提交与调用链；不要求先搭建完整生产系统 |
| 在官方支持平台做离线推理 | 有评估价值：先验证权重、依赖、显存与数值，再测吞吐 | 确切设备型号、权重revision、子模块commit、软件锁定、日志与输出 |
| 在既有 H20 上直接部署 | 当前证据不足：H20 不在该发布支持清单 | 需单独核验依赖/kernel移植能力，不能套用 SM100 数字；本次未开展 |
| 建通用多模型在线服务 | 当前公开范围不足以直接承担该目标 | 先核对模型覆盖、API/协议、路由、缓存、失败处理、指标与运维能力 |
| 复现完整生产 E/P/D+3FS | 仅作架构阅读参考 | 未公开组件、系统集成与规模化验证另行评估；机间实施仍按知识库约定暂缓 |

这里不预设“最少 N 张卡就能高效使用”。官方 Q&A 的“1P+1D 可部署”“高效单元约64P+64D”与 README 的4卡 prefill、64卡 decode benchmark是不同层次；不能把生产推荐容量当成离线功能的硬性最小值，也不能反过来以4卡 prefill图保证4卡完整服务。[S1、S2]

### 8.2 后续最有区分力的验证设计（本次未执行）

在获得适用设备与明确实验范围后，首先固定同一权重、输入输出、采样与并行配置，分别比较：同步/ZOS 的设备空隙与尾延迟；固定/变长验证的真实接受数、验证数及 wall-clock；mask/compact 的 metadata 和固定轨迹数值；不同 EP 的专家负载与通信时间。每次只改变待研究机制，保留失败与负收益点。

性能测量应使用无 profiler 的稳态窗口，另取 trace 解释组成。官方示例说明小 batch 下 profiler 会显著影响步骤时间，且退出后有残余减速；不能从截图 kernel 时间相加反推未插桩吞吐。离线测量之后仍需真实到达过程下的 TTFT/ITL/p99 与成功率验证，才能讨论在线容量。[S3]

### 8.3 自检与回流

1. 为什么引擎存在 `CacheEngine`，README 仍把 KV cache 系统列为缺失项？请区分设备缓冲、跨请求命中和外部存储服务。
2. EP64DP64 在 CP=1 的所述配置下为什么不是4,096卡？若有额外独立副本，应如何另列设备数？
3. 保持测得 steps/s不变，nextn=3时把绘图接受率从75%改到50%，两轴各乘什么因子？答案为 `(1+3×0.50)/(1+3×0.75)=2.5/3.25≈0.769`，只是口径变化。
4. 为什么 mask/compact验证全部通过，仍不能宣布bounded replay完全无损？应另对照哪条基线？

主卡：[[wiki/concepts/推理/DeepInfer 推理引擎]]。先修与关联：[[wiki/concepts/推理/Prefill 与 Decode]]、[[wiki/concepts/推理/KV Cache]]、[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/训练/专家并行 EP]]、[[wiki/concepts/论文/MTP 多 token 预测]]、[[wiki/concepts/推理/LLM 推理延迟指标]]。引擎对照和后续验证归 [[任务管理]] I09，并关联I01/I02/I06/I07；本文不关闭这些机制或实验任务。

### 8.4 一手来源与实际核验范围

下列 DeepInfer 链接均锁定同一提交；源码位置可由文件内关键符号定位。Recipe 是独立项目，仅核对2026-10-28可见README，不宣称已冻结/审计其全部实现。

- **S1**：[README：支持范围、开关、环境、公开边界与基准图](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/README.md)。
- **S2**：[Inference Deployment Q&A：完整系统、并行、缓存、DSpark和异步调度](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/doc/inference_deployment_qa.md)。原图保存在同提交 `doc/images/`，本库4张PNG为原样副本。
- **S3**：[examples/README.md：benchmark口径、窗口、干扰和sweep](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/examples/README.md)；[共享配置](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/examples/_config.py)；[离线入口](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/examples/offline_inference.py)。
- **S4**：[LLM.generate/_run_engine](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/entrypoints/llm.py#L90)。
- **S5**：[LLMEngine.step及异步调用](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/engine/llm_engine.py#L860)。
- **S6**：[C++ Scheduler](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/csrc/engine/scheduler.hpp#L79)。
- **S7**：[Worker.execute_model_step/_correct_seqlens_qk](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/worker/worker.py#L89)。
- **S8**：[CacheEngine及KV/state格式](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/worker/cache_engine.py)。
- **S9**：[DeepseekModel/DeepseekForCausalLM](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/models/deepseek.py)。
- **S10**：[EPLB policy](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/eplb/policy.py)；[权重shuffle](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/eplb/shuffle.py)。
- **S11**：[YoCo metadata与视图](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/input_metadata/yoco.py)；[mask/compact验证说明](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/examples/yoco/README.md)。
- **S12**：[NVIDIA变长验证TileLang实现](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py)。
- **S13**：[plot_pareto.py::decode_tau/decode_axes](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/examples/sweep/plot_pareto.py#L65)；[run_sweep.sh](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/examples/sweep/run_sweep.sh)。
- **S14**：[NVIDIA依赖](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/requirements-nvidia.txt)；[Ascend依赖](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/requirements-ascend.txt)；[子模块入口](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/.gitmodules)。
- **S15**：[质量评估说明与reference results](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/eval/README.md)。
- **S16**：[deepseek-recipe：职责、mock server和MIT许可](https://github.com/deepseek-ai/deepseek-recipe)。
- **S17**：算子接入点：[attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/layers/attention_backend.py)、[linear.py](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/layers/linear.py)、[mlp.py](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/models/v4_modules/mlp.py#L184)、[userbuffer.py](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/parallel_utils/userbuffer.py)、[sampler.py](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/model_executor/layers/sampler.py)。

`last_verified` 仅覆盖上述官方材料、关键执行分支与图表口径的静态核验；没有逐函数审计完整仓库、子模块、权重或后端内核。报告及5张图已检查浏览器实际渲染、文字/坐标、图片加载与正文对应；Obsidian原生渲染、GPU/NPU数值、性能和服务能力未验收。人工复习与掌握仍未知。
