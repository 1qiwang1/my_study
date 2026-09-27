---
title: LLM 推理 Benchmark 实战指南：指标、设计与解读
tags: [AI-Infra, 推理, 性能, benchmark, output]
created: 2026-09-27
status: active
sources:
  - raw/clippings/zero-to-sglang-第5章-Benchmark入门.md
  - wiki/concepts/推理/LLM 推理延迟指标.md
  - wiki/concepts/推理/Prefill 与 Decode.md
  - wiki/concepts/算子/Roofline 模型.md
  - wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界.md
  - wiki/concepts/推理/SGLang 推理框架.md
  - output/Roofline-性能分析使用指南.md
---

# LLM 推理 Benchmark 实战指南：指标、设计与解读

> 一句话定位：benchmark 是"可复现、可对比"的推理性能测量方法。它不回答模型聪不聪明，只回答**这套推理服务在给定负载下跑多快、多稳、能扛多少并发**——并且保证你今天测的数和下周测的数、别人测的数可以放在一起比。

本文以 zero-to-sglang 第 5 章《Benchmark 入门》为底稿（原文已存档于 `raw/clippings/zero-to-sglang-第5章-Benchmark入门.md`），在其指标体系、设计方法与解读原则之上，补入本知识库的三块增强内容：**指标的物理来源**（用 Roofline 解释 TTFT/TPOT 为什么长那样、下限在哪）、**实测与理论上限的交叉验证**、以及**一份可复现测量清单**。

## 一、先分清两类 benchmark

| | 模型能力 Benchmark | 推理负载 Benchmark（AI Infra Benchmark） |
| --- | --- | --- |
| 评什么 | 模型"答得好不好" | 服务"跑得快不快、稳不稳" |
| 输入 | MMLU、GSM8K、HumanEval、SWE-bench 等任务 | 真实/构造的请求集（对话、共享前缀、多轮 trace） |
| 指标 | 准确率、pass@k | TTFT、TPOT、ITL、吞吐、Goodput、P99 |
| 典型出处 | 模型发布报告、评测榜 | Artificial Analysis 速度/价格榜、引擎性能报告 |

两类结果**不能互相替代**：用对话数据衡量代码能力没有意义，用 MMLU 分数也推断不出部署容量。Artificial Analysis 把智能、速度、每 token 价格画在同一张帕累托前沿上，正是在提醒：能力分高不等于部署划算。**本指南以下所有讨论均指推理负载 benchmark。**

benchmark 的三个作用，对应工程上的三个时刻：

1. **摸边界**：改动前后用同一份请求集各测一次，用数据差替代"感觉变快了"。
2. **比方案**：两个实现 / 两种硬件 / 两个版本，同等条件同负载才有定论。
3. **定容量**：单卡能扛多少并发、给定并发下延迟几何，部署前测得，而不是等线上反馈。

## 二、核心指标体系

指标分两套：**延迟**描述单个请求的响应速度，**吞吐**描述系统的总体产出能力。二者回答不同问题，不能互相替代。

### 2.1 延迟四指标与一条时间轴

```
请求发出 ──排队── Prefill ──┐  Decode 步（逐 token）
                          ▼
                        Token1   Token2   Token3  …  TokenN
                        │◄─ITL─►│◄─ITL─►│
        │◄──── TTFT ────►│
        │◄────────────── E2E Latency ──────────────►│
                        TPOT = (E2E − TTFT) / (N−1)
```

- **TTFT（Time to First Token）**：请求发出到第一个 token 返回，含排队 + Prefill + 首个 Decode 步。用户"等待开始输出"的体感。
- **TPOT（Time Per Output Token）**：除首 token 外平均每 token 耗时，主要由 Decode 决定，反映生成速率。
- **ITL（Inter-Token Latency）**：相邻两 token 的间隔。与 TPOT 同现象，但可逐次观测，**均值会抹掉的抖动由 ITL 暴露**。
- **E2E Latency**：请求发出到全部完成的总时长。

**算例**（原文）：输入 1000 token、目标输出 200 token，TTFT=250ms、TPOT=25ms：

```
剩余生成时间 = 25ms × 199 = 4975ms
E2E = 250 + 4975 = 5225ms ≈ 5.2s
```

5.2s 里 Prefill 只占 250ms，其余几乎全是 Decode。所以：**长输出场景优化 TPOT 收益大；长输入短输出场景（文档问答）TTFT 才是主要矛盾。** TPOT=25ms 即 40 token/s；业界常以 100ms/token（10 token/s，约每分钟 450 英文单词）作为阅读体验的参考下限。

### 2.2 吞吐两指标：Throughput 与 Goodput

- **Throughput**：单位时间产出，token/s 或 request/s，系统总效率。
- **Goodput（有效吞吐）**：**满足延迟约束**的那部分吞吐。SLA 规定 TTFT ≤ 500ms 时，超限请求不计入。拉高并发总能抬高 Throughput，但延迟全面超限的吞吐没有业务价值——所以业界近年更认 Goodput。

延迟与吞吐此消彼长：并发越高、batch 越大，GPU 利用率与吞吐越高，但排队更久、TTFT 越差。吞吐曲线前段陡升后段饱和，TTFT 曲线单调上升，**中间存在一个"吞吐接近上限而 TTFT 尚未失控"的并发甜区**——找这个区间就是容量规划的核心工作。

### 2.3 场景决定看哪个指标

| 场景 | 重点指标 |
| --- | --- |
| 对话 / 聊天 | TTFT |
| 长文生成 / 写作 | TPOT |
| 离线批处理 / 评测 | 吞吐 |
| 实时语音 / Agent 多步推理 | TTFT 与尾延迟（P99） |

### 2.4 增强：指标的物理来源——为什么 TTFT 吃算力、TPOT 吃带宽

把指标接回 [[Roofline 模型]] 与 [[Prefill 与 Decode]]，四个延迟指标就不再是抽象名词：

- **TTFT 的主体是 Prefill**：一次算完全部输入 token，是大 GEMM，算术强度高、偏 compute-bound。输入越长 TTFT 越涨，且涨在算力账上。
- **TPOT 的主体是 Decode**：每步只推进 1 个 token，却要读一遍整套权重 + 全部历史 KV，算术强度极低（LLaMA-7B @ A100 约 1）、深 memory-bound。所以 **TPOT 的下限可以用带宽直接估**：

```
单流（batch=1）每步搬运 ≈ 权重大小 = 7B × 2B(FP16) = 14 GB
TPOT 下限 ≈ 14 GB / 2.039 TB/s(A100 HBM) ≈ 6.9ms  →  约 145 token/s
```

实测 TPOT 若远高于这个数，说明带宽没吃满（调度、同步、访存模式问题）；若 batch 增大后单请求 TPOT 变差但总吞吐上升，那是带宽被多个请求分摊的正常现象。**这个估算就是 [[output/Roofline-性能分析使用指南]] 里"Decode 落点"的另一种用法：先算理论下限，再判断实测值还有多少空间。**

- **ITL 的抖动来源**：Decode 步之间若插入新请求的 Prefill（continuous batching 的 chunked prefill 策略）、KV 扩容、抢占与重算，都会让某一步 ITL 突刺。均值 TPOT 看不见这些，逐次 ITL 看得见。
- **量化的不对称收益**：权重 INT8/FP8 化把每步搬运量减半，直接抬高 memory-bound 的 Decode 天花板（TPOT 受益明显）；对 compute-bound 的 Prefill（TTFT）收益则取决于低精度算力是否真被利用。

## 三、设计一次 benchmark

### 3.1 选对请求集

请求集必须与目标业务的请求分布对应。SGLang `bench_serving` 内置四类：

- **sharegpt**：真实对话数据，接近聊天场景——**默认选它**。
- **random**：固定长度随机请求，只测性能上限，不反映真实负载。
- **generated-shared-prefix**：带共享前缀，专门度量前缀复用（RadixAttention / prefix caching）的收益。
- **agentic-trace**：多轮 + 工具调用 trace，对应 Agent 场景。

### 3.2 选对工具层次

SGLang 的四个工具覆盖引擎的不同层次，**层次选错，结论就错**：

| 工具 | 经 HTTP | 经调度器 | 用途 |
| --- | --- | --- | --- |
| `bench_serving` | 是 | 是 | 最接近线上，输出 TTFT/TPOT/ITL/吞吐与分位数 |
| `bench_one_batch_server` | 是 | 是 | 单 batch 端到端延迟，含 HTTP 与调度开销 |
| `bench_offline_throughput` | 否 | 是 | 去掉网络开销，测最大吞吐 |
| `bench_one_batch` | 否 | 否 | 直接调 kernel，仅 kernel 级分析 |

多数场景 `bench_serving` 即可。`bench_one_batch` 的数值显著偏高（绕过调度与网络），**只能用于 kernel 级分析，绝不能当线上性能**——这是原文九误区之四，也是最容易犯的一个。

### 3.3 固定运行参数（可复现清单）

结果不可比的根源几乎都在这一节。逐项固定：

1. **并发或请求速率**：固定并发 `--max-concurrency` 或固定速率 `--request-rate`，二者选其一并写明。
2. **硬件、模型、精度、量化**：FP16 与 INT8 吞吐差异可达 2 倍以上。
3. **预热**：先发若干 dummy 请求，让 CUDA Graph、KV Cache 分配器进入稳态再统计；否则测到的是 CUDA 初始化、模型加载、内存分配的一次性开销。
4. **输出长度或长度分布**：对比两版本时输出分布不同，吞吐数字不可比。
5. **随机种子**：top-p 等采样 kernel 依赖随机数，种子不同可触发不同执行分支；不固定种子，两次测试波动可达 5% 以上，分不清是优化还是噪声。
6. **请求集与版本**：同一份请求集、同一 commit/镜像；多卡多机场景还要固定并行策略与互联拓扑（单机最优并发外推到 8 卡通常会延迟恶化）。

这与 [[GPU 性能计时与证据边界]] 的要求同源：**先声明测量边界（event 边界、warmup、迭代次数、统计口径），再谈结论**。kernel 级用 event/ncu，服务级用 bench_serving，两层数字不要混着比。

## 四、解读结果：先延迟、再分布、后吞吐

**第一步：对 SLA。** 先写下 TTFT 与 TPOT 的上限目标，再看数据是否达标——没有 SLA 的 benchmark 结果无法判好坏。

**第二步：看分布，不看均值。** 原文示例：一批请求 TTFT 的 P50 ≈ 202ms，均值被长尾拉到 246ms，**P99 = 862ms，是中位数的四倍以上**——1% 的用户要等近 1 秒。均值与 P99 差一个数量级，说明尾部才是稳定性的战场。SGLang 工具默认输出 mean / median / P90 / P95 / P99，报告时至少带上 P50 与 P99。

**第三步：看 Goodput 而非裸吞吐。** 30% 请求超 SLA 时，那部分吞吐不具业务价值。

**第四步：逐项核对对比条件。** 模型、精度、硬件、并发、请求集、输出长度任一项不一致，对比即失效。跨模型比 token/s 还要先过**分词器**这一关：同样 1000 个中文字符，模型 A 切 1000 token、模型 B 切 1500 token，token/s 高不代表处理得快。

### 4.1 增强：用 Roofline 交叉验证实测值

benchmark 给出"实测多少"，Roofline 给出"最多多少"。两者对照能立刻定位优化空间（方法见 [[output/Roofline-性能分析使用指南]] 第六、七章）：

- 实测吞吐 ≈ 带宽上限（β × I）→ 已 memory-bound 撞线，再优化访存收益有限，考虑量化/换硬件。
- 实测吞吐 ≈ 算力上限（Π）→ compute-bound 撞线，考虑算子/精度/并行。
- 实测远低于对应上限 → 第三类瓶颈（调度、同步、访存模式、通信），先 profile 再谈算法。
- **三层结论不一致**（kernel 级、服务级、理论上限互相矛盾）→ 通常是瓶颈迁移或测量口径不同，回到 3.3 检查边界声明。

### 4.2 九大误区速览

1. 只看吞吐不看延迟（并发 64 吞吐更高，但 P99 TTFT 可能从 300ms 恶化到 3s）。
2. 只看均值不看尾延迟（99 个快请求掩盖 1 个 2s 请求）。
3. 未预热 / 请求数过少，测到冷启动。
4. 把 `bench_one_batch` 当线上性能。
5. 用不同长度负载比吞吐。
6. 跨模型比 token/s 忽略分词器差异。
7. 只看 token/s 不看 Goodput。
8. 单机结论外推多卡多机（忽略 TP 通信与拓扑）。
9. 不固定随机种子（波动 ≥5%，分不清优化与噪声）。

## 五、一页速查

```
① 分清评什么：能力 benchmark ≠ 推理负载 benchmark；本指南只管后者
② 指标两套：延迟 TTFT/TPOT/ITL/E2E；吞吐 Throughput/Goodput
   长输出看 TPOT，长输入短输出看 TTFT，离线看吞吐，实时看 TTFT+P99
③ 设计：sharegpt 默认；bench_serving 默认；固定并发/速率、硬件精度、
   预热、输出分布、随机种子、请求集版本
④ 解读：先对 SLA → 看 P50/P99 分布 → 看 Goodput → 逐项核对条件
⑤ 交叉验证：实测 vs Roofline 上限（β×I 或 Π）；远低于上限 = 第三类瓶颈
⑥ 物理直觉：TTFT 主体是 Prefill（compute-bound），TPOT 主体是 Decode
   （memory-bound，下限 ≈ 权重大小 / HBM 带宽）；量化对 TPOT 更对症
```

## 六、自测题（源自原文，附知识库视角的提示）

1. TTFT、TPOT、ITL 分别衡量什么？为何长输出场景优化 TPOT 收益更大？（提示：Prefill/Decode 分工 + §2.4 的带宽账）
2. 均值与 P99 差一个数量级说明什么？为何稳定性守 P99？
3. 用户反馈"发出请求后长时间无响应，一旦开始输出便很快"——哪个指标异常？优化方向？（提示：TTFT / Prefill 与排队）
4. 为何跨模型直接比 token/s 不可信？（提示：分词器）
5. 数学推理模型与语音合成模型各选哪类 benchmark？为何不能共用数据集？
6. 列一次可复现、可对比 benchmark 的注意点。（对照 §3.3 清单自查）

## 来源追溯

**原文底稿**：Datawhale zero-to-sglang 第 5 章《Benchmark 入门》，https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC5%E7%AB%A0_Benchmark%E5%85%A5%E9%97%A8.md ；本地存档 `raw/clippings/zero-to-sglang-第5章-Benchmark入门.md`（原文 8 张插图未下载，正文以文字描述替代）。

**知识库**：[[LLM 推理延迟指标]]、[[Prefill 与 Decode]]、[[Roofline 模型]]、[[GPU 性能计时与证据边界]]、[[SGLang 推理框架]]、[[output/Roofline-性能分析使用指南]]。

**原文参考文献**：SGLang Documentation（benchmark_and_profiling）；diy-llm 第 12 章《评估与基准测试》；NN/g《Response Times: The 3 Important Limits》；GSM8K（arXiv:2110.14168）；MMLU（arXiv:2009.03300）；NVIDIA NIM LLMs Benchmarking；《浅谈 LLM 推理基准测试》；《A Survey on Large Language Model Benchmarks》（arXiv:2508.15361）；DeepSeek-R1（arXiv:2501.12948）。
