---
title: DeepInfer 推理引擎
doc_type: concept
directions: [推理, CUDA算子开发]
tags: [AI-Infra, DeepInfer, 推理引擎]
status: active
aliases: [DeepInfer]
last_reviewed: null
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-10-28
sources:
  - https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/README.md
  - https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/doc/inference_deployment_qa.md
  - https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/worker/worker.py
  - https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/examples/sweep/plot_pareto.py
---

# DeepInfer 推理引擎

一句话定义：DeepSeek-AI 围绕模型与硬件协同优化的推理引擎，在本次固定提交 `55374155` 中公开 DeepSeek-V4.1-Flash 的离线执行及规模化服务核心能力，支持清单为 NVIDIA SM100 / Huawei Ascend 950；完整线上缓存服务、VE/P/D分离部署和跨DP副本路由未随发布全部提供。

## 1. 为什么需要这个概念

推理效率既取决于kernel，也取决于请求如何变成batch、专家是否均衡、KV/state是否可复用，以及CPU处理结果时GPU是否空转。DeepInfer把这些机制连接成运行时，是学习“模型优化如何落到引擎”的具体案例。先修 [[wiki/concepts/推理/Prefill 与 Decode]]、[[wiki/concepts/推理/KV Cache]]；本卡不替代V4/V4.1完整模型架构学习。

## 2. 核心机制与图解

![[Assets/DeepInfer-55374155-engine-flow-original.svg]]

图｜本库原创示意，依据固定提交的 `LLM.generate/_run_engine`、`LLMEngine.step` 与 `Worker.execute_model_step`。从左到右看请求入队、C++ scheduler和worker，再看前向/采样与返回结果。图表示组织关系，不是实测时间线。

Attention DP按请求分担计算，MoE EP将token送到专家持有者；EPLB复制热点专家、调整物理放置，区别于完整服务的请求路由。Decoder bounded replay减少符合条件模型的SWA状态重建工作；DSpark用置信度选择验证前缀。异步decode将当前GPU工作与上一轮结果处理重叠，终止时还要排空在途结果。

引擎确实有 `CacheEngine` 与设备KV/state缓冲。README所称缺失的“KV cache system”指完整缓存服务能力，不能解释为没有KV。完整生产架构及存储描述见官方Q&A，其组件不能全部当成当前仓库已经交付。

## 3. 关键性质与设计理由

扩大EP可减少每卡专家权重并改变GEMM效率，但代价是通信、重排和更大的故障域；不保证一直加速。Batch invariant约束不同batch组合的模型结果，确定性采样还需固定seed并满足官方开关条件，两者不能互换。

Bounded replay的SWA近似恢复，与mask/compact两种截断实现的一致性是两个问题。两种布局等价并不能证明相对完整重算无损。类似地，“zero-overhead scheduler”表达隐藏CPU开销的目标，不能当作所有负载都零开销的事实。

## 4. 一个可检查例子

构造记账例：测得100 steps/s，每rank64请求，CP=1，固定nextn=3。官方绘图脚本若取接受率75%，则 `τ=1+3×0.75=3.25`，单用户325 tok/s，每GPU20,800 tok/s；满接受口径则是400与25,600。差异来自接受率折算，不是两次实测框架速度变化。变长验证数据不能再套该固定长度折算。

## 5. 适用条件、常见误解与证据

| 判断/误解 | 条件与正确解释 | 一手依据/身份 |
| --- | --- | --- |
| 可在H20直接运行 | H20未在该版本官方支持清单中；移植能力未核验 | README，公开支持范围 |
| 支持CP就是生产启用CP | README/示例支持CP，Q&A当前生产描述不用CP/TP | 文档静态核对 |
| EP64DP64是4,096卡 | 该配置下DP与EP可由同一组设备承担；独立副本另计 | Q&A、offline示例 |
| 公开生产架构就是完整产品 | 外部缓存服务、分离部署、跨副本LB仍有公开边界 | README、Q&A |
| Decode图是任意流量实测吞吐 | steps/s测量再乘接受率参数；图不等于在线SLO | `plot_pareto.py::decode_tau/decode_axes` |

`last_verified`覆盖2026-10-28官方文档、关键调度/worker分支与绘图口径的静态核验；未运行GPU/NPU或完整服务。

## 6. 关联与自检

- 并行与数据：[[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/训练/专家并行 EP]]。
- 预测与指标：[[wiki/concepts/论文/MTP 多 token 预测]]、[[wiki/concepts/推理/LLM 推理延迟指标]]。
- 对照阅读：[[wiki/concepts/推理/SGLang 推理框架]]；本次没有同条件性能排名。
- 自检：为何没有公开完整缓存服务仍可离线生成？在固定steps/s下把绘图接受率降到50%，上述例子的每GPU吞吐应变成多少？答案16,000 tok/s，仍是记账演算。

## 7. 待深挖与来源

固定版本引擎对照、ZOS与变长验证的负收益边界及后端兼容性归 [[任务管理]] I09，相关机制分别关联I01/I02/I06/I07；不在本卡复制状态。完整证据、4张官方原图、源码入口与构造例子见 [[output/技术报告/DeepInfer调研报告-架构机制与开源边界]]。来源以页首固定提交的一手链接为准，报告只是组织入口，不新增独立证据权重。
