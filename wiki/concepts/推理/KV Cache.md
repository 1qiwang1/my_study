---
title: KV Cache
tags: [AI-Infra, 推理]
aliases: [键值缓存, PagedAttention, GQA]
status: active
last_reviewed: 2026-09-27
sources:
  - raw/ai-infra/论文/Mooncake- A KVCache-centric Disaggregated Architecture for LLM Serving.md
  - raw/笔记同步助手/2026-09-07/超轻量AI Infra 入门教程02——kv cache(1).md
  - raw/笔记同步助手/2026-09-02/KV Cache ：显存吃光.md
  - raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构.md
  - raw/clippings/zero-to-sglang-第4章-推理的核心数据结构入门.md
last_verified: 2026-10-17
---

# KV Cache

一句话定义:缓存注意力计算中的 K/V 张量,避免自回归生成时重复计算历史 token 的注意力结果;它"存的时候吃显存、用的时候吃带宽",是 decode 阶段主要显存压力来源。

## 核心要点

- 自回归 decode 逐 token 生成,历史 token 的 K/V 可复用 → 用缓存换算力
- **为什么只缓存 K/V 不缓存 Q**:第 t 步只需当前 token 的 Q 去查所有历史 K/V;历史 Q 用完即弃,没有缓存价值
- **显存公式**:`KV = 2 × 层数 × 序列长度 × KV头数 × head_dim × 每元素字节`(2 是 K、V 各一份);Qwen3-0.6B 每 token 112KiB、LLaMA-2-70B 每 token 320KB、LLaMA-2-7B(MHA 32 KV头)每 token 512KB——**决定 KV 大小的是层数/KV头数,不是总参数量**
- **容量与带宽分别约束**:权重、workspace、激活和KV共同占显存；KV随上下文与并发增长。容量上限粗估为可用KV显存÷每请求KV，实际并发还受SLO、调度与计算约束；370/11请求等原文数字仅对其配置成立
- **Key 写入时机**:完成 Q/K RMSNorm 与 RoPE **之后**写入 Cache(历史 Key 自带位置);RoPE 前缓存会迫使读历史时再旋转,错误地用当前 token 位置旋转全部历史 Key 会明显偏离 baseline
- **GQA 展开不写回 Cache**:Qwen3-0.6B 16 Q头/8 KV头,只存 8 组原始 KV,attention 前 repeat×2 展开到 16;若把展开结果写回 Cache,显存无意义翻倍
- 缓存复用:相同前缀(prefix)的请求可共享 KV(前缀哈希、分页块)
- **架构解法(砍 KV 头数)**:MHA(64 组 KV 全存)> GQA-8(每 8 个 Q 头共享一组,1/16)> MQA(全共享,1/128 但精度伤);占用比即 KV 头数比
- **MLA(第二类解法)**:不存 K/V 本身,每 token 只存 512 维压缩向量 + 64 维位置通道(共 576 数×2B),同头数 MHA 的 1/57;恢复 K/V 的投影矩阵被 DeepSeek-V3 用矩阵吸收合并进 Q 侧/输出投影;64 维位置通道因 RoPE 旋转矩阵随位置变、无法合并需单独走一路
- **系统解法 PagedAttention**:KV 切固定块 + 块表映射,用多少分多少块;省的是"按最大长度预分配的碎片"(老系统真正装 token 只有 2-4 成),不是 KV 总量;副产品是物理块可被多请求共享(前缀缓存,3 请求共享 1K system prompt 省 43% KV 计算)
- **量化与退路**:K/V FP16→FP8/INT8 减半;K 比 V 娇贵(K 量化误差过 softmax 放大 + 通道离群值,故 K 按 channel、V 按 token 量化);再不够就 offload(换出到 CPU/SSD)、重算(prefill 重跑)、淘汰(保前缀长/共享多的)
- **架构级压缩的三个乘性维度**(2026-09 补充):条目大小 $d_{entry}$ × 序列 $N/m$ × 层 $L_{eff}$;GQA/MLA 压第一维,CSA/HCA 压第二维,**跨层复用**(CLA/IndexCache/YOIO/HySparse/CSA2)压第三维。DeepSeek-V4.1-Flash 三维修正 + FP4 后全局 KV 约 **890 B/token**,相对 V4-Flash 约 1/3.95——详见 [[长上下文 KV Cache 压缩]]
- **Agent 负载把 KV 从"显存问题"变成"存储与搬运问题"**:超长上下文下全局 KV 的 $O(N)$ 占用要持久化到 Host 内存/SSD 并占用互联带宽,压缩收益同时体现在 HBM、SSD 与 KV 传输三处
- 相关:连续批处理(Continuous Batching)、PagedAttention(vLLM)

## 图示

![[Assets/KV Cache.svg]]

*decode 阶段复用历史 K/V,只计算增量注意力(自绘)*

## 与其他概念的关系

- 调度:[[Mooncake 解耦推理架构]]
- 压缩:[[DeepSeek-V3]](MLA 压缩 KV 70%)
- 压缩框架:[[长上下文 KV Cache 压缩]]、[[DeepSeek-V4.1-Flash]]
- 延迟:[[LLM 推理延迟指标]]
- 阶段:[[Prefill 与 Decode]]、[[PD 分离]]
- 硬件:[[NUMA 与 NUMA 亲和性]](vLLM/Mooncake 单机部署)
- 存储分层:[[Mooncake 分层存储与硬件交互]](KV 在 HBM/DRAM/SSD 的分层)

## 待深挖(知识缺口)

- PagedAttention 与 RadixAttention 细节
- MLA 压缩向量恢复 K/V 的矩阵吸收在推理 kernel 里的具体开销
- KV Cache 量化(FP8/INT8)对 TTFT/TPOT 的实测影响

> 适用边界与依据：[[wiki/concepts/推理/Prefill 与 Decode]]与 [[wiki/concepts/算子/Roofline 模型]]，需注明batch、形状、精度和计时范围；原始资料保留其来源身份。
