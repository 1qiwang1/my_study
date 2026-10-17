---
title: 摘要 — DeepSeek-V4.1 Flash 技术报告(1) 模型结构
tags: [AI-Infra, 推理, 论文, 摘要]
source: raw/笔记同步助手/2026-09-17/详细分析 DeepSeek-V4.1 Flash 技术报告(1) - 模型结构.md
author: zartbot(渣B)
ingested: 2026-09-17
---

# 摘要:DeepSeek-V4.1 Flash 技术报告(1) — 模型结构

## 一句话总结

DeepSeek-V4.1-Flash 的目标是把 KV Cache 压缩推到极致:用 CED 让长 prompt 只需过前 20 层(prefill 算力减半),用 CSA2 在"条目大小 × 序列 × 层"三个维度同时压 KV,再叠加 FP4 main KV,把全局 KV 做到约 890 B/token——相对 V4-Flash 运行时约 1/4、持久化约 1/8。

## 核心要点

- **动机**:Long-horizon Agent → 超长上下文;KV 未命中的 prefill 算力 + 全局 KV 的 HBM/Host/SSD 占用与搬运带宽,共同限制 scale
- **模型规模**:主干 552B + Engram 196B;prefill 激活 8B、decode 激活 16B;$L=40$、$d=5120$、64 Q 头、512 维 KV latent(RoPE 64 + NoPE 448)、SWA 窗口 128、1M 上下文
- **CED**:Decoder 的全局 KV 由第 20 层隐状态经 $W_l^{KV},W_l^Z$ 投影得到;配 Bounded Replay 只重放最后 128 个位置(精确恢复需约 2560 个位置),把每轮恢复压成固定开销。$N=32768$ 时算力约为完整 prefill 的 50.2%
- **CSA2**:三种模式 Full / Reindex / Reuse,分别对应"三类自由度全刷 / 刷地址+查询 / 只刷查询";Encoder 为 `1×Full + 5×Reuse` 的 6 层块,Decoder 为 1 个 Full Mode Block + 4 个 Reindex Mode Block;全局 KV 来源层 `[2,8,14,20]`
- **HSI 分层稀疏索引**:Full 层顺带做块级最大分归约,选 2048 块 × 8 位置 = 16384 候选池,后续 Reindex 层只在池内选 Top-512;取块最大值避免峰值稀释,最后一块强制入选;后训练引入、训练推理施加同样限制
- **FP4 main KV**:MXFP4(E2M1)+ 每 16 通道 E4M3 scale,省略第二级全局缩放(幅值上界 2688 ≫ 实测最大约 10);RoPE 之后量化;SWA KV 保留 FP8
- **KV 账本**:Main KV 288 B/条目、Indexer K 68 B/条目,$\sum 1/m = 2.5$ → **720 + 170 = 890 B/token**;相对 V4-Flash(3514 B/token)的因子拆解为 ÷5.39(跨层复用)× 2.5(放松序列压缩)÷ 1.83(FP4)
- **体系结构视角**:把一层 CSA2 当一台小计算机,Main Q/SWA 是"新取操作数",Main KV/Indexer K/TopK 是"可缓存状态",MoE/FFN 是大容量后端 → Full = write-allocate、Reindex = 数据命中重算地址、Reuse = 全命中;三者刷新率 内容 ×4 / 地址 ×8 / 查询 ×40,Indexer 类比 AGU+TLB,HSI 候选池类比页表/工作集约束
- **数学视角**:Reuse 层内容与选择冻结后,输出是固定字典的凸组合;改写 Q ≡ 对基线分布做指数倾斜,可达倾斜集合为 $\operatorname{col}(C_A)$;表达缺口是"召回上限、顶点不可移、倾斜几何不可换"
- **配套**:Single-Pass mHC(4 流、20 次 Sinkhorn)、Engram(第 1/14 层注入,2-4 gram,FP8 表,RDMA 预取)、DSpark(3 个 SWA-128 草稿块、5 草稿位、Markov + confidence 头)、视觉分支(32 层 ViT、3×3 unshuffle 到 1/9 token)、按模态分别维护偏置的 MoE 负载均衡

## 产出概念卡

- [[DeepSeek-V4.1-Flash]]
- [[长上下文 KV Cache 压缩]]
- [[跨层 KV 复用与索引复用]]
- 更新 [[wiki/concepts/推理/KV Cache]]、[[mHC 流形约束超连接]]、[[YOCO 解码器-解码器架构]]

## 待深挖

- HSI 后训练损失形式(报告未公开,原文给出两种合理猜测)
- Bounded Replay 近似的质量影响量级
- Reuse 表达缺口的实测定位(哪类任务最先撞到召回上限)
