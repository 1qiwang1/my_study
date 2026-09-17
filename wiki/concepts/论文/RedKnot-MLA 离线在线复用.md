---
title: RedKnot-MLA 离线在线复用
tags: [AI-Infra, 推理, 论文]
aliases: [RedKnot, MLA-Off, MLA-Online, 多头离线在线复用, non-prefix KV reuse]
status: active
last_reviewed: 2026-09-17
sources:
  - raw/PDFs/2609.07008v1.pdf
---

# RedKnot-MLA 离线在线复用

一句话定义:面向 MLA 结构(单个 packed latent KV 流暴露多个逻辑 Q 头)的**非前缀 KV 复用**方案——把不可变文档离线在规范位置 0 上算好,保留可认证的 Local 头贡献(MLA-Off),服务时用查询侧 RoPE 重定位把文档搬回请求位置,只重算少量 Global 头和受保护的 Local token 行(MLA-Online),两路在共享输出投影前合并。

## 核心要点

- **MLA 打破了按头复用所需的物理边界**:MLA 用一条 packed latent KV 流承载许多逻辑查询头,显存高效,但常规"逐头缓存复用"假设的 per-head cache 边界不存在了。RedKnot-MLA 的立场是:**packed MLA latent 永不切分**,而是在逻辑头维度上做离线/在线拆分
- **离线路径(MLA-Off)**:每个不可变文档在**规范位置 0** 上离线处理,保留可认证的 Local-head 贡献
- **在线路径(MLA-Online)**:服务时通过**查询侧 RoPE 重定位**恢复文档在本次请求中的真实位置;只重算一个小的 Global-head 集合 + 受保护的 Local token 行;两路在**单个共享输出投影**前合并
- **适用位置与规模**:DeepSeek-V4-Flash 有 37 个可复用层,Local/Global 划分为 **56/8**,解析上界 75.29% 的逻辑头行可复用;Pro-0813 配置 55 层、112/16 头划分,上界 78.89%
- **实测(需注意证据边界)**:
  - 冻结的 Flash 工作点上,热 artifact 的 TTFT 加速 **2.02–3.84×**
  - 256K 三数据集归档研究:F1 **+3.24 pp**、EM **+4.16**、主要算子算术量解析节省 **78.7–79.5%**;但**其中一个数据集 F1 下降 2.81 点**
  - 另一项作者报告的 256K 热 artifact QPS 提升约 2.0×,因未附原始并发 trace,论文自己标注为 **preliminary 而非归档证据**
  - 论文还描述了分解方式、位置修复、token-row 闭合性、稀疏 MoE 支持、TP8 集成,以及解读这些结果所需的测量边界

## 与其他概念的关系

- 对象模型:[[DeepSeek-V4]]、[[MLA 多头潜在注意力]]
- 缓存机制:[[KV Cache]]、[[长上下文 KV Cache 压缩]]
- 服务场景:[[Mooncake 解耦推理架构]]、[[PD 分离]](非前缀复用的价值在文档级缓存命中时最大)
- 对照方法:[[SGLang 推理框架]](RadixAttention 的前缀树复用)、[[FlashMemory LSA 前瞻稀疏注意力]]

## 待深挖(知识缺口)

- 位置修复(RoPE relocation)的数值误差在超长位置(>256K)下的累积
- 56/8 与 112/16 的 Local/Global 划分如何确定,是否可自动搜索
- 与非前缀复用正交的技术(块复用、KV 量化)叠加后的净收益
