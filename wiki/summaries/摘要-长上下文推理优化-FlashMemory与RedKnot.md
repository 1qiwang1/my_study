---
title: 摘要 — 长上下文推理优化:FlashMemory(LSA)与 RedKnot-MLA
tags: [AI-Infra, 推理, 论文, 摘要]
source: raw/PDFs/2606.09079v3.pdf
also_source: raw/PDFs/2609.07008v1.pdf
ingested: 2026-09-17
---

# 摘要:长上下文推理优化 — FlashMemory(LSA)与 RedKnot-MLA

## 一句话总结

两篇都直接以 DeepSeek-V4 为对象,但一个走"在线前瞻稀疏"(只把查询关键的 KV chunk 留在显存),一个走"离线/在线头级复用"(不可变文档离线算好、服务时只重算 Global 头与受保护 Local 行)。

## 核心要点

- **FlashMemory-DeepSeek-V4(arXiv 2606.09079v3,Tencent,12 页)**
  - **LSA(Lookahead Sparse Attention)**:不再被动关注全部历史,而是主动预测未来上下文需求,只保留查询关键的 KV chunk;顺带成为有效的"注意力降噪器"
  - **去主干解耦训练**:索引器形式化为标准双编码器,用通用检索训练框架独立训练,**不把主干载入显存**
  - 数字:平均物理 KV 占用压到全上下文基线的 **13.5%**,精度平均 **+0.6%**;1M 上下文每 decode token 计算 **0.30×**,GPU KV **3.73 → 0.37 GB(−90%)**;8×H20 PD 分离下吞吐 **2.8×**、并发 **2.7×**
  - 状态:因组织调整**项目已暂停**,论文公开征集合作 → 作为范式证据而非可直接复用的方案
- **RedKnot-MLA(arXiv 2609.07008v1,Xiaohongshu 等,6 页)**
  - 问题:MLA 用一条 packed latent KV 流承载多个逻辑 Q 头,显存高效但**取消了按头复用所需的物理边界**
  - 方案:不可变文档在规范位置 0 离线处理并保留可认证 Local 头贡献(**MLA-Off**);服务时查询侧 RoPE 重定位恢复真实位置,只重算小的 Global 头集合与受保护 Local token 行(**MLA-Online**);两路在**单个共享输出投影**前合并,**packed MLA latent 永不切分**
  - 规模:V4-Flash 37 个可复用层、56/8 Local/Global → 解析上界 75.29% 逻辑头行;Pro-0813 配置 55 层、112/16 → 78.89%
  - 证据:冻结 Flash 工作点热 artifact TTFT 加速 **2.02–3.84×**;256K 三数据集 F1 **+3.24 pp**、EM **+4.16**、主要算子算术节省 **78.7–79.5%**,但**一个数据集 F1 −2.81**;另一项 QPS ≈2.0× 因缺原始并发 trace 被作者标注为 **preliminary**

## 产出概念卡

- [[FlashMemory LSA 前瞻稀疏注意力]]
- [[RedKnot-MLA 离线在线复用]]

## 待深挖

- LSA 前瞻预测错误时的精度损失上界;13.5% KV 占用与精度的 trade-off 曲线
- RedKnot 位置修复在 >256K 位置的数值误差累积
- 两方案与块复用/KV 量化叠加后的净收益
