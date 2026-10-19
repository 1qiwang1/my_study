# Transformer 模型 MOC

> Transformer 架构、模型压缩等模型相关内容；四方向中的模型主入口见 [[wiki/MOCs/模型]]，本页保留为 Transformer 专题。

完整模型产物查 [[output/README#模型（9篇）]]；任务统一见 [[知识库状态管理#模型]]，共享机制卡保留原位置。

## 概念卡

- [[wiki/concepts/Transformer 模型/Transformer 架构]]
- [[wiki/concepts/Transformer 模型/模型量化与剪枝]]
- [[wiki/concepts/Transformer 模型/残差流利用率诊断与干预]]

> 计算访存比已归入训练模块:[[wiki/concepts/训练/计算访存比]]

## 原始资料

- [[raw/ai-infra/大模型基础知识/Transformer 架构]]
- [[raw/ai-infra/大模型基础知识/模型层]]
- [[raw/PDFs/2609.05309v1.pdf]] — How Does mHC Use Its Residual Streams?（精读:[[output/模型/mHC残差流剖析-论文精读-2026-09-21]]）

## 待深挖

- Attention 的通信模式(KV 并行等)
- 残差流利用率:训练侧能否外推推理侧的"后段混合器可省"结论;$n=3$ 重训练的等价质量对照;Sinkhorn–Knopp 与 Birkhoff 多面体独立概念卡
