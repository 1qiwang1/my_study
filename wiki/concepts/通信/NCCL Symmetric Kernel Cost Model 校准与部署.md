---
title: NCCL Symmetric Kernel Cost Model 校准与部署
tags: [AI-Infra, 通信, NCCL, Symmetric Kernel, Cost Model, 性能分析]
aliases: [Symmetric Kernel 部署模型, AGxLL_R 与 RSxLD_AGxST 校准模型]
status: active
last_reviewed: 2026-09-14
sources:
  - raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new.md
---

# NCCL Symmetric Kernel Cost Model 校准与部署

一句话定义：把 NCCL 的统一经验估时改造成与真实调度一致的模型，需要显式建模实际 CTA 分片、有效数据 Warp、Kernel 路径及启动成本，并在独立验证批次上检验预测精度和自动选型收益。

## 为什么原模型会失配

- 原模型只用一个等效通信量和共同的 `W(B)`：AGxLL_R 的 `9RN` 使随数据量增长项偏大；RSxLD_AGxST 的 `2N(R-1)/R` 则没有表达 Deep16/Deep4/Ends 的路径与有效 Warp 差异，增长项偏小。
- `queryModel` 中的模型 CTA 不是最终 launch CTA。scheduler 按 1 KiB cell 分配 work 后，实际 CTA、最忙 CTA 工作量和活跃 Warp 都可能变化。
- CTA 数与时间并非单调：CTA 改变会同时改变每 CTA 工作量、路径组成、并发带宽和资源占用。

## 从基础模型到部署模型

| Kernel | 基础修正 | 部署时再加入 |
| --- | --- | --- |
| AGxLL_R | 8 rank 通信量按 `14S`；带宽依赖 CTA 与有效 Warp | 实际 CTA、最忙分片 `S_max`、填充修正与 softplus |
| RSxLD_AGxST | 按 Deep16/Deep4/Ends 分别计算 `Σ 1.75S_p/W_p(B,w_p)` | Deep4/Deep16 启动项、实际路径工作量与 CTA 搜索 |

部署模型的形式为：

```text
T_AG = L_AG + softplus(14 × B × S_max / W(B) - f, 1)

T_RS = L_RS + a4·I4 + a16·I16
             + softplus(Σp 1.75·S_p / W_p(B,w_p) - 1, 1)
```

其中 `I4/I16` 表示是否进入相应 Deep 路径。带宽、填充和启动项由多尺寸、多 CTA 的生产 Kernel 数据联合拟合；它们是模型参数，不能当作独立硬件带宽结论。

## 搜索与验证

- 在校准覆盖的 1–16 CTA 中枚举实际配置，先找最低预测时间，再选不超过该值 102.5% 的最少 CTA；评分中的 2.5% 资源惩罚按实际 CTA 计算。
- 校准批次与验证批次分离，参数冻结后再跑原版/新版、强制两个 Kernel/自动选择、OOP/IP 五轮交错对照。
- 独立验证中，固定原配置的预测 MAPE：AG 从 45.41% 降到 3.65%，RS 从 16.65% 降到 3.30%；重新选择 CTA 后分别为 6.68% 和 3.82%。
- 24 个消息尺寸等权平均配对节省：OOP 7.40%，IP 7.24%；32 KiB 和 512 KiB 的 OOP 中位数分别节省 41.31% 和 33.09%。最大 OOP 中位数回退为 128 B 的 2.78%。
- 32 KiB 收益主要来自 Kernel/CTA 选择由 RS/2 改成 AG/11；512 KiB 两版都选 RS，但实际 CTA 由 6 改成 16，并自然改变路径组成。

## 证据边界

- 第六章只替换 host 侧时间模型与 CTA 搜索，设备 Kernel 的 SASS 指令哈希不变；路径变化来自新 CTA 配置，不是修改设备分支。
- 时间是 nccl-tests 外部摊销完成时间，包含 Kernel 与相邻间隔，不等同于 CUPTI kernel duration 或设备内单阶段时间。
- 288 个配置组合中有 47 个五轮跨度超过 5%；32 KiB 的五轮收益波动较大，因此跨机器、rank 数或数据类型泛化仍需独立复测。

## 与其他概念的关系

- 原始模型：[[wiki/concepts/通信/NCCL 代价模型]]
- AG 分片与 Epoch：[[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]
- RS 路径：[[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]
- 计时边界：[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]

## 待深挖(知识缺口)

- 在不同 GPU、rank 数、数据类型、对齐方式和消息分布上做冻结参数的外部验证。
- 把运行时实际 CTA、活跃 Warp 和路径占比记录接入自动回归，区分模型失配与环境波动。
- 评估 1–16 CTA 校准范围外的回退策略及在线 tuner 接入方式。
