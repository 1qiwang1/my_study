---
title: 摘要-AGxLL_R 与 RSxLD_AGxST 专题分析-new
tags: [AI-Infra, 通信, NCCL, Symmetric Kernel, 性能分析]
status: active
last_reviewed: 2026-09-14
sources:
  - raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new.md
---

# 摘要：AGxLL_R 与 RSxLD_AGxST 专题分析-new

## 内容范围

材料围绕 NCCL 2.30.7、单机 8-rank H20 symmetric AllReduce，串联原始 cost model、CTA 搜索、两个 Kernel 的设备路径、理论/打点/CUPTI/nccl-tests 计时边界、受控带宽测试、基础模型修正及部署验证。

## 核心结论

- NCCL 先为候选 Kernel 搜索模型 CTA 和 `kTime`，再以 `kTime×(1+0.025×kBlocks)` 评分；scheduler 按 1 KiB cell 切分后，实际 launch CTA 可能不同。
- 原模型统一使用 `baseLat + softplus(V/W-1,1)`。AG 的 `V=9RN` 高估随数据量增长项；RS 的 `V=2N(R-1)/R` 低估增长项，因为没有表示真实路径和有效数据 Warp。
- AG 以 8 rank 的 `14S` 通信量、实际 CTA/最忙分片和有效 Warp 修正；RS 按 Deep16/Deep4/Ends 拆分工作量与带宽，并加入 Deep 启动成本。
- RS 小消息时 Deep4 可能慢于 Ends-only，但大消息时 Deep 路径提供吞吐收益；路径切换不能只靠调整一个 peakBw 拟合。
- 独立验证中，新部署模型把固定原配置的预测 MAPE 降到 AG 3.65%、RS 3.30%；自动选择在 24 个尺寸上的 OOP/IP 等权平均配对节省为 7.40%/7.24%。

## 证据边界

- 源码公式、路径与调度流程是源码事实；带宽矩阵和时间是指定环境实测；冻结带宽/启动参数是联合拟合值。
- 部署验证只修改 host 侧模型和 CTA 搜索，设备 Kernel 指令不变。
- nccl-tests 完成时间不能与 CUPTI kernel duration 或设备内阶段打点直接混用。

## 相关概念

- [[wiki/concepts/通信/NCCL 代价模型]]
- [[wiki/concepts/通信/NCCL Symmetric Kernel Cost Model 校准与部署]]
- [[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]
- [[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]

## 来源

- [[raw/clippings/AGxLL_R 与 RSxLD_AGxST 专题分析-new]]
