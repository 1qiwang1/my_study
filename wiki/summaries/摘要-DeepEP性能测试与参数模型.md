---
title: 摘要 — DeepEP 性能测试与参数模型
tags: [AI-Infra, 通信, DeepEP, 性能分析, 摘要]
source: DeepEP 性能测试、典型场景性能分析、通信参数与性能模型三份 Clipping
ingested: 2026-08-24
---

# 摘要:DeepEP 性能测试与参数模型

三份材料建立 token/hidden/top-k → message bytes/rank fanout → SM/warp/channel/QP → TMA/RDMA/NVLink traffic 的性能链。H20 数据显示增加 SM 只在并行度不足时有效，进入 500–635GB/s 平台后边际收益很小；SM22 是特定 grid/cluster/同步边界下的局部低效点。async overlap 可产生时间线重叠，却会因资源竞争拉长 GEMM 和 EP kernel，必须以端到端时间判断收益。

- [[wiki/concepts/通信/DeepEP 性能参数与拐点]]
