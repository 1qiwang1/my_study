---
title: GPU 性能计时与证据边界
tags: [AI-Infra, CUDA, 性能分析]
aliases: [CUDA timing boundary, measurement evidence]
status: active
last_reviewed: 2026-10-09
sources:
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
  - raw/笔记同步助手/2026-09-28/CUDA Stream 和 Event：怎样组织异步计算、数据传输与计时.md
  - raw/笔记同步助手/2026-10-20/AI Infra之GPU篇（5）｜性能分析方法介绍.md
---

# GPU 性能计时与证据边界

一句话定义:GPU 性能数字只有在事件边界、采样范围和运行扰动被明确说明后才有可比性，CUDA Event、device timer、NSYS 和 NCU 回答的是不同问题。

## 核心要点

- CUDA Event：适合定义同一 stream 上 whole-kernel 或一组异步工作的 elapsed time；先 warmup，再批量测稳态。
- `%globaltimer` / `clock64()`：适合 kernel 内部某线程或依赖链的阶段采样；单个 CTA/thread 的记录不等于 whole-kernel wall time。
- Nsight Systems：看 host launch、stream timeline、kernel 排序和通信计算 overlap。
- Nsight Compute：看选定 kernel 的硬件 counters；replay、cache save/restore 与序列化使其 duration 不能代表正常运行时。
- load-to-use 要用串行依赖链；store 计时必须区分 issue、fence visibility、flag observation 或 round-trip。
- “源码模型输出”“直接 benchmark”“同架构代理”“工程估计”“待验证计划”必须分别标记。
- 反面教材（实测）：不同步就用 CPU 墙钟量异步 kernel 会低估约 93 倍（量到的是 launch 开销）；跨多流计时时两个计时 Event 必须同流，或用第三个 Event 把另一流的完成 wait 进计时流；把计时 Event 记在默认流的前提是记录时刻默认流为空，否则被测区间混入无关工作（23.98ms → 37.93ms）。
- 分工顺序：先用 Nsight Systems 看整条时间线（CPU 准备/提交 → H2D → kernel 执行 → 同步/回传四段），确定「哪段值得深入」，再进 Nsight Compute 看单个 kernel；反过来先改 kernel 内部布局，通常解决不了「GPU 在等 CPU 提交」这类问题。时间线空洞要先确认是否落在目标请求的关键路径上，多 stream 时间条重叠只说明范围重叠，不证明对延迟/吞吐有收益。
- `--launch-skip N` 数的是**符合 kernel 过滤条件的前 N 次 launch**，不是任意 N 个 GPU 操作，也不等于应用已完成预热；完整采集需多次 Replay，缓存控制与时钟策略会扰动观测，因此 profile 耗时不能当线上端到端延迟。正确次序是「正常执行建基线 → profile 解释原因 → 改动后回同一基线复测」。来源：[[wiki/summaries/摘要-GPU性能分析方法-从计时到Roofline]]（科普转述，未在本机验证命令参数）。

## 与其他概念的关系

- benchmark:[[wiki/concepts/通信/nccl-tests D0-D4 Device API 路径]]
- 延迟:[[wiki/concepts/CUDA与GPU/H20 与远端 GPU GMEM 延迟]]
- 环境:[[wiki/concepts/通信/NCCL 实验能力前置检查]]
- 具体案例:[[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]

## 应用/示例

```text
steady launch: warmup -> record start event -> launch N times -> record stop event -> elapsed/N
load-to-use: dependent pointer chain -> device timer around serialized chain
```

## 待深挖(知识缺口)

- 建立统一报告模板，强制填写 event boundary、warmup、iterations、rank、size、clock 和 profiler mode。
