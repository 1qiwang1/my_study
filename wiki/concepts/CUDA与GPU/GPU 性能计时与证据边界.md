---
title: GPU 性能计时与证据边界
tags: [AI-Infra, CUDA, 性能分析]
aliases: [CUDA timing boundary, measurement evidence]
status: active
last_reviewed: 2026-08-21
sources:
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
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
