---
title: 摘要 — AGxLL_R Kernel 阶段完成时间测量方案
tags: [AI-Infra, 通信, NCCL, CUDA, 摘要]
source: Codex 对话：2026-08-21 AGxLL_R kernel 阶段完成时间测量方案
ingested: 2026-08-21
---

# AGxLL_R Kernel 阶段完成时间测量方案

## 目标

在 172.31.128.219 的 `weicheng_sccl_test` 容器中规划 AGxLL_R 内部阶段计时，要求结束时间反映操作效果已经达到明确定义的完成边界，而不是仅仅记录指令发射。

## 核心结论

- `load` 和 `recvReduce` 通过真实结果依赖定义完成：分别表示数据可在寄存器使用、轮询/读取/规约结果已经就绪。
- `bcast` 和 `store` 不能靠函数返回定义完成；第一版用 system-scope fence 建立顺序边界，并明确命名为 `*_sys_fenced`。
- system fence 不代表 peer 已经观察数据。严格远端完成需要 ACK 协议，而且会改变原 kernel 并增加往返成本。
- 首选 THREAD_COMPLETION：采 CTA 0 / epoch 0 的全部 active threads，不插阶段间 CTA barrier。
- CTA_ISOLATED 仅用于观察 CTA 最慢线程阶段边界；REMOTE_ACK 仅在必须证明 peer observation 时使用。
- 保留无插桩 baseline，并与 timer-only、completion-enforced 两种插桩版本比较扰动；whole-kernel 时间继续由 CUDA Event 给出。

## 首轮范围

- 单机 8 rank，float32 sum，OOP，`-R 2`。
- 强制 `AllReduce_AGxLL_R` 和 1 CTA。
- 测 4 KiB、8 KiB、16 KiB，对应受控条件下的 1、2、4 个 epoch。
- 每个配置 5 warmup、10 measured iterations、5 个独立 cycle。
- 当前仅形成方案，尚未修改远端源码、编译或运行。

## 沉淀出的概念卡

- [[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]
- [[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
- [[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]

