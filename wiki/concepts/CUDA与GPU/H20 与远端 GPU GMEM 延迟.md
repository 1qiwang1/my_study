---
title: H20 与远端 GPU GMEM 延迟
tags: [AI-Infra, CUDA, H20, P2P]
aliases: [remote GPU GMEM latency, peer load-to-use]
status: active
last_reviewed: 2026-08-23
sources:
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
  - Codex 对话：2026-08-23 H20 缓存层次
---

# H20 与远端 GPU GMEM 延迟

一句话定义:H20 本地与对端显存延迟必须按缓存命中、互联路径和 load-to-use 测量边界拆分，并把 H20 实测与 Hopper 代理数据严格分开。

## 核心要点

- 当前历史研究未找到公开 H20 load-to-use 表，不能把 H800/Hopper 数字直接写成 H20 实测。
- 同架构代理：L1 约 32 cycles；L2 near/far hit 约 258/414.1 cycles；L2 miss 后 HBM 约 555.5/743.7 cycles。
- 以 2 GHz 粗略换算：1 cycle = 0.5 ns；换算只改变单位，不提高证据等级。
- 远端访问至少分为 NVLink/NVSwitch、PCIe P2P、无 P2P/host staging；三者延迟和可见性机制不同。
- **容量规格(2026-08 硬件媒体披露)**:L1 每 SM 256KB 统一 L1+共享内存(shared 可配 0~228KB/SM,单 block 约 227KB);L2 **60MB 全 GPU 共享**(注意 H100 是 50MB);HBM 96GB HBM3 / 4.0TB/s;78 SM(全芯片 L1 ≈ 20MB);NVLink 900GB/s,TDP 400W
- **层次语义**:L1/共享内存是 SM 私有(block 内共享),L2 是全 GPU 一致性点(跨 SM 可见),对端 NVLink 写入也落在本卡 L2——这决定远端 load 是"L2 命中"还是"HBM miss"
- 不应把 remote latency × element count 当作并发 kernel 总时间；应考虑有效带宽与未被隐藏的依赖延迟。
- 实测路线：确认 topology/P2P -> 用 nvbandwidth `device_to_device_latency_sm` 或约 2 MiB dependent pointer chase -> 记录 pair、clock、cache policy 与 event boundary。

## 与其他概念的关系

- 访问机制:[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]
- 层次模型:[[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]](L1/SMEM 私有 vs L2 共享)
- 互联拓扑:[[wiki/concepts/通信/PCIe 拓扑与通信性能]]、[[wiki/concepts/通信/通信层次与硬件互联]]
- 计时方法:[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]

## 应用/示例

- 报告中使用“查到的 Hopper/H800 代理值”和“目标 H20 pair 实测值”两个独立表格，避免读者误把架构代理当成本机事实。

## 待深挖(知识缺口)

- 在可用的 H20 GPU pair 上完成 P2P 能力确认和 pointer-chasing 实测。
- 分别测 remote L2 hit、remote HBM miss 与 store visibility/round-trip。
- 用 Nsight/硬件计数器验证 60MB L2 与 78 SM 的实际值(披露数字未经官方规格页确认)。
