---
title: HetCCL：面向混合厂商异构集群的集合通信论文精读
tags: [AI-Infra, 论文精读, 集合通信, NCCL, RCCL, RDMA, 异构计算]
status: completed
last_reviewed: 2026-09-26
sources:
  - raw/PDFs/2605.31000v1.pdf
  - https://arxiv.org/abs/2605.31000
  - https://arxiv.org/html/2605.31000v1
---

# 今日选题概览

**HetCCL** 属于优先级 **2：与 NCCL 同层的 GPU 集合通信库与算法**。它解决 NVIDIA、AMD 及其他加速器混合集群无法共享 NCCL/RCCL 通信域的问题，提供跨厂商的设备缓冲区 RDMA、规约机制与分层 collective，和 [[NCCL]]、[[集合通信原语]]、[[通信层次与硬件互联]] 直接相关。

去重时比对了 `raw/PDFs/`、`output/` 和 `output/论文精读/论文精读-索引.md`，未发现 arXiv:2605.31000 或完整标题。历史任务提到过另一篇 arXiv:2601.22585 的同名 HetCCL；本篇作者、arXiv ID 和技术路线均不同，因此不是重复版本。本篇突出“host 控制 + device 数据路径”、border communicator 和 cluster-to-cluster 分解。

**全文获取说明**：已完整阅读 arXiv HTML 的引言、第 2–5 节设计与实现、第 6 节评测、第 8 节讨论及附录。PDF 从 `arxiv.org` 与 `export.arxiv.org` 各尝试一次，均因连接持续超时只得到残缺内容，残缺文件未入库。本次依据可获得的完整 HTML 主文完成精读。

**补录记录（2026-09-26 回填）**：arXiv 恢复可用后，以 `curl -C -` 断点续传 4 轮完成 PDF 全文下载（7,066,509 字节，18 页，结构校验：单一 %PDF 头、单一 startxref、%%EOF 正常），已按命名规范**新增**入库为 `raw/PDFs/2605.31000v1.pdf`（raw 只读、只新增）。同时从 arXiv HTML 资源提取论文原图 **21 张**（图 1–19 正文 + 图 20/21 附录；18 SVG + 3 PNG）存入 `Assets/`，按「摘自论文图 X（章节号）」图注嵌入正文各对应小节，补上首次运行时缺失的图文核验环节。

## 1. 论文信息

- 英文标题：*HetCCL: Enabling Collective Communication For Mixed-Vendor Heterogeneous Clusters*
- 中文标题：HetCCL：为混合厂商异构集群提供集合通信
- 作者：Yuejie Wang、Tao Chang、Yuanyuan Zhao、Yulong Ao、Zeyu Gu、Zhiyu Li、Yanmin Jia、Yan Zhang、Mingjun Zhang、He Liu、Yongzhe He、Yonghua Lin、Guyue Liu
- 机构：北京大学、北京智源人工智能研究院、Infrawaves、中国科学院计算技术研究所（论文首页）
- 链接：[arXiv 摘要](https://arxiv.org/abs/2605.31000) · [HTML 全文](https://arxiv.org/html/2605.31000)
- 发布信息：arXiv:2605.31000v1，cs.NI / cs.LG；首次提交与最近修订均为 2026-05-29。正式会议或期刊信息：**论文未说明**。

## 2. 研究问题与动机

【论文结论】NCCL、RCCL 等 device-centric CCL 在同厂商环境性能高，但依赖各自的设备内核和编程栈，无法直接建立跨厂商 communicator。Gloo/OpenMPI 等 host-centric 路径能跨设备，却要把数据经 device→host→网络→host→device 转发，受 PCIe 和主机内存复制限制（第 1、2 节，表 3）。

HetCCL 要同时满足：跨厂商可移植性、设备数据路径、厂商无关规约、对上层框架透明，以及在异构拓扑上尽量接近较慢一侧硬件的有效带宽。

![[Assets/HetCCL-图1.svg]]

> 摘自论文图 1（第 1 节）：现有架构与本文提议架构在混合厂商集群下的对比——host-centric 转发路径 vs HetCCL 的设备数据路径。

![[Assets/HetCCL-图2.svg]]

> 摘自论文图 2（第 1 节）：节点间设备数据传输机制对比（device→host→NIC 与 device 直达 NIC 两条路径）。

![[Assets/HetCCL-图3.svg]]

> 摘自论文图 3（第 2 节）：不同数据传输机制的开销（时间与显存占用）。

## 3. 方法与关键技术

![[Assets/HetCCL-图4.svg]]

> 摘自论文图 4（第 3 节）：HetCCL 设计总览——CPU proxy 控制平面 + 设备侧 RDMA 数据平面 + 分层（cluster 内厂商 CCL / cluster 间 RDMA）执行。

1. **控制路径与数据路径解耦**：CPU proxy 管理 MR、QP、CQ、WR 和连接状态；实际载荷保留在设备 RDMA buffer 中。发送端和接收端只做 device-to-device copy，避开 host bounce buffer（第 3.1、4.1 节，图 5）。

![[Assets/HetCCL-图5.svg]]

> 摘自论文图 5（第 4.1 节）：面向设备数据的 P2P Transport——GDR 式设备缓冲区直发 RDMA 的收发路径。
2. **host-device 依赖维护**：用 stream query、事件以及 `launchHostFunc` 在设备 stream 中保留顺序语义；固定大小 chunk 流水化 d2d copy 与 RDMA。默认每连接预分配 64 MiB buffer pool，并切成 4 MiB chunk（第 4.1、5 节）。
3. **分层拓扑抽象**：把全局异构 communicator 分解为多个同厂商 homogeneous cluster，在 cluster 内调用 NCCL、RCCL 或厂商 CCL；cluster 间用 RDMA border ranks 传输（第 4.2 节）。

![[Assets/HetCCL-图6.svg]]

> 摘自论文图 6（第 4.2 节）：异构集群拓扑抽象——同厂商 cluster + border rank + cluster 间 RDMA 链路。

4. **border communicator 规约**：对于 AllReduce/ReduceScatter 等 combining collective，接收数据先落到目标 cluster 中尚未占用的 rank/offset，再借助该厂商原生 CCL 的 Reduce 完成规约，从而避免为每种设备编写 reduction kernel（第 4.2.2 节，c2cRed）。

![[Assets/HetCCL-图7.svg]]

> 摘自论文图 7（第 4.2.1 节）：cluster 间数据传输原语 c2cCpy。

![[Assets/HetCCL-图8.png]]

> 摘自论文图 8（第 4.2.2 节）：厂商无关规约原语 c2cRed——接收数据落到目标 cluster 空闲 rank/offset 后由原生 CCL 执行 Reduce。

5. **cluster-to-cluster 算法**：把 collective 分成 `start homColl → c2cCpy/c2cRed → end homColl`。cluster 级 ring 最小化跨 cluster 数据量，并按各 border rank 的 NIC 带宽分片；流水执行重叠 cluster 内 collective 和 cluster 间传输（第 4.3 节，算法 1、表 7）。

![[Assets/HetCCL-图9.svg]]

> 摘自论文图 9（第 4.3 节）：流水线化的 collective 算法执行——cluster 内 homColl 与 cluster 间传输的相位重叠。

![[Assets/HetCCL-图20.svg]]

> 摘自论文图 20（附录）：AllGather 的 cluster-to-cluster 分解示意（start homColl → c2cCpy → end homColl 的数据排布）。

![[Assets/HetCCL-图21.png]]

> 摘自论文图 21（附录）：AllReduce 的 cluster-to-cluster 分解示意（含 c2cRed 规约相位）。

## 4. 实验设置与核心结果

【论文结论】系统约 3 万行 C/Python，并通过 PyTorch custom backend 接入。测试覆盖 NVIDIA A800 以及匿名的三种厂商设备，其中包括 GPGPU 和 ASIC；集群最多使用 4 个 A800 节点、每节点 8 卡，以及多种 8/16 卡异构节点。基线为 NCCL、各厂商原生 CCL 与使用 RDMA host forwarding 的 Gloo（第 5、6 节，表 6）。

- HetCCL wrapper 达到原生厂商 CCL **98%–99%** 的带宽（图 10/11，第 6 节）。

![[Assets/HetCCL-图10.svg]]

> 摘自论文图 10（第 5 节）：HetCCL 厂商 CCL wrapper 与原生库的带宽对比——达到原生的 98%–99%。

- 异构 P2P SendRecv 相对 Gloo 带宽超过 **6×**；延迟为厂商库的 **1.2–2.4×**，绝对范围约 **0.10–0.40 ms**，但仍低于 Gloo 的 **1.73 ms**（图 11，第 6.1.1 节）。

![[Assets/HetCCL-图11.svg]]

> 摘自论文图 11（第 6.1.1 节）：异构 P2P 数据传输性能（带宽与延迟，对比 Gloo 与各厂商库）。

- 异构 AllGather 达到两端较慢厂商同构实现的 **85.7%–97.8%**；异构 AllReduce 最高达到 **70.8%**（图 12、13，第 6.1.2 节）。

![[Assets/HetCCL-图12.svg]]

> 摘自论文图 12（第 6.1.2 节）：异构 AllGather 性能。

![[Assets/HetCCL-图13.svg]]

> 摘自论文图 13（第 6.1.2 节）：异构 AllReduce 性能。

- 在 4 节点、32 张 A800 上，把同构集群人为分成两个 cluster，C2C AllGather 与 AllReduce 分别达到 NCCL 带宽的 **97.4%** 和 **59.1%**（图 14，第 6.1.3 节）。

![[Assets/HetCCL-图14.svg]]

> 摘自论文图 14（第 6.1.3 节）：cluster-to-cluster collective 分解效率（32×A800 拆分两 cluster 的对照实验）。

![[Assets/HetCCL-图15.svg]]

> 摘自论文图 15（第 6.1.4 节）：与多 NIC 硬件的兼容性——跨 8 个 RNIC 的带宽利用。

- 相对 Gloo，Llama3-3B 与 Llama3-8B 训练吞吐分别提升 **9.98%** 和 **20.38%**（图 16，第 6.2.1 节）。论文摘要和结论另以 per-step-time 表述最高 **16.9%**；两种指标口径不同，本文不将其混为同一个数字。

![[Assets/HetCCL-图16.svg]]

> 摘自论文图 16（第 6.2.1 节）：HetCCL 相对 Gloo 的端到端训练加速。

![[Assets/HetCCL-图17.svg]]

> 摘自论文图 17（第 6.2.1 节）：HetCCL 端到端训练扩展性。

- Qwen2-7B 的 PD 分离服务中，相对 host forwarding，HetCCL 将 TTFT 降低 **65%**，输出 token 吞吐提高 **19%**（图 18、19，第 6.2.2 节）。

![[Assets/HetCCL-图18.svg]]

> 摘自论文图 18（第 6.2.2 节）：端到端服务延迟性能（PD 分离下 TTFT 对比）。

![[Assets/HetCCL-图19.svg]]

> 摘自论文图 19（第 6.2.2 节）：端到端服务吞吐性能（输出 token 吞吐对比）。

## 5. 与 NCCL / GPU 集合通信栈的具体关联与启示

【论文结论】HetCCL 没有试图用一个通用内核取代 NCCL/RCCL，而是把它们作为 homogeneous sub-communicator 的执行后端。跨厂商层只承担设备缓冲区 RDMA、数据布局和 cluster 级调度。这种组合保留了 NCCL 在 NVLink/NVSwitch 域中的优化，同时绕开其 communicator 不能跨厂商的问题。

【推断】这是一种“联合多个 CCL”的控制平面。对 NCCL 生态的启示是：统一通信栈不一定要求统一 device kernel；只要明确 homogeneous domain、border rank、offset ownership 和完成事件，就能在外层构造全局 collective。其代价是 combining collective 需要额外的 cluster 内规约，因此 AllReduce 相比 AllGather 的性能损失更明显。

## 6. 局限与开放问题

- 【论文结论】单 rank 厂商 cluster 无法使用 border communicator 规约，只能退回 CPU reduction；作者称生产环境未遇到这种配置（第 4.2.2 节脚注）。
- 【论文结论】当前没有额外的故障处理机制，只继承厂商 CCL 的能力，并提供 NCCL 风格日志（第 8 节）。
- 【论文结论】目前仍依赖厂商提供高性能 homogeneous CCL；未来希望把 cluster 内外拓扑一并纳入算法搜索（第 8 节）。
- 厂商 1–3 与部分硬件细节匿名，代码链接因匿名评审省略，限制了结果复现与平台归因。
- 【推断】CPU proxy 的开销在大消息下容易隐藏，但论文给出的 0.10–0.40 ms P2P 延迟说明细粒度 MoE 或低延迟推理通信可能需要进一步的 device-initiated 控制路径。
- 论文将多 NIC 带宽利用展示到 8 个 RNIC，但没有公开更大 cluster 数、复杂故障或拥塞下的公平性与稳定性结果。

## 7. 个人点评

HetCCL 最有意思的设计是 border communicator：它把“跨厂商规约”转换成“跨厂商搬数据 + 在接收厂商域内调用原生 Reduce”，减少了对 CUDA/ROCm 等统一 kernel 编程模型的依赖。这比简单包装 NCCL/RCCL 更接近真正的跨厂商 collective。

结果也揭示了清晰边界：AllGather 几乎可以贴近较慢端的同构性能，AllReduce 因多一次本地规约只达到约七成。这说明下一阶段的核心不是继续优化 memcpy，而是减少 combining collective 的额外数据布局与规约轮次。

## 知识缺口

- `[[异构集合通信]]`：缺少混合厂商 communicator、数据路径与控制路径的独立概念卡。
- `[[Border Communicator]]`：缺少用厂商原生 CCL 实现跨厂商 reduction 的机制卡。
- `[[Cluster-to-Cluster Collective]]`：缺少 cluster 级 primitive、最小跨域数据量和流水执行的概念卡。
