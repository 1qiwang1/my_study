---
title: 摘要-SDCSW-744-SDC200-group-planner方案
doc_type: summary
directions: [CUDA算子开发]
tags: [AI-Infra, 通信, NCCL, SDC200]
status: active
source_version: "修订表 CAAP2_0.1.0，2026-10-13；页面路径 CAAP2_0.2.0，版本归属待确认"
last_verified: 2026-10-19
sources:
  - raw/clippings/SDCSW-744 SDC200 group planner 方案.md
---

# 摘要：SDCSW-744 SDC200 group planner 方案

## 1. 资料身份与实际处理范围

作者字段为 zhaoruocong，本地剪藏创建于 2026-10-19，来源地址保存在 raw frontmatter。修订表记 CAAP2_0.1.0、2026-10-13，但页面目录为 CAAP2_0.2.0，不能据目录推定正文版本；材料未固定 NCCL commit。

本次阅读正文 §2–4 和 §7（含原生链路、Graph、launch、算法/协议），检查其余章节的内容状态，完成摘要与主机制提炼。§5、§6、§8–10 仍含占位或 Optional；目录列出 §11，但本地正文没有对应章节。未读取远端页面、未独立审计源码、未运行适配或实验。长行 SVG 的视觉内容及远程原图未完成核验。

## 2. 核心问题与结论

方案要在目标 Runtime/Driver 上保留 Group 收集、Planner 调度、stream/event 顺序、普通及专用执行路径，同时处理三类能力差异：不支持 Graph、缺少 cudaGetFuncBySymbol、普通算法与协议范围收窄。

材料的关键设计是保留调度组织，只替换或限制相应能力入口。它包含明确改动建议和检查点，没有给出提交记录、测试日志或性能结果，不能据此宣称 SDC200 已支持这些功能。

## 3. 核心机制链路

普通链路为 API/Task → 最外层 GroupEnd/groupLaunch → 聚合调优与 Work → Channel/Batch/Plan → finishPlan 参数布局 → uploadWork → launch → GPU 按 funcId 执行。详见新主卡 [[wiki/concepts/通信/NCCL Group 与 Kernel Planner]]。

| 适配项 | 材料提出的改动 | 必须保留的约束 |
| --- | --- | --- |
| Graph，§7.1 | capture 查询统一返回未捕获，清理普通路径触及的 capture-mode 调用 | stream/event、注册、callback 与资源回收继续配对；仅返回未捕获不代表所有符号依赖已消除 |
| Runtime launch，§7.2 | 普通/Symmetric 从 symbol→CUfunction→Driver extra 改为 Runtime symbol launch | grid/block/smem/stream、属性、profiler、错误处理与 symbol 注册仍须适配 |
| 参数容量，§7.2.2–4 | Host 分配完整且清零的 4096 字节，kernelArgsSize 继续表示有效布局长度 | 不扩大 Plan 预算；校验有效长度；普通与 Symmetric 的分配所有权及回收不同 |
| launch 属性，§7.2.5 | 按 Runtime 能力映射或降级 | 缺 Launch Completion Event 时 implicit ordering 启用者降 Serial；PDL 同时关闭 Host 属性与 device 指令 |
| 普通候选，§7.3.2 | Ring+Simple；未来经验证开放 AllReduce Tree+Simple | cost table、tuner 前后、CTA efficiency 覆盖和最终结果都受硬约束 |
| P2P，§7.3.3 | 独立把两个方向 protoLL 设 false | Work/proxy 协议及 chunk/step 从同一选择推导，不能只改 Work 标志 |
| 专用路径，§7.2.6、§7.3.4 | CE/RMA 保留专用提交，Symmetric 独立调度并走 Runtime kernel launch | 不把普通 cost table 限制误用于全部专用路径 |

读表按“能力缺口→改动→仍需满足的语义”横向理解。它支持定点适配的设计思路，不证明目标库具备对应能力。Graph 关闭也不等于删除普通 event 或停止全部内存注册。

参数地址数组只有一个元素时，`args[0]` 应是按值参数内容的起始地址。材料特别指出不能用 `&plan->kernelArgs` 代替 `plan->kernelArgs`：前者提供指针字段自身的地址，无法代表完整 4 KiB 结构体内容。Runtime 需按签名复制并持有参数；通信 payload 仍通过 Work 中的地址访问。

## 4. 关键公式、表格与证据解读

原文 §3.1 的 A/B/C 构造例固定 2 rank、2 Channel、Ring+Simple：AllReduce 输入 16/32 KiB，AllGather 输入 16 KiB；traffic 权重分别 32/64/32 KiB，总计 128 KiB。分配后两个 Channel 各承担 64 KiB；3 Work、3 Batch 可装入 1 Plan。详细 Batch 表及手算在主卡，不重复全文。

这些是说明调度关系的设定和算术，不是测量带宽、wire traffic 或目标平台自动选择结果。原文图 3-1 为远程图片，其余图形导出混入长 SVG 与串接标签；本轮未下载原图，也不把破碎标签伪装成已核验图解。新文采用可直接阅读的 Markdown 表格；实际阅读器视觉验收尚未完成。

| 重要结论 | 原文定位与身份 | 尚缺证据 |
| --- | --- | --- |
| 聚合调优不等于 Task/Work 合并 | §3.1.3–4，机制描述与构造例 | 对应版本源码核对 |
| 参数有效长度、分配容量、形参大小分开管理 | §7.2.2–4，适配设计 | Args/FIFO、普通/Symmetric 边界及错误注入 |
| tuner 不能打开平台禁用候选 | §7.3.2，设计约束 | tuner 覆盖、环境变量无候选与 NVLS 二次覆盖测试 |
| Host 返回不表示 GPU 完成 | §3.1.7–8，材料描述 | 目标 Runtime 顺序与参数持有验证 |

## 5. 与已有知识的关系及提炼产物

- 新建 [[wiki/concepts/通信/NCCL Group 与 Kernel Planner]]：专注 Group 边界与 Task/Work/Channel/Batch/Plan 组织。
- 更新 [[wiki/concepts/通信/NCCL AllReduce 源码执行链]]：增加主卡入口与本材料适用边界，不以设计方案替换既有源码依据。
- 关联 [[wiki/concepts/通信/NCCL 算法与协议]] 与 [[wiki/concepts/通信/NCCL 代价模型]]：该方案的 Ring+Simple 是平台限制，不能据此改写 NCCL 通用默认。已有算法卡的历史枚举与固定消息阈值仍须按版本复核，当前材料不能独立消除这项缺口。

## 6. 限制、未解问题与回溯

材料缺少固定 NCCL commit、目标 Runtime 版本、实测与错误恢复记录；性能设计/可靠性设计尚无实质结果。Graph 接口仅有 stub 并不能证明编译、链接、运行与资源生命周期均正确。4 KiB 按值 ABI 亦须对目标编译产物核对。

后续问题归 [[知识库状态管理]] K09（算法/协议及 tuner 边界）、K10（API 到 kernel 映射），保持原任务未完成状态。跨节点 proxy 在此仅记录材料边界，本轮不启动机间研究或恢复暂停实验。

原文入口：[[raw/clippings/SDCSW-744 SDC200 group planner 方案]]；last_verified 仅涵盖本地正文归纳、章节定位及构造例算术。

## 7. 摄入登记边界

本次在 `wiki/.ingested.json` 登记首次摄入、正文摘要和部分机制提炼；原始文件内容保持不变。摘要、主卡提炼、源码核验、目标实现验证和人工掌握分别处理；未写人工复习或掌握结论。

## 后续定点核验：上游源码与设计分开

2026-10-19 后续输出 [[output/技术报告/NCCL-Group-Planner源码分析-从API到Kernel执行计划]]，核对官方 v2.30.7-1/73cf1122 核心 8 文件。新增认识：普通 AllGather 内部按 Int8 字节计数；普通 Ring Work 主要在 ncclTasksRegAndEnqueue 生成；非 CollNet CBD 的 nMaxChannels 不等于逐 Task 实际硬上限；Host Plan 回收与 FIFO 复用及 GPU 完成分开。上文未核源码的描述指首次摄入范围；此补充不证明设计材料采用相同 commit，也不证明 SDC200 改造已实现。
