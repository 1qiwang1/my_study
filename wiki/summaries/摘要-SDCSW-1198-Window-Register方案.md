---
title: 摘要-SDCSW-1198-Window-Register方案
doc_type: summary
directions: [CUDA算子开发]
tags: [AI-Infra, 通信, NCCL, SCCL, Device-API]
status: active
source_version: "2026-10-30本地剪藏；修订表仍为v0.1/2026-10-20；正文以NCCL 2.30.7为背景，未固定实现commit"
last_verified: 2026-10-30
sources:
  - raw/clippings/SDCSW-1198 Window Register 方案 1.md
---

# 摘要：SDCSW-1198 Window Register 方案

## 1. 资料身份与实际处理范围

作者字段为 sunqijie，修订表署名孙琪杰；本地剪藏创建于2026-10-30，来源是raw frontmatter保存的内部XWiki页面，目录为CAAP2_0.2.0。修订表仅列v0.1、2026-10-20，不能将剪藏日期或目录名当作新的正式版本号。

本次读取最新版正文§1–11及附录A，完成全文文本摘要和Window注册、寻址、资源所有权的机制提炼。原文引用的远程SVG未下载或视觉核验；下文使用本库原创示意。附录列出的源码路径/行号是作者提供的索引，本次没有重新读取对应源码、SDK、测试原始日志或远程页面。`last_verified`仅表示上述本地文本、定位、公式和提炼范围已核对。

## 2. 核心问题与结论

材料针对SDC平台不支持VMM的约束，提出在SCCL中保留NCCL公开Host API和Window管理结构，以**普通allocation + IPC导入 + 外置peer表**提供单节点完整LSA team内的单播load/store寻址。

原NCCL背景路径把各peer allocation映射到本进程固定stride的地址槽；方案改为记录每个peer注册区间在当前device/context下可访问的真实起点。二者都需要准备映射和元数据，不应把VMM解释成免句柄交换，也不能把IPC解释成每次payload访问都调用Host接口。

作者报告模拟器上的正常功能流程及两/四rank、两条AllReduce、FP32/BF16 Sum通过；**物理芯片性能P01–P07为NOT_RUN**。功能报告不等于本库复现，正常路径通过也不覆盖故障回收、任意拓扑和全部边界。

## 3. 核心机制链路

### 3.1 USER与RESOURCE：共用寻址，各管存储

USER描述应用send/recv区间，经`ncclCommWindowRegister`进入原group注册流程，内部保留`ncclCommRegister`及`localRegHandle`配对。RESOURCE描述barrier、LL及custom状态，由`ncclDevCommCreate`的完整资源planner创建，走私有memory/window路径，不调用公开WindowRegister或CommRegister。

二者复用`symMemoryObtain`/`symWindowCreate`的IPC适配，但分别管理allocation、窗口和引用。RESOURCE非零时才分配；零资源devComm仍需稳定的window table根，以支持先创建devComm、后注册USER。

### 3.2 注册与发布

`ncclCommWindowRegister → regTaskQueue/group完成 → ncclDevrWindowRegisterInGroup → ncclCommRegister及allocation校验/引用 → symMemoryObtain交换并导入/复用 → symWindowCreate及H2D → 元数据完成与bootstrap同步 → handle map登记/注册完成`。

缓存按allocation身份复用import，但每次Window仍交换和校验本次区间信息。各rank的逻辑长度和flags必须一致，VA、allocation大小和注册偏移可以不同。输出`win`可以先被赋值；只有注册及所属group成功完成后才可使用。指针非空不是发布完成的证据，group也不额外承诺整组原子回滚（§7.3）。

### 3.3 设备寻址与协议

Host管理记录留在Host；descriptor和peer表在本地设备显存，H2D复制的是元数据。kernel参数传递`win`的设备地址值，accessor读descriptor、索引peer表后返回payload地址。RESOURCE的inlined副本借用同一peer表，不另建一张。

Window table回答“本地指针属于哪个Window”，peer表回答“这个Window的peer区间在哪”。资源handle按128 B计量；UBR handle、IPC token与资源handle不能互换。

barrier通过RESOURCE定位epoch/signal，LL通过RESOURCE定位data/tag槽位。地址建立后，发布、轮询、消费及bank复用仍由各自协议保证；128 bit LL搬运宽度不构成原子快照保证（§7.5–7.6、§7.8.4）。

### 3.4 注销与回收

相关设备访问先停止，再撤销窗口入口/元数据和引用；USER注销保留应用buffer，RESOURCE存储由库管理。共享import最后一个本地引用解除后才close，使用open返回的原始指针。最终backing storage回收还取决于远端引用及驱动语义，本地引用归零不足以作出判断。

驱动保护与库内延迟回收如何衔接仍需确认。正常`retired-owned`与异常`QUARANTINED`分开；timeout、abort返回或peer退出均不直接证明所有设备访问已停止（§7.7、§10、§11.4.1）。

## 4. 关键图表、公式与证据解读

![[Assets/SDCSW-1198-2026-10-30-window-address-original.svg]]

图1｜本库原创示意，依据最新版§3.2–3.3、§7.3–7.7；没有复刻远程原图，也不表示实测布局。先看上半部两种peer起点的取得方式，再看中间Host准备与Device使用，最后看底部回收条件。它强调地址、数据可见性和回收是三个独立问题；未画出完整bootstrap、失败出口或barrier/LL协议。

[图文阅读版](../../Assets/SDCSW-1198-2026-10-30-window-reader.html) · [静态PNG预览](../../Assets/SDCSW-1198-2026-10-30-window-address-preview.png)。

原文§7.4的构造例：`importBase[1]=0x40000000`、peer 1注册偏移`0x2000`，表项为`0x40002000`；访问窗口内`0x80`处得到`0x40002080`。注册偏移在建表时只加一次，且使用远端peer自己的偏移。

§9.5按64 bit地址给出每rank USER元数据逻辑大小`W × (D_user + 8P)` B。P含self，W为本rank窗口数，D_user为目标构建的完整descriptor大小。4 rank、每rank send/recv两个窗口：每rank表项共64 B，全job共256 B；均未含descriptor、RESOURCE、window table、分配粒度、映射元数据及延迟回收存储，不是实际显存峰值。

| 重要结论 | 原文定位与证据身份 | 条件/尚缺信息 |
| --- | --- | --- |
| 正常Window生命周期及跨rank读写通过 | §11.1，作者报告的模拟器功能结果 | 未附本次可独立复查的原始日志、实现commit和产物 |
| 两/四rank的RSxLD_AGxST、AGxLL_R，FP32/BF16 Sum通过 | §11.1，8个kernel/dtype/rank组合；含257元素、4100 B操作offset、连续launch记录 | 4100 B是窗口内操作offset，不证明非零/各peer不同注册偏移；后者列T03 |
| -Os/-O2分别117 VGPR、170/176 s；-O3为153 VGPR且首次launch不返回 | §9.6，作者报告的模拟器构建现象 | 秒数不能排序硬件性能，VGPR相关性不能证明故障原因 |
| 地址表不必破坏同一peer内合并访存 | §9.2，条件分析 | 需保持线程映射、对齐与访问宽度；向量化、页属性、寄存器及缓存仍待生成代码和硬件测量 |
| P01–P07未执行 | §9.1、§11.1，原文明确NOT_RUN | A/B/C/D寻址对照及arena/内嵌表均不能写成已获性能收益 |

## 5. 与已有知识的关系及提炼产物

- 新建 [[wiki/concepts/通信/NCCL Window 注册与生命周期]]：对象、Host/Device元数据、发布时机、peer偏移及引用回收的主卡。
- 更新 [[wiki/concepts/通信/LSA 与 Multimem 寻址与同步]]：明确flat布局属于上游背景实现，IPC peer表属于SCCL适配；两者并存于材料说明，不据此推定multimem支持。
- 定点修正 [[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]] 与 [[wiki/summaries/NCCL-Symmetric-Kernel-拆解]] 中“免IPC注册/句柄交换”的无条件表述，保留历史来源并说明校订依据。
- 在 [[wiki/concepts/通信/NCCL Device API]] 增加Window主卡入口。同步的通用语义继续参考 [[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]]，不从SDC指令名推定与PTX逐项等价。

## 6. 限制、未解问题与回溯

当前支持边界为受控allocator、blocking comm、控制面串行、完整单节点LSA team；不支持任意外部分配、重叠活跃USER窗口、跨comm缓存、GIN、multimem、TMA、graph capture或旧device二进制（§5–6、§7.8）。平台指令的作用域、LL撕裂、驱动free/import保护与异常停止条件仍需版本化确认。

附录以NCCL 2.30.7为背景并提示工作区含实验修改，没有固定实现commit。新Window材料不能被既有73cf1122源码报告“代为验证”。W01–W15、F01–F07、T00–T08是回归/复核/扩展范围，不能因表格存在就登记为全部PASS。

问题归 [[任务管理]] K12，测量边界关联K05、同步边界关联K01-1；本轮只整理本地资料，不运行实验，不改变已有暂缓约束。回溯入口：[[raw/clippings/SDCSW-1198 Window Register 方案 1]]。

## 7. 摄入登记边界

`wiki/.ingested.json`仅登记2026-10-30最新版的首次摄入，深度为全文文本摘要与部分机制提炼。远程原图未验收，作者模拟器结果未独立复现，物理芯片性能未测；人工复习和掌握记录保持未知。
