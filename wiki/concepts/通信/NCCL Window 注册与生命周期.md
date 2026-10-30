---
title: NCCL Window 注册与生命周期
doc_type: concept
directions: [CUDA算子开发]
tags: [AI-Infra, 通信, NCCL, SCCL, Device-API]
status: active
aliases: [NCCL Window 生命周期, SCCL IPC_TABLE 寻址]
last_reviewed: null
human_reviewed_at: null
mastery: unassessed
last_verified: 2026-10-30
sources:
  - raw/clippings/SDCSW-1198 Window Register 方案 1.md
---

# NCCL Window 注册与生命周期

一句话定义：Window描述一个本地注册内存区间及定位peer对应区间所需的设备元数据，由Host建立映射和管理引用，Device通过Window、peer与区间内byte offset取得地址；使用时还须满足注册完成、数据同步和存储存活条件。

## 1. 为什么需要这个概念

进程A持有的显存指针值不能直接当作进程B中的可访问地址。通信库必须先共享底层allocation，再在访问方建立合法映射，并告诉kernel如何定位逻辑对应的区间；同时还要防止窗口或映射仍在使用时释放实际存储。

本卡依据SDCSW-1198的2026-10-30本地剪藏，区分其NCCL 2.30.7背景介绍与SCCL无VMM方案。前者按flat base/stride取址，后者按IPC peer表取址。它们是材料中两个不同后端，不能把SCCL字段当作上游原生字段，也不能由普通分配fallback推定上游已具备无VMM Window能力。先修见 [[wiki/concepts/通信/NCCL Device API]] 和 [[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]。

## 2. 核心机制与图解

### 2.1 对象定位：谁保存数据，谁保存地址

| 对象 | 位置与内容 | 关键所有权/入口 |
| --- | --- | --- |
| allocation | 设备显存；USER应用数据或RESOURCE内部状态 | USER由应用申请/发起释放，RESOURCE随devComm由库管理 |
| UBR记录/handle | Host的ncclReg登记与传输注册管理 | USER保留localRegHandle，注销配对CommDeregister；不是IPC token |
| memory/import | Host管理本地allocation引用与当前device/context中的peer映射 | 同一peer allocation可被多个非重叠窗口共享 |
| Host Window | ncclDevrWindow；本地区间、索引、引用及设备descriptor位置 | 维护对象关联，不作为kernel中的Host指针使用 |
| device descriptor | 本地设备显存；ncclWindow_t指向它 | SDC分支增加sdcPeerUserBases、sdcWindowBytes、sdcPeerCount |
| 外置peer表 | 本地设备显存；按LSA rank排列，含self | 每个Window各一张表；RESOURCE inlined副本借用同一张 |
| device window table | 本地指针范围到Window的索引 | ncclFindWindow先找窗口；直接传win可跳过这一步 |

USER与RESOURCE共用寻址后端，但不共用同一块payload或同一个生命周期。RESOURCE handle表示窗口内以128 B为单位的位置，与UBR handle及IPC共享句柄分别解释（原文§7.2、§7.4–7.5）。

![[Assets/SDCSW-1198-2026-10-30-window-address-original.svg]]

图1｜本库原创示意，依据原文§3、§7；图中箭头表示寻址/准备依赖。先比较两种peer基址取得方式，再从Host元数据准备向Device accessor阅读，最后检查底部释放条件。图中没有画出完整协议或驱动实现；映射和元数据H2D不等于复制应用payload，取址也不构成数据就绪证明。

[图文阅读版](../../../Assets/SDCSW-1198-2026-10-30-window-reader.html) · [静态PNG预览](../../../Assets/SDCSW-1198-2026-10-30-window-address-preview.png)。窄屏阅读版中的图可横向滚动，SVG本体可单独打开查看。

### 2.2 Host注册链：输出指针与可用时机

USER链路按原文§7.3整理如下，名称是材料给出的接入位置，本次未独立审计实现：

```text
ncclCommWindowRegister
  → 原regTaskQueue / group完成路径
  → ncclDevrWindowRegisterInGroup
  → ncclCommRegister：取得localRegHandle
  → 校验受控allocation、区间/对齐/flags，持有allocation引用
  → symMemoryObtain：交换本次窗口信息，建立或复用IPC import
  → symWindowCreate：descriptor、peer表、索引及H2D；填写win
  → 等待本地元数据完成 → 原bootstrap跨rank同步
  → handle map登记；本次注册及所属group成功完成后可使用
```

复用import只省去重复导入，不省去每个Window的区间交换、长度/flags核对和独立元数据。allocation引用在成功取得memory后转交给memory，再由Window管理对应引用，失败时按已取得/已转交所有权清理，避免漏释放或重复释放。

原文特别澄清：`win`的设备地址值可以在H2D/最终同步完成前写入输出参数；使用条件由成功完成的注册/group建立，不能通过轮询指针非空提前启动kernel。

### 2.3 Device地址链：两个偏移各加一次

原NCCL背景路径：`peerAddress = windowFlatBase + lsaPeerRank × strideBytes + byteOffset`。windowFlatBase已包含allocation布局位置及本地注册偏移；各进程绝对VA不要求相等，VA预留不等于对应容量的物理显存（原文§3.2、附录A）。

SCCL IPC_TABLE路径：

```text
peerUserBase[p] = localImportBase[p] + remoteUserOffset[p]
peerPointer(p, byteOffset) = peerUserBase[p] + byteOffset
resourcePointer(p, handle) = peerResourceBase[p] + 128 × handle
```

`remoteUserOffset[p]`从peer allocation raw base计算，在Host建表时合并；`byteOffset`从该Window注册区间起点计算，在设备访问时增加。world/team rank须先转为LSA rank，self表项直接使用本地注册指针。

Host临时descriptor中的`sdcPeerUserBases`必须填peer表的设备地址。H2D后，kernel参数传入descriptor的设备地址值；accessor读descriptor和表项，后续load/store才访问payload。此时不再调用Host IPC open，不随每次launch重新复制整张表（原文§7.4）。

### 2.4 RESOURCE与协议的边界

`ncclDevCommCreate → ncclDevrCommCreateInternal → 完整RESOURCE planner → 非零时普通allocation → 私有symMemoryObtain/symWindowCreate → 资源/epoch/bank初始化与同步 → devComm可用`。

RESOURCE用`kind=RESOURCE, flags=0`，不调用公开CommRegister/WindowRegister；零资源跳过这部分分配，仍建立稳定的window table根。devComm可先于USER创建，后续在无device读者的控制面串行阶段更新表项。

barrier通过资源地址写peer signal、轮询本地槽位，并按调用的memory_order执行相应release/acquire；LL发送data/tag、检查epoch并推进bank。RESOURCE提供这些存储的地址，数据发布、消费及复用由协议负责。SDC指令适配是原文§7.8.4报告的实现路径，作用域、撕裂和前进性仍有§11.4确认项；不能由128 bit搬运推定128 bit原子快照。

## 3. 关键性质与设计理由

**规则布局与查表是空间/依赖取舍。** VMM通过规则地址布局减少逐peer元数据；无VMM平台通过外置表表示不规则导入地址。表项增加读取依赖，但固定peer基址可能被循环复用，也可能增加寄存器压力；具体代价需生成代码和硬件计时，不能预填固定load次数或损失比例（原文§9.1–9.3）。

**UBR、allocation、import三类引用分别保护记录、实际存储和本地导入映射。** 即使LOCAL_REGISTER配置使CommRegister返回空handle，Window仍需自己的allocation/import引用。共享allocation的窗口有各自descriptor与区间，一个窗口注销不能提前关闭其他窗口仍使用的映射（§7.2）。

**清理先确认使用结束，再撤销入口，最后按引用回收。** USER WindowDeregister不释放应用buffer；devComm销毁不负责停止仍在运行的kernel。import close使用open返回的原始映射指针，不能传加过窗口偏移的地址，也不能对import执行普通free（§7.7）。

**本地不用与全局可释放分别判断。** exporter free后存活import是否继续持有backing storage，仍需驱动确认；若不保证，库须持有allocation并跟踪远端关闭，延迟发起free。异常结果未知时进入QUARANTINED并停止相关新提交；正常retired-owned等待本身不表示comm故障。timeout/abort返回不代替设备停止证据，保留资源记录也不证明地址仍有效（§10）。

## 4. 一个可检查例子

以下是依据§6.2、§7.4构造的2 rank手算，不是本库实测。假定注册区间长度均为N=8192 B，其他flags/owner/范围条件合法：

| 在Rank 0观察 | self / rank 0 | peer / rank 1 |
| --- | --- | --- |
| allocation在当前context的基址 | 本地0x10000000 | IPC导入0x40000000 |
| 各自注册偏移 | 0x1000 | 0x2000 |
| 本窗口peer表项 | 0x10001000 | 0x40002000 |
| 访问窗口内0x80处 | 0x10001080 | 0x40002080 |

注册起点和注册偏移都满足4096 B对齐。读取一个float时，操作offset=0x80只需满足完整访问在窗口内且自然对齐，无须再次4096 B对齐。误用本rank注册偏移计算peer项会得到0x40001080；再次增加peer注册偏移则得到0x40004080，两者都不指向预期的peer窗口位置。

再把byteOffset改为8190 B：一个4 B float会越过8192 B边界，且不满足4 B自然对齐。原始指针接口不带未来访问宽度，调用者不能因accessor返回了地址就认为读写合法。

容量例沿用原文§9.5：P=4、W=2、64 bit地址，每rank两张表共`2 × 8 × 4 = 64 B`，USER逻辑元数据为`2D_user + 64 B`；全job仅peer表为256 B。实际分配还受粒度/对齐约束，RESOURCE及其状态、window table、Host记录、驱动元数据和payload另计。RESOURCE inlined副本借用同表不重复加一张。

## 5. 适用条件、常见误解与证据

| 判断/误解 | 条件与正确解释 | 原始依据/证据身份 |
| --- | --- | --- |
| 所有普通显存都能注册 | 当前限受控allocator；USER区间须在用户范围与单一allocation内；拒绝重叠活跃窗口 | §5–6，方案接口约束 |
| 各rank须相同VA和注册偏移 | SCCL表项分别合并各peer偏移；长度/flags须相同，VA/allocation大小/注册偏移可不同 | §6.2、§7.3–7.4，方案机制 |
| COLL_SYMMETRIC指定某条算法 | 它保留普通Device API能力并供symmetric collective使用；实际命中受compiled mask、能力和资源限制 | §6.2、§7.8；各rank collective输入offset分别相同、输出offset分别相同，输入与输出可不同 |
| 注册长度及操作offset都须4 KiB对齐 | 起点P和P-A须4096 B对齐；N无需4096/4 B整数倍；实际访问仍需范围与自然对齐 | §6.2，方案约束，不推广到其他后端 |
| 表项可访问就意味着payload就绪 | 注册只准备访问关系；barrier/LL负责数据与epoch顺序 | §7.3–7.6；取得地址、数据完成、缓冲复用分别核对 |
| 模拟器PASS证明硬件性能及所有边界 | 作者报告两/四rank、两kernel、FP32/BF16 Sum正常路径通过；P01–P07未运行 | §9.1、§9.6、§11.1；本库未独立复现 |
| 4100 B非零offset证明不同注册偏移已测 | 它是操作offset；非零且各peer不同userOffset仍列扩展T03 | §11.1、§11.7，作者报告与覆盖边界 |
| 无VMM后端同时支持Multimem/GIN/TMA | 本版均不支持，亦不支持graph capture、非blocking comm和旧device二进制 | §5、§7.8，版本/构建限制 |

2026-10-30的`last_verified`仅覆盖最新版本地文本与上述定位、地址/容量手算；没有独立读取实现commit、SDK或作者测试产物，没有执行GPU/模拟器实验。附录源码行号只作为作者索引，不当作本轮源码核对证据。

## 6. 关联与自检

- 上游接口入口：[[wiki/concepts/通信/NCCL Device API]]；LSA与多播语义：[[wiki/concepts/通信/LSA 与 Multimem 寻址与同步]]。
- 消费顺序：[[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]]；复用：[[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]]。
- 内部使用：[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]、[[wiki/concepts/通信/NCCL RSxLD_AGxST Kernel 流程]]、[[wiki/concepts/通信/AGxLL_R 内核数据流]]。

自检：为什么descriptor里的peer表指针必须是设备地址，而交换来的exporter原始VA不能直接解引用？两个非重叠Window共享同一allocation时，哪些对象复用、哪些必须独立，先注销一个为何不能关闭全部import？

手算：把例子peer注册偏移改为0x3000，访问offset仍为0x80，重算表项和地址；再说明哪些注册/引用信息需要更新，哪些payload无需复制。人工复习时间和掌握程度须用户确认。

## 7. 待深挖与来源

后续范围归 [[任务管理]] K12，测量方法关联K05、发布/复用验证关联K01-1。具体问题包括驱动backing storage保护及延迟回收推进、失败/停止判据、不同注册偏移与共享引用、RESOURCE handle边界、LL时序及硬件P01–P07。只登记资料与问题，不将作者正常流程报告视为这些任务验收。

一手材料：[[raw/clippings/SDCSW-1198 Window Register 方案 1]] §6–7、§9–11、附录A；资料身份、模拟器结果和构建限制集中见 [[wiki/summaries/摘要-SDCSW-1198-Window-Register方案]]。原文修订表为v0.1/2026-10-20，实际阅读对象为2026-10-30剪藏；未固定实现commit。
