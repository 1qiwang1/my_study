---
title: "SDCSW-1198 Window Register 方案"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/"
author:
  - "[[sunqijie]]"
published:
created: 2026-10-30
description: "SDCSW-1198 Window Register 方案"
tags:
  - "clippings"
---
## Device API Window Register 设计说明

本设计在 SCCL 通信库中沿用 NCCL 的用户缓冲区登记和资源管理，通过普通显存分配、IPC 导入和设备端 peer 表，实现在无 VMM 平台上的 Window 寻址。应用保留 NCCL 公开接口，应用数据窗口与内部资源窗口复用同一地址适配。

分配、注册、跨 rank 读写、同步及注销释放的完整正常流程已经验证通过。当前功能基线覆盖两/四 rank，以及 AllReduce\_RSxLD\_AGxST、AllReduce\_AGxLL\_R 的 FP32/BF16 Sum。详细结果见第 11 章，性能评估与异常场景按各自的专项记录。

**目录**

## 1 修订历史

| 版本号 | 日期 | 作者 | 修订内容 |
| --- | --- | --- | --- |
| v0.1 | 2026-10-20 | 孙琪杰 | 初版LLD |

## 2 Quick Start

**提供的功能。** 将本 rank 的一段普通设备内存注册为 Window，使设备代码能通过 Window、peer rank 和 byte offset，访问对端对应的用户区间。注册还为 devComm 内部的 barrier、LL 和 custom resource 提供统一地址入口。

**适用场景。** 适用于设备 kernel 直接读写同一 LSA team 内 peer 数据的场景，包括应用编写的通信 kernel 和使用 symmetric Window 的集合通信 kernel。

**使用方式。** 沿用 NCCL 的公开接口，按下图完成资源准备、kernel 执行和资源清理。

![Device API 使用流程：突出 WindowRegister 与 WindowDeregister](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-usage.svg?rev=1.2)

*图 2-1　沿用 NCCL 公开接口的示例顺序。devComm 也可先于应用数据窗口创建，见 8.2。*

## 3 技术背景

本章以 NCCL 2.30.7 的 LSA 单播实现为基础，说明 WindowRegister 建立的访问关系、VMM 在原实现中的作用，以及采用 IPC 和 peer 表的设计依据。

### 3.1 Window 的定义与用途

Window 是 NCCL 用于描述已注册内存区间及其跨 rank 寻址信息的对象，由通信库创建。各 rank 的 Window 分别描述本地区间，并提供定位其他 rank 对应区间所需的信息。实际数据或内部状态保存在所描述的显存中。

调用 NCCL 集合通信接口时，peer 寻址由 NCCL 内部完成。使用 Device API 时，应用 kernel 通过 Window + peer + offset 获取对端区间内的地址，再执行 load/store；NCCL 内部的 symmetric kernel 也通过 Window 访问应用数据。offset 从对应窗口区间的起点计算。

![Window 与 buffer、peer 地址的关系](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-window-concept.svg?rev=1.2)

*图 3-1　各 rank 注册本地区间，Rank 0 使用自己的 Window 定位 Rank 1 的对应区间。offset 从该区间的起点计算。*

Window 既用于访问应用数据，也用于访问设备代码运行所需的内部资源。本文按所描述内存的用途，将两者称为应用数据窗口（USER）和内部资源窗口（RESOURCE）。

| 对比项 | 应用数据窗口（USER） | 内部资源窗口（RESOURCE） |
| --- | --- | --- |
| 描述的内容 | 应用的 send/recv 等数据缓冲区。 | barrier 状态、LL 协议缓冲区及 custom resource。 |
| 内存提供方 | 应用分配数据缓冲区。 | 通信库按 devComm 的资源需求分配内部存储。 |
| 使用目的 | 供 kernel 读写应用数据。 | 供设备代码执行同步、通信协议及自定义资源操作。 |

两者使用同一套 Window 机制。分别描述这两类内存，可以让应用数据按业务需要注册和复用，同时让内部资源随 devComm 统一管理。

![应用数据窗口与内部资源窗口的内容及访问关系](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-window-roles.svg?rev=1.1)

*图 3-2　图示为各 rank 的本地对象，USER 窗口分别描述应用数据区间，RESOURCE 窗口描述 devComm 的内部资源区间。内部资源的种类及布局由 requirements 决定；设备接口以 LSA 寻址为例，连线表示注册、描述及地址提供关系，不表示数据拷贝。*

### 3.2 NCCL 的 VMM 实现

VMM 将物理显存分配与虚拟地址映射分开管理，允许软件将已有显存映射到指定的虚拟地址位置。数据仍保存在原物理显存中，NCCL 控制的是访问地址的布局。

以 USER Window 为例，创建过程分为四步：

1. **分配应用显存。** 应用调用 ncclMemAlloc，cuMem 路径创建 allocation，并建立应用使用的本地映射，返回 buffer 指针。
2. **确定注册区间并交换句柄。** 应用调用 ncclCommWindowRegister，NCCL 确认 buffer 所属的 allocation，计算注册区间相对 allocation 起点的偏移，取得并交换底层显存的共享句柄。
3. **建立跨 rank 映射。** NCCL 复用或预留 communicator 的虚拟地址区域，导入 peer 的共享句柄，将本地及 peer 的 allocation 映射到规划的位置，再设置设备访问权限。
4. **创建 Window 描述符。** NCCL 根据映射布局和注册偏移填写设备端的基址、stride 等信息，完成映射及元数据准备和注册同步后发布 Window 句柄。

如图 3-3 所示，NCCL 利用对映射位置的控制，在每个进程内部为 LSA team 的各 rank 安排固定间距的虚拟地址槽位，再将对应 allocation 映射到各槽位的相同相对位置。

![VMM 固定间距映射与物理显存的关系](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-vmm-layout.svg?rev=1.3)

*图 3-3　NCCL 在当前进程中按固定 stride 组织各 rank 的映射；实心点表示窗口内访问位置。虚拟地址预留不增加对应大小的物理显存，映射不复制用户数据；图中区间长度不按比例。*

图中的 base 是 LSA Rank 0 槽位内的窗口起点：从该槽位的起点出发，加上 allocation 在槽位内的布局偏移，再加上本次注册区间相对 allocation 的偏移，即得到 Window 基址。stride 是相邻 rank 槽位的固定间距，也是对应窗口起点之间的距离。

stride 由 NCCL 在 communicator 的设备运行时初始化时确定，默认取该 comm 内所有 rank 的 GPU 总显存容量最大值，也可通过环境变量 NCCL\_WIN\_STRIDE 按字节指定；最终均向上对齐到 4 GiB。同一 comm 的各个 Window 共用这个 stride，不随单个 buffer 的大小变化。

每个进程为 LSA team 预留的虚拟地址总长度为 LSA rank 数 × stride。这只是供映射使用的地址空间，不等于分配同等容量的物理显存；实际数据仍由各 rank 的 allocation 存储。

设备端读取 Window 中的基址和 stride，按下式定位目标地址：

peerAddress = base + peerRank \* stride + offset

peerRank 使用 LSA rank 编号，offset 是本次访问相对窗口起点的字节偏移。注册偏移在创建 Window 时已计入 base，kernel 只需增加 peer 对应的地址间距和本次访问偏移。这就是 NCCL 的 flat base/stride 寻址。

由于 peer 地址可以从规则布局中计算得到，Window 无需维护逐 peer 的基址数组，设备代码也省去了读取 peer 表项的步骤。各进程的绝对虚拟地址可以不同，只需各自维持这套布局。其优势体现在寻址元数据和地址计算上；实际 load/store 仍通过设备映射、访问权限和互连访问原始显存。

### 3.3 无 VMM 方案的设计依据

当前 SDC 驱动不支持 VMM，无法沿用 NCCL 的地址预留和指定位置映射方式。已验证的 IPC 路径能够共享普通 allocation，并取得当前设备可直接访问的对端显存地址。因此，本方案使用 IPC 建立映射，再用 peer 表记录各注册区间的起点，使 kernel 仍能通过 Window、peer 和区间内 offset 定位并访问对端注册区间。

SDC100 曾采用 UBR 注册用户 buffer 并建立全局地址表，使内部通信 kernel 能够取得对端 dst 地址，绕过原有中间环形缓冲区直接访问目标 buffer。本方案延续提前准备 peer 地址、由 kernel 直接访问用户内存的思路，并通过 Window 向应用 kernel 和内部 symmetric kernel 提供统一的区间寻址接口。

注册阶段，各 rank 交换 allocation 的共享句柄及注册区间偏移。IPC 导入返回 peer allocation 在当前设备上的基址；通信库将该基址与对应 peer 的注册偏移相加，得到窗口起点并写入 peer 表。表项按 LSA rank 排列，本 rank 的表项直接使用本地注册指针。

原 VMM 方案利用固定布局，以 base + peerRank \* stride 计算 peer 窗口起点；本方案从 peerUserBase\[peerRank\] 读取已记录的起点，再加上本次访问的 offset。逐 peer 保存地址可以处理不规则的映射地址和不同的注册偏移，无需恢复固定 stride 布局。kernel 仍通过 Window accessor 获取地址，再执行 load/store。

## 4 术语列表

| 术语 | 本文含义 |
| --- | --- |
| Window | 本地注册区间及定位各 peer 对应区间所需的设备端访问描述。 |
| allocation | 一次底层显存分配；本方案以它作为 IPC 共享单位，可由多个 Window 引用。 |
| UBR | User Buffer Registration，用户缓冲区登记，用于维护本地登记记录及引用。 |
| VMM | Virtual Memory Management，将物理显存分配与虚拟地址映射分开管理的机制。 |
| IPC | Inter-Process Communication；本文特指通过共享句柄跨进程导入显存映射的机制。 |
| LSA team | 设备端可通过 load/store 相互访问内存的一组 rank。 |
| devComm | 供 device kernel 使用的通信上下文，保存 rank/team 信息、Window 访问入口及内部资源句柄。 |

## 5 特性列表

本章说明本版提供的功能及使用边界。已验证的 rank 配置与目标 kernel 见 11.1，边界及异常覆盖见 11.2、11.7。

**支持特性**

| 特性 | 说明 |
| --- | --- |
| 应用数据注册 | 沿用 NCCL 的内存分配、Window 注册、指针查询及注销释放用法，为应用 buffer 建立设备端访问描述。 |
| 内部资源窗口 | 根据 devComm 需求创建 barrier、LL 和 custom resource 的窗口，由通信库随 devComm 管理其生命周期。 |
| 设备端 peer 访问 | 在同一完整 LSA team 内支持普通单播 load/store 和非零 byte offset，不引入 payload 暂存拷贝。 |
| 映射复用与生命周期管理 | 同一 allocation 内的多个不重叠窗口共享导入映射；通信库管理引用并协调回收，Window 注销不释放应用数据内存。 |

**使用边界**

| 范围 | 约束 |
| --- | --- |
| 内存来源 | 仅接纳适配后的受控 allocator 创建的普通设备内存；不支持任意外部分配自动查询及 host/managed memory。 |
| 注册区间 | 一个 Window 位于一个 allocation 内；不接受重叠或完全重复的活跃 USER 窗口。 |
| 各 rank 的注册参数 | allocation 大小、VA 和注册偏移可不同；逻辑窗口长度和 flags 必须一致。 |
| 通信与映射范围 | 限于单节点内的一个完整 LSA team；不支持跨节点、任意子 team 及跨 comm 映射缓存。 |
| 并发与生命周期 | 仅支持 blocking comm，控制操作串行；注册、注销、表更新和销毁期间，相关 device 访问须已停止。 |
| 暂不支持的能力 | GIN、multimem、TMA、graph capture，以及旧 device 二进制。 |

deviceApiSupport 反映当前构建和拓扑下可用的 Device API 能力；目标 collective 的选择还结合已编入的 kernel 变体和资源条件，见 7.8.2。

具体对齐、flags 及 RESOURCE handle 规则见第 6 章；性能评估、异常处理和测试记录要求分别见第 9、10、11 章。

## 6 接口设计

### 6.1 公开 Host API

公开声明和返回类型保持不变，平台适配在接口内部的 SDC 分支完成。

ncclResult\_t ncclMemAlloc(void\*\* ptr, size\_t size);  
ncclResult\_t ncclMemFree(void\* ptr);  
ncclResult\_t ncclCommQueryProperties(  
ncclComm\_t comm, ncclCommProperties\_t\* props);  
ncclResult\_t ncclCommRegister(  
const ncclComm\_t comm, void\* buff, size\_t size, void\*\* handle);  
ncclResult\_t ncclCommDeregister(  
const ncclComm\_t comm, void\* handle);  
ncclResult\_t ncclCommWindowRegister(  
ncclComm\_t comm, void\* buff, size\_t size,  
ncclWindow\_t\* win, int winFlags);  
ncclResult\_t ncclCommWindowDeregister(  
ncclComm\_t comm, ncclWindow\_t win);  
ncclResult\_t ncclWinGetUserPtr(  
ncclComm\_t comm, ncclWindow\_t win, void\*\* outUserPtr);  
ncclResult\_t ncclDevCommCreate(  
ncclComm\_t comm, ncclDevCommRequirements\_t const\* reqs,  
ncclDevComm\_t\* outDevComm);  
ncclResult\_t ncclDevCommDestroy(  
ncclComm\_t comm, ncclDevComm\_t const\* devComm);

ncclCommRegister 与 ncclCommWindowRegister 均接收应用提供的 buffer，但返回对象和使用方式不同：

| 比较项 | ncclCommRegister | ncclCommWindowRegister |
| --- | --- | --- |
| 调用方式 | 本地登记；保留原引用、配置和错误语义。 | communicator 内各 rank 同序参与；group 完成前不得使用输出。 |
| 参数与返回对象 | buff/size 指定登记区间，handle 返回本地登记管理句柄。 | buff/size 指定本地逻辑区间，winFlags 指定用途，win 返回指向设备描述符的 Window 句柄。 |
| 地址使用方式 | 后续通信流程按需准备，由 NCCL 内部使用，不向应用返回 peer 指针。 | kernel 通过 Window、peer 和区间内 offset 获取地址。 |

应用使用 Device API 注册数据窗口时，调用 ncclCommWindowRegister 即可。该接口内部已调用 ncclCommRegister，应用无需为同一 Window 另行登记；注销时使用配对的 ncclCommWindowDeregister。同一 comm 可以注册多个 USER Window。保留用户缓冲区登记的设计依据见 7.3。

其余 Host 接口的参数与生命周期约束如下：

| 接口 | 参数与结果 | 同步和所有权 |
| --- | --- | --- |
| MemAlloc | size 为请求字节数；ptr 返回本地设备地址；失败输出为空 | 本地操作，无 comm 依赖，无 peer exchange；记录 raw base 与用户范围。 |
| MemFree | 传入 allocator 返回的用户指针 | 本地仍有 UBR/Window 引用则拒绝；内部使用 raw base 释放；失败保留记录。 |
| QueryProperties | props 使用官方 initializer；保留 magic/version 检查 | 查询进入无 VMM 幂等初始化；返回真实 capability 和 team 信息。 |
| CommDeregister | 接收 ncclCommRegister 返回的 UBR handle | 本地操作；配对释放本次登记引用，保留原错误语义。 |
| WindowDeregister | win 属于该 comm；空 handle 为 no-op | 本地操作；调用前所有相关 peer 使用均已停止；不释放 USER allocation。 |
| WinGetUserPtr | 返回注册时的本地 buff | 从 Host Window 记录查询，保留用户传入的区间起点。 |
| DevCommCreate | reqs 描述 barrier/custom 等资源；返回 devComm | 不依赖应用数据窗口；RESOURCE 通过私有路径创建；发布前完成资源初始化。 |
| DevCommDestroy | 销毁所属 comm 的 devComm | 要求资源使用停止；关闭本地引用；通信库持有的 allocation 可延迟回收，见 10.3。 |

IPC 地址后端能力开放时，WindowRegister 成功返回有效 Window，注册失败返回错误。能力关闭时保留 NCCL 原有的空窗口返回行为；应用先通过 QueryProperties 选择可用路径，测试同时记录能力、返回码和 handle。

ncclCommRegister 可按原 LOCAL\_REGISTER 配置跳过用户缓冲区登记并返回空 handle。该配置不影响 Window 自身的映射建立和 allocation 引用，三类引用的关系见 7.2。

### 6.2 注册选项与区间约束

**注册选项**

flags 指 ncclCommWindowRegister 的 winFlags 参数，用于选择 Window 的注册用途。

| 取值 | 用途与行为 |
| --- | --- |
| 0（NCCL\_WIN\_DEFAULT） | 建立普通 Device API Window，供应用自行启动的 device kernel 使用。 |
| NCCL\_WIN\_COLL\_SYMMETRIC | 保留普通 Device API 访问能力，同时供通信库内部的 symmetric 集合通信路径使用，并触发相关 kernel 初始化。 |

两种取值均采用本方案的 IPC 映射和 peer 表寻址。NCCL\_WIN\_COLL\_SYMMETRIC 不指定具体算法，算法选择仍取决于构建、能力和调度条件。本版仅接受上述两种取值；NCCL\_WIN\_STRICT\_ORDERING（strict ordering）及未知选项位均返回错误。

使用 NCCL\_WIN\_COLL\_SYMMETRIC 的窗口进行 collective 调用时，各 rank 的输入相对输入 Window 的 offset 必须相同，输出相对输出 Window 的 offset 也必须相同；输入 offset 与输出 offset 之间可以不同。

**注册区间**

Window 注册的是 allocation 内的一段用户内存。该区间必须同时位于 allocator 返回的用户范围和所属 allocation 内，分配时预留的 padding 不属于应用可登记空间。

| 区间 | 起点 | 长度 |
| --- | --- | --- |
| 底层 allocation（IPC 导出对象） | A：raw base | E：实际分配长度 |
| allocator 返回的用户区间 | U：用户起点 | M：可用长度 |
| 本次 Window 注册区间 | P：注册起点 | N：注册长度 |

分配记录保证用户区间位于 allocation 内。注册时先检查 P 非空、N > 0、owner device 正确，再依次校验：

1. **用户范围。** 依次验证 P >= U、P - U <= M、N <= M - (P - U)。
2. **allocation 范围。** 确认 P >= A 后，计算注册偏移 userOffset = P - A，再验证 userOffset <= E、N <= E - userOffset。

**对齐要求**

| 对象 | 本版要求 |
| --- | --- |
| 注册起点 P、注册偏移 userOffset | 均须 4096 B 对齐。 |
| allocation raw base、IPC 导入基址 | 均须 4096 B 对齐。 |
| 注册长度 N | 不要求是 4096 B 或 4 B 的整数倍。 |
| kernel 的窗口内访问偏移 offset | 不受上述注册对齐限制，但实际 load/store 必须满足访问范围和自然对齐要求。 |

若 allocation raw base 未对齐，仅扩大分配并返回对齐的内部指针，也无法同时保证 P 与 P-A 对齐；不满足要求时拒绝注册。驱动的对齐保证与适用范围见 11.4.1。

### 6.3 内部边界接口

下列名称表示 SDC 适配职责，实现在 NCCL 原有函数及必要的平台薄封装中，具体驱动接口见表后说明。

| 内部接口 | 职责 |
| --- | --- |
| queryAllocation / retain / release | 查询受控 registry；验证身份、范围、类型和设备；维护本地引用。 |
| exportAllocation | 导出 raw allocation；同一生命周期缓存一份原始 opaque token。 |
| importAllocation / closeImport | 在当前设备导入 peer allocation；只释放本地 import，不释放 exporter payload。 |
| allocDeviceMetadata / publishMetadata | 为 descriptor、peer 表和 window table 分配本地显存；H2D 完成后才发布。 |
| allocResourceRange / retireResourceRange | 本版分配独立的普通 allocation；退出使用后按引用条件回收。 |
| symMemoryObtain / symWindowCreate / symWindowDestroy 的 SDC 分支 | 保留既有内部入口，适配映射、descriptor 和清理；USER 保留 localRegHandle，RESOURCE 沿用内部资源路径，注销保持本地。 |

有输出参数的平台封装先将输出置空。失败或完成状态未知时，保留资源身份、错误状态和未完成清理记录；是否重试按驱动失败语义判断，见 10.4。owner device 操作保存并恢复调用者当前设备。allocation registry 仅覆盖通信库的受控分配。

通信库负责维护 allocation/Window 记录、交换共享句柄、跟踪引用及协调回收；显存分配、IPC 导出/导入/关闭等底层操作通过 SDC runtime／driver 提供的接口执行。

本版调用 SDC Runtime API：普通分配/释放对应 sdcMalloc/sdcFree，导出、导入和关闭对应 sdcIpcGetMemHandle/sdcIpcOpenMemHandle/sdcIpcCloseMemHandle。V0.1.0-dev2 的 open flags 取 0；close 使用 open 返回的原始映射指针，不能传入增加 Window 偏移后的地址或对 import 调用 sdcFree。Driver API 中的 sdMemAlloc/sdMemFree、sdIpc\* 作为底层参考，实际声明和 handle 类型以目标 SDK 为准。

### 6.4 设备端地址接口

保留现有设备 accessor 的名称与参数语义，在 SDC 构建中切换地址计算后端。

| 入口 | 参数和结果 |
| --- | --- |
| ncclGetLocalPointer | Window 与 byte offset，返回本 rank 原用户区间内的地址。 |
| ncclGetLsaPointer | Window、byte offset 和 LSA peer rank，返回该 peer 在当前 context 的可访问地址。 |
| ncclGetPeerPointer | world/team peer 先转换为 LSA peer，再使用相同 peer 表；本版只接受既定完整 team。 |
| ncclGetResourceBuffer\*Pointer | Local / Lsa / Peer 变体使用 devComm 的 RESOURCE 表；handle 单位仍为 128 B。 |
| ncclFindWindow | 由本地指针查询 device window table；平台适配包括其 warp 查询原语，回归覆盖见 W14。 |

上述原始指针接口不携带后续访问宽度，调用者负责范围和自然对齐。multimem accessor 不受支持；host capability 和 requirements 在启动 kernel 前拒绝相关请求，返回空指针仅作为异常保护措施。

## 7 方案设计

### 7.1 总体方案

本方案沿用 NCCL 的注册、调度和资源管理结构，保留公开接口及原有的 group、索引维护和错误传播路径。针对平台不支持 VMM 的差异，采用以下存储与寻址设计：

| 设计选择 | 设计考虑 |
| --- | --- |
| IPC 共享映射 | 通过 runtime／driver 的共享句柄与导入接口，取得当前设备/context 可访问的 peer 地址，无需按固定 stride 布置虚拟地址。 |
| 独立 allocation | 使分配容量和生命周期对应具体 buffer，便于分别维护其引用与回收条件。 |
| 外置 peer 表 | 按实际 LSA rank 数组织地址项，设备描述符无需预留固定的最大 peer 容量。 |

USER Window 由应用通过 ncclCommWindowRegister 注册已有 buffer；RESOURCE Window 由通信库在 ncclDevCommCreate 内部按需分配资源并创建。两类窗口均进入原 symMemoryObtain 和 symWindowCreate 路径，复用 IPC 映射和设备描述符构建逻辑，但各自的 allocation、Window 和引用仍按创建路径管理。

![应用数据窗口与内部资源窗口的适配分工](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-backend-overview.svg?rev=1.3)

*图 7-1　USER 与 RESOURCE 保留各自的创建入口和资源管理，通过共用的 IPC 映射与外置 peer 表支持设备访问。*

对象与引用关系见 7.2，注册和设备使用过程分别见 7.3、7.4。候选优化方案集中在 7.9 比较。

### 7.2 Window 的资源组成与管理

#### 7.2.1 资源组成与关联

应用数据和内部状态保存在 allocation 中。Window 关联该存储、IPC 映射、Host 管理记录及设备寻址元数据，具体关系如下。

| 资源 | 职责 | 与 Window 的关联 |
| --- | --- | --- |
| allocation | 存放应用 send/recv 数据，或 barrier、LL、custom resource 等内部资源。 | Window 描述其中的注册区间；USER 的显存由应用申请并发起释放，RESOURCE 的显存由通信库随 devComm 管理。 |
| memory 与 IPC 映射 | ncclDevrMemory 管理本地 allocation 引用及各 peer 的导入映射。 | Host Window 持有 memory 引用，同一 allocation 上的多个窗口可以复用映射。 |
| UBR 登记记录 | ncclReg 记录登记范围、引用和传输注册状态，由 ncclRegCache 管理。 | USER Window 保存 ncclCommRegister 返回的 localRegHandle，用于配对注销；RESOURCE 的该字段为空。 |
| Host Window | ncclDevrWindow 管理本地区间、索引、关联引用及设备描述符的位置。 | 通信库通过该对象维护显存、登记记录和设备元数据之间的关联及引用。 |
| 设备描述符与 peer 表 | 保存 kernel 所需的寻址信息，供 accessor 读取。 | ncclWindow\_t 指向设备描述符；每个 Window 独立维护自己的区间与 peer 寻址信息。 |

UBR 登记 handle 标识 Host 管理记录；IPC 共享句柄由 runtime／driver 针对 allocation 导出，用于其他进程导入显存，两者不能互换。设备描述符的具体字段见 7.4。

#### 7.2.2 引用与映射复用

通信库分别维护登记、allocation 和 import 三类引用，各自保护不同的资源，不能相互替代。

| 引用 | 保护的资源与释放原则 |
| --- | --- |
| UBR 登记引用 | 沿用 localRefs/graphRefs 管理登记记录及关联的传输注册资源。Window 注销只减少本次取得的引用，不会一并删除应用另行取得的登记。 |
| allocation 引用 | 保证实际存储在使用期间存活，防止仍被窗口或其他使用方引用的显存提前释放。 |
| import 引用 | 管理当前设备/context 中的 peer 映射。相关设备访问结束且最后一个本地映射引用解除后，才关闭该导入映射。 |

同一 peer allocation 被多个 Window 使用时，复用已有导入映射并增加 import 引用；各 Window 保留自己的区间、设备描述符和注销时点。正常注销与回收流程见 7.7，异常处理见第 10 章。

即使原配置使 ncclCommRegister 返回空 handle，Window 仍持有自己的 allocation 和映射引用。

#### 7.2.3 分配记录与映射缓存

ncclMemAlloc 内部通过 SDC 接口分配显存，并建立由通信库维护、独立于 comm 的 allocation 记录。记录包含底层起点 raw base、用户指针、请求与实际长度、owner device/context，以及存活引用。注册据此取得真实边界和 owner，不依赖平台尚未提供的任意指针查询；UBR 按页取整的登记范围不能代替 allocation 边界。

导入映射缓存在原 memory 管理路径中按 allocation 复用。缓存以 comm 和导入设备/context 为范围，结合 peer rank、导出设备、进程实例和 allocation ID/generation 识别映射。其中，allocation generation 是受控 allocator 记录的分配代次，process incarnation 是当前 job 内唯一的进程实例标识；两者用于区分 VA 或 PID 复用前后的分配与进程，避免误用旧映射。

allocation 记录同时保存其 ID/generation 和导出的共享句柄 export token。token 按 allocation 生命周期缓存，由引用管理保证其对应存储在使用期间存活。

### 7.3 Window 注册流程

图 7-2 对比 USER 与 RESOURCE 的创建流程。本节展开 USER Window 的注册步骤，RESOURCE 的资源规划与创建见 7.5。

![USER 与 RESOURCE 的创建流程及 allocation、登记 handle、Window 的关系](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-window-creation.svg?rev=1.2)

*图 7-2　两类窗口沿各自入口复用下层 memory/window 路径。箭头表示创建顺序，不表示数据搬运；USER 的 UBR 登记 handle 不作为 IPC 映射输入。RESOURCE 以资源需求非零为例。*

USER Window 从应用已分配的数据 buffer 开始。应用先通过 ncclMemAlloc 取得 allocation，再调用 ncclCommWindowRegister 注册其中的合法区间。注册沿原注册队列和 group 流程进入 ncclDevrWindowRegisterInGroup，建立管理记录和访问映射，不重新分配或改写应用数据。以下步骤保持 NCCL 原有调用顺序。

1. **取得本地登记与 allocation 引用。** 调用 ncclCommRegister，暂存返回的 localRegHandle。保留该调用，使该 buffer 后续用于 NCCL 集合通信时仍可使用原有的用户缓冲区登记机制。Window 的 IPC 映射独立建立，不依赖该登记返回的 handle。随后按 flags 执行原 symmetric kernel 初始化，从受控 allocation 记录取得 owner 和范围，按 6.2 校验区间、对齐及 flags，计算本地 userOffset。校验通过后持有 allocation 引用，保证后续共享与映射期间存储有效。在引用转交给 memory 或 Window 之前，由本次注册过程负责管理。
2. **交换窗口信息并取得映射。** 进入 symMemoryObtain 的 SDC 路径，通过原 bootstrap 交换 allocation 身份、分配长度、IPC token，以及本次 Window 的 userOffset、逻辑长度、flags 和处理状态。按对端 allocation 的范围校验注册区间，并检查各 rank 的逻辑窗口长度和 flags 一致；allocation 大小、VA 和 userOffset 可以不同。对远端 peer，按 allocation 身份查找映射缓存，复用已有映射或在当前设备/context 执行 IPC 导入；self 使用原本地地址。缓存命中只省去重复导入，不省去本次窗口信息的交换与校验，也不能沿用其他 Window 的注册偏移。成功取得 memory 后，本地 allocation 引用由 memory 管理。
3. **创建窗口元数据并填写输出指针。** 在原 symWindowCreate 路径中，根据本次交换的偏移计算 peer 表项，创建设备描述符，建立 Host 范围索引和 device window table entry，并提交元数据写入。Window 接管本次用户缓冲区登记和 memory 引用，后续注销由它配对释放。沿原位置将设备描述符地址写入输出参数 win。指针赋值只确定设备对象的位置，不表示元数据写入或跨 rank 同步已经完成；Host 到 device 的元数据准备与传参过程见 7.4。
4. **完成同步与句柄登记。** 先等待本地元数据写入完成，再执行原 bootstrap 跨 rank 同步，随后登记 handle map 并完成注册流程。应用在本次注册及所属 group 成功完成后才能使用 win，不能以输出指针非空判断窗口已经可用。本文所称的“发布”表示满足上述使用条件，不要求调整原有输出指针的赋值位置。

交换消息按 comm、注册顺序和窗口类别匹配，使用固定宽度字段、版本和有界长度。消息传递共享句柄及区间信息，不传递供接收方直接解引用的进程内指针；若句柄类型包含 FD，按驱动规定传递有效的跨进程句柄。

失败处理沿用原错误传播，以本次注册取得的引用和元数据为清理范围；具体回滚与完成状态未知时的处理见第 10 章。group 不额外承诺整组原子回滚。

![USER Window 注册：映射复用与可用时机](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-registration-publication.svg?rev=1.4)

*图 7-3　注册阶段顺序示意，不按时间比例。映射可以复用，本次窗口信息仍需交换；填写 win 指针不表示窗口已可用，须等待注册及所属 group 成功完成。*

### 7.4 Peer 寻址与 Descriptor

**设备描述符与 peer 表**

通信库将设备描述符和 peer 表写入本地设备显存，Host Window 管理记录保留在 Host 内存中。ncclWindow\_t 是指向设备描述符的设备指针。本版采用外置 peer 表：描述符保存表的设备地址、窗口长度和 peer 数，表内保存各 peer 注册区间的可访问地址。

每个 rank 为本地的每个 Window 分别维护一份设备描述符和 peer 表。peer 表覆盖 LSA team 的全部 rank，包括自身；表项按当前 rank 的设备/context 填写。元数据在窗口创建时准备并写入，后续 kernel 可重复使用，显存开销见 9.5。

本文用 IPC\_TABLE 标识 IPC 映射与 peer 表寻址这套实现。在 SDC 编译分支中，USER descriptor 与 ncclResourceWindow\_vidmem\_t 增加以下字段：

// Device metadata for the SDC IPC address backend.  
char\*\* sdcPeerUserBases;  
size\_t sdcWindowBytes;  
int sdcPeerCount;

RESOURCE 的访问入口和资源 handle 寻址见 7.5.2。

**从 Host 到 kernel**

以下以应用直接传入的 USER Window 为例，说明元数据准备、传参和设备使用之间的关系：

1. **Host 准备元数据。** IPC 映射建立后，通信库在 Host 组织 peer 地址数组，并为 peer 表和描述符分配本地设备显存。填写设备描述符的 Host 临时副本时，sdcPeerUserBases 保存的是 peer 表的设备地址，而不是 Host 数组的地址。
2. **写入设备显存。** 通信库通过 H2D 将 peer 地址数组和描述符临时副本分别写入对应的设备存储。复制仅涉及寻址元数据，应用 buffer 的内容不随此步骤复制；完成与发布条件沿用 7.3。
3. **传递设备指针。** 注册及所属 group 成功完成后，应用使用已经填写的 win 启动 kernel。runtime 传递的是 win 保存的设备地址值，描述符和 peer 表本身保留在设备显存中。
4. **设备端取址与访问。** kernel 中的 accessor 读取描述符，再索引 peer 表得到目标区间的起点，并加上访问偏移。accessor 返回数据地址，后续 load/store 才访问该地址对应的显存；取址过程不调用 Host IPC 接口。

**Peer 地址计算**

peerUserBase\[p\] 保存 peer p 的注册区间在当前设备/context 中可访问的起点，由当前设备的导入基址 localImportBase\[p\] 与该 peer 公布的注册偏移 remoteUserOffset\[p\] 合并得到。kernel 取出表项后再增加窗口内访问偏移 offset。表按 LSA rank 排列，world/team rank 在进入这一地址计算前完成转换。

![IPC 导入地址、注册偏移与窗口内访问偏移](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-ipc-address.svg?rev=1.3)

*图 7-4　注册阶段合并远端注册偏移，kernel 取出表项后增加窗口内访问偏移。地址为示例，图中区间长度不按比例。*

peerUserBase\[p\] = localImportBase\[p\] + remoteUserOffset\[p\]  
peerPointer(p, offset) = peerUserBase\[p\] + offset

例如，Rank 0 将 Rank 1 的 allocation 导入到 0x40000000，Rank 1 的注册区间从 allocation 内 0x2000 处开始，则 peer 表中保存 0x40002000。kernel 访问窗口内 0x80 处时得到 0x40002080。注册偏移只合并一次，使用的是 Rank 1 公布的偏移；self 表项则直接保存本地注册指针。

**最小 kernel 示例**

以下片段由一个线程读取 peer 窗口内的一个 float，并写入本地输出显存。win 已完成注册，peer 是有效的 LSA rank，outDevice 指向独立的本地输出显存，至少容纳一个 float；offset 以字节计，满足 float 的自然对齐且完整访问位于注册区间内。peer 数据在启动前已就绪并对读取设备可见，执行期间保持不变；同步协议见 7.6。

\_\_global\_\_ void readPeerValue(ncclWindow\_t win, size\_t offset,  
int peer, float\* outDevice) {  
const float\* peerPtr =  
static\_cast\<const float\*>(ncclGetLsaPointer(win, offset, peer));  
outDevice\[0\] = peerPtr\[0\];  
}  
  
// Host-side launch after registration and peer data synchronization.  
readPeerValue<<<1, 1, 0, stream>>>(win, offset, peer, outDevice);

示例中，win 指向设备描述符，peerPtr 指向对端注册数据在当前设备上的可访问映射，peerPtr\[0\] 才执行实际的数据读取。传入 win 不会复制整个描述符或应用数据。

**访问约束**

peer 数和窗口长度用于 accessor 的入口校验，地址计算检查 peer、空表项、offset 和溢出。原始指针接口不携带后续 load/store 的访问宽度，完整访问范围和自然对齐仍由调用者保证。descriptor 和 peer 表发布后只供设备读取，回收发生在相关 device 访问结束之后。

### 7.5 DevComm、RESOURCE 与 Window table

#### 7.5.1 RESOURCE Window 的创建

ncclDevCommCreate 不依赖已经注册的 USER Window。创建任务由原 group 流程执行，进入 ncclDevrCommCreateInternal 后，按以下顺序准备内部资源。

1. **规划资源。** 根据 requirements，沿用原 RESOURCE planner 计算 barrier、LL 和 custom resource 各段的大小、对齐与偏移。
2. **分配内部 allocation。** 资源总量为零时保持空 resourceWindow，跳过该资源的分配、映射和初始化。非零时，将原 cuMemCreate 分配替换为通信库持有的 SDC 普通 allocation，实际的 barrier 状态、LL 缓冲区等存放在这块显存中。
3. **建立共享映射。** 调用共用的 symMemoryObtain SDC 分支，从内部 allocation 取得 IPC 共享句柄，经 bootstrap 交换后建立或复用 peer 映射，并持有相应引用。同时比较 barrierCount、各段 offset/长度及 LL/custom 配置，确认各 rank 的资源布局一致。该路径使用 kind=RESOURCE, flags=0，不调用公开 ncclCommWindowRegister 或 ncclCommRegister，也不会再次触发 symmetric kernel 初始化。
4. **创建 Window 元数据。** 通过 symWindowCreate 建立 Host 管理对象、设备描述符及 peer 表，localRegHandle 保持为空，并填写 devComm 的资源访问入口，具体见 7.5.2。
5. **初始化并发布 devComm。** 初始化内部资源存储、barrier epoch 和 LL banks，完成元数据写入、资源初始化及原跨 rank 同步后返回 devComm。重复 kernel launch 沿用已有 session/epoch 和 bank 状态，不重新清零。

#### 7.5.2 内部资源的设备访问

devComm.resourceWindow 指向内部 Window 的设备描述符，devComm.resourceWindow\_inlined 按字段保存供 kernel 使用的描述符副本。两者引用同一 peer 表，表由内部 Window 统一管理，inlined 副本不另建一张表。

资源 handle 沿用 NCCL 的 128 B 单位，表示资源在窗口内的位置，与 ncclCommRegister 返回的登记 handle 不同。设 peerResourceBase\[p\] 为内部 Window 的 peer 表中 LSA rank p 的资源区间起点，则设备端按下式定位资源：

resourcePointer(p, handle) = peerResourceBase\[p\] + 128 \* handle

peer 基址的取得遵循 7.4 的通用规则；这里将资源 handle 转换为窗口内字节偏移，再访问 barrier、LL 等资源。

#### 7.5.3 Window table 查询

USER Window 独立注册和注销，通常作为单独的参数传给 kernel；devComm 保存 RESOURCE Window 及 window table 的查询入口。先注册 USER Window 再创建 devComm 是一种使用顺序，不改变这些对象的归属。

Window table 将待查询的本地指针与表项保存的 userPtr 和逻辑长度匹配，返回所属 Window；peer 表则根据 Window 和 peer 定位对端地址。原 Host 范围索引、handle map 和 device window table 均保留，table entry 中仍记录注册时的本地指针。

为支持先创建 devComm、后注册数据窗口，devComm 发布前建立稳定的空 window table 根，后续注册更新其管理的表项。本版控制面串行，更新期间没有 device 读者，在下一次 kernel 启动前完成元数据写入。ncclFindWindow 的 warp 查询原语随平台适配接入。

两条寻址路径见图 7-5；应用直接传入 win 时可跳过 Window table 查询。

![devComm 的内部资源访问与 Window 查询](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-window-access.svg?rev=1.1)

*图 7-5　内部资源通过 devComm 直接寻址；Window table 按本地登记范围查找 Window，peer 表用于定位该窗口的对端地址。应用直接传入 win 时跳过查询。图示为 SDC 方案中的设备端寻址关系，p 为 LSA rank，offset 相对窗口起点；箭头不表示数据复制。*

### 7.6 RESOURCE Window 在同步协议中的使用

设备协议通过 devComm 的资源入口使用已创建的 RESOURCE Window，定位资源显存中的 barrier 状态和 LL 缓冲区。Window 提供可访问的地址，协议负责决定何时通知、等待和使用数据。资源创建及通用 handle 寻址规则见 7.5，以下说明这些地址在协议中的用途。

#### 7.6.1 Barrier 状态的访问

barrier session 通过本地资源地址读取保存的 epoch 记录，并按 barrier 索引定位 signal 槽位。在单播路径中，到达操作向对端接收槽位写入本轮状态，等待操作则检查本地由各 peer 更新的槽位；状态位置和 epoch 偏移沿用 NCCL 原布局。

RESOURCE Window 使这些本地和对端状态都能通过统一的资源 accessor 访问。取得 signal 地址本身不表示对端已到达，也不保证先前数据已可见。需要数据可见性时，barrier 仍按调用的 memory\_order 执行所需的 release、signal/poll 和 acquire 操作，保持原有的参与范围与完成条件。

#### 7.6.2 LL 协议缓冲区的访问

LL session 通过资源 accessor 取得本地或对端缓冲区，再按 block、bank 和 slot 定位具体槽位。发送方将协议数据及 epoch tag 写入对端槽位；接收方轮询本地槽位，确认对应 tag 均与本轮 epoch 匹配后才消费或归约其中的数据，随后按原规则推进 epoch 和复用 bank。

这些槽位承载原 LL 协议传输的数据，与 Window 注册时复制的寻址元数据不同。RESOURCE Window 负责缓冲区寻址；数据与 tag 的匹配、轮次推进及槽位复用仍由 LL 协议保证，不以地址可访问代替数据就绪判断。

![RESOURCE Window 对 barrier 与 LL 协议的支持](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-barrier-visibility.svg?rev=1.4)

*图 7-6　RESOURCE Window 提供内部状态和协议缓冲区的访问地址；通知、等待及数据可用条件由各自协议决定。图示为已创建资源的使用关系，各 rank 仍执行完整协议，barrier 的 release/acquire 遵循调用的 memory\_order。*

AllReduce\_RSxLD\_AGxST 使用 LSA barrier 状态，AllReduce\_AGxLL\_R 使用 LL session 的协议缓冲区。本方案保留原算法和协议控制流，通过 RESOURCE Window 提供内部资源地址，并适配底层访存与同步指令。

### 7.7 注销与释放

正常回收按三个时点衔接：相关设备访问结束、Window 及映射引用解除、实际 allocation 回收。应用先按 NCCL 的使用约定完成相关 kernel 和 peer 访问，再调用注销和释放接口；通信库在此前提下清理对象并协调 IPC 回收。ncclDevCommDestroy 销毁的是已退出使用的内部资源，不承担停止正在执行的 kernel 的职责。

| 操作 | 通信库处理 | 保留的对象 |
| --- | --- | --- |
| ncclCommWindowDeregister | 经 symWindowDestroy 清理索引和窗口元数据，释放映射引用，并配对调用 ncclCommDeregister(localRegHandle) | 其他窗口仍使用的 import，以及应用持有的 buffer。 |
| ncclDevCommDestroy | 销毁已退出使用的 RESOURCE Window，释放 descriptor、peer 表及本地映射和 allocation 引用 | 尚未满足最终回收条件的通信库持有的 allocation。 |
| ncclMemFree | 有本地有效登记或 Window 引用时返回错误；引用解除后，按 owner 和 raw base 回收或转入通信库的延迟回收流程 | 远端映射仍依赖、且驱动不能保证继续持有的 backing storage。 |

共享 import 在最后一个本地引用解除后才 close，不影响其他 Window 仍在使用的映射。close 使用 open 返回的原始本地映射指针，不能传入叠加窗口偏移后的地址，也不对 import 调用普通 free。

本地引用归零不能说明远端映射已经关闭。若驱动保证 exporter free 后存活 import 继续持有 backing storage，通信库复用该引用机制；否则，将 allocation 转入延迟回收集合并跟踪远端关闭状态，待回收条件满足后调用 SDC Runtime 释放接口。实际释放使用正确的 owner device 和 raw base，成功后才删除 allocation 记录；物理显存由 runtime／driver 按其引用语义回收。

WindowDeregister 保持本地操作，应用无需增加 peer-close API 或同时注销，额外协调由通信库内部处理。正常延迟回收的状态管理见 10.3；close/free 失败或完成状态未知时的保留、停止提交与后续处理见第 10 章。驱动引用语义和回收推进机制集中在 11.4.1 确认。

### 7.8 代码改动范围

#### 7.8.1 模块改动

改动按原 NCCL 模块组织，沿用 AP-01 至 AP-06 编号与测试章节对应。本节说明各模块承担的适配职责，回归覆盖、版本接入复核和补测项见第 11 章。代码路径相对本文 NCCL 2.30.7 基线，源码索引见附录 A。

| 编号与模块 | 主要代码位置 | 改动职责 |
| --- | --- | --- |
| **AP-01 Comm 与能力查询** | src/init.cc、src/dev\_runtime.cc、src/include/dev\_runtime.h | 无 VMM 初始化状态、QueryProperties 和能力交集；保留 bootstrap、版本检查和设备绑定。 |
| **AP-02 MemAlloc / MemFree** | src/allocator.cc、src/include/alloc.h、src/include/allocator.h | 普通分配、allocation 记录、对齐、export 缓存、引用与实际回收。 |
| **AP-03 应用数据 Window** | src/dev\_runtime.cc、src/dev\_runtime\_internal.h、src/register/register.cc | 原 CommRegister/localRegHandle 配对，IPC 映射复用、窗口创建、索引、group 发布与回滚。 |
| **AP-03/04 设备寻址** | src/include/nccl\_device/impl/core\_\_types.h、core\_\_funcs.h、comm\_\_types.h、src/devcomm/ | peer 表与 accessor、Host/Device 布局复制、window table 查询及相关 warp 原语。 |
| **AP-04 DevComm / RESOURCE** | src/dev\_runtime.cc 及 RESOURCE 相关类型 | 原 planner 接普通 allocation 和私有 IPC 路径，资源初始化、inlined descriptor 及回收。 |
| **AP-05 公共 LSA barrier** | src/include/nccl\_device/impl/lsa\_barrier\_\_types.h、lsa\_barrier\_\_funcs.h、src/nccl\_device/lsa\_barrier.cc | 原 state/session/epoch 接 SDC memory Ops 与 cooperative 原语。 |
| **AP-06 RS / LL kernel** | src/device/symmetric/generate.py、src/sym\_kernels.cc、src/scheduler/symmetric\_sched.cc、src/enqueue.cc、src/device/symmetric/all\_reduce.cuh 及 LL/BF16 相关设备头 | compiled mask、完整资源初始化、work packing、launch ABI，以及 LL/BF16 平台操作。 |

src/group.cc 仅在新增失败点需要接入错误传播时调整。已有适配包中的 SDK adapter、wire codec 和测试可复用，正式接入仍以上述 NCCL 对象和调用链为基础。

#### 7.8.2 初始化与平台兼容

Comm 的 bootstrap、topology 和 query 流程保留。无 VMM 分支采用明确的初始化状态，不再以 VMM 地址槽大小 bigSize 作为初始化哨兵。Device API 能力由适配版本、peer 拓扑和工具链支持共同决定；目标 collective 的启用还需满足 kernel 变体已编入、symmetricSupport 调度条件及资源配置要求。

平台兼容处理集中在薄封装中：普通指针属性从受控 registry 查询，cuMem 查询留在原分支；owner device 操作保存并恢复调用者的当前设备。shadow mempool 保留原 index/page 管理，仅在明确返回 NotSupported 时成对切换分配与释放，OOM 和设备异常继续向上传播，元数据写入及最后读者完成的顺序不变。

新增字段按各自结构逐字段赋值，不假定 USER 与 RESOURCE 的新增布局相同。Host/Device 对真实 NCCL 类型核对 sizeof/alignof/offsetof 及版本兼容复制路径，并全量重编；原 NVIDIA 分支保留，SDC 不使用的 flat、GIN 和 multicast 字段清零。

本版不支持 graph capture；capture-mode exchange/restore 只在确认无 capture 的 SDC 路径中适配，并保持成功与失败出口配对。通信库的 Host 运行时实现与 device 头文件分开，GIN 保持关闭，隔离未支持的 GIN/PTX 实现，同时保留公共类型布局和目标 kernel 所需依赖。

#### 7.8.3 目标 kernel 与构建接入

两条目标 kernel AllReduce\_RSxLD\_AGxST 与 AllReduce\_AGxLL\_R 沿用原 generator、kernel list 和 scheduler，通过 compiled mask 限定可选 variant/dtype，资源仍由完整 planner 提供。调度阶段只选择当前构建已支持的变体，初始化阶段准备对应资源，kernel 内继续使用原有访问和同步接口。

launch 层传递实际 kernel 函数，使用 cudaLaunchKernel，按生成入口的真实声明准备参数缓冲区，先清零再执行原 work packing。当前 ncclSymkDevWorkArgs4K 至少需要 4096 B staging，并保持声明要求的长度、对齐和边界。SCC 受影响的 BF16 路径分别处理 packed lane 顺序和 scalar RNE，保持 FP32/BF16 Sum 的原有数值语义。构建配置与优化级别单列于 9.6。

构建固定 SDK/SCC 头文件与实际加载的通信库及 runtime／driver 动态库，保留符号解析和设备绑定信息，不忽略未解析符号。代码、注释、日志和测试输出使用英文。

#### 7.8.4 同步与 LL 指令适配

将直接使用 lsaFlatBase/stride4G/add4G 的寻址路径统一到 accessor；同步适配保留原 cooperative、session/epoch、state 布局和算法，仅替换平台操作。已验证路径中的 SDC 实现如下，release/acquire 按调用要求使用：

| 操作 | SDC 实现 | 适配要求 |
| --- | --- | --- |
| Release | \_\_sdc\_fence\_fr() 配合 compiler memory barrier | 将参与者先前的数据写入排在通知之前。 |
| Signal / poll | 32 bit signal 使用 cd.nc LD/ST；store 后以 fence 等待 final response | 发布本轮到达状态，轮询时重新读取 signal。 |
| Acquire | 观察到目标状态后执行 \_\_sdc\_cctrl\_inv\_all()，配合 compiler memory barrier | 在消费数据前处理本地缓存可见性和编译器重排。 |
| LL 数据与 tag 搬运 | 128 bit cd.nc 搬运 {data0, epoch, data1, epoch}，store 后执行 fence | 接收端按原协议检查 tag 并重试，保留 bank 切换和 epoch 复用规则。 |

CTA 内协作继续使用原生 \_\_syncthreads() 和对应 cooperative 封装。CTA 同步与跨设备可见性分别由各自机制承担；release/acquire 的执行范围覆盖实际写入者和读取者，不将单个 signal lane 的操作等同于整个 CTA 的内存同步。

LL 的 128 bit 搬运宽度用于适配 slot 布局，不能据此假定 128 bit 原子快照；正确性仍依赖 data/tag 协议。作用域、原子性和前进性的架构与编译器确认项见 11.4。

### 7.9 候选优化方案

本版采用独立 allocation 和外置 peer 表。以下方案作为后续优化候选：arena 调整存储分配粒度，内嵌 peer 表调整寻址元数据布局，两者可以独立评估，均保留 IPC 共享和 Window 的设备访问方式。

暂存拷贝会改变对原 buffer 的直接访问，DMA/proxy 会改变 kernel 的访问与等待方式，均不纳入本版。同进程 P2P 仅用于性能对照，不能替代多进程验证。

#### 7.9.1 arena 分配

arena 预先申请较大的 allocation，再按子区间提供存储，使多个窗口能够共享较少的底层分配和 IPC 映射。它有望减少 allocation、export/import 及资源创建次数，但需要管理预留容量、碎片、子区间复用和整体存活时间；子窗口结束后，底层 allocation 仍需满足相关引用的回收条件才能释放。

对于布局由通信库掌握的 RESOURCE，arena 更适合优先评估；对于生命周期独立的应用 buffer，收益取决于分配频率和复用程度。arena 仍通过 IPC 共享显存，不会自动恢复 VMM 的固定 stride 寻址。是否采用，以第 9 章 P05/P06 的建立、回收与显存成本对照结果为依据。

#### 7.9.2 内嵌 peer 表

内嵌方案将 peer 基址数组直接放入 descriptor，替代当前单独分配的外置表。两种布局使用同一批 IPC 映射，不改变 import 数量。

| 比较项 | 外置表：本版采用 | 内嵌表：对比方案 |
| --- | --- | --- |
| 地址读取 | descriptor 保存表指针，再索引 peer 基址 | 数组位于 descriptor 内，可能缩短取址依赖链。 |
| 空间与分配 | 按实际 peer 数单独分配；64 bit 地址下每窗口占 8 × nPeers B | 减少一次独立表分配；候选 peerBase\[16\] 占 128 B，随描述符副本存在。 |
| 容量与参数 | peer 数由分配长度表达 | 固定容量需要检查，且增大 devComm 按值参数及相关副本。 |

内嵌表是否带来收益，需要结合参数搬运、寄存器占用、spill、空槽空间和完整生命周期成本判断，由第 9 章 P07 结合 USER、RESOURCE 和目标 kernel 进行比较。候选容量 16 仅用于布局对照，不代表已支持 16 rank。

## 8 典型使用场景

### 8.1 应用分配并注册数据窗口

以下沿用 NCCL LSA 示例的用法，展示已初始化 comm 后的资源准备。NCCLCHECK 为错误处理宏；WindowRegister 内部完成用户缓冲区登记，应用无需额外调用 CommRegister。

ncclCommProperties\_t props = NCCL\_COMM\_PROPERTIES\_INITIALIZER;  
NCCLCHECK(ncclCommQueryProperties(comm, &props));  
if (!props.deviceApiSupport || props.nLsaTeams!= 1) {  
return ncclInvalidUsage;  
}  
  
void\* send = nullptr;  
void\* recv = nullptr;  
ncclWindow\_t sendWin = nullptr;  
ncclWindow\_t recvWin = nullptr;  
NCCLCHECK(ncclMemAlloc(&send, bytes));  
NCCLCHECK(ncclMemAlloc(&recv, bytes));  
  
// Match the NCCL LSA example registration flags.  
NCCLCHECK(ncclCommWindowRegister(  
comm, send, bytes, &sendWin, NCCL\_WIN\_COLL\_SYMMETRIC));  
NCCLCHECK(ncclCommWindowRegister(  
comm, recv, bytes, &recvWin, NCCL\_WIN\_COLL\_SYMMETRIC));  
  
ncclDevCommRequirements\_t reqs = NCCL\_DEV\_COMM\_REQUIREMENTS\_INITIALIZER;  
reqs.lsaBarrierCount = ctaCount;  
ncclDevComm\_t devComm;  
NCCLCHECK(ncclDevCommCreate(comm, &reqs, &devComm));

示例使用 NCCL\_WIN\_COLL\_SYMMETRIC，普通 Device API Window 的零 flags 用法见 6.2。资源准备完成后，应用通过 NCCL 原有方式启动 kernel 并完成相关使用。

### 8.2 DevComm 先于数据窗口

应用可在 query 后先按 requirements 创建 devComm，再分配和注册 send/recv。通信库自行创建 RESOURCE，不占用已有应用数据窗口的存储空间。零资源 devComm 仍有稳定的 window table 根，后续 USER 注册不会使根指针失效。

### 8.3 多进程结束与释放

complete kernel use according to the NCCL contract  
\-> ncclDevCommDestroy  
\-> ncclCommWindowDeregister  
\-> ncclMemFree  
\-> ncclCommFinalize  
\-> ncclCommDestroy

应用按 NCCL 的约定结束所有相关使用，再调用上述清理接口。WindowDeregister 保持本地操作，各 rank 无需同时注销；额外的 IPC 关闭与回收协调由通信库承担。资源管理机制见 7.7，驱动引用及异常回收语义见 11.4.1。

## 9 性能设计

### 9.1 评估范围与比较基线

性能评估重点回答三个问题：peer 表改变了多少设备寻址开销，导入映射是否影响后续显存访问，以及注册与回收成本在实际使用中占多大比例。比较限定在本文的 LSA 单播范围。

原 NCCL 通过 VMM 将各 rank 的 allocation 映射到固定间距的地址槽位，设备端读取 descriptor 中的基址和 stride，再计算 peer 地址。本方案由 IPC 返回本地可访问的导入地址，注册时生成 peer 表，设备端从表中取得窗口起点。两种方案都需要共享句柄、导入映射和设备元数据，差异主要在地址布局、映射管理及寻址代码，不能将新方案中的 export/import 全部计为额外成本。

peer 地址取得后，kernel 直接通过 load/store 访问显存，不会为每次读写调用 Host IPC 接口，也不增加通信库层的 payload 暂存拷贝。因此，性能分析分开考察寻址、实际数据访问和资源管理，既关注稳态 kernel 时间，也记录完整生命周期的时间与显存占用。

SDC 不支持 VMM，无法在本平台直接测得相对原 VMM 后端的损失比例。P01–P07 当前状态为 NOT\_RUN；以下给出影响分析和对比方法，硬件性能结论由对应实测形成。

### 9.2 运行时性能影响

**寻址与生成代码。** 外置 peer 表引入取表指针、读取 peer 基址的依赖关系，但原 flat 路径也读取基址和 stride，实际差别要看生成代码。固定 peer 的基址可以在循环中复用，查表不一定发生在每次 payload 访问之前；保留多个基址又可能增加寄存器占用、产生 spill 或降低 CTA 驻留。比较时同时观察表项读取的位置、次数和寄存器变化，只复用稳定地址，不缓存会变化的 signal 或 LL tag。

内嵌 peer 表的设计取舍见 7.9.2。P07 记录表项读取、参数搬运、寄存器和 spill 的变化，并结合目标 kernel 耗时判断布局变化的实际收益。

**Payload 访存。** 不同 peer 的基址不连续，不会直接破坏同一 peer 内的连续访问；线程映射、地址对齐和访问宽度相同，仍可保持原有合并访存方式。间接指针可能影响编译器对对齐的判断，从而改变向量指令；普通 allocation 与 VMM allocation 的页大小、映射属性、缓存策略也可能不同。这些差异取决于具体实现，不能由“使用 IPC”直接推断。若实际指令、映射属性和数据路径一致，payload 读写带宽有望接近，需通过跨页和不同工作集的测试验证。

**同步与并发。** 小消息和频繁 barrier/LL 交换更容易暴露取址依赖、轮询、fence 和缓存操作的成本；大消息则更关注连续读写带宽及并发程度。SDC 同步原语本身与 NVIDIA 平台不同，跨平台耗时不能全部归因于 peer 表。在 SDC 上比较寻址方案时，保持相同的 release/acquire、signal/tag 协议和 CTA 配置，才能区分地址变化与同步变化的影响。

![VMM 与外置 peer 表的取址依赖和后续访存](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-address-cost.svg?rev=1.1)

*图 9-1　两种寻址方式的逻辑依赖，不代表固定 load 次数或耗时比例。固定 peer 的基址可复用；获得地址后的实际访存性能还受各自映射属性影响。*

### 9.3 对比方案与测试内容

先在同一批 IPC 映射上比较地址入口，使 allocation、导入地址和数据路径保持一致，再扩展到完整通信库和真实 kernel。

| 版本 | 地址入口 | 比较目的 |
| --- | --- | --- |
| A：直接指针 | 将已合并远端注册偏移的 peer 起点作为 kernel 参数 | 固定 peer 下的 IPC 数据访问基线。 |
| B：基址复用 | 从外置 peer 表读取基址，在固定 peer 循环中复用 | 观察表项读取、参数传递和基址复用的综合代价。 |
| C：正式 accessor | 在实际调用位置使用 window/resource accessor，由编译器正常优化 | 评价 descriptor、校验和 rank 转换在正式路径中的成本。 |
| D：内嵌表 | 将 C 的外置表替换为 7.9.2 中的候选 peerBase\[16\] | 比较元数据布局，其他访问和同步语义与 C 一致。 |

A/B/C 用于固定 peer 对照；轮换 peer 时保持相同的访问序列，重点比较 C/D 的表项访问。各版本保持相同 payload 操作，不以 volatile 强行阻止基址复用，生成代码相同也是有效结果。B/A、C/B、D/C 的差值都包含参数和寄存器分配的变化，不解释为单条 load 的固定延迟。

寻址微基准测试共用 import；完整通信库 C/D 分别全量构建并记录实际映射地址，不混用 descriptor 布局。A/B/D 是测试对照，不增加公开 API。

| 编号 | 测试设计 | 主要指标与判断目标 |
| --- | --- | --- |
| P01 寻址 | USER/RESOURCE 固定 peer 比较 A/B/C，轮换 peer 比较 C/D；寻址后执行少量可校验读写 | 耗时、表项 load、依赖链和寄存器，确认正式 accessor 是否产生重复取址。 |
| P02 Peer 读写 | 在固定有向 peer pair 上比较 A/B/C，覆盖单向及不重叠区域的双向访问、连续与跨页工作集 | 延迟、有效 payload 带宽和生成指令，判断地址变化是否影响后续数据访问。 |
| P03 同步 | 空 payload lsaBarrier、带 payload 的 LL 交换；比较正式 accessor 与合法的基址复用版本 | 每轮平均耗时及采样分布，观察寻址在同步密集场景中的占比。 |
| P04 目标 kernel | 对 AllReduce\_AGxLL\_R、AllReduce\_RSxLD\_AGxST 扫描消息大小，比较正式外置表与内嵌候选 | 设备时间、Host 端到端时间和实际 dispatch，评价小消息延迟及大消息吞吐。 |
| P05 建立与回收 | 测量分配、USER 注册/注销、devComm 创建/销毁及最终回收 | 各阶段耗时、export/import/close 次数，区分首次建立和已有映射复用。 |
| P06 规模与复用 | 在已验证的两/四 rank 配置下增加窗口和 allocation 数，对照共享与独立 allocation | 元数据、映射数、显存峰值及稳态时间，观察复用收益和规模变化。 |
| P07 元数据布局 | 在 USER、RESOURCE 和目标 kernel 中系统比较 C/D | descriptor 大小、分配/H2D 字节、参数、寄存器/spill 及生命周期成本，判断是否切换布局。 |

测试从两独立进程扩展到四 rank，并覆盖支持的全部有向 peer pair。目标 collective kernel 覆盖 FP32/BF16 Sum，寻址、访存和同步微基准测试按各自的数据格式执行。消息大小在 4 B 至 64 MiB 中选取符合 dtype、协议和容量的档位，同时覆盖合法非零 offset、页/向量边界及 tail。各 rank 使用可区分的数据，独立校验目标区和 guard；结果写出，防止编译器消除实际访问。内嵌候选先满足与外置表相同的功能和生命周期条件。

如需与原 VMM 后端直接对照，可在同时支持两种后端的 NVIDIA 平台上，固定拓扑、算法、同步和 payload kernel 分别测量。两条路径若使用不同来源的 allocation 或页属性，结果也包含分配与映射差异。这类结果用于分析方案特点，不换算为 SDC 的性能损失比例。

### 9.4 测量方法与结果解释

计时首先区分准备、首次访问、稳态执行和最终回收。各版本固定 rank/die 绑定、输入布局、CTA 配置、同步协议及编译选项，记录 SDK/SCC、驱动、firmware 和实际加载的通信库及 runtime／driver 动态库。性能数据在物理芯片上采集，模拟器用于功能和构建诊断。

设备时间使用各 rank 自身 stream 的起止 event，Host 端到端时间另计；每批取最大 rank 的执行时长，不直接相减未校准的跨 die 时间戳。可使用 sdcEventElapsedTime 或 sdGetEventProfilingInfo，计时精度和覆盖范围按 QP-M1 校准，event 不跨 stream 混用计时序列。

P02 的写操作默认统计相同发布/观察协议下、数据对远端可见的有效吞吐。写指令发出、本地完成和远端可见是不同计时终点，若另测前两者则单列结果。接收方最终校验正确，只能证明结果正确，不能证明计时已覆盖远端完成。各版本采用相同的完成协议；校验、日志和非测量用途的 profiling 置于计时区间外。

正确性检查后先预热，建议不少于 10 轮，再采集不少于 30 个批次，并交替运行各版本。每批持续时间应明显大于计时分辨率。保存原始批次，报告中位数、P95 和离散程度；批次耗时除以迭代数得到平均每轮耗时，批次 P95 不标为单次 barrier 的尾延迟。首次访问单独记录。

耗时变化按 T\_variant / T\_reference - 1 计算，带宽变化按 BW\_variant / BW\_reference - 1 计算，reference 与所用 A/B/C/D 对照一致。读写带宽注明单向或双向有效字节，collective 注明算法有效数据量与带宽定义，不将 payload 字节数当作实际链路流量。

解释结果时结合生成代码、编译报告和可用计数器：B 接近 A，表明该配置下查表及基址复用的综合代价有限；C 慢于 B，优先检查重复加载、校验及寄存器；若 D 降低微基准测试耗时，但增加目标 kernel 的执行时间，则检查参数大小和 spill。没有相应证据时，只报告观测差异，不直接归因于 TLB、缓存或寄存器压力。驱动、架构和编译器需确认的性能项统一列于 11.4.2。

### 9.5 注册、显存与生命周期成本

对反复执行的通信，注册成本由后续多次 kernel 调用分摊；对频繁创建和销毁的窗口，映射建立和回收延迟可能占较大比例。对于串行准备、复用 N 次、最终回收的用法，可用下式估计平均每次通信成本：

T\_average = T\_kernel + (T\_prepare + T\_reclaim) / N

T\_prepare 包括分配、用户缓冲区登记、句柄交换、导入、元数据写入及相关 devComm 资源准备；T\_reclaim 计到实际回收完成，同时单列注销/free API 的返回时间。P05 按阶段记录时间和次数，P06 观察其随窗口及 allocation 数量的变化，避免仅以稳态 kernel 时间判断方案收益。

完整 team 中每 rank 新增一个 allocation 时，每 rank 最多新增 nRanks - 1 个远端 import。同一 peer allocation 上的窗口共享映射，因此增加窗口主要增加区间记录和设备元数据，不必按窗口重复导入。导入视图不重复计入物理 payload，驱动映射元数据和 import 数单独记录。

设备元数据按每个 rank 统计。设 P 为 LSA team 的 rank 数（含自身），W 为本 rank 的 USER Window 数，D\_user 为目标构建中完整 USER 设备描述符的 sizeof。在 64 bit 地址和本版外置表布局下，每个 Window 的 peer 表逻辑大小为 8 × P B，USER 设备元数据合计为：

M\_user\_metadata\_per\_rank = W \* (D\_user + 8 \* P) // Bytes

以 4 rank 为例，每个 rank 为 send、recv 各注册一个 USER Window（共两个），每张 peer 表为 8 × 4 = 32 B，每 rank 两张表合计 64 B，连同描述符的逻辑大小为 2 × D\_user + 64 B。四个 rank 的 peer 表合计为 256 B；该数值不含描述符、RESOURCE、window table 或底层映射开销。

上述公式计算的是元数据的逻辑大小。实际分配量还需考虑各次分配的最小粒度、对齐以及分配池预留的空闲空间；不能直接把 64 B 当作这两张表的实际显存增量。应用数据、RESOURCE 的设备元数据及 barrier、LL 等内部存储、window table 和延迟回收存储分别统计。RESOURCE 的 inlined 副本借用已有 peer 表，同一张表只计一次；内嵌表候选则将数组及空槽计入对应描述符副本，不再另加外置表。

Host Window、UBR 登记记录和 Host 临时数组计入 Host 内存，不计入设备显存。驱动映射元数据按其实际存储位置统计，未知部分单列待测。P06/P07 结合通信库分配记录与 sdMemGetInfo，对照逻辑大小、实际分配量及显存峰值；相关性能项尚未实测，以上数值仅为容量计算。未知硬件属性的默认 0 不作为容量依据。

候选方案按 7.9 的定义设置对照：P05/P06 比较 RESOURCE arena 与独立 allocation，P07 比较外置与内嵌 peer 表。测量覆盖建立、稳态执行和实际回收，显存峰值计入预留容量、碎片、未释放的空闲子区间及延迟回收存储。

### 9.6 当前构建约束

现有模拟器测试报告记录了 LL 生成 kernel 在不同优化级别下的表现，当前以已通过的 -Os 配置作为功能基线。

| 优化级别 | 报告 VGPR | 模拟器测试结果 | 当前用途 |
| --- | --- | --- | --- |
| \-Os | 117 | PASS，170 s | 功能回归基线。 |
| \-O2 | 117 | PASS，176 s | 保留构建对照，补齐重复运行资料。 |
| \-O3 | 153 | 首次 launch 不返回，约 8 分钟后 VM 异常 | 按 T08 定位，暂不作为可用构建。 |

这些秒数反映模拟器运行，不用于排序硬件性能。VGPR 增加与故障同时出现，尚不足以确定原因，也不能由 153 × 512 推定硬件容量。编译产物、资源统计及故障资料按 T08 补齐，结合 ABI、同步和模拟器行为定位后，再纳入优化级别比较。

## 10 可靠性设计

### 10.1 异常分类与处理边界

正常流程的资源取得与释放关系见第 7 章。本章处理注册中途失败、设备执行异常和回收结果不确定三类情况。异常处理先确定哪些操作已经完成、哪些资源仍可能被访问，再决定回滚或保留；返回错误与允许释放资源是两个独立判断。

对明确未发布、且相关异步工作已经完成或停止的注册，可以撤销本次取得的引用和元数据。若提交、执行或清理结果未知，则将受影响的资源标记为异常隔离状态（QUARANTINED），保留状态记录，并停止通信库对相关 comm 的后续业务提交。该状态不表示业务可以自动恢复。

错误传播沿用原 group 和 bootstrap 路径。已进入 collective 注册的 rank 发生本地校验、导入或分配失败时，在约定的交换阶段报告失败状态；控制通道正常且参与者能够继续协议时，各 rank 可以据此终止本次注册。peer 退出、通道断开或等待超时后，转入 comm 的异常停止路径，不再假设所有 rank 都能收到相同结果，也不临时增加一次 collective 尝试完成清理。

### 10.2 注册失败与局部回滚

回滚以单次注册实际取得的所有权为边界。用户缓冲区登记、allocation 和 import 引用分别记录其取得、转交和释放情况；引用转交给 Window 后，由 Window 的清理路径处理，注册过程不再重复释放。group 中其他已成功注册的窗口仍保留记录，不随本次失败一并销毁。

| 失败阶段 | 已取得的资源 | 回滚处理 |
| --- | --- | --- |
| 本地登记与 allocation 查询 | 本次用户缓冲区登记和 allocation 引用 | 释放已成功取得的引用，未取得的资源不进入清理。 |
| 句柄交换与 peer 导入 | 已建立或复用的部分 import | 逐 peer 解除本次引用；共享 import 仍有其他引用时保留。 |
| 元数据写入与索引创建 | descriptor、peer 表、Host 索引、device table entry 及拷贝源缓冲 | 撤销本次建立的访问入口，确认相关更新与拷贝完成或停止后，再释放其引用的存储。 |
| 最终同步与句柄发布 | 已准备完成的 Window 及其引用 | 确认本次注册未被使用或相关访问已结束后清理；同步失败或远端使用状态不明时，保留资源并进入异常隔离。 |

撤销访问入口先于释放对象，是为了避免索引仍指向已经回收的 descriptor。这里的入口同时包括 Host 索引和 device window table：删除 Host 记录不能证明设备侧表项已失效。H2D 或表项撤销仍在执行、或其结果未知时，descriptor、peer 表以及拷贝仍使用的 shadow/source 缓冲都继续保留。

每个清理步骤完成后更新现有 window、memory 或 allocation 记录，后续清理只处理剩余部分。注册失败不会将尚未完成注册的窗口作为可用句柄返回；已经取得但尚未释放的资源也不会因为输出为空而丢失管理记录。部分 close 或引用释放失败时，回滚转入 10.4 的清理规则。

### 10.3 执行异常与资源回收

kernel hang、CTA/LSA 等待超时或 peer 异常退出后，通信库先停止相关 comm 的新提交，保存失败阶段及资源状态。超时不证明设备已停止，peer 退出也不证明所有在途访问已经结束；通信库停止提交同样不能终止应用自行 launch 的 kernel。释放依据是 SDC runtime／driver 已确认的工作完成或停止条件，而非某个超时或 abort 调用已经返回。

barrier/LL 出错后不通过推进 epoch 或伪造完成状态继续执行。若设备协议提供错误退出路径，参与 lane 按一致的 cooperative 控制流退出，避免部分线程退出后其余线程仍等待 CTA 同步。Host watchdog 记录超时并触发异常处理，不替代设备完成判定。

资源保留分为两种情况：

- **正常延迟回收（retired-owned）。** 内部资源已退出使用，但 allocation 仍需等待远端映射引用解除或驱动回收条件。通信库保留 backing storage 的所有权，在条件满足后调用 SDC Runtime 接口释放；这类等待本身不要求将 comm 判为故障。
- **异常隔离（QUARANTINED）。** 隔离后按已确认的 runtime／driver abort/drain/reset 机制处理；取得有效的停止依据后，才继续检查映射引用和存储回收条件。

设备访问停止与映射引用解除分别判断。前者允许清理不再被访问的元数据，exporter backing storage 的最终释放还取决于远端引用和驱动保护能力，具体机制沿用 7.7。通信库的回收协调保持在原有公开生命周期内，应用无需增加 peer-close 操作；停止判据、失败语义和延迟回收推进方式集中见 11.4.1。

![异常清理的判据、隔离和延迟回收](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/CAAP2_0.2.0%20%E9%9C%80%E6%B1%82%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/SDCSW-1198%20Window%20Register%20%E6%96%B9%E6%A1%88/WebHome/fig-recovery-gates.svg?rev=1.1)

*图 10-1　各类资源按对应条件回收，USER Window 注销不释放应用 payload。close/free 结果未知同样进入异常隔离；超时或 abort 返回不能替代设备停止判定。*

### 10.4 清理重试、并发与诊断

close/free 返回错误不一定表示操作尚未执行。清理记录按 peer 和资源保存已确认完成的步骤；成功关闭或释放的部分不重复执行。只有驱动明确说明资源仍有效且允许重试时，才再次发起对应操作。结果未知时保留身份、原指针或 token 及错误状态，但不再将该地址用于数据访问，也不以保留记录推定实际存储仍然存在。

同一 comm 的控制操作串行，清理也遵守这一约束。handle map 等索引锁只保护短时记录更新，不跨 bootstrap、驱动调用或 stream 等待持有，避免清理过程等待一个同时需要该锁的操作。相关 device 访问结束后再修改设备表项，沿用第 7 章的发布条件。

回收沿用 7.2 的 allocation 和进程实例身份检查，不改变裸 handle 失效后不可继续使用的接口约定。范围、偏移和消息长度在进入映射操作前校验，避免错误参数进入设备寻址。

公开错误保持 ncclResult\_t，诊断分别记录最初失败和后续清理失败，并保留 comm、阶段、rank/peer、allocation 身份、runtime 原始错误及未完成的清理项。IPC token 不写入普通日志。异常回滚与回收验证按 W09–W11、T05 执行，结果与正常流程的验证记录分别保存。

## 11 可维可测设计

### 11.1 已有验证结论

模拟器测试结果表明，分配内存 → 注册 Window → device 获取 peer 地址 → 非零 offset 读写 → 同步并校验 → 注销 → 释放 的完整正常流程已经通过。普通 allocation、IPC 导入和 peer 表可以支撑本方案的设备端访问路径，以下结果作为后续接入与回归的功能基线。

| 验证对象 | 当前结论 | 已覆盖范围 |
| --- | --- | --- |
| 内存与跨进程共享 | 普通设备内存可导出、交换和导入，设备端能够访问 peer 地址 | 多进程 IPC 与已测有向 peer 访问路径。 |
| Window 完整流程 | 注册、非零操作 offset 读写、同步校验及注销释放通过 | 本地与对端地址定位，正常生命周期。 |
| 公共 LSA barrier | 当前适配路径通过功能验证，可用于目标 kernel 的同步 | 两/四 rank 下的已测配置；特殊时序和异常场景按专项记录。 |
| 目标集合通信 kernel | 两条算法的 FP32/BF16 Sum 通过 | 两/四 rank，矩阵如下。 |

| kernel | 类型 / 操作 | 两 rank | 四 rank |
| --- | --- | --- | --- |
| AllReduce\_RSxLD\_AGxST | FP32 / Sum | PASS | PASS |
| AllReduce\_RSxLD\_AGxST | BF16 / Sum | PASS | PASS |
| AllReduce\_AGxLL\_R | FP32 / Sum | PASS | PASS |
| AllReduce\_AGxLL\_R | BF16 / Sum | PASS | PASS |

已有目标 kernel 记录包括 257 个元素、4100 B 操作 offset 和连续 launch。操作 offset 从窗口起点计算，与注册区间在 allocation 内的 userOffset 不同；非零注册偏移、各 peer 不同注册偏移和共享引用的扩展覆盖列入 T03。

早期 IPC 写测试的地址偏移错误已修正，不再作为当前硬件丢写或访问受限的依据。

正常流程、异常恢复和边界覆盖分别记录结果。硬件性能 P01–P07 尚未执行，方法与构建约束见第 9 章。

### 11.2 Window 回归覆盖

W01–W15 定义后续修改需要保持的行为，各项执行状态以对应版本的测试报告为准。

| 编号 | 场景 | 检查重点 |
| --- | --- | --- |
| W01 | 两/四 rank 注册与 userPtr 查询 | 有效非空 handle，返回原本地指针，self/peer 定位正确。 |
| W02 | 不同 VA 与非零注册偏移 | 各 peer 使用自己的 userOffset，操作 offset 只叠加一次。 |
| W03 | 长度、对齐、页边界与 tail | 合法区间可用，注册及 accessor 可检测的越界或溢出被拒绝；裸指针后续访问宽度由调用者保证。 |
| W04 | 用户缓冲区登记与多窗口共存 | UBR、allocation 和 import 引用分别管理，共享映射不被提前关闭。 |
| W05 | 重复/重叠注册、错误 comm、空注销 | 按接口约定返回，不误释放其他对象。 |
| W06 | VA 复用与重复生命周期 | generation 区分不同分配；最终回收条件满足后无残留，正常延迟回收单列。 |
| W07 | group 内多个注册 | 输出在 group 完成后使用；单次失败不丢失其他已完成对象的记录。 |
| W08 | size/flags/ABI/RESOURCE 布局不一致 | 包含总字节数相同而布局不同的情况；控制通道正常且参与者能完成状态交换时共同拒绝，通信中断按 W10 处理。 |
| W09 | export/import/分配/H2D/发布失败 | 不发布注册尚未完成的句柄，不错误关闭共享映射；异步结果未知时保留相关资源。 |
| W10 | 最终交换中断、peer 退出、设备异常 | 停止通信库的后续提交，确认工作停止后再检查引用与实际回收条件。 |
| W11 | 各 rank 延迟注销和释放 | 相关访问结束后，本地注销无需同时进入；按驱动引用语义验证存储保护，必要时由通信库延迟发起释放，并确认底层最终回收。 |
| W12 | RESOURCE 非零 handle 与重复运行 | 128 B 单位和各段范围正确，epoch/bank 按协议复用。 |
| W13 | 用户数据与内部资源初始化 | USER 注册不改写 payload，RESOURCE 按布局初始化。 |
| W14 | 构建、设备绑定与访问路径 | 真实 device 产物、Host/Device ABI 和实际通信库一致，无残留 VMM/flat 依赖或空实现。 |
| W15 | 目标 kernel 集成 | 实际命中两条目标算法，保持两/四 rank、FP32/BF16 Sum 和 offset/tail 正确性。 |

### 11.3 校验与诊断方法

寻址校验从原始 allocation 建立独立参照。输入编码 source rank、destination rank、索引和 iteration，逐轮更换数据，检查目标区、前后 guard、其他非目标区及输入是否被意外修改。USER 从 Host 已知的原 allocation 读回；RESOURCE 按原资源地址与 128 × handle 定位，避免使用被测 accessor 同时生成地址和期望值。

定位问题时依次检查设备绑定与实际 launch、原始 IPC、公共 Window、CTA/LSA 同步和目标 kernel。寻址专项测试可用 Host rendezvous 分隔初始化、写入完成、读回和区间复用；公共 barrier/LL 用例在同一 kernel 内验证发布与消费，不添加协议之外的 ready/ack、fence 或 invalidate。

正常用例发生 CTA/LSA 超时即记为失败；故障注入用例只有命中预期错误并按设计结束，才记为通过。区分 HOST\_TIMEOUT 与 DEVICE\_TIMEOUT，watchdog 超时不等于设备已停止。结果使用 PASS / FAIL / BLOCKED / NOT\_RUN，并记录具体场景和原因。

每次结果绑定 commit/diff、SDK/SCC/驱动/firmware、编译选项、实际加载的通信库及 runtime／driver 动态库、device 产物及 rank/die 绑定。目标 kernel 记录实际函数、launch 与 stream 完成信息，不能只根据选择环境变量或退出码判断命中。日志保留阶段、peer、allocation generation、资源计数和原始错误，不记录 IPC token；代码、注释及测试输出使用英文。T00 负责归档这些资料，不另作功能通过项。

### 11.4 平台待确认项

已验证的实现路径作为接入基线。以下确认用于明确支持范围、异常语义和性能解释，答复应绑定 SDK、驱动、编译器及设备版本。

#### 11.4.1 功能与生命周期

| 责任方 | 需要确认的内容 | 对设计的影响 |
| --- | --- | --- |
| runtime／driver | allocation/import base 的对齐保证、导出粒度、handle ABI、owner/context、权限与 import 限额 | 明确受控 allocator、合法注册区间及映射容量。 |
| runtime／driver | exporter free 后存活 import 是否继续持有 backing storage，最终物理回收的触发条件及驱动处理方式 | 确定复用驱动引用机制，或由通信库延迟调用释放接口。 |
| runtime／driver、通信库 | runtime／driver 明确 close/free 失败后的资源状态、可重试条件，以及在途访问、进程退出和 abort/drain/reset 的停止判据；通信库明确 bootstrap 有界等待、peer 失联及控制通道错误的处理 | 落实第 10 章的异常隔离和安全清理，支撑 W08–W10。 |
| runtime／driver、SDK 维护方 | 已测多进程模式的正式支持范围；手册 Stream“仅支持单进程”的具体含义；mempool/capture 等不支持项的错误码和元数据 stream 顺序 | 保持已测使用方式，界定其他使用模式及兼容分支。 |
| 架构 | 已测拓扑之外的计算核 peer LD/ST 支持范围，alias/cache 可见性与元数据发布关系 | 确定可开放的有向 peer pair，避免从设备数或 DMA 能力推导支持范围。 |
| 架构、编译器 | 32 bit signal 的不可分割性，fence.fr、cd.nc、cctrl\_inv\_all 的作用域与完成点，所有 writer/reader 的顺序；CTA/warp 同步与前进性 | 固化 barrier 使用的内存序条件，解释不同 CTA 并发配置的支持范围。 |
| 架构、编译器 | LL data/tag 搬运的撕裂条件、tag 检查与 bank/epoch 复用规则；Host/Device ABI、参数复制、BF16 packed lane 与 RNE 语义 | 支持协议及数值边界的验证，向量指令宽度不作为原子快照依据。 |
| 通信库、runtime／driver | 通信库明确延迟回收的通知、引用跟踪及推进机制；runtime／driver 明确底层引用保护和回收条件，双方确认无后续应用调用时如何完成回收 | 保证通信库的生命周期管理能够完成，不增加应用 peer-close 协调。 |

VMM 不支持已明确。任意外部分配查询属于后续扩展，当前方案继续从受控 registry 取得 allocation 信息。

#### 11.4.2 性能问题

| 编号 | 责任方 | 确认内容 | 对应测试 |
| --- | --- | --- | --- |
| QP-D1 | runtime／driver、架构 | IPC 访问的实际链路，是否存在转发、暂存或迁移，以及首次建链与有向 peer pair 的差异 | P02/P04 |
| QP-D2 | runtime／driver、架构 | 映射页大小、页表层级及大页支持，导出粒度与映射页的关系 | P02/P06 |
| QP-D3 | runtime／driver、架构 | IPC alias 的内存类型、缓存属性，以及首次访问、权限建立和 close 的同步代价 | P02/P03/P05 |
| QP-D4 | runtime／driver | 重复 import 的实际复用行为、元数据成本、限额及回收占用 | P05/P06 |
| QP-C1 | 编译器 | peer 表的地址空间与 load，固定基址循环外复用的条件 | P01/P04 |
| QP-C2 | 编译器 | 间接指针的对齐信息、向量 LD/ST 与 alias 假设 | P02/P04 |
| QP-C3 | 编译器 | 多 peer 基址、校验和 descriptor 对寄存器、spill、驻留的影响及报告方法 | P01/P03/P04 |
| QP-C4 | 编译器、架构 | barrier/LL 指令生成、fence/cache 等待与轮询开销 | P03/P04 |
| QP-C5 | 编译器 | 外置/内嵌表的实际读取及 RESOURCE/devComm 参数变化 | P07 |
| QP-M1 | runtime／driver、编译器、架构 | event/profiling 的单位、范围、精度及跨 die 可比性，可用计数器与采样扰动 | P01–P07 |

#### 11.4.3 SDK 依据与适用版本

Runtime/Driver 手册作为接口依据，实际声明、handle 类型及错误码以目标 SDK 头文件和实现为准。保留 sdcGetVersionInfo/sdGetVersionInfo、头文件、实际 runtime／driver 动态库与 firmware 信息，避免将不同版本的说明合并使用。

V0.1.0-dev2 文档仅明确部分设备属性有效，默认 0 不作为拓扑、频率或驻留参数。Stream 数量和优先级限制按该版本执行；Event 文档中的计时与跨流记录约束纳入 QP-M1。

### 11.6 版本接入复核

F01–F07 来源于既有实现快照的审阅，用于复核交付版本是否符合本 LLD。各项检查均关联对应测试，并记录具体提交、验证结果与关闭状态。

| 编号 | 当前版本复核点 | 对应覆盖 |
| --- | --- | --- |
| F01 | USER 保留 CommRegister/localRegHandle 配对，RESOURCE 接原私有路径与完整 planner | W04/W07/W12/W13，T06 |
| F02 | 释放依据来自实际设备完成与引用状态；结果未知时保留身份、错误和未完成清理记录，不推定存储仍有效 | W06/W10/W11，T05 |
| F03 | 失败出口撤销本次索引与表项，确认异步更新结束后再释放对象 | W09/W10，T05 |
| F04 | 能力由通信库配置及支持范围决定，应用正常使用不依赖测试专用的能力开启调用 | W14/W15，T06 |
| F05 | barrier state/epoch 布局与 planner、访问器及 near-wrap 校验一致，保留 NCCL 布局 | W12/W13，T04 |
| F06 | mempool 仅在明确 NotSupported 时切换分配方式，OOM 和设备错误正常传播 | W09/W14，T05 |
| F07 | 每轮独立检查输入、输出和全部 guard，负向控制能检出错误 | W15，T01/T02 |

### 11.7 扩展覆盖与补测

下表针对已通过流程补充边界、异常和数值覆盖。已完成项关联当前版本的测试结果，未覆盖项纳入补测。T00 为资料归档，T01–T07 按版本结果检查覆盖，T08 承接尚未完成的优化级别定位与硬件性能测量。

| 编号 | 覆盖方向 | 补充内容与结果要求 |
| --- | --- | --- |
| T00 | 结果归档 | 按 11.3 绑定版本、产物及逐 rank 结果，保留实际 dispatch、stream 完成、数据校验和清理记录。 |
| T01 | 独立 oracle 与完整 guard | FP32/BF16 检查输入、目标区及全部非目标区；主动破坏目标、guard 或输入时，校验器能准确报告失败。 |
| T02 | 重复执行与工作量边界 | 每轮更换输入并独立读回，扩展短/大消息、向量/tile 边界、tail、多 channel 和支持的 in-place。 |
| T03 | 注册偏移与共享引用 | 非零且各 peer 不同的 userOffset，同 allocation 多窗口、用户缓冲区登记共存及非零 RESOURCE handle；从原 allocation 校验。 |
| T04 | Barrier/LL 时序 | 不同 rank/warp writer、延迟参与者、多 CTA、epoch 回绕、bank 复用与混合 tag；两/四 rank 缺席及设备超时返回单列，relaxed 不用于证明 payload 可见性。 |
| T05 | 异常与最终回收 | 注入导入、索引/H2D、最终交换、close/free 和 mempool 失败；覆盖 peer 退出、设备异常、部分清理成功、完成未知、VA 复用、延迟注销和远端引用，按第 10 章检查保留与回收依据。 |
| T06 | 公开用法与资源组合 | devComm 先于 USER、零资源及 barrier/custom/LL 组合、反复创建/销毁；无额外应用协调或测试开关，未编入变体不命中，目标 kernel 不静默 fallback。 |
| T07 | SCC ABI 与 BF16 | 参数大小、对齐、staging 边界及 work packing；packed lane、RNE 中点、符号/抵消和支持的特殊值，按实际 reduction 顺序建立独立数值参照。 |
| T08 | 优化级别与硬件性能 | 按 9.6 保存编译产物和资源统计、定位 LL 的 -O3 差异；物理芯片执行 P01–P07。 |

回归范围随改动确定：寻址和引用改动覆盖 T03/T05，资源与同步改动覆盖 T04/T06，ABI 或数值改动覆盖 T07，并回归受影响的两/四 rank 目标 kernel。已有通过结果作为比较基线，新增覆盖和失败原因单独记录。

## 附录 A NCCL 源码索引

路径相对 source/upstream/nccl/，基线为 NCCL 2.30.7。符号和行号用于接入核对；工作区含实验修改，以实际内容为准。

| 核对点 | 原实现与源码位置 |
| --- | --- |
| 分配与 VMM | src/allocator.cc:17/110 为公开分配/释放入口；:38/76/79/81/89 为 cuMemCreate → cuMemAddressReserve → cuMemMap → cuMemSetAccess；普通分配 fallback 见:96。 |
| 能力初始化与调度 | src/dev\_runtime.cc:112/1460：NCCL 设备运行时初始化与能力查询；src/enqueue.cc:401、src/dev\_runtime.cc:868：symmetric 调度条件及资源初始化。 |
| 公共声明与 group | src/nccl.h.in:351；src/group.cc:255；src/dev\_runtime.cc:1336/1356/1363。窗口注册入队，group 完成后发布。 |
| 用户缓冲区登记与 Window | src/include/register.h:39、src/include/dev\_runtime.h:21；src/register/register.cc:26/155/203；src/dev\_runtime.cc:864/725/826/945。登记 handle 标识 Host 记录；USER Window 的 Host 对象保存 localRegHandle，设备描述符供 kernel 寻址，失败或销毁时配对注销。 |
| NCCL 集合通信中的用户缓冲区登记 | src/enqueue.cc:2141/2157：查询登记状态用于调度；src/transport/p2p.cc:1242/1245：按地址找到有效登记后按需执行 IPC 注册；src/register/coll\_reg.cc:268/271：集合通信的传输注册与地址准备。 |
| allocation 范围及引用 | src/nccl.h.in:68；src/dev\_runtime.cc:872/879/880/887/897：查范围、算 memOffset、检查 4096 B 对齐、retain 底层 handle。 |
| stride 与 VA 容量 | src/dev\_runtime.cc:28/136/143：NCCL\_WIN\_STRIDE、默认最大 GPU 总显存容量及 4 GiB 对齐；:323：按 LSA rank 数乘以 stride 预留虚拟地址空间。 |
| 句柄交换与映射 | src/dev\_runtime.cc:230/246/267/281/316/320/579/598：安排 bigOffset，交换/导入共享 handle，预留 VA、map 并设访问权限。POSIX FD 需取得本进程有效 FD。 |
| descriptor 与发布 | src/include/nccl\_device/impl/core\_\_types.h:26；src/dev\_runtime.cc:719/734/738/752/754/909/912：host 记录原 buffer 与引用，device 描述寻址；完成元数据写入及 rank 同步。 |
| flat 寻址 | src/dev\_runtime.cc:136/143/323/723/738/740；src/include/nccl\_device/impl/core\_\_funcs.h:114/123。stride 按 4 GiB 单位表示；窗口基址含 bigOffset 和 memOffset。 |
| Window 查找与算法 | src/include/nccl\_device/impl/core\_\_funcs.h:159；src/enqueue.cc:3043；src/sym\_kernels.cc:664/675；src/device/symmetric/all\_reduce.cuh:394/422/507/577。 |
| CTA 与 LSA 同步 | src/include/nccl\_device/coop.h:156/167；src/include/nccl\_device/impl/lsa\_barrier\_\_funcs.h:70；src/nccl\_device/lsa\_barrier.cc：CTA 同步、LSA release/session 和资源布局。 |
| RESOURCE | src/dev\_runtime.cc:1268/1271/1284/1289/1295；src/include/nccl\_device/impl/core\_\_funcs.h:189/203。原 planner 非零资源调用私有 memory/window 路径，localRegHandle 可为空。 |
| RESOURCE 的协议访问 | src/include/nccl\_device/impl/lsa\_barrier\_\_types.h:37/43、lsa\_barrier\_\_funcs.h:25：访问本地轮次记录及本地/对端 signal 槽位；src/include/nccl\_device/impl/ll\_a2a\_\_funcs.h:21/48/161/195：读取轮次、写对端槽位及检查本地 tag；src/device/symmetric/all\_reduce.cuh:396/509：两条目标 kernel 的 session 入口。 |
| 注销与回收 | src/dev\_runtime.cc:658/678/685/791/826/1376/195：销毁窗口、解映射、释放引用并配对普通注销；USER payload 仍由应用释放。 |

原注册主链：

ncclCommWindowRegister  
\-> ncclDevrInitOnce / regTaskQueue  
\-> group completion / ncclCommGroupRegisterSymmetric  
\-> ncclDevrWindowRegisterInGroup  
\-> ncclCommRegister  
\-> allocation range / retain handles  
\-> symMemoryObtain  
\-> metadata exchange / bigOffset  
\-> symMemoryMapLsaTeam  
\-> handle exchange / import / reserve VA / map / set access  
\-> symWindowCreate  
\-> metadata completion / bootstrap barrier

原寻址可写成 windowFlatBase = commFlatBase + bigOffset + memOffset，再计算 peerAddress = windowFlatBase + lsaPeerRank × strideBytes + byteOffset。各进程绝对 VA 可以不同；VA 预留和 stride 不代表额外物理 payload。

ncclMemAlloc 的普通分配 fallback 不会自动提供无 VMM Window。上游在 symmetricSupport=false 时可返回成功且保持空窗口（src/dev\_runtime.cc:1336/1342）；SDC 能力开放后的返回约定见 6.1。