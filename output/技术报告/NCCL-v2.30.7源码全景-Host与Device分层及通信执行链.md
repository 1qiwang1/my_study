---
title: NCCL v2.30.7 源码全景：Host 与 Device 分层及通信执行链
doc_type: technical-report
subtype: source-analysis
directions: [CUDA算子开发]
tags: [AI-Infra, NCCL, 源码, 集合通信, P2P]
status: active
provenance: original
source_version: "NVIDIA/nccl v2.30.7-1 / 73cf112295c33aee2b895f329f592f2a9b4b0f97"
last_verified: 2026-10-27
sources:
  - https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97
  - Assets/NCCL-v2.30.7-Host-Device-source-baseline.json
  - Assets/NCCL-v2.30.7-Host-Device-ring-trace.json
---

# NCCL v2.30.7 源码全景：Host 与 Device 分层及通信执行链

## 1. 分析问题与核心结论

**Host 把通信请求组织成设备可读的执行描述；Device 按描述组织线程、运行通信算法、搬运与归约数据，并推进协议状态。** 在普通 SM kernel 路径中，collective 与 Send/Recv 共用 Group、Plan、kernel 分派等框架，但使用不同的 Host 队列、调度规则、Work 结构和设备执行器。底层 `Primitives` 又有相当部分可以共用。

“集合通信怎么走”要分两层回答。`ncclAllReduce` 通常进入 collective 调度；但此版本的 AllToAll、Gather、Scatter 在 kernel-based 分支会展开为 P2P 任务。**API 的语义分类不能直接当作内部 kernel 分类。** 同样，`ncclTransportP2pSetup` 这个函数名并不意味着只有 Send/Recv 才用它：集合通信的相邻 rank 连接也通过这套 transport 建立框架处理。

本文解决四个问题：

1. 打开源码时，Host 与 Device 分别从哪些层次读？
2. 普通集合通信和 Send/Recv 在哪里分叉，又在哪里复用实现？
3. 请求描述、用户数据、线程、连接与完成信号分别属于谁？
4. 一次 4 rank AllReduce 如何从初始化走到结果可消费，Send/Recv 有什么不同？

推荐阅读顺序：先看 §3 的分层图，再看 §4 的两条路径，最后用 §7 的完整例子把函数、数据与同步对上。§5–6 用来回查结构与关键代码。已经理解 Group/Planner 的读者可配合 [[output/技术报告/NCCL-Group-Planner源码分析-从API到Kernel执行计划]]；那篇展开并批与参数偏移，本篇扩展整个通信栈和 Device 执行层。

![[Assets/NCCL-v2.30.7-Host-Device-01-overview-original.svg]]

图 1｜全栈总览，本库原创源码示意。依据：`collectives.cc`、`group.cc:309,598`、`enqueue.cc:1568,1753`、`device/common.h:356`、`proxy.cc:577`，版本见 §2。

读图从左上向下：用户请求经 Host 规划，随后 GPU 执行。中列是控制描述，右下才是真实 payload；图中的 Work 上传不是把用户数组复制给 Planner。右上 Proxy 仅在相应分支需要时参与进展，虚线表示条件关系，不表示每次调用必须等待 CPU 搬运数据。图只给架构关系，不表达延迟比例或所有内部线程的时序。

## 2. 源码基线、环境与阅读范围

### 2.1 实际代码与一手依据

基线固定为 [NVIDIA/nccl 官方 v2.30.7-1](https://github.com/NVIDIA/nccl/tree/v2.30.7-1)，解析 tag 后得到 commit `73cf112295c33aee2b895f329f592f2a9b4b0f97`。实际阅读目录是 `C:/Users/weicheng/Downloads/nccl-2.30.7-1`。本次通过 GitHub API 解析 tag，并从固定 commit 下载文件文本，在统一 CRLF/LF 后逐文件比较：**清单中的 45 个文件全部一致**。本地和官方原始字节 SHA-256 均保存在[版本清单](../../Assets/NCCL-v2.30.7-Host-Device-source-baseline.json)。这一结论只覆盖清单中的文件，不宣称整个目录没有其他修改。

| 实际阅读与核对范围 | 用途与深度 |
| --- | --- |
| `makefiles/version.mk`、`collectives.cc`、`include/group.h` | 包版本、API 包装、内部 Group 深度 |
| `init.cc`、`bootstrap.cc`、`graph/{topo,search,connect,tuning}.cc` | 初始化调用、rank 信息交换、拓扑/图/调优模型的职责；未逐条推导拓扑搜索策略 |
| `transport.cc`、`transport/p2p.cc`、`proxy.cc` | transport 选择、setup/connect、P2P 与可选 progress 的边界；未展开 NET 的全套协议 |
| `group.cc`、`enqueue.cc`、`include/{comm,device,collectives}.h` | 请求、准备、选型、规划、提交、结构布局与完成/回收，主线细读 |
| `device/{Makefile,generate.py,common.cu,common.h,common_kernel.h}` | 构建时生成、kernel/函数表、共享状态和 Batch 分派 |
| `device/{all_reduce.h,sendrecv.h,primitives.h,prims_simple.h,prims_ll.h,prims_ll128.h,reduce_kernel.h,op128.h}` | Ring 与 SendRecv 主线细读；Tree/NVLS/LL/LL128 提供层次与差异定位 |
| `scheduler/symmetric_sched.cc`、`sym_kernels.cc`、`device/symmetric/{kernel,all_reduce}.cuh` | symmetric 分流、参数和 kernel 家族，不代替这些算法的独立逐指令分析 |
| `ce_coll.cc`、`dev_runtime.cc`、`include/nccl_device.h`、`include/nccl_device/{core,comm,ptr,lsa_barrier}.h` | CE 与公开 Device API 的入口、资源与相邻关系 |
| `nccl_device/{core,lsa_barrier}.cc`、`include/nccl_device/impl/ptr__funcs.h`、`devcomm/devcomm_v23000.cc` | Device API 的 Host 支持、地址实现与 ABI 兼容层；其余相邻文件只做目录定位 |

文中 `src/` 下的相对源码路径均指这个固定 commit，带行号链接直达官方文件。代码片段仅摘取决定行为的语句；注明“示意”的代码用于解释，不能当成可直接编译的完整程序。

### 2.2 分析与执行的边界

- **源码核对**：45 文件身份、主调用链、结构字段和本文引用分支。
- **构造追踪**：4 rank、FP32 Sum、普通 Ring + Simple；单机直连 P2P transport、无 CE memcpy 模式、无注册 direct 用户缓冲、无 CUDA Graph，按一个活跃 channel 解释。环顺序显式设为 `0→1→2→3→0`，不声称实际拓扑必然给这个顺序。
- **CPU 模型核验**：按 `runRing` 的 chunk 顺序模拟数值流转，检查四个 rank 的输出；模型不执行 NCCL、CUDA 或设备协议。
- **未执行**：编译、GPU/集群实验、profiler、实际算法选择和性能测量。这里没有某台 GPU 的延迟、带宽、SM 占用或默认配置实测。

§7 的分支条件是为了把一次执行讲完整。真实运行应核查是否提前进入 symmetric/CE、实际 ring 顺序、channel 数、协议、注册模式和连接承载，不能根据消息很小或环境变量名字就认定选路结果。

## 3. 总体结构与入口定位

### 3.1 Host 六层：长期能力与每轮计划分开看

先把目录看成职责地图，后文再追调用。下面是本版本的相关目录节选，不是完整仓库清单：

```text
src/
├─ collectives.cc / group.cc / enqueue.cc    API、收集、规划和提交
├─ init.cc / bootstrap.cc                   comm 初始化与 rank 协作
├─ graph/                                  拓扑、算法图、成本模型
├─ transport.cc / transport/                连接选择与具体承载
├─ proxy.cc / register/                     按需服务/进展与注册
├─ scheduler/                              symmetric、AllGatherV 等专用调度
├─ device/                                 内置 GPU kernel 与协议实现
│  ├─ generate.py / common.h / common.cu     生成、外壳、共享状态与分派
│  ├─ all_reduce.h / sendrecv.h / ...        collective 算法与 P2P 执行器
│  ├─ primitives.h / prims_*.h               协议接口和特化
│  ├─ reduce_kernel.h / op128.h              数据运算与指令构件
│  └─ symmetric/                            内置 symmetric kernel 家族
├─ include/nccl_device.h                    公开 Device API 总入口
├─ include/nccl_device/                     公共类型、接口与设备内联实现
│  └─ impl/*__types.h / *__funcs.h           类型与实现拆分；并非独立 kernel
├─ nccl_device/*.cc                         上述接口的 Host 支持/资源需求
├─ dev_runtime*.cc                         window 与设备通信运行时
└─ devcomm/                                不同 devComm 版本的兼容层
```

尤其注意 `src/device/` 与 `src/nccl_device/`：前者主要是库内 kernel/协议，后者并不是“全部设备代码”的集中目录。比如 `nccl_device/core.cc` 暴露 Host 侧 team 查询，`lsa_barrier.cc` 生成 barrier buffer 的资源需求；真正供用户 kernel 内联调用的定义还要进入 `include/nccl_device/impl/`。这些命名相近目录必须按内容和调用方识别。

![[Assets/NCCL-v2.30.7-Host-Device-02-host-original.svg]]

图 2｜Host 阅读地图，本库原创源码示意。依据：`init.cc`、`transport.cc`、`group.cc`、`enqueue.cc`。图中层次是职责组织，不表示每次 API 都顺序执行全部初始化。

先看第 2 层：comm 持有可以跨多轮复用的拓扑、连接、协议缓冲和设备镜像。再看第 3–5 层：每轮 Group 收集新任务，Host 在既有能力上选路与编计划。首次通信仍可能触发按需连接，所以“已经初始化”不等于“所有算法、所有 peer、所有连接都已建立”。最后看第 6 层：每轮 Plan、外部 Work 缓冲和整个 comm 的回收属于不同生命周期。

| 层次 | 主要文件/入口 | 输入 → 输出；为什么分这一层 |
| --- | --- | --- |
| 公共 API | [collectives.cc:168](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/collectives.cc#L168) `ncclAllReduce`；`:273` `ncclSend`；`:295` `ncclRecv` | 用户参数 → `ncclInfo`，统一送 `ncclEnqueueCheck`。API 层表达用户要求，不承担整个通信算法 |
| 初始化与能力 | [init.cc:2562](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/init.cc#L2562) `ncclCommInitRank` → `ncclCommInitRankDev` → `ncclCommInitRankFunc` → `initTransportsRank` | rank/设备/配置 → 已知拓扑、channel、连接能力与设备状态，避免每轮重复发现硬件 |
| 拓扑与 transport | `graph/`；[transport.cc:22](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/transport.cc#L22) `selectTransport` | 拓扑与 peer 能力 → 逻辑邻接和具体连接。算法规定“与谁交换”，transport 规定“如何承载” |
| 收集与准备 | [enqueue.cc:3014](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3014) `taskAppend`；`group.cc:598` `groupLaunch` | API → Task 队列、需要连接的集合、流依赖与注册资源。Group 确定何时把收集到的请求交给下一阶段 |
| 选型与计划 | `ncclPrepareTasks`、`ncclGetAlgoInfo`、`ncclTasksRegAndEnqueue`、`ncclLaunchPrepare` | Task → 算法/协议/线程上限 → Work → channel Batch → Plan。kernel 只能读设备描述，不能直接遍历 Host Task 链表 |
| 发射与进展 | [group.cc:309](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/group.cc#L309) `doLaunches`；`enqueue.cc:1753` `ncclLaunchKernel`；`proxy.cc` | Plan → CUDA 提交、按需 Proxy ops、用户 stream 上的依赖。提交不等于数据完成 |
| 回收 | `hostStreamPlanTask`、`reclaimPlan`、`ncclLaunchFinish`、`ncclCommFinalize/Destroy/Abort` | 分别处理 Host 描述、完成事件/FIFO 水位、comm 资源；不能共用一个“完成”来解释 |

Host 不等于一个线程。调用线程承担 API 与规划工作，Group 内部准备可以使用异步 job；Proxy service、Proxy progress、CUDA host callback 又各有职责。nonblocking comm 还能让 Group 在后台推进。本文主例子选择 blocking、非 Graph，避免把这些可选异步机制混成一根线程上的调用栈。

### 3.2 Device 六层：从分派到底层指令

![[Assets/NCCL-v2.30.7-Host-Device-03-device-original.svg]]

图 3｜Device 分层与相邻家族，本库原创源码示意。依据：`device/generate.py:93–180`、`device/common.h:266–450`、`device/primitives.h`、`scheduler/symmetric_sched.cc`、`include/nccl_device/`。

从左上向下读：构建时生成候选函数，Host 运行时选 `funcId`，GPU 在已编译的实现中分派，最终进入协议与访存。右侧 symmetric kernel 和公开 Device API 是不同入口；它们共享部分构件，不意味着公开 Device API 的调用必须先经过普通 `ncclKernelMain`。右下提醒 CTA/channel 对应关系只适用于本文普通 kernel 框架，不能外推到任意用户 kernel 或 CE。

| 层次 | 具体代码 | 这一层决定什么 |
| --- | --- | --- |
| 构建时生成 | [device/generate.py:93](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/generate.py#L93)、`device/Makefile` | 枚举 collective、reduction、type、algo、proto 的有效组合；生成设备函数、kernel 和映射表。`ONLY_FUNCS`、CUDA/架构条件会裁剪候选，笛卡尔积不是全部可用实现 |
| kernel 外壳 | `common.cu:23`；[common.h:356](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L356) `ncclKernelMain` | block→channel；加载 comm/channel/Batch/Work 到共享状态；循环处理本 channel 的 Batch 链 |
| Batch/Work 执行器 | `common.h:284` `RunWorkBatch`；`sendrecv.h:13` 特化 | collective Batch 逐 Work 执行；SendRecv Batch 可以把多个 Work 分配给不同 warp 组并发 |
| 算法编排 | `all_reduce.h`、`all_gather.h`、`reduce_scatter.h`、`broadcast.h`、`reduce.h`；`sendrecv.h` | 决定 peer、chunk 顺序、reduce/copy/send 组合；SendRecv 决定 channel 分段与发送/接收线程分工 |
| 协议原语 | `primitives.h` 与 `prims_{simple,ll,ll128}.h` | 算法只说“收并归约再发”，具体缓冲、credit、flag、slice、等待与发布由协议承担 |
| 数据与指令 | `reduce_kernel.h`、`op128.h`、`common_kernel.h` | 向量化加载/存储、寄存器归约、对齐与尾部处理、warp/命名 barrier、fence 和 PTX。这里不是另一个 Host transport 层 |

**为什么要分算法和协议？** 同一个 Ring chunk 次序能用 `ProtoLL`、`ProtoLL128` 或 `ProtoSimple` 实例化；同一个协议又能服务不同 collective 与 SendRecv。这样可以单独改变交换拓扑或线上编码/同步方式，而不用把每种组合完整重写。代价是模板参数很多，因此阅读时应先固定一个组合，再沿着该组合向下追踪。

### 3.3 普通 kernel、symmetric kernel 与公开 Device API

| 路径 | 谁调用/启动 | Host 侧入口 | 设备执行形态 |
| --- | --- | --- | --- |
| 普通 NCCL SM collective / SendRecv | 应用调用 Host API，NCCL 启动 kernel | `enqueue.cc` 普通 Planner | `common.h` 的 Batch 框架，进入 `RunWorkColl` 或 SendRecv 特化 |
| NCCL 内置 symmetric collective | 仍可由普通 Host collective API 触发 | `ncclMakeSymmetricTaskList` → `ncclSymmetricTaskScheduler`，能力/注册/成本/回退另判 | `device/symmetric/*.cuh`，使用专用 `ncclSymkDevWorkArgs` 等描述 |
| 公开 NCCL Device API | 应用自己的 CUDA kernel 调用通信构件 | Host 先准备 window / `ncclDevComm` 与所需 barrier、信号等资源 | `include/nccl_device/*.h` 及实现，提供 LSA 寻址、multimem、barrier、GIN 等；算法由调用方组织 |
| CE collective | Host 根据能力与策略选择 | `ce_coll.cc`，`doLaunches` 的 CE 分支 | Copy Engine 与相关同步；不把它画成普通 SM reduction kernel |

公开 Device API 的资源入口可从 [dev_runtime.cc:1333](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/dev_runtime.cc#L1333) `ncclCommWindowRegister`、`:1502` `ncclDevCommCreate` 开始；`ncclSymPtr` 在 `ptr.h` 中把 window 与 offset 组合成可解析的地址表示。**“device 代码”是广义 GPU 实现，“Device API”是对外接口，二者不能互换。** GIN 在此只定位到构件与入口，不展开跨节点后端和运行环境。

### 3.4 构建层是怎样接到运行时分派的

`generate.py` 的 `required_cuda` 先过滤合法组合，`equivalent_primary` 合并等价实现，`best_kernel` 为函数选一个 kernel 代表；生成的 `ncclDevFuncRowToId`、`ncclDevFuncTable`、`ncclDevKernelForFunc` 等把 Host 索引与设备实现连起来。`include/device.h:605` 的 `ncclDevFuncId` 按同样的枚举顺序映射。

重要细节：**launch 的 kernel 名字不一定就是最终 Work 的算法/协议。** 例如 `best_kernel` 可用一个 Ring/LL 的代表 kernel 承载另一个协议的 Work。`ncclKernelMain` 比较实际 Batch 的 `funcId`，只有匹配特化 ID 才直接内联执行，否则通过 `ncclDevFuncTable[funcId]()` 分派。所以，仅看 profiler 上的 kernel 符号不足以证明这个 Work 真用 LL。

本次核对的 Makefile 用 `-dc` 编译普通 `.cu`，经 `-dlink` 生成 `device_glue.o`；部分生成 kernel/symmetric 编译规则使用 `-dw`。这是构建组织，不能推导“每个 API 对应独立 .cu”或“一个头文件就是一个 kernel”。本文没有执行这些构建命令；既有 Unity/RDC 对照见 [[output/技术报告/CUDA-RDC与Unity编译流程说明]]，不要把自定义构建开关当成所有上游文件的统一默认。

## 4. 控制流、调度与路径选择

### 4.1 先建立通信世界：初始化主链

![[Assets/NCCL-v2.30.7-Host-Device-04-init-original.svg]]

图 4｜初始化职责时序，本库原创源码示意。依据：`init.cc:965–1690`、`transport.cc:22,129`、`group.cc:138–198`。图省略异步 job 的实际线程并发，虚线末项为延后连接的条件路径。

先看 peer 信息如何进入拓扑，再看拓扑结果如何变成 channel/连接，最后看设备镜像的准备。初始化同时有跨 rank 协作和本 rank 的资源构造，不是 rank 0 统一生成全部任务并派给其他 rank。右下的延后连接提醒：设备镜像已存在，后续仍可能更新尚未建立的连接。

具体链条是：

1. 应用选择本进程的 CUDA device，提供相同的 unique ID、`nranks` 与各自 rank；unique ID 的分发属于应用/启动层，NCCL 的 bootstrap 用于后续初始化协调。
2. `ncclCommInitRank` 通过初始化 job 进入 `initTransportsRank`，交换 peer 信息，建立 rank、node、localRank 等映射。
3. `ncclTopoGetSystem` 获取系统拓扑，`ncclTopoComputePaths` 计算可达路径；`ncclTopoCompute` 构造 Ring/Tree 等候选图，`ncclTopoPostset` 协调并整理逻辑拓扑。**同一物理 NVLink 拓扑可以有多条逻辑 Ring，不把 channel 直接解释成物理链路。**
4. `setupChannel` 设置每个 channel 的 ring 邻居和 rank 映射；`ncclP2pSchedule` 构建 Send/Recv 的确定性 peer 轮次，避免不同 rank 任意挑 peer 导致执行安排不兼容。
5. `selectTransport` 按 `canConnect` 选择可用 transport，再执行 setup/connect。列表中有 P2P、SHM、NET、CollNet；不能看到 `P2pSetup` 就断言实际承载一定是 `p2pTransport`。
6. `ncclTopoTuneModel` 准备调优模型；`devCommSetup` 把 rank、buffer 大小、channel、peer 等设备执行所需信息放到 GPU 可读状态，并分配 Work FIFO 等资源。

连接有两种时机。`init.cc:1552` 的 `runtimeConn` 成立时，初始化先建结构并延迟某些算法连接；准备本轮任务时，`ncclPrepareTasks` 标记 `algoNeedConnect`，Group 的 `ncclCollPreconnect` 再调用 Ring/Tree 等连接函数。Send/Recv 首见 peer 则由 `p2pTaskAppend` 标记 `connectSend/Recv`，通过 P2P preconnect 建立 connector 1。关闭 runtimeConn 时，更多连接在初始化阶段完成。不能把首次调用的连接成本混入稳态搬运成本后再声称“算法本身慢”。

### 4.2 API 到 Task：分流发生得比 kernel 更早

![[Assets/NCCL-v2.30.7-Host-Device-05-routes-original.svg]]

图 5｜语义与执行家族分流，本库原创源码示意。依据：[enqueue.cc:3014](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L3014)、`:363–484`、`:1568–1635`、`scheduler/symmetric_sched.cc:66–193`。

先看 API 到 `taskAppend` 的公共入口，再沿左侧 SendRecv 或中间 collective 阅读。右侧列出早分流的 RMA/CE 和后分流的 symmetric。底部是一个反例：AllToAll/Gather/Scatter 虽是集合 API，仍可生成 P2P Task。图并未列尽所有 API 的每种优化分支；准确顺序与条件见本节文字和原始代码。

`ncclEnqueueCheck` 检查 comm、ready 状态与参数，调用内部 `ncclGroupStartInternal` / `ncclGroupEndInternal`。显式外层 Group 存在时，内部 Start/End 只是增加再减少深度；最外层 End 才触发处理。没有显式 Group 时，单次 API 也会通过这一边界提交。

`taskAppend` 的分支顺序是理解框架的第一张“地图”：

- `Send/Recv` → `p2pTaskAppend`，按 peer、方向入队。
- RMA 信号类 → `rmaTaskAppend`，独立路径。
- 其余集合：`count==0` 可直接返回；单 rank 可进入 `ncclLaunchOneRank`；多 rank 再判断 CE 能力与策略。
- kernel-based 分支中，AllToAll/Gather/Scatter 可展开成多个 `p2pTaskAppend`；一般 collective 进入 `collTaskAppend`。Broadcast 在相关开关下还有 `ncclTaskBcast` / AllGatherV 调度，本篇不把它误画成必经普通 WorkColl 的路径。

### 4.3 普通 collective：调优的是任务，分片的是数据，打包的是描述

对 AllReduce 主线，可按下列阶段追踪：

```text
ncclAllReduce → ncclEnqueueCheck → taskAppend → collTaskAppend
  → 最外层 GroupEnd → groupLaunch
  → ncclPrepareTasks（含 symmetric 分流/回退、普通调优与连接需求）
  → 按需 collective preconnect → ncclTasksRegAndEnqueue
  → doLaunches → ncclLaunchPrepare
  → scheduleCollTasksToPlan → finishPlan
  → ncclLaunchKernelBefore_NoUncapturedCuda（uploadWork）
  → ncclLaunchKernel → ncclLaunchKernelAfter_NoCuda
  → ncclLaunchFinish（建立完成依赖，不代表 Host 已等到 GPU 完成）
```

依据：`collectives.cc:168`、`enqueue.cc:2690,3014,3124,363,302,576,1568,1740` 与 `group.cc:598–724`。上面是阶段链；内部异步 job、不同 rank 的准备及 GPU/Proxy 进展不能据此推成全局串行。

`collTaskAppend` 把操作、buffer、count、reduction 和估算 traffic 放进 `ncclTaskColl`。普通任务先按大小，再按 `(function, op, datatype)` 分组；相近大小的请求可以用聚合描述共同调优。聚合改变选型估算，不把用户 buffer 拼成一块，也不把原来的 Task 全部合成一项。

`ncclGetAlgoInfo` 根据能力、拓扑成本表、配置与 tuner 选择 algorithm/protocol，并求 `nMaxChannels`、`nWarps`。随后普通 `scheduleCollTasksToPlan` 根据 traffic 负载分配 channel 范围，把 `countLo/countMid/countHi`、`chunkGrains` 写进 Work，并把 Work 的索引加入每个 channel 的 Batch。**候选/上限 channel 数不等于这个 Task 最终实际分到的 channel 数。** 预算不足会生成多个 Plan，Group 也不保证只有一次 kernel launch。

Host 会为需要的连接构造 Proxy 操作描述，但 `ncclAddProxyOpIfNeeded` 询问实际连接是否存在 `proxyProgress` 后才保留相应操作。对于本文设定的普通直连 P2P transport、关闭 memcpy 模式且无 profiler progress 的 case，没有把 payload 每一步交给 CPU Proxy 推进的必要；初始化服务仍可能使用 Proxy。这两个事实不矛盾。

### 4.4 P2P：按 peer 排队、按轮次配对、按方向配置

完整阶段链是：

```text
ncclSend / ncclRecv → ncclEnqueueCheck → taskAppend → p2pTaskAppend
  → peers[peer].sendQueue / recvQueue
  → Group 准备：首次 peer 使用时 preconnect connector 1
  → doLaunches → ncclLaunchPrepare → scheduleP2pTasksToPlan
  → addP2pToPlan → ncclDevWorkP2p → channel Batch → finishPlan
  → uploadWork / launch → ncclKernelMain
  → RunWorkBatch<SendRecv,...> → runSend / runRecv
  → Primitives 的 directSend / directRecv → 协议同步 → stream 完成
```

依据：[enqueue.cc:2615](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/enqueue.cc#L2615)、`:866–1212`、[sendrecv.h:13](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/sendrecv.h#L13)。

这里“配对”有两种不同含义。**本 rank 的调度配对**是从某个 round 的 `sendRank` 和 `recvRank` 队列各取一项，放进一份 Work；两者可以是不同 peer，甚至只有一方向有任务。**两端的通信匹配**是发送端与接收端的相应消息在设备协议上配合，Host 不会拿到对端的 C++ Task 指针再合并为全局 Task。

`addP2pToPlan` 分别计算两个方向的 channel 数、chunk、协议与注册模式。缺失方向在 Host 用 `bytes==-1` 区别于合法零字节操作；设备 Work 用 `nSendChannels/nRecvChannels==0` 表示该方向无任务。零字节任务仍可有一个 channel 和协议步骤，所以不能用 `bytes==0` 无条件当成“没有通信”。

P2P 的 LL/Simple 选择看该方向连接是否有 LL buffer，以及总字节数相对 `nChannels * P2P_LL_THRESHOLD` 的条件；该版本阈值参数默认值为 16384，但实际结果还受连接与配置影响。**SendRecv 这条实现没有 LL128 分支。** `RunWorkBatch` 模板标签中的 `NCCL_ALGO_RING, NCCL_PROTO_SIMPLE` 是执行器特化入口，内部再按 `sendProtoLL/recvProtoLL` 选择 `ProtoLL` 或 `ProtoSimple<1,1>`；这既不表示 SendRecv 运行 Ring 算法，也不保证每方向都用 Simple。

### 4.5 对比表：共享到哪里、差异从哪里开始

| 项目 | 普通 collective（以 AllReduce 为例） | Send/Recv |
| --- | --- | --- |
| Host 请求 | `ncclTaskColl`，function/op/type/count | `ncclTaskP2p`，peer/direction/bytes |
| 队列与调度 | sorter、同类聚合调优、collective channel 负载 | 每 peer send/recv Queue，`p2pSchedule` 轮次与 epoch |
| 设备描述 | `ncclDevWorkColl`，连续 channel 范围与 CBD 分片 | `ncclDevWorkP2p`，双方向字段、channelBase 与分段数量 |
| 设备执行器 | 通用 `RunWorkBatch` 逐 Work → `RunWorkColl` | SendRecv 特化按 Work/方向分 warp 组 |
| 协议 | 算法有效组合内可有 Simple/LL/LL128 | 这条实现按方向选择 LL 或 Simple |
| 邻接 | 由算法拓扑给出，例如 Ring 的 prev/next | 由用户 peer 和调度 round 给出 |
| connector | 主例 Ring 使用索引 0；其他算法须另查 | 本篇 SendRecv 使用索引 1 |
| 复用 | Group、Plan、Batch 加载、函数分派、部分 Primitives、stream 完成框架 | 同左；不代表两者调度规则相同 |

`ncclLaunchPrepare` 先耗尽普通 collective，再安排 P2P，是为了避免各 rank 的 P2P 数量不同导致 Plan 切分、后续 collective channel 安排发生不一致。P2P Batch 还限制同 round 重复、跨组轮次及 epoch（由对应开关控制）等并发安排；这些约束防止同时重用同一连接或形成不兼容执行次序，不是单纯为了减少描述数量。

## 5. 关键结构、布局与资源生命周期

![[Assets/NCCL-v2.30.7-Host-Device-06-objects-original.svg]]

图 6｜Task、Plan、Batch、Work 与数据缓冲，本库原创源码示意。依据：`comm.h:309,429`、`device.h:133,240,284,392,473`、`enqueue.cc:121–282,1248`。

先看上方 Task→Plan，再看左下两个 channel 的 Batch 如何引用同一 Work。这个双 channel 关系是解释用的扩展示意，§7 主例只有一个活跃 channel。最后看右边：Work 保存地址与分片，用户数组和协议 FIFO 是独立存储。图中同一个 W 被引用不表示两个 channel 处理同一段数据；各 channel 用自身 ID 解出不同分片。

| 结构/缓冲 | 定义与归属 | 主要内容/布局 | 生命周期与正确性约束 |
| --- | --- | --- | --- |
| `ncclComm` / planner | `include/comm.h`，每 rank 的 Host 状态 | 拓扑、channels、queues、stream、长寿命缓冲/资源 | comm 创建到销毁；多个 API 复用，不能和一个 Group 等同 |
| `ncclTaskColl/P2p` | `comm.h`，Host pool | 用户语义、地址、size、op/peer、选型结果 | 入队后由计划接管，Plan 回收时归还 pool；不是设备任务数组 |
| `ncclKernelPlan` | `comm.h:309`，Host | kernelFn、参数、channelMask、Work/Proxy/Task 队列 | 普通分支一份 Plan 一次 launch；非 persistent 的 Host 描述可在提交后回收，不代表 payload 可重用 |
| `ncclDevWorkBatch` | `device.h:392`，设备可读参数 | `funcId/workType`、`offsetBase`、64 位 `offsetBitset`、`nextJump/nextExtends` | 每 channel 索引链；首 Batch 对应 `blockIdx.x`，扩展 Batch 可加载成一个执行批次 |
| `ncclDevWorkColl` | `device.h:284` | channelLo/Hi、nWarps、buffer 指针、reduction 参数、CBD counts/chunkGrains | 一份描述可被多个 channel 引用；offset 单位与元素大小/协议 grain 必须一致 |
| `ncclDevWorkP2p` | `device.h:240` | send/recv 地址、字节数、peer、channels、协议/注册标志 | 字节化搬运；缺失方向看 channel 数；Device 在共享副本内调整为本 channel 分段 |
| `ncclKernelComm` / `ncclDevChannel` | `device.h:419,438` | rank、nRanks、协议 buffer 大小、peer 连接与 Ring/Tree 等 | 初始化及连接阶段准备；不是每轮 Work 的副本 |
| `ncclConnInfo` | `device.h:133`，peer 连接状态 | `buffs[protocol]`、head、tail、step、ptrExchange、connFifo | 协议推进与持久 step；必须避免连接状态被不兼容的并发操作重用 |
| Work 存储 | `ncclDevWorkStorageType` | Args 内联、外部 FIFO、Graph 持久 buffer 三类 | Args 随 launch 传参；FIFO 受 produced/consumed 控制；Graph 受其持久引用与析构约束 |
| 用户数据 | 应用的 send/recv buffer | 真正参与 copy/reduction 的数组 | 后续写入/释放/消费需要满足 stream 依赖，不能因 Host Task 已释放就覆盖 |
| 协议 FIFO | `ncclConnInfo.buffs[]` | 各协议的 slot、数据/flag；Simple 使用 step%8 | 是 payload/协议流水缓冲，和“保存 Work 描述的 FIFO”完全不同 |

### 5.1 一个 offset 怎样从 Host 算到 GPU

普通 collective 的 CBD（代码注释称 continuous-byte-distribution）把 channelLo/Mid/Hi 的 count 写进 Work；`ncclCollCbdPart` 根据当前 channel ID 返回 `partOffset`、`partCount` 和 `chunkCount`。这些返回的 count/offset 按元素计，chunkGrains 则乘上 `ncclProtoGrainSize(proto)/sizeof(T)` 转成元素数。Simple grain 是 512 字节，因此 FP32 每 grain 是 128 元素。

以另一个分片示意说明：如果 channelLo=0、channelHi=1、countLo=256、countHi=256，channel 1 的 `gridOffset=256`，接着 `runRing` 再在自己的 256 元素内计算 chunkOffset。**先分 channel 范围，再在每个范围内分 Ring chunk**，不能把两种分片当成同一层。

P2P 则用 `part=(channelId-channelBase)&(nP2pChannels-1)` 找到当前 part，再由 `ncclP2pPartBounds` 计算字节区间，其 part 大小向上按 4 KiB 对齐。若 bytes=10000、nParts=2，则 partBytes=8192，第 0 段是 `[0,8192)`，第 1 段是 `[8192,10000)`。它不是简单的两个 5000 字节等分；此例只验证分段公式，不声称这些输入必然被 Host 选为两个 channel。

### 5.2 block、channel、Work 和 SM 如何对应

`ncclLaunchKernel` 设 `grid.x=popcount(plan->channelMask)`。`ncclKernelMain` 用 mask 中第 `blockIdx.x` 个置位 bit 找 channel ID。因此 mask=`0b0101` 时，block 0→channel 0，block 1→channel 2，而不是 channel 1。

普通 collective 的 Batch 中，Work 按顺序进入 `RunWorkColl`；每个 Work 用自己的 `nWarps*32` 个线程。SendRecv Batch 则把 block 的 warp 分给多个 Work，再按其 send/recv 方向分工。Simple 的等待/发布角色可以由少数线程承担，workers 执行 copy/reduce；“控制线程”和“搬运线程”并不必然是两组永久互斥的线程。

CTA 由 CUDA 调度到 SM。**channel 数、CTA 数、活跃/驻留 CTA、所占 SM 数是不同量**，不能说 8 channels 就必定永久独占 8 个 SM，也不能把一个 CTA 等同于一个 rank。

## 6. 核心代码分段解释

### 6.1 分派：kernel 名字与真正执行的函数分开

以下为 [device/common.h:413](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common.h#L413) 附近的关键语句，省略 profiler 与 Batch 迭代：

```cpp
if (0 <= SpecializedFnId && ncclShmem.funcId == (unsigned)SpecializedFnId) {
  SpecializedRunWorkBatch().run();
} else {
  ncclDevFuncTable[ncclShmem.funcId]();
}
```

前提是当前 Batch 和对应 Work 已加载到共享状态。匹配时使用 kernel 编译时特化的执行器，减少函数调用；不匹配时调用表里的实际函数。**后置条件是当前 Batch 的工作被执行，不是整个 comm 的所有任务都完成**，后面还要检查 `nextBatchIx`。这也说明同一个 kernel 外壳可以处理不同兼容批次，而不是由 kernel 名字永久锁死本次 Group 的每个 Work。

### 6.2 Ring 的原语组合：算法说“做什么”

Ring 主循环在 [all_reduce.h:14](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/all_reduce.h#L14)，Simple 特化在同文件 `:229`。它构造 `Primitives<T,RedOp,FanSymmetric<1>,1,Proto,0>`，从一个 prev 收、向一个 next 发。

| 原语 | 数据来源 | 归约 | 写本 rank 输出 | 向 next 发送 | 使用时机 |
| --- | --- | --- | --- | --- | --- |
| `directSend` | 本地 input | 否 | 否 | 是 | 把一个 chunk 启动到环上 |
| `directRecvReduceDirectSend` | prev + 本地 input | 是 | 否 | 是 | 继续累计部分和 |
| `directRecvReduceCopyDirectSend(...,true)` | prev + 本地 input | 是 | 是 | 是 | 生成完整结果并立即启动分发；true 是 postOp 参数 |
| `directRecvCopyDirectSend` | prev 的完整结果 | 否 | 是 | 是 | 保存结果并转发 |
| `directRecv` | prev 的完整结果 | 否 | 是 | 否 | 最后一块结果只接收 |

这些是算法语义表，实际读写位置由协议和连接模式决定。名称里的 `direct` 表示允许尝试 direct 路径，**不是一定绕过协议缓冲**。Simple 会检查 direct flags、IPC/NET 注册等条件；LL/LL128 通过 `PrimitivesWithoutDirect` 把这些名字映射到自身常规 send/recv 实现。

最终归约原语在 Simple 中对应：

```cpp
genericOp<1, 1, 1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
// 参数依次为 DirectRecv1, DirectSend1, Recv, Send, SrcBuf, DstBuf。
```

依据：[prims_simple.h:937](https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/prims_simple.h#L937)。前提是两个连接已准备且本地 input 有效。操作组合是“读接收源+本地源→归约→写本地 output 与发送目的”。在一个原语内完成这些动作，减少中间落地和阶段切换；对 Sum，postOp 不额外除法，对某些其他 reduction 则可能有最终后处理，不能一概省略其语义。

### 6.3 Simple 的等待与发布：协议说“什么时候可用”

![[Assets/NCCL-v2.30.7-Host-Device-07-protocol-original.svg]]

图 7｜Simple FIFO 的发布与 credit，本库原创源码示意。依据：`prims_simple.h:84–300,474–571`、`device.h:26,133`。此图限定普通 FIFO 数据路径，没有把 direct read/write、NET 注册或 NVLS 的特殊地址规则画进同一根箭头。

读图先看发送方需要等空间，再看写数据和发布 tail，接着看接收方等数据、消费并返还 head。它同时包含“数据何时可读”和“slot 何时可覆盖”两条依赖。只证明前一条不能证明 buffer 重用安全；图中的 8 是本版本 `NCCL_STEPS`，不是一个任意跨卡同步库都必须采用的窗口大小。

`waitPeer` 的等待条件可改写为（变量均为该连接方向上的单调 step，本文忽略整数回绕细节）：

- recv 可继续：`cachedTail >= step + StepPerSlice`。
- send 可继续：`cachedHead + NCCL_STEPS >= step + StepPerSlice`，即窗口内有空闲 slot。

`genericOp` 先设置 src/dst 指针、调用 `waitPeer`，再经过 `subBarrier` 让 workers 看到本轮指针/状态；workers 调用 `reduceCopy`，随后 `barrier` 与 post 角色协调。发送方 `postPeer` 在需要时调用 `fence_acq_rel_sys()`，再 `st_relaxed_sys_global(connStepPtr,step)` 发布进度；接收方 post 更新 head 返还空间。少数等待/发布线程可以把控制成本与主要搬运流水组织在一起，但 barrier 仍需参与者和命名 group 匹配。

必须保留源码边界：普通 `loadStepValue` 用的是 `ld_volatile_global`，源码还专门说明其与数据读取方式的配合；只有特定 NVLS polling 分支用 `multimem.ld_reduce.acquire.sys`。**这里不能把实际实现改写成“所有 flag 都用 C++ acquire load”，也不能从一条 volatile 指令推出普遍的内存一致性保证。** 本文解释这个实现的等待/发布/credit 组织，没有对任意 GPU 平台做独立形式化证明。通用发布/消费与安全复用原理见 [[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]。

### 6.4 Simple、LL、LL128 的职责区别

| 协议 | 设备实现与数据组织 | 进度/就绪识别 | 本文不能外推的地方 |
| --- | --- | --- | --- |
| Simple | `prims_simple.h`；独立 payload buffer，支持不同 direct/注册模式与 slice 流水 | head/tail credit、slice step、协作 barrier 与发布排序 | 并非所有传输都多一次 staging copy；direct 条件必须核对 |
| LL | `prims_ll.h`；16 字节 line 中含 8 字节数据与两份 32 位 flag | `readLL` 检查当前 step 对应的 flag；发送 credit 与 flag 清理另有逻辑 | flag 占比是此编码的事实，不是性能固定下降 50% 的证明 |
| LL128 | `prims_ll128.h`；每 128 字节 line 含 120 字节数据与 8 字节 flag | flag thread、寄存器/共享内存配合，协议自有等待/发布 | 协议名 128 不是消息大小阈值；硬件/有效算法组合要核对 |

协议常量见 `device.h:26–108`，协议接口与有效载荷换算见 `primitives.h:23–75`。切换协议会改变线上编码、线程/寄存器开销和同步方式；因此“算法相同”不足以断言两次运行的数据流成本相同。没有目标平台测量时，不给哪种协议更快的固定阈值。

### 6.5 SendRecv 的执行器：先分 Work，再分方向

`sendrecv.h` 首个 warp 在共享 Work 副本上计算当前 channel 的 part，调整 sendAddr/recvAddr 与 bytes，并生成 send/recv bitmask。随后按 `nWorks` 把 block warps 分给各 Work；非 self 且双方向都有工作时，再分为 send warp 与 recv warp，使用不同 barrier group，允许两个方向在同一 CTA 内推进。

实际发送入口构造 `FanAsymmetric<0,1>`，没有接收源；接收构造 `FanAsymmetric<1,0>`，没有发送目的。两者都以字节类型执行，并把 `connIndexRecv/Send` 指到 1。`runSend/runRecv` 按 chunk 循环调用原语，**没有 AllReduce 的相加和 Ring chunk 轮转**。

若 `nWorks=1`、block 为本版本 P2P 最大线程数 640（20 warps），公式得到 send 10 warps、recv 9 warps，剩余 1 warp 不参与这个双方向 Work；单方向会使用该 Work 的合计 19 warps。这个算例由源码线程分配公式推得，不是 profiler 观察；它解释了为何 `threadPerBlock` 不能直接当成实际 copy worker 数，Simple 内部还会继续分角色。

Self-send 另走本地 `reduceCopy`，Host 要求匹配的 self-recv；同地址 self-send/recv 可直接跳过。零字节也不直接跳过 `runSend/runRecv`，代码的 do/while 至少执行一轮，以维持协议配合。缺少对端匹配、方向安排错误或不兼容的并发复用可能导致等待；这些边界不能用“P2P 就是一条 memcpy”概括。

## 7. 一次最小执行追踪

### 7.1 固定输入与分支条件

主例是 **4 进程、4 rank、每进程 1 GPU，单机直连 P2P，非 in-place FP32 Sum AllReduce**。每 rank 输入 16 个 FP32（64 B）：

$$
X_r[i]=100r+i+1,\quad r\in\{0,1,2,3\},\ i\in[0,16),
$$

$$
Y[i]=\sum_{r=0}^{3}X_r[i]=604+4i.
$$

例如 `Y[0]=1+101+201+301=604`，`Y[15]=16+116+216+316=664`。这组小整数在 FP32 内可精确表示，适合核对每次归约是否遗漏或重复贡献，不用浮点误差掩盖调度错误。

为了读清代码，设定实际走普通 Ring+Simple、单个活跃 channel 0，环顺序 `0→1→2→3→0`；无 symmetric/CE、无注册 direct buffer、无 Graph、无 P2P memcpy 模式、无 profiler progress，且参数预算足够容纳一份 Work/Batch。这些是静态追踪前提，不是对 64 B 的默认调优预测。**未给出“设置两个环境变量就保证满足全部前提”的运行承诺。**

### 7.2 应用与初始化：先把 rank 和 GPU 对上

下面是主例的应用侧阶段示意，不是完整错误处理/启动程序：

```cpp
// 每个进程：rank/localRank 与同一个 id 由应用启动层提供。
cudaSetDevice(localRank);
ncclCommInitRank(&comm, 4, id, rank);
// 在 stream 上准备 X_rank，分配独立的 Y_rank。
ncclAllReduce(X_rank, Y_rank, 16, ncclFloat32, ncclSum, comm, stream);
cudaEventRecord(done, stream);
// 需要 Host 读结果时等待 done；之后核对 Y_rank[i] == 604 + 4*i。
```

初始化过程按 §4.1 建 rank 信息、拓扑、逻辑 Ring、channel、设备 comm；如果连接延后，首次 AllReduce 准备阶段再补 Ring 连接。应用不能把 rank 编号直接等同于物理 GPU ordinal；这里用 localRank 选 GPU，环序则另作示例设定。

### 7.3 Host：一项请求怎样成为一份可执行计划

| 阶段 | 本例的具体状态/变化 | 所属边界 |
| --- | --- | --- |
| API | `func=AllReduce,count=16,type=Float32,op=Sum,send=Xr,recv=Yr` | `collectives.cc:168` 包装为 info |
| 收集 | `ncclTaskColl` 保存同一请求；`opHost/opDev` 确定 reduction | `collTaskAppend`，没有复制 64 B payload |
| Group 结束 | 单次 API 内部 Group 回到最外层，触发 `groupLaunch` | 每个 rank 独立持有自己的 comm/Task |
| 准备与选型 | 本例条件固定选择 Ring+Simple；明确实际 `nWarps` 应由选型逻辑写入 | 选路前仍须经过 symmetric/CE 的条件判断 |
| 连接与注册 | Ring 的 prev/next connector 可用；主例不启用注册 direct 路径 | `ncclCollPreconnect` / `ncclTasksRegAndEnqueue` |
| Work 构建 | buffer 地址、Sum 参数、`nWarps`、`oneNode=1` 等写入 `ncclDevWorkColl` | Work 是描述，不是 `Xr` 数据 |
| channel 分配 | `channelLo=channelHi=0,countLo=16,countMid=countHi=0` | 这是所选单 channel 条件下的实际分片表示 |
| Batch | `workType=Coll,funcId=AllReduce/Sum/Float32/Ring/Simple` 映射的 ID；一项 offset bit | 一个 Batch 引用一份 Work |
| Plan | `channelMask=1`，1 Batch、1 Work，普通参数预算允许 Args 内联 | `finishPlan` 决定 Work storage，非一律外部 FIFO |
| 提交 | `uploadWork` 把描述写进参数；`grid.x=1`，block 线程数取计划值 | 启动一次 NCCL kernel；不是每个 Ring 阶段各启动一次 |
| 返回与完成 | Host 提交返回；GPU 稍后执行；done event 位于同 stream 之后 | event 完成后本 rank 输出可由 Host 消费 |

单 Work 的常规结构加 Batch 能装入 kernel args 时，`finishPlan` 会把最初的 Fifo 类型提升为 Args，因此本例不人为绕到 Work FIFO 上。kernel 的整个参数上限在这份代码里由 `ncclMaxKernelArgsSize` 返回 4 KiB，实际预算还取 comm 配置的限制；这里假设该限制不排除本例。

### 7.4 Device：从 block 0 到四块数据

block 0 对应 `channelMask` 的第一个置位 bit，即 channel 0。启动阶段把 comm、channel 和首 Batch/Work 装进 shared state；`funcId` 找到实际 Ring+Simple `RunWorkColl`，进入 `runRing<float,FuncSum<float>,ProtoSimple<2,2>>`。`ProtoSimple<2,2>` 来自本版本 `ALLREDUCE_CHUNKSTEPS=4`、`ALLREDUCE_SLICESTEPS=2` 的比值与 step 参数。

`ncclCollCbdPart` 返回 `gridOffset=0,channelCount=16`。Simple 的初始 chunkCount 来自 Host 的 grain 描述；在这次极短尾部循环里，代码执行：

```cpp
if (remCount < loopCount)
  chunkCount = alignUp(divUp(remCount, nranks), 16 / sizeof(T));
```

依据：`all_reduce.h:39–40`。代入 `remCount=16,nranks=4,sizeof(float)=4`，得到 `chunkCount=alignUp(4,4)=4` 元素。因此本轮四块是 C0=`[0,4)`、C1=`[4,8)`、C2=`[8,12)`、C3=`[12,16)`，各 16 字节。**最终尾部 chunk 大小不等于 Host 的协议 grain 大小**；grain 组织描述与尾部有效数据范围属于不同约束。

### 7.5 按源码顺序追踪全部原语，而不是只画抽象环

设本例 `ringIx=rank`。每个 rank 在这一轮按如下顺序处理 chunk：

| 本地原语序号 | 实际原语 | rank 0 | rank 1 | rank 2 | rank 3 |
| --- | --- | --- | --- | --- | --- |
| 0 | `directSend` | C3 | C0 | C1 | C2 |
| 1 | `directRecvReduceDirectSend`，j=2 | C2 | C3 | C0 | C1 |
| 2 | 同上，j=3 | C1 | C2 | C3 | C0 |
| 3 | `directRecvReduceCopyDirectSend(...,true)` | C0 | C1 | C2 | C3 |
| 4 | `directRecvCopyDirectSend`，j=1 | C3 | C0 | C1 | C2 |
| 5 | 同上，j=2 | C2 | C3 | C0 | C1 |
| 6 | `directRecv` | C1 | C2 | C3 | C0 |

读表沿列向下读某个 rank；同一行只是逻辑阶段对照，**不是实际 GPU 全局 barrier 或 profiler 时间戳**。序号 3 的融合原语先完成最后一次归约，再把完整结果发送出去。之后其他 rank 只保存/转发完整结果，不再加本地 input。

![[Assets/NCCL-v2.30.7-Host-Device-08-ring-original.svg]]

图 8｜C0 的归约与分发，本库原创构造示例。依据：`all_reduce.h:14–92`；输入、原语顺序和完整结果见[数值追踪数据](../../Assets/NCCL-v2.30.7-Host-Device-ring-trace.json)。

先读上半部分 `rank1→rank2→rank3→rank0`：首元素从 101 变为 302、603、604。再读下半部分 `rank0→rank1→rank2→rank3`，完整 C0 四元素为 `[604,608,612,616]`。rank0 的本地 1 最后才加入 C0，因此结果所有者是 rank0；C1/C2/C3 的所有者依次为 rank1/2/3。这里的归属取决于给定 ringIx；其他拓扑环序不能直接套用 user rank 编号。

对于 C0 的完整数值链：

| 动作 | C0 当前四元素 | 为什么这样变化 |
| --- | --- | --- |
| rank1 初始发送 | `[101,102,103,104]` | 只取 rank1 input |
| rank2 收并加本地 | `[302,304,306,308]` | 加 `[201,202,203,204]` |
| rank3 收并加本地 | `[603,606,609,612]` | 加 `[301,302,303,304]` |
| rank0 最后归约并写出/发送 | `[604,608,612,616]` | 加 `[1,2,3,4]`，所有四 rank 贡献齐全 |
| rank1、rank2、rank3 依次保存 | 均为 `[604,608,612,616]` | AllGather 只传播完整结果 |

Ring 的 textbook 传输轮数是 `2*(nRanks-1)=6`，而上表每 rank 的原语调用数是 `1+2+1+2+1=7`：前 6 个原语都有发送，最后一个只接收；第 4 个原语（序号 3）跨越 ReduceScatter/AllGather 的语义边界。因此“6 步”和“7 次原语调用”并不冲突。它们也都不是 Simple 内部 head/tail 的 step 数；一个算法原语还可以包含多个 slice/credit step。

每 rank 的逻辑发送 payload 为 `6*16=96 B`，接收同为 96 B，等于 `2*(4-1)/4 * 64 B`。这是构造 Ring 的算法账本，**不含 flag、对齐、空 slice、事务粒度、协议计数和控制流量，不能直接当成 NVLink 计数器或实测总字节数**。

### 7.6 模型核验到哪一层

[绘图与构造模型源文件](../../Assets/NCCL-v2.30.7-Host-Device-diagrams.py) 的 `ring_trace` 按上述原语顺序建立每 rank 的上一条消息，逐阶段验证 incoming chunk ID、累计各 rank 输入，并检查最终四个输出都等于 `[604,608,…,664]`。模型真实在 CPU 上运行并通过断言。

它验证“本文 chunk 顺序和数字是否自洽”，不验证 CUDA 线程同步、硬件内存可见性、实际 API 匹配、协议 step、进展或性能；不能把这个结果写成“NCCL AllReduce 已在四卡运行通过”。

### 7.7 对照 case：rank0 向 rank1 发 16 个 FP32

保留四 rank 的初始化环境，但本轮只有 rank0/1 参与点对点通信，rank2/3 没有数据任务。以该连接没有可用 LL buffer 为分支前提，追踪未注册 Simple 路径；并非声称 64 B 默认会选 Simple。

```cpp
// 各进程的本地代码示意：buffer 已准备，stream 与本进程 GPU 匹配。
ncclGroupStart();
if (rank == 0) ncclSend(X0, 16, ncclFloat32, 1, comm, stream);
if (rank == 1) ncclRecv(Y1, 16, ncclFloat32, 0, comm, stream);
ncclGroupEnd();
// rank1 在本地 stream 完成后，Y1 应等于 X0；没有求和。
```

![[Assets/NCCL-v2.30.7-Host-Device-09-p2p-original.svg]]

图 9｜Send/Recv 两端的独立计划与协议配合，本库原创源码示意。依据：`collectives.cc:273,295`、`enqueue.cc:2615,866,1130`、`sendrecv.h:13–197`。图中 LL 不可用、Simple 与单方向单 channel 是示例前提/该前提下的小消息分段结果，不是默认配置实测。

先沿两列分别向下读 Host 队列与 Work，再看底部数据/tail 和反向 head 的协议关系。两个 Host 不交换 Task 指针；他们各自发射本地 GPU 的 kernel，通信在连接缓冲与进度状态上配合。图没有画多个 peer、双向 Work 或并行 Batch，不能据此理解为 SendRecv 永远每次只启动一对线程组。

逐层落实：

1. rank0 的 Task 放进 `peers[1].sendQueue`；rank1 的 Task 放进 `peers[0].recvQueue`。Task 保留 datatype/count，但执行字节数是 `16*4=64`。
2. 首次使用需要的 connector 1 会被标记并 preconnect。按 `p2pSchedule` 找到对应 round；它的另一个方向 peer 可不同，缺失方向只是不生成工作，并不把 peer 字段随意写成 -1。
3. 本例每方向分到一个 channel，rank0 Work 的 `nSendChannels=1,nRecvChannels=0`；rank1 相反。`channelBase` 取实际 round 的映射结果，**不强行指定它是 channel 0**。
4. `finishPlan/uploadWork/ncclLaunchKernel` 与普通 kernel 框架复用；设备特化是 SendRecv，类型按字节执行。`ncclP2pPartBounds(1,0,64)` 得 `[0,64)`，没有字节重排或 FP32 归约。
5. rank0 调 `runSend<ProtoSimple<1,1>>`，rank1 调对应 runRecv；普通 FIFO 路径分别搬运数据、发布 tail、接收并写 Y1、返还 head。数据是 `[1,…,16]`，输出不是 `[604,…,664]`。
6. rank1 的后续消费由其本地 stream 完成关系保障。rank0 的 Host API 返回不能代替 rank1 的输出完成通知；如果应用要跨进程协调 Host 消费，还要建立相应应用层同步。

如果把这个例子改成双向交换，同一个 rank 的一份 Work 可以同时发送给某 peer、从另一个 peer 接收，SendRecv 再分 warp 推进；两端必须给出兼容的调用次序与匹配。对于需要同时推进的多项 P2P，Group 用于收集并发需求，不能把任意两个独立 API 返回当作对端匹配完成证据。

## 8. 正确性、完成语义与性能影响

### 8.1 四种“完成”与 comm 生命周期

![[Assets/NCCL-v2.30.7-Host-Device-10-completion-original.svg]]

图 10｜API、Host Plan、Work 描述与用户数据的完成边界，本库原创源码示意。依据：`enqueue.cc:1216,1436–1525,1853–1958`、`init.cc:2731–2914,3025`。横向排列只表示依赖主题，不按真实延迟比例绘制。

从上到下看四行：API 已提交、Host 描述可回收、Work 描述可复用、用户数据可消费，分别有各自条件。尤其第 2 行不能当成第 4 行的 GPU 完成证明。底部把 comm 的 finalize/destroy/abort 拉出，说明它还要处理跨多轮和共享资源的生命周期。

`hostStreamPlanTask` 推送 Proxy ops、启动其进展后，就可把非 persistent Plan 的 reclaimer 放入 Host callbackQueue；`reclaimPlan` 归还 Task、Proxy 描述与 Plan，处理其 cleanupQueue。普通 kernelArgs 还涉及 Group 的 scoped memory 管理，不能把所有 Host 内存都说成由这一个函数释放。这段代码注释明确允许并发回收。CUDA launch 参数的传递规则和 Proxy 自身持有的运行状态，使它不需要等待所有用户 payload 都完成才释放同一份 Host Plan。

Work FIFO 复用则走另一条控制链：`uploadWork` 用 produced 水位放描述，`waitWorkFifoAvailable` 检查空间；`ncclLaunchFinish` 在 launchStream 上记录 finishedEvent，并按阈值安排 event callback，事件实际完成后更新 `workFifoConsumed`。本版本不能仅凭 `ncclDevChannel` 中还有 `workFifoDone` 字段，就杜撰“当前 Device 每读完一项就用它通知 Host 立即复用”的主线。

用户数据的完成以 kernel 和 stream 依赖为准。本文非 Graph 路径的 launchStream 是 planner stream 列表的第一个用户 stream；`ncclLaunchPrepare` 把其他用户 stream 的前序工作汇入，`ncclLaunchFinish` 再把结果依赖分发回其他用户 stream，并推进内部 strong stream。**内部 deviceStream 的存在不意味着普通 kernel 永远发射在那个内部 stream 上。** 本例仅一条用户 stream，完成事件排在其后即可判断本 rank 的操作完成。

comm 级释放见 `ncclCommFinalize` / `ncclCommDestroy` / `ncclCommAbort`：它们协调未完成工作、内部异步 job、连接与共享资源回收；abort 是请求终止和清理，不表示未完成的输出仍然有效。本文只分析这些入口的职责，不宣称所有错误路径均被注入测试。

### 8.2 几类正确性约束及其源码落点

| 约束 | 为什么需要 | 关键定位/边界 |
| --- | --- | --- |
| collective 次序、类型、大小和 reduction 必须兼容 | 各 rank 以相容计划/数据解释参与同一通信 | `ncclEnqueueCheck`/Group 检查；普通参数检查不等于所有跨 rank 错误都能提前发现 |
| Send/Recv 必须在对端匹配并可推进 | 一端等待数据/credit 时，对端需要实际发起对应操作 | peer Queue、schedule round、SendRecv；self-send 无配对会报无效使用 |
| slot 复用前必须有消费 credit | 数据就绪与旧读取结束是两件事 | `waitPeer` / `postPeer` 的 head/tail；与 Work FIFO 分开 |
| barrier 参与集合和 group ID 正确 | 同 CTA 内多个 Work/方向不能交叉使用同一 barrier 状态 | `sendrecv.h` group 计算、`prims_simple.h` barrier/subBarrier |
| direct 地址与注册能力匹配 | 普通 pointer、IPC 映射、window、NIC 注册不能互换 | `regUsed`、send/recvIpcReg、ptrExchange、`setDataPtrs` |
| 输入/输出生命周期覆盖异步访问 | API 返回后 GPU 仍可能访问用户缓冲 | 同 stream 顺序、event、同步；Host Plan 回收不能替代 |
| abort 时停止无效工作并清理 | 避免持续 polling 与资源泄漏扩大 | `checkAbort`、groupCleanup、comm abort 入口；不承诺透明重试 |

### 8.3 性能成本落在哪些层

初次调用可能包含连接和注册；稳态 Host 成本包含任务组织、模型选型与计划构建；CUDA launch 和 Batch/Work 加载构成设备启动固定成本；数据期成本来自有效 payload、协议开销、copy/reduction、同步等待和资源争用。一个慢时间要先定位它包含哪些阶段。

channel 增加可能提升并行度，也增加 CTA、描述/缓冲与资源竞争；LL 的编码、LL128 的 flag/寄存器组织、Simple 的大块流水有不同开销；direct/注册模式可能省搬运，也增加准备成本。`trafficBytes` 是调度估算，`ncclTopoGetAlgoTime` 是模型估算；它们不是链路计数器或本轮实测。本文的 96 B 是算法 payload 推导，不能和这两个 Host 估算字段或硬件事务字节混为同一账本。

主例刻意很小且指定 Ring+Simple，只为追踪机制，不是性能建议。若要验证性能，先从真实日志/选型信息确定算法、协议、实际 channel、注册和 transport，再分别测冷启动与稳态、Host 提交与 GPU 完成，并保留每 rank 配置与结果。没有这一步，不从源码图推导“这台硬件可以达到多少 GB/s”。

## 9. 验证、版本差异与关联

### 9.1 本次验证矩阵

| 行为判断 | 原始定位 | 证据身份 | 已核验范围/限制 |
| --- | --- | --- | --- |
| 基线为官方 2.30.7-1/73cf1122 | 官方 tag API 与 45 文件清单 | 在线身份/文本核对 | 45 文件一致；非全树审计 |
| collective/P2P 共用框架但分任务与执行器 | `enqueue.cc:2615,2690,3014,1568`；`common.h`、`sendrecv.h` | 源码核对 | 普通路径与指定例外，不泛化到所有 RMA/CE |
| 部分集合 API 展开 P2P | `enqueue.cc:3079–3116` 附近 | 源码核对 | AllToAll/Gather/Scatter 的 kernel-based 分支；能力分流仍需先判 |
| P2P 模板标签不锁定方向协议 | `sendrecv.h:13,180–197`；`enqueue.cc:932` | 源码核对 | 此实现内部 LL/Simple，没有 LL128 方向分支 |
| kernel 符号不等于实际 Work 的协议 | `generate.py:157–175`；`common.h:413–419` | 源码核对 | 代表 kernel 与函数表分派；没有实际 profiler trace |
| 4 rank Ring 数字与 chunk 次序自洽 | `all_reduce.h:14–92`；ring-trace.json | 源码 + CPU 构造模型 | 四个输出逐元素正确；没有验证设备协议/实际 NCCL |
| Host Plan 回收与 GPU 完成分离 | `enqueue.cc:1436–1525,1876` | 源码核对 | 非 Graph 主线；Graph 持久计划只说明边界 |
| 图文显示清晰与内容一致 | 本文 10 SVG、PNG 预览与 Markdown 转 HTML | 浏览器渲染检查 | 见下节实际显示检查范围；不是 Obsidian 全环境兼容认证 |

### 9.2 图表资源与显示方式

十张图均为**本库原创示意**，由本节固定源码阅读与构造示例生成，不是 NVIDIA 官方原图，也不是性能采样。可编辑来源是[绘图源文件](../../Assets/NCCL-v2.30.7-Host-Device-diagrams.py)，静态数值数据是[Ring 追踪 JSON](../../Assets/NCCL-v2.30.7-Host-Device-ring-trace.json)。每张 SVG 有同名 `-preview.png`，例如[总览静态预览](../../Assets/NCCL-v2.30.7-Host-Device-01-overview-preview.png)，用于无法显示 SVG 的阅读器。

正文使用 Obsidian 的 `![[Assets/...]]` 引图。另提供[可移植 HTML 阅读版](../../Assets/NCCL-v2.30.7-Host-Device-reader.html)，通过同目录相对路径加载 SVG，图可单独打开；移动时须保留 `Assets/` 内配套资源与知识库目录关系。HTML 是同一正文的派生阅读视图，不是第二份技术证据，也没有交互状态或实验功能。

本次显示验收覆盖浏览器渲染的十张 SVG/PNG、整篇正文的标题/表格/代码/公式与图注，检查中文字体、连线、裁切、数值和相对资源；未在 Obsidian 内逐页操作。后续若修改正文，HTML 阅读版也需重新生成，技术正文以本 Markdown 为准。

### 9.3 版本与分支变化会影响哪里

本文的 SendRecv 调度、640 线程上限、Work 布局、Args 预算、代表 kernel 选择、symmetric/CE/RMA 分流均绑定到本 commit。旧 NCCL 的 `ncclWorkElem`/旧 enqueue 讲解或新的 kernel 架构不能逐字段套入。跨节点 transport、GIN 后端、Graph 捕获/重放、CE 及 NVLS/symmetric 算法内部值得分别分析，但本文没有把它们未展开的内容写成已完成实验。

如果换成 NVLS，算法邻接、归约载体和部分协议状态都会变化，不能只把主例“Ring”三个字替换成 NVLS；如果进入 symmetric，Work 参数和调度器会改变；如果走 SendRecv，即使 launch 符号中出现 Ring/Simple，也要重新看双方向字段与执行器分支。

### 9.4 关联入口与阅读自检

- 对象打包与 Group：[[wiki/concepts/通信/NCCL Group 与 Kernel Planner]]、[[output/技术报告/NCCL-Group-Planner源码分析-从API到Kernel执行计划]]。
- 全栈主卡：[[wiki/concepts/通信/NCCL AllReduce 源码执行链]]；算法入口：[[wiki/concepts/通信/NCCL 算法与协议]]、[[wiki/concepts/通信/Ring AllReduce]]。
- GPU 对端寻址与同步：[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]、[[wiki/concepts/通信/NCCL Device API]]、[[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]。
- 编译链：[[output/技术报告/CUDA-RDC与Unity编译流程说明]]；历史 8 卡流程：[[output/技术报告/单机8卡-AllReduce-从Host到Device完整流程]]，阅读时保留其版本和实验边界。
- 唯一任务入口：[[任务管理]] 的 K09/K10 与本篇静态分析子任务；文档产出不代替硬件执行或人工掌握验收。

自检时尝试回答：为什么 P2P 的 SIMPLE 模板标签不代表一定用 Simple？为什么 `channelMask=0b0101` 的 block1 读 channel2？C0 的首元素为什么从 rank1 的 101 出发却在 rank0 形成 604？为什么第 3 号融合原语不是一个额外 kernel？为什么 `reclaimPlan` 已执行仍不能释放用户输入？能把这些问题分别指回字段、代码和完成条件，才说明已经把层次连接起来。
