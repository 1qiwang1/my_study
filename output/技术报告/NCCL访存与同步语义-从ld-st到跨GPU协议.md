---
title: NCCL 访存与同步语义：从 ld/st 到跨 GPU 协议
doc_type: technical-report
subtype: mechanism
directions: [CUDA算子开发]
tags: [AI-Infra, NCCL, CUDA, PTX, 内存序, P2P, 同步]
status: active
provenance: original
source_version: "NCCL v2.30.7-1 / 73cf112295c33aee2b895f329f592f2a9b4b0f97; PTX ISA 9.4; CUDA Programming Guide 13.4.2 在线页"
last_verified: 2026-10-27
sources:
  - https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97
  - https://docs.nvidia.com/cuda/parallel-thread-execution/
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html
  - https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
  - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/memory-sync-domains.html
  - https://docs.nvidia.com/cuda/inline-ptx-assembly/
---

# NCCL 访存与同步语义：从 ld/st 到跨 GPU 协议

## 1. 核心答案与学习目标

理解 NCCL 的访存，先把六件事分开：**地址决定访问哪里，地址空间决定对象类别，内存序决定跨线程因果关系，scope 决定保证覆盖谁，cache/proxy 决定访问机制，协议决定何时可读及何时可复用。** 它们相互约束，但没有一个后缀能包办全部问题。

例如 `ld.acquire.sys.global.u64` 的意思是“按 acquire 语义、system scope，从 global 地址读 64 bit”；它是否访问对端显存，要继续看地址映射。`sys` 不表示“向所有 GPU 广播”，`global` 不表示“所有 GPU 的内存”，acquire 也不表示“等待所有写入完成”。依据：[PTX ld][P-ld]、[Scope][P-scope]。

读完应能回答：

1. GPU0 写 GPU1 内存时，哪些是远程访问，GPU1 在哪里轮询？
2. 为什么 `relaxed` 可以用于原子计数，却不能单独发布独立的普通 payload？
3. acquire/release 配对还需要哪些地址、作用域、平台和生命周期条件？
4. 为什么 NCCL 有些地方用 volatile、有些用 relaxed，还有些用 fence + relaxed？
5. 为什么 LL/LL128 不能直接翻译成一段普通 C++ flag 程序？
6. 什么时候需要检查异步复制、proxy、同步域、ACK、调度进展，而不是继续加 fence？

推荐顺序：先读 §3 的六个维度，再读 §4 的发布/消费，接着用 §6 走完整例子，最后进入 §5 的真实 NCCL。已有基础见 [[output/技术报告/CUDA内存序与缓冲复用-从发布消费到Epoch]]；本篇补齐指令解释、NCCL 对照与特殊边界。

## 2. 背景、基线与证据范围

### 2.1 朴素程序为什么不够

初始 `payload=0, ready=0`，生产者写 `payload=42; ready=1;`，消费者轮询 `ready` 后读 `payload`。源代码看起来有顺序，但跨线程需要合法的同步关系；如果 ready 和 payload 都是并发访问的普通 C++ 对象，程序还可能有数据竞争，不能仅解释成“缓存偶尔没更新”。即使 ready 改成 relaxed 原子，仍没有自动把另一个地址上的 payload 发布出去。[CUDA C++ Memory Model §5.7.3–5.7.5][G-model]

另一类程序把数据和代际标志一起编码进通信 line，每次轮询同时读取二者。它的正确性问题包括传输粒度、配对字段、重新读取和安全复用。NCCL LL 属于这条分析路线，不能仅凭“没有 acquire”就判错，也不能凭“用了向量指令”就判定整体原子。

### 2.2 本次实际核验

| 项目 | 实际范围与限制 |
| --- | --- |
| NCCL | 官方 tag `v2.30.7-1`，commit `73cf112295c33aee2b895f329f592f2a9b4b0f97` |
| 本地目录 | `C:\Users\weicheng\Downloads\nccl-2.30.7-1`；本次涉及的 17 个文件与官方 commit 对照，忽略 CRLF 后均一致 |
| 规范 | 2026-10-27 读取 PTX ISA 9.4、CUDA Programming Guide 13.4.2 在线页及 Inline PTX 文档；规范比旧源码的新特性不自动算成 NCCL 已使用 |
| 范围 | 单 GPU / 单机多 GPU 的 SM load/store、传统协议、symmetric / Device API 的相关实现；host 与网络只讲必要边界 |
| 证据身份 | 规范核对、固定版本源码核对、条件化推导、构造例子；没有 CUDA 编译、SASS 检查、GPU 实测或全协议形式化证明 |
| 不执行 | 不访问远程实验环境，不恢复 D1–D4，不启动跨节点研究或性能测量 |

可复查清单：[源码与规范基线](../../Assets/NCCL-v2.30.7-ldst-source-baseline.json)。清单只证明列出的文件身份；不证明整个目录完全一致，也不证明某台机器实际选择了这些分支。

### 2.3 问题、分析主线与图表

| 要解决的问题 | 分析主线 | 图表 |
| --- | --- | --- |
| 后缀混在一起怎么读？ | 六个维度分别判断 | 图1 + 指令表 |
| scope 与本地/对端有何关系？ | 参与线程集合 vs 地址映射 | 图2、图3 |
| 数据何时可读、何时可覆盖？ | 发布链与回收链 | 图4 + 双 GPU 逐代账本 |
| NCCL 为何有多套实现？ | 独立通知、内嵌标志和平台约束 | 图5 + 文件/符号证据表 |

## 3. 总体机制地图：先读懂一条指令

![[Assets/NCCL-v2.30.7-ldst-01-axes-original.svg]]

图1｜本库原创语义示意，依据 [PTX Memory Consistency Model][P-model] 和 [ld/st 定义][P-ld]。先看顶部完整指令，再按六个框检查不同维度；底部强调指令之外还有协议。图中框是本篇的分析方法，不是官方模块划分；没有表示访问延迟。

### 3.1 地址空间、本地显存与对端显存

**CTA = Cooperative Thread Array，对应 CUDA thread block。** PTX state space 是地址空间类别，local/remote 在通信语境里通常是相对发起 GPU 的物理归属。两套分类不能混用。[PTX state spaces][P-space]

| 名称 | 精确含义 | 具体例子 | 限制/易错点 |
| --- | --- | --- | --- |
| `.global` | global state space；多个线程可访问的相应对象 | GPU0 的 input；已映射 GPU1 buffer；合法的 host-mapped 地址 | 不能只凭 `.global` 判断物理归属、P2P 路径或 L2 命中 |
| `.shared` / `.shared::cta` | CTA 的 shared memory；省略子限定时默认 `::cta` | block 内 tile 经 `__syncthreads()` 交接 | 扩大 scope 不会让 CPU/GPU1 获得 shared memory 访问权 |
| `.shared::cluster` | cluster shared 地址访问形式，用于同 cluster 的分布式 shared memory | CTA0 访问同 cluster 中 CTA1 的 shared 对象 | 需支持的架构、正确映射和对象生命周期；不是跨 GPU shared memory |
| `.local` | 每线程私有 local state space | 寄存器溢出、某些线程私有数组 | “私有”是可访问性；实现可能使用设备内存，不等于在本卡的全部显存 |
| `.const` / `.param` | 常量 / 参数空间 | kernel 参数读取 | 不是通信 inbox；不能任意 store 到 const |
| generic address | 没显式指定 state space 时，按 generic 寻址规则解析 | Device API 中省略 `.global` 的合法 global 指针 | generic 不是 `.global` 的同义词；显式 state-space 指令需要对应地址表示 |

构造例：GPU1 分配接收区 `B`，GPU0 导入/映射后得到本进程可访问的 `peerB`。GPU0 对 `peerB` 的 global store 是远程写；GPU1 对自己的 `B` 的 global load 是本地读。二者可引用同一物理内存，但不要求不同进程中的指针数字相等。

UVA 提供统一虚拟寻址体系，**不自动授予 peer access**。IPC 交换可导入的 allocation handle，VMM 显式组织保留/映射/访问权限；哪条链路实际成立需要检查分配与拓扑。NCCL Device API 的 `ncclSymPtr` 包含 window/offset，`localPtr()`、`lsaPtr(peer)`、`multimemPtr()` 返回不同用途的地址，具体包装见 [ptr__funcs.h:94–127][C-ptr]；不是给任意指针换个名字就能跨卡。

![[Assets/NCCL-v2.30.7-ldst-03-peer-original.svg]]

图3｜本库原创推送式 P2P 地址与发布图，结合 [P2P transport][C-p2p]、[Device API pointer][C-ptr] 与 CUDA 消息传递规则。按 ①→④ 看：本地 input、远程 payload 写、ready 发布、接收方本地轮询。下方给出拉取变体，提醒重新核对归属。图没有把到达某级 cache、写回 HBM 或消费完成画成同一事件。

### 3.2 scope：范围覆盖谁，不决定数据放哪里

![[Assets/NCCL-v2.30.7-ldst-02-scopes-original.svg]]

图2｜本库原创线程集合图，依据 [PTX Scope][P-scope]、[CUDA scope relations][G-model]。由内向外读 CTA→cluster→GPU→system；右侧 GPU1/CPU 用来检查 sys 范围。虚线只表示已建立映射时的 peer 地址访问，不表示小 scope 自动获得跨 GPU 同步。CUDA C++ device scope 还要求同同步域，见 §7.3。

| scope | 覆盖的参与者 | 正例 | 反例与限制 |
| --- | --- | --- | --- |
| `.cta` | 发起线程所在 CTA 的线程 | block 内 producer/consumer 用同一 shared/global flag 同步 | 同 GPU 上 CTA0 与 CTA1 不在彼此 cta scope 内；同一个 SM 上也不改变这一点 |
| `.cluster` | 同一 thread-block cluster 的线程 | 显式形成同一 cluster 的 CTA0/CTA1，使用合法 cluster-scope 同步 | 两个普通 blocks 不因相邻编号就处于同 cluster；相关指令要求 `sm_90+`，需合法 cluster 配置 |
| `.gpu` | PTX 当前程序中同一 compute device 的相关线程；CUDA C++ device scope 另受同步域约束 | 同 GPU、同同步域的两个 CTA，通过 device-scope 原子 flag 发布/消费 | 无法直接覆盖另一块 GPU；也不是每次访问都必须打到 GPU L2 的指令提示 |
| `.sys` | 当前程序中相关 GPU grids 与 host 线程 | GPU0 与 GPU1、GPU 与 CPU 之间在平台允许的原子对象上同步 | 不赋予任意远端地址访问权，不覆盖任意网络主机，不保证任意 host 分配上的原子性 |

**双方都要检查。** CTA0 `st.release.cta`，CTA1 `ld.acquire.gpu`，即使消费者范围更大，生产者仍没覆盖消费者。反过来，双方不同 scope 并非必然错：同一 CTA 内一侧 cta、另一侧 gpu，范围可能相互覆盖；还须检查同一对象、proxy、内存序与平台条件。PTX 更精确的关系叫 **morally strong**：对不同线程的相关操作，要检查双方为 strong、scope 相互覆盖、相同 proxy，以及内存操作的完全重叠等条件。[PTX §8.7][P-strong]

warp 是执行/协作单位，**不是这组 PTX 内存 scope 之一**。`__syncwarp(mask)` 是被指定 lanes 的同步工具；不能由 mask 推出某个 `.warp` 内存序后缀。CUDA C++ `cuda::thread_scope_block/device/system` 对应常见层次，但不要臆造所有版本都有 `cuda::thread_scope_cluster`：本次核对的 §5.7 枚举没有该项；较新的 `__nv_atomic_*` 内建接口提供 `__NV_THREAD_SCOPE_CLUSTER`，使用时另查 Toolkit 与架构要求。[CUDA language extensions][G-ext]

PTX 的 **strong operation 是内存模型分类，不是“最强内存序”**：relaxed 也属于 strong。它与 weak 的区别不能简化为“一个快、一个慢”；还要在相互作用时检查 morally strong 条件。类似地，`memory_order_relaxed` 中的 relaxed 不表示访问被取消或计数更新可以随意丢失。

`.cluster` 在这里用于补齐规范层次和使用限制；本次列出的 NCCL 访存例子不据此宣称已采用 cluster-scope 通信。规范支持一种 scope、源码定义一个包装、最终运行实际使用它，是三种不同证据。

### 3.3 拆解真实指令与合法组合

以 `ld.acquire.sys.global.u64 r, [p]` 为例：`ld` 是读；`acquire` 是接收发布的内存序；`sys` 是参与者范围；`global` 是地址空间；`u64` 是 64 bit 数据类型；`p` 的映射决定物理目标。`st.release.sys.global.u32 [p], r` 是相应的 store 形式，而不是把 load 的后缀原封不动换过去。

| 形式 | 解读与用途 | 具体例子 | 限制 |
| --- | --- | --- | --- |
| `ld.global.u32` / `st.global.u32` | 对这里的普通 ld/st，未指定内存语义时默认 `.weak` | 有合法 barrier/发布链保护的 payload | 默认 weak 不等于 relaxed；其跨线程可见性依赖其他同步 |
| `ld.relaxed.gpu.global.u64` | strong load，gpu scope，无 acquire 顺序 | 单纯观察同卡原子状态值 | 不能由读到计数推导另一个地址的普通 payload 已发布 |
| `ld.acquire.sys.global.u64` | 以 sys scope 接收匹配发布 | 等待跨卡 ready 后读 payload | 要观察对应发布；不强制本次 load 返回目标值，不代替循环等待 |
| `st.relaxed.sys.global.u64` | sys scope 的 relaxed store | release fence 后更新通知值 | 单独使用时没有发布此前独立 payload 的 release 边 |
| `st.release.sys.global.u64` | 把此前满足依赖的操作接入发布 | producer 更新 ready | 不等待对方实际消费，不纳入未同步的其他 worker 写入 |
| `ld/st.volatile.global.v2.u64` | PTX volatile，向量形式 | `op128.h` 的 `load128/store128` | 不等于 acquire/release，不意味着 16 B 整体原子 |
| `ld.global.cg...` / `st.global.cs...` | cache operator | 合法只读数据或已同步数据的访问策略 | 不能当发布/消费保证；具体组合看对应指令语法 |
| `multimem.ld_reduce...` / `multimem.st...` | 访问多映射地址并归约/存储 | NVLS / Multimem 数据路径 | 对 multimem 地址使用普通非 multimem 指令，规范定义为未定义行为；实验性特例见 §7.1 |

基础语法限制：load 的内存序可选 relaxed/acquire；store 可选 relaxed/release；atomic RMW 则可按指令选择 acquire、release 或同时包含两者的 acq_rel。因此不要写 `ld.release`、`st.acquire` 或 `st.acq_rel`。`weak/volatile/relaxed/acquire` 对 load 互斥，store 有相应的 release 版本。对这里的普通 ld/st，relaxed/acquire/release 适用于规范允许的 global/shared 或对应 generic 地址；不能把 `.cta` 当作 `.shared` 的替代写法。[PTX ld][P-ld]、[st][P-st]、[atom][P-atom]

同样不要拼 `ld.acquire.sys.global.cg`：经典 `.cop` cache operator 不允许与这类有内存序的 ld 组合。新规范另有某些合法 eviction/cache hint 形式，不能把“不允许 `.cg`”推广成“所有缓存相关 qualifier 一概禁止”。指令、数据类型、宽度、SM/PTX 版本都要逐项查。

### 3.4 四种经常被混称为 volatile 的东西

| 写法 | 作用层次 | 例子 | 不能据此保证什么 |
| --- | --- | --- | --- |
| CUDA C++ `volatile T*` | 语言/编译器的 volatile 访问规则 | 轮询状态时产生相应访问 | 不是 C++ 原子对象，不建立 C++ release/acquire，不是通用“绕 L1”承诺 |
| PTX `ld/st.volatile` | PTX 指令语义 | `ld.volatile.global.u64` | 不是 acquire/release，也不是固定数量 MMIO 总线事务 |
| `asm volatile("...")` | 约束编译器对 inline asm 的优化/移动 | 防止 asm 被当成无用计算删除或移动 | 不改变字符串内 `ld.global` 的 weak 语义，不自动插入 GPU fence |
| inline asm `"memory"` clobber | 告知编译器 asm 可能读写未列出的内存 | payload 操作不能凭错误假设跨越 asm 优化 | 不生成硬件缓存刷新，不代替跨 SM/GPU 同步 |

PTX 9.4 §8.4.2 将 volatile 内存操作描述为 **system-scope relaxed 加额外实现约束**；保持 volatile 指令执行数量、限制 volatile 指令相互重排，不等于内存事务不合并，也不保证操作完成顺序等于指令顺序。因而“PTX volatile 完全没有内存模型语义”也不准确。应分别谈语言层是否为 atomic，以及 PTX 层的 strong/relaxed 关系。[PTX volatile][P-volatile]、[Inline PTX optimization][G-inline]

正例：源码里 `asm volatile("ld.relaxed.sys..." ... : "memory")` 同时包含编译器约束与 PTX relaxed 语义，两层职责各自存在。反例：把 asm 字符串里的 `ld.relaxed` 改成 `ld.global`，保留外层 `volatile` 和 clobber，不能声称 GPU 语义相同。

MMIO/doorbell 又是另一类对象。设备寄存器可能把每次读写当作有副作用的命令；普通 volatile 允许的事务行为未必适用。PTX 提供 `.mmio` 的相关约束，具体副作用由设备定义；本篇不把任意对端显存当 MMIO，也不审计 NIC doorbell。[PTX MMIO][P-mmio]

### 3.5 缓存策略、可见性与原子性分别是什么

缓存一致性关注同一内存位置的值如何被观察；内存序关注不同操作间允许的顺序；原子性关注访问是否可能与另一访问撕裂/交错；可见性应说明“对哪个观察者，在什么同步条件下可见”。四者没有简单等号。

| 限定/路径 | 直觉与具体例子 | 限制 |
| --- | --- | --- |
| load `.ca` | 允许在相应各级缓存；同一只读表复用 | 不发布 ready；不保证某次一定命中 L1 |
| load/store `.cg` | 在 global 层级缓存，避免相应 L1 路径；可用于不需 L1 复用的数据 | 绕过某级缓存不提供 acquire/release |
| `.cs` | streaming / 较早驱逐的缓存策略；一次性大段数据 | 不等于“完全不缓存”或“没有顺序” |
| load `.lu` | last-use 提示；例如最后一次使用的数据 | 性能提示，不是对象生命周期回收协议 |
| load `.cv` | 对规范所述 global system-memory 地址，丢弃匹配 L2 line 并重新取数 | 不等于让整张卡所有显存缓存失效，不能泛化为任意 peer 数据的 acquire |
| store `.wb` / `.wt` | write-back / 对所述 system memory 的 write-through 策略 | `.wt` 不等于所有远端写已被应用层接收；不要当 HBM 持久化或 ACK |
| `ld.global.nc` / `__ldg` 类只读路径 | kernel 期间不被修改的只读数据 | PTX 普通内存一致性模型不覆盖 `ld.global.nc`；不拿它轮询并发更新 flag |
| `__ldcs` / `__stcs` 等 intrinsic | 在相应工具链中请求 streaming 等访问策略 | intrinsic、生成 PTX 与最终 SASS 需要分层核对；本轮未编译 |

依据：[PTX cache operators][P-cache]、[ld.global.nc][P-nc]、[CUDA cache intrinsics][G-ext]。NCCL 使用哪种形式见 §5；表内背景项不代表每项都在本次 17 个文件中出现。

`ld.global` 是地址空间意义的“从全局内存读”，不等于“每次读 HBM”。L2 命中、HBM 回填、P2P 路由属于动态硬件路径。不能从 `.sys`、release 或源码注释推断实测 L2 命中率，也不应把可见性讲成“必须先落 HBM”。

**宽度的反例：** `ld.volatile.global.v2.u64` 一条指令读 16 B，但 PTX 对向量访存按各 scalar 元素的操作建模，不赋予整个向量统一的原子快照。两个 u64 可在规范允许的条件下来自不同更新阶段。它更不等于一个 atomic RMW。显式 128-bit atomic 指令/API 有各自的类型、架构和对齐规则，不能倒推普通向量 load/store 也具备相同保证。[PTX vector data types §8.2.4][P-vector]

## 4. 关键过程：内存序、发布与同步

### 4.1 每一种内存序都用例子解释

下面均为**构造例子**。先假设对象已正确初始化、存活且对齐，访问方式合法，scope 相互覆盖，flag 的原子性满足平台条件，执行布局有合理进展；这些条件不是内存序自动提供的。

| 语义 | 正例与得到的保证 | 改变条件后的反例/限制 |
| --- | --- | --- |
| weak / 普通 ld/st | block 中线程0写 shared tile，全部参与者完成合法 barrier 后线程1读；同步由 barrier 提供 | 删除 barrier，仅因代码在源文件里先写后读，不能推出跨线程顺序；PTX weak 不等于 C++ relaxed atomic |
| relaxed | 多线程对一个合法原子计数器 `fetch_add(1, relaxed)`，用于独立统计已执行次数；RMW 仍有原子更新语义 | 看到 count 到 N，不自动说明 N 份普通 payload 已发布给观察者 |
| release | P 写 payload=42，再 `ready.store(1, release)`；为匹配 acquire 提供发布端 | 把 ready=1 放到 payload 写之前，或 payload 来自尚未同步的其他线程，发布依据不成立 |
| acquire | C 循环 `ready.load(acquire)`，在观察到相应 release 值后读取 payload | 一次 acquire 返回0不表示已经收到发布；读到旧代 ready 不能证明新代 payload |
| acq_rel | 两个 CTA leader 先各自汇聚本 CTA 数据，再对同一 counter 做 `fetch_add(1, acq_rel)`；后完成者能沿 RMW 观察链承接先前发布 | relaxed RMW 虽可把数加到2，却没有本例所需 acquire 边；计数器复位和 CTA 汇聚仍要另证 |
| seq_cst | 合法同范围的两个原子 x/y：P 写 x=1、再读 y；Q 写 y=1、再读 x；均用 seq_cst，不能双方都读到0 | 换成只有 release store + acquire load，若两次 load 都读初值，就没有对应的发布观察边；seq_cst 也不让所有线程在同一时刻会合 |

seq_cst 在 CUDA/C++ 层包含 acquire/release 的相关语义及适用操作集合的全序约束，仍受 scope 和合法访问条件约束。PTX 没有可随手附加给普通 ld/st 的 `.seq_cst` 后缀；编译器以相应指令序列实现，`fence.sc` 也不是“给一个 load 加全局 barrier”。本轮不声称某种 C++ 写法固定生成某段 SASS。[CUDA C++ Memory Model][G-model]、[PTX fence][P-fence]

旧式 `atomicAdd` 等接口的原子更新，不自动带本例所需的 acquire/release；要核对具体 API 的 order 与 scope，不能从函数名的 atomic 推导发布语义。需要 CAS 时还须分别核对成功与失败时的 memory order；失败的比较没有发生预期写入，不能当成成功发布。[CUDA atomic functions][G-ext]

### 4.2 release/acquire 配对到底证明了什么

对单次发送，定义：W=写 payload，S=release 写 ready，L=观察到 S 值的 acquire 读，R=读 payload。

```text
producer: W --sequenced-before--> S
                                 |
                        synchronizes-with
                                 |
consumer:                         L --sequenced-before--> R
因此：W --happens-before--> R
```

这里最关键的不是词序，而是**跨线程的那条边来自哪个实际原子对象、哪次写和哪次读**。必要条件包括：

1. S/L 对应同一原子对象，L 观察相关发布值（本例采用直接匹配，不展开所有 release-sequence 变体）。
2. 双方 scope 覆盖对方；相关分配、原子访问和代理关系合法。
3. W 确实已经沿依赖链发生在 S 前，而不是另一个 CTA 还在写。
4. 在 R 结束前，不存在另一个未排序的线程覆盖 payload。

反例：ready 的两侧都是 relaxed，payload 是普通非原子对象。不能用“flag 最后变成1，所以 payload 肯定写完”补出缺失的 happens-before；在 CUDA C++ 层可能构成数据竞争/未定义行为。本篇不会为这类负例规定“必然读出0”或“跑十万次必错一次”。[G-model]

release/acquire 也不只保护“先写、后读”：消费者在旧读取结束后 release done，生产者 acquire 观察 done 再执行下一代**写入**，同样建立顺序。这解释了为什么回收链也用这组语义。它约束可观察的行为；不要机械理解成所有先前访问都必须已写回HBM，或 acquire 后的所有底层预取都绝不允许提前发起。

### 4.3 fence + relaxed 为什么也可能成立

正例采用合法原子 flag：

```text
P: 写 payload
P: release fence
P: ready.store(e, relaxed)

C: 等待 ready.load(acquire) 观察本代 e
C: 读 payload
```

发布端由 fence 与后面的原子 store 组成发布模式；消费者要实际观察这次通知。另一个合法模式是匹配的 strong/atomic relaxed read 之后执行 acquire fence，再访问受保护 payload。**fence 不能脱离 flag 的观察关系单独连起两个线程。** PTX 的 release/acquire patterns 有精确规定，不同层次的普通非原子 C++ 访问不能随意替代 strong/atomic 操作。[PTX release/acquire patterns][P-pattern]、[CUDA fence synchronization][G-model]

限制例：P fence 后更新 ready，C 只读 relaxed ready，随后直接读另一个普通 payload，没有匹配 acquire/fence 或其他有效协议。不能只因发送端有 `fence.sys` 就把接收端缺失的边视为存在。NCCL Simple 的特殊接收路径另见 §5.2，不以这个通用例子为其全实现证明。

### 4.4 fence、barrier、atomic 和 wait 不可互换

| 机制 | 解决的问题与具体例子 | 边界 |
| --- | --- | --- |
| `__syncthreads()` | 合法 block 会合并排序相应 shared/global 访问；workers 写 tile 后 leader 发布 | 需要正确的参与者与控制流；不能会合另一 CTA |
| `__syncwarp(mask)` | 指定 lanes 间的会合/内存排序；warp 共享数据交接 | 被点名的活跃参与者要满足调用约定；shuffle 不自动替代 shared-memory 屏障 |
| `__threadfence_block()` / `__threadfence()` / `__threadfence_system()` | 按各自 scope 排序调用线程的相关访问 | 不让其他线程停下等待，不直接表示接收方已观察；按当前 API 语义分别对应 scoped seq_cst fence |
| PTX `fence.acq_rel` / `fence.sc` | 各自的内存序约束与模式组成；NCCL 有 acq_rel fence 包装 | 不能把旧式 `membar` 与任意 fence 形式在所有架构上机械替换 |
| atomic load/store | 对一个对象的合法原子观察/更新，带 scope 和 memory order | 不等于 RMW，也不自动锁住邻近 payload |
| atomic RMW / `atom`、`red` | `fetch_add/CAS` 之类不可分割更新；`red` 不返回旧值 | 是否返回值与内存序是不同维度；不同指令允许的 order 不同 |
| 异步 copy 的 wait/mbarrier | 确认该异步机制定义的完成点 | 不是所有在途操作的万能 drain，也不是消费方 ACK |
| stream/event 依赖 | 组织已提交操作的执行先后与相应内存同步 | 不替代正在并发运行的 kernel 内部自旋协议；不同 stream 默认无此依赖 |

**多 worker 到 leader 的具体例子：** block 内每个线程写自己负责的 4 个元素；所有线程到达 `__syncthreads()`；线程0再 release ready。barrier 先把 worker→leader 的链接通，leader 再发布。若删除 barrier，线程0先写完自己的4个元素，并不代表其他线程的元素已经完成。跨 CTA 要使用另一个有正确内存序和进展条件的汇聚协议，不能把 `__syncthreads()` 扩大理解。[G-ext]

“更大 scope”可能付出更多硬件排序成本，但本篇没有计时数据，不给固定开销倍数。选择 scope 的顺序是先保证覆盖，再考虑避免不必要的范围；不能为了快任意缩小。

## 5. 为什么 NCCL 采用多种协议：固定版本源码对照

![[Assets/NCCL-v2.30.7-ldst-05-protocols-original.svg]]

图5｜本库原创源码机制示意，来源为下表固定 commit 的实现。逐行看 Simple、传统 LL、传统 LL128、Device API 的数据/通知组织。它支持“检查完整协议，不能只按一个后缀判断”的结论；不承诺 line 是原子事务，也不证明协议在任意新平台成立。

### 5.1 源码定位表：先找到定义，再找调用者

以下行号均对应官方固定 commit；表中两个不同的 LL 家族分开命名。

| 文件与符号 | 本次实际读到的行为 | 定位 |
| --- | --- | --- |
| `src/device/op128.h`：`load128/store128`、`ld_*`、`st_*`、`fence_*` | volatile 向量访存、relaxed gpu/sys、acquire sys、release sys、架构回退 | [14–18、258–405][C-op] |
| `src/device/common_kernel.h`：`reduceCopyPacks` | 为配合 volatile credit polling 使用 volatile payload load；Multimem load 有对应注释 | [83–132][C-common] |
| `src/device/prims_simple.h`：`loadStepValue/waitPeer/postPeer/genericOp` | step 等待、角色分工、barrier、按条件 fence + relaxed 通知 | [84–172、226–277][C-simple] |
| `src/device/prims_ll.h`：`readLL/storeLL/incSend/postRecv` | 两个 flag 都匹配；data/flag 同次向量读取；回绕清理与 credit | [73–157][C-ll] |
| `src/include/device.h`：`ncclLLFifoLine`、`NCCL_LL128_*` | LL 的 data/flag 布局及传输假设；LL128 line 常量 | [75–111][C-device] |
| `src/device/prims_ll128.h`：`recvReduceSendCopy/postSend` | flagThread、warp any、退出 polling 后重读；按架构选择 fence | [87–95、188–286][C-ll128] |
| `src/graph/tuning.cc`：协议候选过滤 | LL128 默认启用受 compcap/拓扑/版本条件约束 | [518–535][C-tuning] |
| `src/include/nccl_device/impl/ll_a2a__funcs.h`：`send/recvUnrolled` | peer store 与本地 load 使用 relaxed.sys 向量形式并比较 epoch | [41–60、157–200][C-lla2a] |
| `src/include/nccl_device/impl/lsa_barrier__funcs.h`：`arrive/waitInternal` | unicast 的 release fence + relaxed store、acquire 等待；multimem 的 release/relaxed RMW | [55–141][C-lsa] |
| `src/include/nccl_device/utility.h`：`acquireOrderOf/releaseOrderOf` | 根据 order 拆出到达/等待两侧所需语义；atomic helper 显式分派 scope | [345–389][C-util] |
| `src/include/nccl_device/impl/multimem__funcs.h` | typed load-reduce、普通 Multimem store 与实验性窄 store 边界 | [64起、675–736][C-mm] |
| `src/device/symmetric/{all_reduce,primitives,data_ops}.cuh` | symmetric 算法使用的数据操作/协作层；不是传统 LL128 的别名 | [all_reduce][C-sym]；其余身份在基线清单中 |

这张表区分**定义存在、调用关系、实际执行**。例如 `op128.h` 定义了 relaxed.gpu 等包装，本次在上述 device/Device API 路径检索到的是这些包装的定义，不能因此宣称某次通信 kernel 执行了它。相反，symmetric `data_ops.cuh` 的 `loadMem(GMemTag,...)` / `storeMem(GMemTag,...)` 明确使用 `__ldcs/__stcs`，而 `GMemTemporalTag` 用编译器默认的普通访问；这是实际的缓存策略实现差异，顺序仍由外层协议负责。[data_ops.cuh:3–95][C-data]

### 5.2 Simple：看完整的等待—数据—通知链

`genericOp` 一条主要路径可按下列顺序静态阅读，具体模板分支仍由实际配置决定：

```text
waitPeer：等待数据或等待可复用 credit
  → subBarrier：等待角色与 workers 交接信息
  → reduceCopy：真正加载、归约与写 payload
  → barrier：汇聚本轮数据操作
  → postPeer：按角色/是否写数据决定 fence，然后更新 step
```

`postPeer` 在发送角色且写了数据或需要更新 ConnFifo 时执行 `fence_acq_rel_sys()`，然后使用 `st_relaxed_sys_global`。所以不能截取最后一个 relaxed store，就断言“前面的数据没有排序”。其接收端 `loadStepValue` 普通分支使用 `ld_volatile_global`，NVLS min-polling 分支另用 `multimem.ld_reduce.acquire.sys...min.u64`；不能一概写成 acquire polling。[C-simple]

这里必须保留源码的边界：`loadStepValue` 注释明确指出 volatile 相比 acquire 的正确性差异，并要求 reduceCopy 数据加载也使用 volatile 避免旧 L1 数据；`common_kernel.h` 相应位置确有配套选择。[C-simple]、[C-common] 本篇核对到了这种实现耦合，**没有据此把普通 volatile flag + 普通 payload 的 C++ 程序认证为正确，也没有独立证明该历史优化路径满足全部通用发布模型条件**。移植时不能只复制通知那条指令，遗漏 payload 的访问方式、barrier 与 transport 假设。

构造追踪：step=4，receiver 需要 step≥5 才能读本 slice；sender 的 workers 写完 slice 后汇聚，发送角色执行所需 fence 并通知5。receiver 的等待角色观察 step，再让 workers 访问正确的 source。head/credit 的反向更新另负责 slot 复用。数字4/5用于说明协议状态，不是本库运行 trace。

### 5.3 传统 LL：数据与两个标志一起返回

`ncclLLFifoLine` 是16 B：`data1:u32 | flag1:u32 | data2:u32 | flag2:u32`。每 line 有8 B有效 payload。`storeLL` 使用 `st.volatile.global.v4.u32`，`readLL` 使用相应向量 load，直到两个 flag 都等于 `recvFlag(i)`，再从**本次读取的寄存器 data1/data2**组合出64 bit数据。[C-device]、[C-ll]

例：本代 flag=7；读到 `{D0,7,D1,6}` 时继续轮询，不能提前消费第二半；两个 flag 都匹配后才组合 payload。区别在于标志与所保护的数据是协议编码的一部分，不是先读一个独立 flag、再去另一个任意地址读取普通数据。

但“两个 flag 匹配”仍依赖相应传输约束。`device.h` 的注释把 data 放在 flag 前，并针对网络明确提到连续接收或8 B原子写等假设；这是一条具体 transport 假设，**不是 PTX 对16 B向量原子性的保证，也不能不经验证推广到新总线/自定义后端**。本篇没有重审所有 transport 的证明。

回收也存在：`waitSend` 根据接收方 head 与 `NCCL_STEPS` 限制重用；`postRecv` 在 barrier 后归还；`incSend` 在清理边界重写 flags，以处理有限宽度标志的回绕。删掉 cleanup 或 credit，单次收发看似正确也不代表长期安全。[prims_ll.h:73–105][C-ll]

### 5.4 传统 LL128：128 B 是 line 大小，不是原子性承诺

本版本 `NCCL_LL128_LINESIZE=128`，每16个 u64 中一个是 flag，即120 B data + 8 B flag，逻辑有效比例 `120/128=93.75%`。这是 line 格式的比例，不是实测链路效率。[C-device]

`recvReduceSendCopy` 中部分线程作为 flagThread 检查 flag，通过 `__any_sync` 决定 warp 是否继续 reload；退出轮询后还有一次 `load128` 重读数据。发送时 flagThread 把对应 word 换为 flag。[prims_ll128.h:188–286][C-ll128]

例：一个 flagThread 已看到本代9，但 warp 内另一条受检查 line 仍为8，`__any_sync` 让相关 warp 继续轮询。不能改成“任意一个 lane 看到9，所有人马上消费”。同样，`load128` 是16 B向量读，不是“128 B缓存行原子读”；协议名字、line 大小、线程单次访问宽度是三件事。

`postSend` 在 `__CUDA_ARCH__>=900` 分支用 `__threadfence_system()`，其他分支用 `__threadfence()`，再更新 tail。该差异是源码事实，不能解释成“所有旧 GPU 的跨卡数据都只需 device fence”。LL128 候选还受到 `tuning.cc` 的 inter/intra path、compcap、特定 Toolkit 组合等过滤；强制协议或移植时不能丢掉这些条件。[prims_ll128.h:87–95][C-ll128]、[C-tuning] 本篇不从这一段源代码反推所有硬件的具体事务顺序。

### 5.5 Device API LLA2A 与传统 LL 不混称

`ncclLLA2ASession::send` 获取 **peer resource pointer**，以 generic `st.relaxed.sys.v4.u32` 写 `{data0,epoch,data1,epoch}`；`recvUnrolled` 获取 **local resource pointer**，以 `ld.relaxed.sys.v4.u32` 加载并同时检查两个 epoch。`sm_70` 以下回退为 volatile 形式。[C-lla2a]

这段代码是很好的“本地/对端与 scope”例子：写端地址在 peer，读端地址在本地，但双方都用 sys，因为通信参与者跨 GPU。指令省略 `.global` 使用 generic 寻址，不表示另有一个特殊的跨 GPU 地址空间。

它解释了“relaxed 出现在通信代码里”并不等于错误：数据/标志编码、预期 epoch、slot 分配和回收共同构成协议。反例是把接收端改为只检查一个标志，然后到独立 buffer 读取普通 payload；这已经改变了协议，不能沿用原实现的结论。本篇对该编码机制做静态核对，不宣称任意新平台都满足其传输粒度前提。

### 5.6 LSA barrier：显式分解到达与等待的顺序

unicast 路径先 `coop.sync()`，按 `releaseOrderOf(order)` 执行 fence，再用默认 system scope 的 `cuda::atomic_ref<uint32_t>` 向各 peer inbox 做 relaxed store；等待方用 `acquireOrderOf(order)` 轮询自己的 inbox，最后 `coop.sync()` 把结果交给协作组。[C-lsa]、[C-util]

multimem 路径在需要发布时使用 `multimem.red.release.sys.add.u32`，纯 relaxed order 时使用对应 relaxed 形式。等待读的是 **本地副本**，不是使用普通 load 直接读取 multicast 地址。`arrive` 是本 rank 到达并发出通知，`wait` 才检查全部相应到达，`sync` 把两者接起来。[lsa_barrier__funcs.h:55–166][C-lsa]

以 team=2、初始 epoch=0 为例，unicast 向对方所属槽写1，本地等待对方槽达到本代目标；multimem 每个 rank 对各映射副本加1，本地目标为2。源码使用无符号差值的半范围比较，不是简单无限宽整数比较；不能让某参与者任意落后超过可比较窗口。session/index 的并发使用和资源存活也要服从 API 契约。

把 barrier 的 order 改为 relaxed，仍可能实现某种到达协调，但不能继续宣称保留默认发布/获取的 payload 顺序。`coop.sync()` 只覆盖传入的 Coop 参与者，不能自动汇聚 kernel 的所有 CTAs。CTK<12.6 的构造函数会因 ptxas workaround 关闭 multimem barrier 路径，这是编译期兼容条件，不是本篇发现硬件没有 Multimem。[lsa_barrier__funcs.h:19–23][C-lsa]

## 6. 完整例子：跨 GPU 发送两代数据并安全复用

![[Assets/NCCL-v2.30.7-ldst-04-lifecycle-original.svg]]

图4｜本库原创双 GPU SPSC 语义图，依据 CUDA 的消息传递和 fence 规则。先沿蓝色正向发布链，再沿绿色回收链；纵向位置只表示协议阶段，不表示时间间隔或性能比例。它支持“ready 解决可读，done 解决可覆盖”的结论；不是 NCCL 某个函数的逐指令 trace。

### 6.1 固定对象与初始条件

GPU1 拥有一个可被 GPU0 访问的 payload slot，存两个32 bit元素。ready、done 是初始化为0的、合法构造且满足所选原子接口对齐要求的32 bit原子对象。本例让它们也位于 GPU1 分配的内存，GPU0 使用相应 peer 映射。**只允许一个生产者和一个消费者，不允许另一个 stream/kernel 同时改同一协议状态。**

还须满足：GPU0→GPU1 的 peer 访问及所需 native atomic 条件，双方 system scope，allocation 生命周期，初始化在两个 kernel 启动前完成；数据不是通过未完成的异步引擎写入。若用多个 worker，则先添加 §4.4 的合法汇聚。实际初始化、导入、能力查询和 kernel launch 不包含在下列伪代码里。

### 6.2 伪代码与逐代账本

```text
producer GPU0:
  for e in [1,2]:
    wait until done.load(acquire, system) == e-1
    peerPayload[0] = e
    peerPayload[1] = 1000+e
    ready.store(e, release, system)

consumer GPU1:
  for e in [1,2]:
    wait until ready.load(acquire, system) == e
    result[e] = copy(localPayload[0:2])
    done.store(e, release, system)
```

这里 `load(order, scope)` 是说明性伪接口；真实 `cuda::atomic_ref<T, Scope>` 的 scope 是类型参数，不能把这段直接当可编译 C++。它对应的标量发布/读取语义可由 `st.release.sys` / `ld.acquire.sys` 等合法形式表达，但本轮未编译验证映射。

| 阶段 | ready / done | slot 内容 | 允许谁操作，依据是什么 |
| --- | --- | --- | --- |
| 初始 | 0 / 0 | 未作为有效消息使用 | 初始化依赖成立；P 可开始第1代 |
| P 写完第1代，尚未发布 | 0 / 0 | `[1,1001]` | C 仍不能消费；仅“物理上可能已经到达”不构成读取授权 |
| P release ready=1 | 1 / 0 | `[1,1001]` | C acquire 观察本次发布后可读 |
| C 已复制第1代，release done=1 | 1 / 1 | `[1,1001]` | P acquire 观察归还后可写第2代 |
| P 写完并发布第2代 | 2 / 1 | `[2,1002]` | C 等到对应2后消费；不能拿旧 ready=1 证明这一代 |
| C 保存结果并归还 | 2 / 2 | `[2,1002]` | 两代结果各保存在私有输出，slot 不再被本例消费 |

期望结果是 `result[1]=[1,1001]`、`result[2]=[2,1002]`。这是条件化推导，不是 GPU 测试输出。

### 6.3 逐项破坏条件，看哪里出问题

| 改动 | 缺失的依据/结果边界 |
| --- | --- |
| ready 的 store 改 relaxed，其他不变 | 独立普通 payload 的正向发布链缺失；不能规定某个必现错误值 |
| consumer 把 acquire 改 relaxed | 没有本例的消费获取边；看到整数 e 还不够 |
| 两侧改 gpu scope | 跨 GPU 参与者不被正确覆盖；地址仍可能可达，但同步证明失败 |
| 删除 done，只不断更新 ready | 快生产者可能覆盖慢消费者正在读的 slot；即使每次 ready 都正确 release 也无济于事 |
| C 先 done，再复制 payload | 过早归还，P 可合法进入下一代而与旧读取冲突 |
| 多 worker 写 payload，但 leader 不先汇聚 | ready 只承接已经传递到 leader 的写，不代表所有切片完成 |
| ready 改1 bit反复0/1，允许任意落后 | 旧代值可能与新代混淆；要结合 credit/epoch/有限在途量证明，不靠计数器“够大”代替证明 |
| consumer kernel 尚未调度，producer 占满资源忙等 | 内存序不能创造调度进展；会出现等待循环而非简单“缓存太旧” |

把例子改成拉取式也可分析：payload 留在 GPU0，GPU1 在 acquire ready 后远程读取它；done 必须在这些旧读取按协议结束后才发布。通知位置、访问方向和 native atomic 查询方向要重新标注，不能机械照抄图3。

## 7. 正确性、特殊路径与适用边界

### 7.1 Multimem：多映射地址不是普通 peer 指针

Multimem 地址指向一组设备上的多个内存位置；`multimem.ld_reduce` 读取该组并执行指令指定的 reduction，`multimem.st` 向该组存储。这里的“组”不必等于整台机器所有 GPU。普通 peer load/store 访问一个相应位置，没有凭空多播。[PTX Multimem addresses][P-mmaddr]

例：两 GPU 的对应32 bit inbox 都初始为0，每个 rank 做一次覆盖两副本的 `multimem.red.release.sys.add.u32`，每个副本最终各收到两次加1；它不是把两个 GPU 的整个内存都做一次 barrier。还要检查 multicast mapping、参与组、类型/对齐、SM/Toolkit、通知 order 与等待对象。

**限制不能只看包装函数名。** PTX 规定 multimem 地址只能使用支持的 `multimem.*` 操作。官方本版 `impl/multimem__funcs.h` 的1/2 B store 存在 `NCCL_DEVICE_PERMIT_EXPERIMENTAL_CODE` 保护，未开启时 assert，开启后出现普通8/16 bit store；源码自身提示这属于可能不保留的实验代码。本篇保留这个规范/实现边界，不将它推荐为可移植的合法普通地址用法。4/8/16 B 分支用明确的 multimem store。[multimem__funcs.h:675–716][C-mm]

另一个容易忽略的界限：**一组地址上的多播/归约，不自动等于整个组的一次原子快照、所有消费者已经获取、或者缓冲已经可覆盖。** 必须继续检查相应指令定义及上层协议。公共 helper 支持的类型/算子也不能从某一条 PTX 指令的能力反推。

### 7.2 异步复制、TMA、mbarrier 与 proxy

本节先列规范背景，再回到已核对的 NCCL TMA 分支。`data_ops.cuh` 中某个 TODO 只代表那个局部尚待替换；**不能由该 TODO 断言本版本没有使用异步 bulk copy**。实际 `symmetric/all_reduce.cuh` 与 `primitives.cuh` 已有相关 C++/PTX 包装调用。

| 场景 | 具体需要的链 | 错误用法 |
| --- | --- | --- |
| 非 bulk `cp.async` global→shared | 发起对应 copy，使用该机制规定的 commit/wait 或 mbarrier 完成机制；跨线程消费再建立必要同步 | 只执行一个普通 `__syncthreads()` 就推断所有异步 copy 已完成；普通 fence 不能代替 copy completion |
| TMA/bulk global→shared | 正确初始化 barrier、设置 phase/expected transaction bytes、发起操作，观察对应 phase 的完成后消费 | 把“线程已 arrive”当“全部字节已搬完”；误用上一 phase 的完成状态 |
| generic shared 写→async 引擎读 | workers 的写先按协议汇聚，再建立所需 generic→async proxy 顺序，例如适用的 `fence.proxy.async.shared::cta`，随后发起 copy | 只有普通 release/global fence，遗漏不同 proxy 之间所需的边 |
| bulk-group 等待与源缓冲复用 | 根据目标选择 wait 语义；`.read` 变体只等待相应 source reads，不能当目标 writes 已全部完成 | 本地 source 可重用便宣布远端消费者已结束 |
| 同一物理内存的虚拟别名 | 检查 alias proxy 规则，必要时使用相应 `fence.proxy.alias` | 以为相同物理页或相同 offset 就天然具有同 VA 访问的全部顺序 |

完成可能自带规定的 proxy ordering；不要在所有路径机械插同一种 proxy fence。应把“generic worker writes→引擎 reads”“引擎 writes→消费者 reads”分别按具体指令证明。mbarrier 的 arrive count、transaction count、phase、参与者和对象生命周期都是协议状态，不能只记“等一个 barrier”。[PTX Proxies][P-proxy]、[asynchronous copies][P-async]、[membar/fence][P-fence]

具体反例：线程写 shared tile 后马上发起由 async proxy 读取该 tile 的 TMA store，但没有建立要求的 proxy 顺序；即使最后 ready 用 sys release，也不能补救“引擎先前读入了错误数据”的问题。反过来，数据 copy 完成也没有证明消费者已消费，仍需 §6 的回收条件。

**源码中的完整局部链：** `allreduceDeep` 的 `EnableTma` 分支受 `__CUDA_ARCH__>=1000` 保护。lane0 使用 `cuda::device::memcpy_async_tx` 把相应 peer input 搬入 shared scratch，累积 transaction bytes；参与线程通过 `barrier_arrive_tx` 及 `bar.wait(token)` 等待该批到达/传输完成，再从 shared 读取并归约。归约结果写回 shared 后，各线程执行 `ptx::fence_proxy_async(ptx::space_shared)`，接着 `__syncwarp()`；lane0 才发起 shared→相应 peer output 的 `ptx::cp_async_bulk`。随后 commit group 并执行 `cp_async_bulk_wait_group_read<0>`，保证该批 source reads 完成后可重用 shared scratch。[all_reduce.cuh:45–238][C-sym-tma]

这里能具体看到三个不同问题：transaction-aware barrier 等待输入搬运；proxy fence + warp 同步把线程写交给 async 引擎；wait-group-read 保护 shared 源缓冲的复用。**最后一个等待不能直接当成各 peer 消费者已经读取输出的 ACK。** 跨 rank 完成仍要继续看外层 LSA barrier、输出生命周期和相应异步操作的规范条件；本轮不把这个局部链当作整条 TMA 路径的形式化证明。`primitives.cuh:tmaLoadStoreMc` 也有 async input→barrier→bulk output→wait-group-read 的链，具体地址约束需按相应调用点核对。[primitives.cuh:326–335][C-tma-helper]

本次静态读到了这些分支，但没有运行时选型证据；不能说某台 H20 或某次 AllReduce 实际执行了它们，也不能把 `sm_90+` 的 TMA 硬件支持自动等同于该段 `>=1000` 的 NCCL 编译条件。

### 7.3 memory synchronization domains：同 GPU 也有额外边界

CUDA 从 Hopper/CC9.0 与 CUDA12.0 开始提供内存同步域，用来减轻 fence 对无关在途流量的干扰。kernel launch 与其写/fence 被标记到相应 domain；CUDA C++ device scope 的关系要求同设备、同同步域。[Memory Synchronization Domains §4.15][G-domain]

构造例：同 GPU 的计算 kernel A 在 domain0，通信 kernel B 在 domain1；若 A/B 通过 device-scope flag 并发握手，不能只看“同 GPU”便认为足够。跨域排序/同步需要规范要求的 system-scope fencing。remote domain 的名字也不决定访问是否合法，它是同步域组织，不能替代 P2P 权限。

该机制解释了为什么 sys/device fence 还涉及累积性：leader 对外发布时可能需要承接其他线程先前已传递给它的写入，而不只是 leader 自己发出的 store。它不支持“release 刷新整卡一切在途请求”的简化说法。本轮没有核对某次 NCCL launch 的实际 domain 配置，不从默认值推断真实运行。

### 7.4 跨 GPU / CPU 的平台能力检查

| 条件 | 例子与检查方式 | 不可替代的边界 |
| --- | --- | --- |
| 地址可达与访问权限 | GPU0 能否访问 GPU1 allocation；Peer Access、IPC/VMM 映射与生命周期 | `cudaDeviceCanAccessPeer` 只回答相关可达能力，不证明全部 atomic/scope 条件 |
| GPU memory 上的 sys 原子性 | 多 GPU 并发访问对象时，按实际 srcDev→对象拥有者 dstDev 查询 `cudaDevP2PAttrNativeAtomicSupported` 等规范条件 | 不能只查询一个任意方向；单 GPU 并发访问特例与多 GPU 场景区分 |
| managed / system / mapped 分配 | 分别检查 `concurrentManagedAccess`、`pageableMemoryAccess`、`hostNativeAtomicSupported` 及规范例外 | 普通 host 指针、mapped、managed 不是同一种分配；不用一条 P2P 查询为所有对象背书 |
| 对齐、宽度与对象类型 | flags 用符合 atomic_ref 对齐/存活规则的对象；PTX 访存遵守相应总访问大小对齐 | 非对齐强转、混用32/64 bit覆盖同 flag、普通访问并发穿插 atomic_ref，不能只靠 scope 修好 |
| 初始化与跨进程共享 | 初始化发生在使用前；导入同一底层共享对象，地址在各进程可不同 | IPC handle 成功不等于跨进程 C++ 对象/协议已正确建立；需相应 API 契约 |
| GPU–CPU 通知 | 在受支持内存上 GPU release、CPU 合法 atomic acquire，或使用明确 API 同步 | CPU 普通 while-load/volatile 不是自动匹配的 acquire；显存可映射也不等于 CPU 可随意解引用 |

当前官方 §5.7.3 对不同分配和 load/store/RMW 有细分例外，包括 mapped memory 的自然对齐访问及16 B system support 条件。**应按实际对象逐项查，不把表格当穷尽所有设备的能力证书。** 本轮没有现场查询任何 GPU/CPU 原子能力。[G-model]

版本速查：本篇所用普通 ld/st 的 relaxed/acquire/release 与显式 scope 指令要求 `sm_70+`；cluster scope 的相关指令要求 `sm_90+`；Multimem 相关指令也有各自 `sm_90+` 和 PTX/Toolkit 条件。`op128.h` 的 `<700` fallback 与 LSA barrier 的 Toolkit workaround 是本版实现策略，本轮未编译这些分支，不能当作独立验证过的旧架构替代方案。[P-ld]、[P-st]、[C-op]、[C-lsa]

### 7.5 issue、可见、完成、ACK、持久化不能合成一个词

| 说法 | 应要求的实际证据 |
| --- | --- |
| 已 issue | 发起线程执行了指令/提交异步操作；不代表下游已经观察 |
| 对消费者可安全读取 | 匹配的发布/获取或该协议完整的正确性条件成立 |
| 某 copy 完成 | 观察对应引擎/指令定义的完成事件，明确 source-read / destination-write 等层次 |
| NCCL 操作完成 | 对应 API/stream 的完成约定满足；host API 返回与 GPU 完成分开 |
| 对方已消费 | 消费协议的 done/ACK/credit，或明确覆盖旧读取结束的依赖 |
| 数据已持久化 | 需要持久化平台/接口契约；普通显存 release/sys fence 不提供断电持久化承诺 |

scope 是语义覆盖范围，不是物理事务一定在哪级 cache 落地的观测报告；cache coherence 不等于跨地址的因果顺序；一次成功压力测试也不等于协议证明。

网络边界：普通 global peer 指针不能默认直接指向任意另一台主机的 GPU。GIN/RDMA 的入队、doorbell、网络进展、远端完成/可见性与 flush/signal 需按具体 API 和后端核对；不能从 `.sys` 推出远端 NIC 已执行、远端 GPU 已消费。本篇不进入该暂缓方向的实现或实验。

### 7.6 本篇能证明到哪里

| 判断 | 证据身份 | 未覆盖部分 |
| --- | --- | --- |
| memory order、scope、cache operator 是不同维度 | 官方规范核对 | 不给某块 GPU 的固定开销或 cache 命中结论 |
| §6 的条件化 SPSC 链与反例 | 根据 CUDA 内存模型构造的推导 | 未编译、未测 GPU；不能自动扩展多生产者/多消费者 |
| 本版 NCCL 的指令、布局与分支 | 17 文件官方对照 + 相关代码段静态阅读 | 未证明所有 transport、旧架构 fallback、异常/abort 全路径 |
| LL/LL128 依赖完整协议与平台条件 | 代码结构、注释、候选过滤核对 | 未独立建立所有硬件传输/可见性保证的形式化证明 |
| 异步 copy/proxy/domain 的边界 | 官方机制说明 | 未证明 NCCL 本次运行启用 TMA 或某个同步域 |

## 8. 应用、自检与后续验证

### 8.1 读 NCCL 一段访存代码的检查顺序

1. **圈参与者：** 哪个 rank/GPU/CTA/lane 在执行，哪个 Coop 会到达？
2. **画地址：** payload、ready、done 各归谁，load 是本地还是远程，是否为多映射/别名？
3. **拆指令：** space、order、scope、width、cache、proxy，哪些被省略？
4. **找正向链：** 谁写数据，怎样汇聚，谁发布，谁观察哪次发布？
5. **找反向链：** 旧读取何时结束，credit/ACK/epoch 怎样阻止覆盖？
6. **查平台与进展：** 映射、原子能力、对齐、SM/Toolkit、同步域、调度是否满足？
7. **最后看性能：** 要有编译/trace/计数器与同轮参数；不能从语义后缀猜固定耗时。

### 8.2 用于核验理解的问题

| 题目 | 解题检查点 |
| --- | --- |
| `ld.relaxed.gpu.global` 的指针指向 peer，是否自动变成 sys？ | 指针和 scope 不同维度；访问可达不能补同步覆盖 |
| 两个 CTA 一侧 cta release、一侧 sys acquire，为何不够？ | 双方 scope 都要覆盖对方 |
| acquire 读到0，能否开始读本代 payload？ | 是否观察到相应发布；acquire 不是阻塞通知 API |
| 为什么 `asm volatile` + `"memory"` 不等于 `fence.sys`？ | 编译器约束与 GPU 内存指令语义分层 |
| 为什么16 B向量访问不等于16 B原子快照？ | 向量按 scalar 操作建模；显式 atomic API 另有契约 |
| Simple 最后的通知是 relaxed，为何不能立即判错？ | 向前找 barrier/fence，向后检查实际 polling 和 payload 访问；保留特殊优化边界 |
| LL 的 flag1 已匹配、flag2 未匹配，应返回哪个值？ | 继续轮询；不能提前组合成有效消息 |
| ready 的发布完全正确，为什么仍需 done？ | 数据就绪与旧消费者读完是两条不同的依赖链 |
| TMA 已发起，随后 sys release ready，为何不一定够？ | 检查引擎完成及 proxy 顺序；release 不代替未完成异步操作 |
| 同 GPU 不同同步域，为何仍需额外核验？ | CUDA device scope 的同域条件与跨域 system fencing |

用户完成解释/推导并确认后，才记录人工复习；文档写完不代表已掌握。

### 8.3 待执行的实验方案，不是本次结果

后续验证沿 [[任务管理]] K01-1 / K12，在明确环境与执行授权后进行。本篇机制与静态源码交付归 K01-2，不关闭 GPU 待验证任务。

| 组 | 固定条件与单变量 | 验收与限制 |
| --- | --- | --- |
| 编译检查 | 固定 Toolkit/SM，最小标量 ld/st、fence、atomic_ref；检查 PTX 与 SASS | 记录实际指令和回退；不能只看函数名；本轮未执行 |
| 同 CTA/同 GPU 发布 | 正确参与者/launch/同域，逐代 payload 含 epoch 与校验值 | 先检查规范合法性再跑；作用域负例不可用“没报错”证明正确 |
| 双 GPU SPSC | 固定分配位置、P2P/native atomic、有向访问、system scope | 全部条件成立才运行；逐代保存首个错误和配置，不只汇报跑通 |
| 安全复用 | 正例含 ACK；故意延迟 consumer；有限 epoch 与在途量 | GPU 的 UB 负例不规定必现值；可用独立有限状态模型展示协议反例 |
| LL/LL128 | 固定实际协议、拓扑、line 格式、编译产物与 credit | 需覆盖 transport 假设，不用普通 flag 示例替代协议验证 |
| TMA/domain | 有支持的架构后，分别改变完成等待/proxy 边/同步域 | 独立最小用例；不把未支持的平台失败当内存序结论 |

Compute Sanitizer 的检查能力受工具和访问类型限制，特别是跨 GPU/网络协议；未报错、压力测试未失败、规范推导成立和目标平台性能良好是四种不同证据。

### 8.4 关联、附件与来源

- 作用域：[[wiki/concepts/CUDA与GPU/CUDA 同步参与者与原子作用域]]。
- 正向/反向链：[[wiki/concepts/CUDA与GPU/Release-Acquire 发布与消费]]、[[wiki/concepts/CUDA与GPU/Epoch 与缓冲区安全复用]]。
- 地址与平台：[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]、[[wiki/concepts/通信/LSA 与 Multimem 寻址与同步]]、[[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]。
- 执行全景：[[output/技术报告/NCCL-v2.30.7源码全景-Host与Device分层及通信执行链]]；该文是独立已有产物，保留其自己的验收边界。
- 配图可编辑来源：[原创 SVG 生成脚本](../../Assets/NCCL-v2.30.7-ldst-diagrams.py)；SVG 与 PNG 预览均位于 Assets。
- 可移植派生阅读版：[打开 HTML](../../Assets/NCCL-v2.30.7-ldst-reader.html)；它是本文的静态阅读副本，不是额外实验/交互工具。正文仍以本 Markdown 为主。

2026-10-27 实际核验范围：上述规范章节、17 个源码文件身份及本文指出的相关代码段；核对图文与派生 HTML 渲染。未在 Obsidian 内逐页验收，未编译或运行 GPU；静态阅读不能替代目标平台的协议与性能验证。

[P-model]: https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model
[P-space]: https://docs.nvidia.com/cuda/parallel-thread-execution/#state-spaces
[P-scope]: https://docs.nvidia.com/cuda/parallel-thread-execution/#scope
[P-strong]: https://docs.nvidia.com/cuda/parallel-thread-execution/#morally-strong-operations
[P-volatile]: https://docs.nvidia.com/cuda/parallel-thread-execution/#volatile-operation
[P-mmio]: https://docs.nvidia.com/cuda/parallel-thread-execution/#mmio-operation
[P-vector]: https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-operations-on-vector-data-types
[P-proxy]: https://docs.nvidia.com/cuda/parallel-thread-execution/#proxies
[P-pattern]: https://docs.nvidia.com/cuda/parallel-thread-execution/#release-acquire-patterns
[P-ld]: https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-ld
[P-st]: https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-st
[P-cache]: https://docs.nvidia.com/cuda/parallel-thread-execution/#cache-operators
[P-nc]: https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-ld-global-nc
[P-mmaddr]: https://docs.nvidia.com/cuda/parallel-thread-execution/#multimem-addresses
[P-fence]: https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar
[P-atom]: https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-atom
[P-async]: https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-asynchronous-copy
[G-model]: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html
[G-ext]: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
[G-domain]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/memory-sync-domains.html
[G-inline]: https://docs.nvidia.com/cuda/inline-ptx-assembly/#incorrect-optimization
[C-op]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/op128.h#L14-L405
[C-common]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/common_kernel.h#L83-L132
[C-simple]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/prims_simple.h#L84-L277
[C-ll]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/prims_ll.h#L73-L157
[C-ll128]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/prims_ll128.h#L87-L286
[C-device]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/device.h#L75-L111
[C-tuning]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/graph/tuning.cc#L518-L535
[C-lla2a]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/ll_a2a__funcs.h#L41-L200
[C-lsa]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/lsa_barrier__funcs.h#L55-L166
[C-util]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/utility.h#L345-L389
[C-ptr]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/ptr__funcs.h#L94-L127
[C-p2p]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/transport/p2p.cc
[C-mm]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/multimem__funcs.h#L675-L736
[C-sym]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_reduce.cuh
[C-data]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/data_ops.cuh#L3-L95
[C-sym-tma]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/all_reduce.cuh#L45-L238
[C-tma-helper]: https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/device/symmetric/primitives.cuh#L326-L335
