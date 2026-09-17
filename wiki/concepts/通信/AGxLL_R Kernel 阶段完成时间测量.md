---
title: AGxLL_R Kernel 阶段完成时间测量
tags: [AI-Infra, 通信, NCCL, CUDA, 性能分析]
aliases: [AGxLL_R phase timing, AGxLL_R globaltimer instrumentation]
status: active
last_reviewed: 2026-08-25
sources:
  - Codex 对话：2026-08-21 AGxLL_R kernel 阶段完成时间测量方案
  - Codex 对话：2026-08-24 AGxLL_R 分阶段插桩、编译与 8-rank 实测
  - 已移除：output/nccl-agxll-8rank-report/analysis/REPORT.md（2026-09-03 从库中移除，提交 fb25167；回溯见其父提交 1e379e9）
  - 已移除：output/nccl-agxll-timer-only-8rank-20260825/analysis/REPORT.md（2026-09-17 按用户确认清理，提交 ef28733；回溯见其父提交 fd59c6d）
  - 已移除：output/nccl-agxll-timer-only-8rank-211-20260825/analysis/REPORT.md（2026-09-03 从库中移除，提交 fb25167；回溯见其父提交 1e379e9）
  - raw/clippings/本机 Codex 工作内容摘录-2026-08-21.md
  - raw/clippings/NCCL Symmetric Kernel 拆解：9 倍延迟，收益到底来自哪里.md
---

# AGxLL_R Kernel 阶段完成时间测量

一句话定义:在 AGxLL_R 内用 `%globaltimer` 测量 `load`、`bcast`、`recvReduce`、`store` 时，采样边界必须由数据依赖、system-scope fence 或远端 ACK 明确定义，不能把函数返回或指令发射误称为阶段完成。

## 核心要点

- `load`：加载结果进入后续不可优化掉的数据依赖后再采结束时间，表示数据已经进入寄存器并可被消费，即 load-to-use completion。
- `recvReduce`：对最终规约结果建立真实数据依赖后再采样；结束点覆盖 epoch 轮询、所需数据读取和本地规约结果就绪。
- `bcast` / `store`：函数返回只说明程序执行越过调用点，不证明写入已经被远端观察。
- system-scope fence 只能建立先前写操作的系统级顺序边界，不能证明另一个 GPU 已经读到数据；因此指标应命名为 `bcast_sys_fenced`、`store_sys_fenced`。
- 若“完成”必须表示目标 GPU 已实际观察数据，必须增加 `poll → observe → ACK` 协议；这会改变原算法并引入往返开销。
- 原 AGxLL_R 中 `recvReduce()` 本身就是对 LL epoch/data 的观察者，所以严格拆分“bcast 被观察完成”和 `recvReduce` 需要额外的 bcast-only 微基准。
- `%globaltimer` 的 inline PTX 需要 `"memory"` clobber，并给 load/reduce 结果建立编译器无法移除的数据依赖，防止采样点前后重排。
- 时间戳先保存在寄存器中，在 epoch 完成后一次性写 trace buffer；所有 rank 走相同插桩路径，避免非对称插桩改变轮询关系。
- 阶段统计不能直接相加成 whole-kernel 时间，因为线程之间存在流水和重叠；外层仍需 CUDA Event 定义完整 kernel 边界。

## 推荐的 THREAD_COMPLETION 计时边界

```cpp
t0 = globaltimer();

inp = loadPack(...);
data_dependency(inp);
t1 = globaltimer();

lla2a.bcast(...);
system_fence();
t2 = globaltimer();

out = lla2a.recvReduce(...);
data_dependency(out);
t3 = globaltimer();

storeValue = applyCast(...);  // 排除在 store 区间之外
t4 = globaltimer();

storePack(..., storeValue);
system_fence();
t5 = globaltimer();

lla2a.endEpoch(cta);
t6 = globaltimer();
```

```text
load_done         = t1 - t0
bcast_sys_fenced  = t2 - t1
recvReduce_done   = t3 - t2
store_sys_fenced  = t5 - t4
epoch_sync        = t6 - t5
```

## 2026-08-24 实现打点与结果

```text
kernelBegin → loadBegin → loadDone → bcastReturn → bcastDone
            → recvReduceDone → storeBegin → storeReturn → storeDone → endEpochDone
```

- `pre = loadBegin-kernelBegin`；load/reduce 通过插桩 helper `dependentConsume` 建立不可优化掉的结果依赖。
- bcast/store 同时记录 issue 与 system-fence tail；cast 独立，前置操作统一记为 pre。
- 详细 P50/P95、per-epoch 和 polling 见 [[wiki/summaries/摘要-2026-08-24-AGxLL_R分阶段计时与8卡实测]]。16KB/32KB/64MB per-epoch bcast completed 约 2.96–3.14μs，recvReduce 约 0.98–1.45μs，store completed 约 0.82–0.83μs。
- 64MB OOP bcast completion-enforced 约 52.014ms，其中 fence tail 约 31.595ms；这不是原生 bcast 裸时间。正确性 `#wrong=0`。

## 三种测量模式

### THREAD_COMPLETION（首选）

- 不在原生阶段间增加 CTA barrier，保留线程级流水结构。
- 首轮采集 CTA 0 / epoch 0 的全部 active threads，而不是只采 thread 0。
- trace buffer 用 `rank/block/thread/epoch` 固定下标写，避免 atomic 干扰。
- 输出每阶段跨线程、跨 rank 的 min、median、P95、max。

### CTA_ISOLATED（解释性实验）

- 每个阶段后增加 CTA barrier，由 thread 0 记录 CTA 中最慢线程也已结束的边界。
- 能得到整齐的 CTA 阶段区间，但会序列化原生流水、改变竞争关系，只能作为诊断微基准。

### REMOTE_ACK（严格远端观察）

```text
source bcast
    → destination poll and observe epoch/data
    → destination writes ACK
    → source waits for all ACKs
```

- 表示所有目标 GPU 已实际观察写入。
- 测得的是远端观察加 ACK 往返延迟，不是裸 `bcast()` 指令成本。

## 对照实验与扰动控制

1. 未插桩 baseline：只用 CUDA Event 测 whole-kernel 时间。
2. Timer-only：加入 `%globaltimer` 与数据依赖，不加 system fence。
3. Completion-enforced：加入 timer、数据依赖和 system fence。

必须同时报告 timer-only 和 completion-enforced 相对 baseline 的膨胀。连续两次 `%globaltimer` 用于标定采样开销；阶段很短时保留原始值，不盲目扣除固定开销。

## 2026-08-25 timer-only 固定/动态 CTA 对照

- 219固定1 CTA；211不指定CTA，运行时对8B/4KB/8KB/16KB/32KB/64MB分别选择1/4/4/6/7/7 CTA。
- 固定1 CTA时，4KB/8KB/16KB/32KB分别为1/2/4/8 epoch；动态CTA的block0在16KB以前都只有1 epoch，32KB为1–2 epoch，64MB约2341 epoch。
- `pre`稳定在约0.74–0.86μs；load/cast/store issue的单epoch成本基本稳定；bcast还受活跃线程数和P2P store注入压力影响；recvReduce受peer到达、L2可见性和polling长尾影响，不严格单调。
- 64MB固定/动态的block0 epoch比约7.0，各阶段总时间大多相差6–7倍；准确含义是block0工作分片，不是整个grid的加速比。
- 详细数据与硬件解释见[[wiki/summaries/摘要-2026-08-25-AGxLL_R固定与动态CTA分阶段对照]]和[[wiki/concepts/通信/AGxLL_R CTA 分片与阶段扩展性]]。

## 首轮实验矩阵

```text
host/container: 172.31.128.219 / weicheng_sccl_test
ranks:          单机 8 rank
datatype/op:    float32 / sum
buffer mode:    OOP
registration:   -R 2
kernel:         NCCL_SYM_KERNEL=AllReduce_AGxLL_R
CTAs:           NCCL_SYM_CTAS=1
sizes:          4 KiB, 8 KiB, 16 KiB
cycles:         每轮 5 warmup + 10 measured iterations，共 5 个独立 cycle
```

- 单 CTA 下，512 threads × 8-byte `Pack` = 4 KiB，可分别观察 1、2、4 个 epoch。
- 每次运行前重新确认 GPU 占用、Fabric 与 P2P 状态。
- 保持 baseline 源码无 timer、fence、分支和 trace 写入；trace 使用独立源码副本、独立 build 与编译期 specialization。
- 保存原始 per-rank/per-thread/per-epoch CSV、源码 hash、构建信息、完整命令和 `#wrong` 校验结果。

## 与其他概念的关系

- 算法与数据流:[[wiki/concepts/通信/Symmetric Memory 与 Symmetric Kernel]]
- 通用计时证据边界:[[wiki/concepts/CUDA与GPU/GPU 性能计时与证据边界]]
- 跨卡可见性与同步:[[wiki/concepts/通信/GPU P2P 内存访问与跨卡同步]]
- 实验前置条件:[[wiki/concepts/通信/NCCL 实验能力前置检查]]
- L2/GMEM:[[wiki/concepts/CUDA与GPU/L2 Cache 与 Global Memory]]
- polling:[[wiki/concepts/通信/NCCL LL recvReduce polling 计数]]

## 待深挖(知识缺口)

- system fence 在目标 H20/NVLink 路径上的实际增量成本与线程间离散程度。
- 是否需要把“写入达到系统级顺序边界”升级为“所有 peer 已观察并 ACK”。
- 多 CTA 下 epoch 分片、CTA 调度和 LL slot 竞争如何改变各阶段分布。
- `recvReduce` 内部进一步拆分为 epoch polling、远端 load 与 reduce arithmetic 的可行性和扰动。
