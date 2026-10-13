---
author: 因式分解X
source: AI整理 - 小红书
url: https://www.xiaohongshu.com/discovery/item/6ac0eb2f0000000015011f3b?app_platform=ios&app_version=9.48&share_from_user_hidden=true&xsec_source=app_share&type=normal&xsec_token=CBFt9Lr8FChRpJVJxYz1sLCQc3YQO2PKRt9Ty6npKfHD0=&author_share=1&xhsshare=WeixinSession&shareRedId=N0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8&apptime=1791036139&share_id=27ea0c4218744f28815409f4f616b41d&track_code=7XijSRVuFj6
saved: 2026-10-03 22:06:49
tags:
  - 笔记同步助手
id: 805e4395-bad9-40f6-8743-e627becae429
---

# AIInfra训练篇07-异步H2D

### 7.1 理论

第 06 章已经把 Chat Template 和 Tokenize 移出了训练热路径，每个 Batch 可以直接从离线 Token Shard 读取。但是，Shard 寻址与校验、右 Padding 组批和 Host-to-Device（H2D）拷贝仍然可能占在 GPU 计算之前。本章不再改数据内容或组批策略，只把"先准备完再计算"改成跨 Step 错拍：当前 Batch 计算时，Worker 准备未来 Batch，独立 CUDA Stream 同时搬运下一 Batch。

#### 7.1.1 同步数据路径留下的 GPU 空隙

设第 k 步的宿主端数据准备时间为 $t\_{\\text{host},k}$，H2D 拷贝时间为 $t\_{\\text{copy},k}$，Forward、Backward 和 Optimizer 的总计算时间为 $t\_{\\text{compute},k}$。同步 Baseline 的主线程顺序是：读 Shard、校验、组批，把三张 Tensor 阻塞式复制到 GPU，然后才提交模型计算。因而

$$t\_{\\text{sync},k} = t\_{\\text{host},k} + t\_{\\text{copy},k} + t\_{\\text{compute},k}. \\tag{7.1}$$

数据阶段没有可与之并行的 GPU 工作。即使它只有几毫秒，这几毫秒也全部暴露在关键路径上。数据路径不需要占用 CUDA Core 也能让 GPU 等待：问题来自提交顺序，而不是两类工作争用同一计算单元。

错拍路径在第 k 步计算期间准备和搬运第 $k+1$ 个 Batch。设这一跨步数据阶段耗时为

$$t\_{\\text{supply},k+1} = t\_{\\text{host},k+1} + t\_{\\text{copy},k+1}. \\tag{7.2}$$

理想稳态下，下一步仍然可见的数据时间为

$$t\_{\\text{visible},k+1} \\approx \\max(0,, t\_{\\text{supply},k+1} - t\_{\\text{compute},k}) + t\_{\\text{queue},k+1}. \\tag{7.3}$$

其中 $t\_{\\text{queue},k+1}$ 是主线程等待 Worker 交付未来 Batch 的时间。只要当前计算比下一批的准备和拷贝更长，稳态数据工作就可以被完全覆盖。首批没有前一步计算可供隐藏，尾批则没有后续 Batch 需要发起；这是流水线的填充和排空边界。

#### 7.1.2 Pinned Memory 与异步拷贝的条件

本章的 Host Batch 包含 input\_ids、attention\_mask 和 labels。它们在 CPU 上都是 $\[B, T\_{\\text{max}}\]$、int64 Tensor；正式实验中 $B = 1$、$T\_{\\text{max}} \\leq 512$。复制完成后，它们归 cuda:0 上的 Rank 0 所有。模型输出的 Logits Shape 为 $\[B, T\_{\\text{max}}, V\]$，dtype 为 FP32，V 是词表大小。

普通 pageable 内存可被操作系统换出，DMA 引擎不能直接假定它的物理页始终固定。从 pageable 源复制到 GPU 时，运行时通常需要先把数据搬到临时 page-locked 缓冲区，再发起 DMA。这个中间暂存步骤会阻碍主机端正的异步提交。Pinned Memory 用页锁定换取可直接 DMA 的稳定源地址，是可重叠 H2D 的必要条件之一。

`non_blocking=True` 只表示调用者不在这次 `.to` 上等待拷贝完成。它不会自动创建独立 Stream，也不会自动防止计算读到未完成的 Tensor。实现重叠需要同时满足四个条件：源 Tensor 在 Pinned Memory；拷贝提交到非默认 CUDA Stream；计算在另一 Stream 上有足够长的工作；事件依赖保证消费者等到对应拷贝完成。Pinned 源缓冲区在事件完成前也不能被覆写或复用。

#### 7.1.3 两条 Stream 之间的事件依赖

对第 k 个 Batch，拷贝流 $S\_{\\text{copy}}$ 先依次提交三张 Tensor 的 H2D，再记录事件 $E\_k$。计算流 $S\_{\\text{compute}}$ 在使用该 Batch 前建立

$$S\_{\\text{compute}}.\\texttt{wait\_event}(E\_k). \\tag{7.4}$$

这个依赖只阻止后续计算越过 $E\_k$，不会要求主机线程等待整张 GPU。运行时因此可以在 $S\_{\\text{compute}}$ 执行第 k 步时，让 $S\_{\\text{copy}}$ 处理第 $k+1$ 个 Batch。

图 7.1 把同步与错拍路径放在同一条向右的时间轴上。上半部中，青色数据块完整插在两个深蓝计算块之间，橙色描边标出这段暴露在关键路径上的数据等待。下半部中，下一批从 Pinned Memory 进入拷贝流，青色拷贝块与当前深蓝计算块在时间上重叠；橙色圆点是拷贝完成事件，下一个计算块只能在该事件之后开始。图中块的宽度只表示时间关系，不是本章实测毫秒数的比例绘图。

本章源码使用同一个事件建立消费前的顺序关系，具体 API 是主机端的 `Event.synchronize()`。式 7.4 写的则是 `Stream.wait_event()`。前者会让 CPU 等待当前 Batch 拷贝的剩余时间，后者只向计算流插入依赖。两者都能防止计算早于拷贝；它们的主机线程阻塞语义不同，源码解析会按当前实现说明。

#### 7.1.4 双缓冲的错拍次序

预取 Loader 保留两个逻辑位置：`current` 指向下一个要返回的 Host Batch，`_gpu` 指向它在 GPU 上的对应 Tensor。启动时先发起第 0 批拷贝。之后每次取数都遵守以下次序：

1.  等待当前 Batch 的拷贝事件；
2.  先保存当前 `current` 和 `_gpu` 作为本次返回值；
3.  从有界队列取出下一个 Host Batch，立即在拷贝流发起它的 H2D；

---

**图 7.1** 同步串行与双缓冲错拍。同步路径的数据准备与 H2D 完整占在两段 GPU 计算之间；预取路径使用 Pinned Memory 和独立拷贝流，把下一批拷贝与当前计算重叠。橙色圆点表示下一批计算必须等待的拷贝完成事件。时间块不按实测比例绘制。

4.  返回刚才保存的 Batch，让训练步体开始计算。

这个顺序实现"计算 k，拷贝 k + 1"。第 2 步必须在发起下一批前完成，因为发起函数会覆盖 current、\_gpu 和当前事件。若先覆盖再取返回值，主线程会把第 k + 1 批送进第 k 步，表面 Shape 仍然合法，样本顺序却已经错了。

### 7.1.5 有界队列与异常传播

预取 Worker 与训练主线程的速度可能不同。无界队列会让较快的 Worker 不断产生 Pinned Batch，使宿主内存随 Epoch 长度增长。设队列深度为 D，单个 Batch 三张 Tensor 的字节数为

$$m\_b = \\sum\_{X \\in {ids, mask, labels}} \\text{numel}(X) \\cdot \\text{element\_size}(X). \\quad (7.5)$$

若各 Batch Shape 不同，取上界 $m\_{\\max}$，则队列内的 Tensor 内存满足

$$M\_{\\text{queue}} \\leq D \\cdot m\_{\\max}. \\quad (7.6)$$

总的 Pinned 内存还要加上已从队列取出、正在拷贝或由调用者持有的 Batch。式 7.6 只给出队列本身的硬上界，不把 Python、线程栈或 Shard Reader 计入其中。本章固定 D = 2，没有扫描队列深度。

队列另一个容易被忽略的安全问题是 Worker 失败。如果子线程只是停止生产，主线程可能永久阻塞在 `queue.get()`。本章用 None 作为结束哨兵，同时在 Worker 对象上保留原始异常。主线程取到哨兵或正常 Batch 后都检查错误，将子线程失败以异常链的形式重新抛出。这些代码不直接提高 Token/s，但它们避免了无界内存增长和无错误信息的死等。

### 7.1.6 可隐藏量与收益上限

把同步路径的数据侧暴露时间记为

$$t\_{\\text{data,sync}} = t\_{\\text{host}} + t\_{\\text{copy}}. \\quad (7.7)$$

预取不能节省比它更多的 Step 时间，因此理论上界为

$$0 \\leq t\_{\\text{hidden}} \\leq t\_{\\text{data,sync}}. \\quad (7.8)$$

$$\\frac{t\_{\\text{hidden}}}{t\_{\\text{step}}} \\leq \\frac{t\_{\\text{data,sync}}}{t\_{\\text{step}}}. \\quad (7.9)$$

本章实测（RTX 3080 Ti, $B = 1$, $T\_{\\max} = 512$）给出三层数字。同步路径的整个数据窗口均值约 1.00 ms，其中阻塞 H2D 约 0.88 ms、Shard 读取与组批约 0.11 ms；Step P50 约 226.8 ms，数据侧占比

$$\\frac{1.00}{226.8} \\times 100% \\approx 0.44%. \\quad (7.10)$$

预取路径把这个窗口里的设备端阻塞等待压到微秒量级，但窗口本身没有消失：主线程还要在同一窗口内向拷贝流提交下一批的三个非阻塞拷贝并记录事件，这部分宿主端提交成本与被隐藏的阻塞拷贝同一量级。因此端到端 Step 时间在本章不会观察到可见变化。只有数据侧进入可观比例时，例如大语料在线 Tokenize、未缓存分词器，或更小模型把计算 Step 缩短后，这个机制才可能转化成可见的端到端收益。数据侧进入百毫秒量级的条件在本章没有出现，也没有实测。

理论中的 Host Batch、有界队列、拷贝流和事件，分别对应源码中的 HostBatch、PrefetchWorker.queue、copy\_stream 和 current\_event。SyncBatchLoader.next\_batch 实现式 7.1 的串行顺序，PrefetchBatchLoader.next\_batch 实现式 7.3 的跨步错拍。本章不引入多进程 DataLoader、多 Worker、Pinned Memory 池化、CUDA Graph、BF16、梯度累积或分布式训练。

### 7.2 源码解析

#### 7.2.1 有界队列中的未来 Batch

PrefetchWorker 的输入是 ShardCorpus、完整 Batch 成员计划、Pad ID、队列深度和是否 Pin Memory。这些输入都属于 Rank 0 进程；Worker 是该进程内的 daemon 线程，不是独立 Rank。它的输出是 CPU 上的 HostBatch 或结束哨兵。

构造函数用 queue\_depth 把队列槽位限制为 $D$。当队列已满，Worker 在 put 处等待消费者，不会继续分配 Pinned Batch。队列深度小于 1 时直接报错，避免一个永远无法交付数据的队列。

finally 保证正常结束和异常结束都会向队列写入 None。物化失败时，原始异常先保存到 self.error；主线程调用 check\_error 时再以它作为 RuntimeError 的 cause 抛出。易错点是只写哨兵而丢掉原异常，这样主线程只能看到数据结束，无法分辨正常 EOF 和 Worker 失败。

#### 7.2.2 先物化 CPU Batch，再按条件 Pin Memory

materialize\_host\_batch 按已固定的成员索引读取 Shard，然后调用与第 06 章相同的 pad\_pairs。输入中每条记录的 IDs 和 Labels 是 CPU 上 $\[1, L\_i\]$、int64 Tensor；

### 7.2.3 同步 Loader 的串行顺序

SyncBatchLoader.next\_batch 按一个完整的串行顺序返回 GPU Batch、Host Batch、物化毫秒数和 H2D 毫秒数。输出 GPU Batch 是字典，包含三张 \[B, T\_max\]、int64、Rank 0 cuda:0 Tensor。

物化阶段输出三张 Tensor 是 CPU 上 \[B, T\_max\]、int64。supervised\_tokens 是 Causal Shift 后 labels != -100 的 Python 整数计数。

pin\_host\_batch 不原地修改输入，而是构造新的 HostBatch，让三张 Tensor 的生命期一起转移。只有 pin=True 且 CUDA 可用时才调用 pin\_memory()。CPU Smoke Test 不应为了模仿 GPU 路径而触发 CUDA 初始化或同步；这条分支使同一 Loader 状态机可以在 CPU 上检查。

pad\_pairs 内部使用 Pad ID、0 Attention Mask 和 -100 Labels 初始化右 Padding 区域，再复制每条真实前缀。同步和预取路径共用这一函数，所以本章没有把 Collate 差异混入调度对照。

to\_device\_batch 使用默认的阻塞 to(device)。之后只在设备类型为 cuda 时调用 torch.cuda.synchronize，使 h2d\_ms 包含完成拷贝的等待。如果 CPU 分支也无条件调用 CUDA 同步，Smoke Test 会不再是 CPU-only，无 CUDA 环境还会直接失败。

### 7.2.4 预取 Loader 启动首批与独立拷贝流

start 先把设备标准化为 torch.device。CUDA 路径才创建 copy\_stream；CPU 路径保持 None。然后启动 Worker，阻塞取出首个 Host Batch，并在正式训练循环前发起它的拷贝。

\_next\_host 在拿到哨兵后先检查 Worker 异常；正常 Batch 也会执行同样的错误检查，避免队列中已经缓冲的旧 Batch 把异常延迟到 Epoch 末尾。

CUDA 分支在拷贝流上依次搬运三张 Tensor，均设置 non\_blocking=True，随后在同一 Stream 记录事件。Stream 内顺序性保证事件只会在三次拷贝都完成后变为已完成。CPU 分支则调用普通 to\_device\_batch，并把事件留为 None。

### 7.2.5 覆盖前捕获返回值

next\_batch 返回已预发起的 GPU Batch、其 Host Batch、当前拷贝剩余暴露时间和队列等待时间。对 CUDA 路径，第一段使用 current\_event.synchronize() 测量上一步提交的 H2D 还剩多久。它是主机等待，并未调用计算流的 wait\_event(...)。

#### Listing 7.3：共享组批与条件式 Pinned Memory

```
def materialize_host_batch(corpus: ShardCorpus, members: Sequence[int], pad_token_id: int) -> HostBatch:
    pairs = [corpus.materialize(index) for index in members]
    batch = pad_pairs(pairs, pad_token_id)
    return HostBatch(
        members=tuple(members),
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        labels=batch.labels,
        supervised_tokens=batch.supervised_tokens,
    )

def pin_host_batch(batch: HostBatch, pin: bool) -> HostBatch:
    """Copy the host batch into page-locked memory when CUDA is available."""
    if not pin or not torch.cuda.is_available():
        return batch
    return HostBatch(
        members=batch.members,
        input_ids=batch.input_ids.pin_memory(),
        attention_mask=batch.attention_mask.pin_memory(),
        labels=batch.labels.pin_memory(),
        supervised_tokens=batch.supervised_tokens,
    )
```

第 233～234 行先把 `self._gpu` 和 `self.current` 捕获到局部变量，然后第 239 行才调用 `_issue(nxt)`。这个先后顺序是双缓冲的样本身份保证：`_issue` 会立即覆盖对象字段，因而返回值必须先保存。

队列等待记在 `supply_ms`。事件剩余记在 `exposed_ms`。末批没有下一 Batch，因而第一个字段保持 0。

#### 7.2.6 同一训练步体的人口

Loader 之后，`train_device_batch_step` 只接收已在 `cuda:0` 上的三张 `[B, Tmax]`、`int64` Tensor、Rank 0 FP32 模型、AdamW 和梯度裁剪阈值。函数开头将模型切到训练模式并清梯度，同步 GPU 后开始 Wall Clock 与 CUDA Event 记账。

#### Listing 7.4：步内物化与阻塞 H2D 的同步 Baseline

```
def next_batch(self) -> tuple[dict[str, torch.Tensor], HostBatch, float, float]:
    """Return (gpu_batch, host_batch, materialize_ms, blocking_h2d_ms)."""
    if self.position >= len(self.batches):
        raise StopIteration
    start = time.perf_counter()
    batch = materialize_host_batch(self.corpus, self.batches[self.position], self.pad_token_id)
    batch = pin_host_batch(batch, self.pin)
    materialize_ms = (time.perf_counter() - start) * 1000
    copy_start = time.perf_counter()
    gpu_batch = to_device_batch(batch, self.device)
    if self.device.type == "cuda":
        torch.cuda.synchronize(self.device)
    h2d_ms = (time.perf_counter() - copy_start) * 1000
    self.position += 1
    return gpu_batch, batch, materialize_ms, h2d_ms
```

`batch_loss` 使用 `token_mean`，在 Causal Shift 后只对 `labels != -100` 的位置取平均。随后的 Backward、全局梯度裁剪和 AdamW Step 没有 Loader 分支。

计算步体在入口和结束都调用 `torch.cuda.synchronize(device)`，Wall Clock 因而覆盖完整计算主体。CUDA Event 分别给出 Forward、Backward 和 Optimizer 时间。数据等待由 Loader 在步体之外单独记录：同步路径是物化加阻塞 H2D，预取路径是事件剩余加队列等待。这个边界使本章的数据窗口可以从结果 JSON 重算。

```
def next_batch(self) -> tuple[dict[str, torch.Tensor], HostBatch, float, float]:
    """Return the pre-issued batch; issue the copy for the next one.

    Returns (gpu_batch, host_batch, exposed_copy_ms, supply_ms). The
    exposed copy is the residual time of the H2D issued one step earlier
    (event synchronize); the supply time is the queue wait for the batch
    after next. Both are expected to be near zero when the overlap works.
    """
    if self.current is None or self.position >= len(self.worker.batches):
        raise StopIteration
    copy_start = time.perf_counter()
    if self.current_event is not None:
        self.current_event.synchronize()
    exposed_ms = (time.perf_counter() - copy_start) * 1000
    supply_ms = 0.0
    returned_gpu = self._gpu
    returned_host = self.current
    if self.position + 1 < len(self.worker.batches):
        supply_start = time.perf_counter()
        nxt = self._next_host()
        supply_ms = (time.perf_counter() - supply_start) * 1000
        self._issue(nxt)
    self.position += 1
    return returned_gpu, returned_host, exposed_ms, supply_ms
```

Listing 7.7: 捕获当前 Batch，再预发起下一 Batch

#### 启动 Worker 并预发起首个 Batch

```
def start(self, device) -> None:
    self.device = torch.device(device)
    if device.type == "cuda":
        self.copy_stream = torch.cuda.Stream(device)
    self.worker.start()
    self._issue(self._next_host())

def _next_host(self) -> HostBatch:
    item = self.worker.queue.get()
    if item is None:
        self.worker.check_error()
        raise StopIteration
    self.worker.check_error()
    return item
```

Listing 7.5: 启动 Worker 并预发起首个 Batch

#### 侧流异步 H2D 与完成事件

```
def _issue(self, batch: HostBatch) -> None:
    """Copy the batch on the side stream without blocking the CPU."""
    if self.copy_stream is not None:
        with torch.cuda.stream(self.copy_stream):
            gpu_batch = {
                name: getattr(batch, name).to(self.device, non_blocking=True)
                for name in BATCH_FIELDS
            }
            event = torch.cuda.Event()
            event.record(self.copy_stream)
    else:
        gpu_batch = to_device_batch(batch, self.device)
        event = None
    self.current = batch
    self._gpu = gpu_batch
    self.current_event = event
```

Listing 7.6: 侧流异步 H2D 与完成事件

#### 7.3 实验分析

##### 7.3.1 环境、对照与运行方式

正式结果由 RTX 3080 Ti 重跑产生，逐 Step 原始记录与环境快照保存在 results\_RTX3080ti/chapter\_07/。服务器使用 1 张 NVIDIA GeForce RTX 3080 Ti 12GB，驱动 595.71.05，Python 3.12.3，PyTorch 2.8.0+cu128，CUDA 12.8，NCCL 2.27.3。节点 4 卡同属 NUMA 0，卡间拓扑为 NODE/PIX；本章只用其中 1 卡，World Size、DP、TP、PP degree 均为 1，没有 GPU 间通信。正式 dtype 为 FP32，TF32 关闭，Attention 使用 Eager 实现。

12GB 显存装不下前几期在 24GB 卡上使用的 B = 4、L = 512 FP32 配置，本章正式配置为 B = 1、512 条样本、整 Epoch 512 个 Batch、扣除 4 个 Warm-up Step 后测量 508 Step，双路径交替重复 3 次。其余口径与前几期一致：最大长度 512、Assistant-only Labels、token\_mean、AdamW、学习率 (2 \\times 10^{-5})、权重衰减 0.1、梯度裁剪阈值 1、种子 20260912；单 Worker、队列深度 2、两条路径消费同一 Token Shard 和同一 Batch 计划。Baseline 每步在主线程内读取 Shard、校验、组批，再阻塞式 H2D 到默认流；Variant 用 1 个 Worker 线程向深度 2 的有界队列预取 Pinned Host Batch，并在独立 CUDA Stream 上双缓冲地发起 non\_blocking H2D。唯一改变是数据准备与 H2D 相对当前计算的调度时机。

从 chapter\_07/ 依次运行：

```
CUDA_VISIBLE_DEVICES=" python smoke_test.py
python compare_correctness.py --batch-size 1 \
    --output correctness-results.local.json
python benchmark.py --batch-size 1 \
    --output benchmark-results.local.json
```

CPU Smoke Test 不下载模型、不占用 GPU；后两条命令使用一张 GPU。同步数据等待包括 Shard seek/read、校验和、pad\_pairs 与阻塞 H2D 及同步；预取数据窗口是整个 next\_batch 调用，包含事件剩余、队列等待和向拷贝流提交下一批拷贝的宿主端成本。Forward、Backward 和 Optimizer 用 CUDA Event 计时，Step 主体用同步边界内的 Wall Clock 计时；Checkpoint 和 GPU 遥测查询不在这些时间中。

运行前的判据分为两层。语义层要求两条 Loader 交付完全一样的设备 Batch，同种子的逐步 Loss 和梯度范数不变，Worker 失败可见。调度层要求首批之后的事件剩余和队列等待降到微秒量级。若这两层均通过而 Step Time 和 Token/s 仍无可分辨变化，结论就应是"机制工作，但可隐藏的量太小"。

```
def train_device_batch_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    gpu_batch: dict[str, torch.Tensor],
    device: torch.device,
    max_grad_norm: float,
    collect_telemetry: bool = True,
) -> dict[str, float]:
    """Same body as train_batch_step for a batch already on the device."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    wall_start = time.perf_counter()
    events[0].record()
    logits = model(gpu_batch["input_ids"], attention_mask=gpu_batch["attention_mask"])
    loss = batch_loss(logits, gpu_batch["labels"], "token_mean")
    forward_end = torch.cuda.Event(enable_timing=True)
```

Listing 7.8: 已在设备上的 Batch 进入共享步体

```
    forward_end.record()
    loss.backward()
    events[1].record()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    events[2].record()
    torch.cuda.synchronize(device)
    step_ms = (time.perf_counter() - wall_start) * 1000
    metrics = {
        "forward_time_ms": float(events[0].elapsed_time(forward_end)),
        "backward_time_ms": float(forward_end.elapsed_time(events[1])),
        "optimizer_time_ms": float(events[1].elapsed_time(events[2])),
        "step_time_ms": step_ms,
        "loss": float(loss.item()),
        "gradient_norm_before_clip": float(grad_norm.item()),
    }
```

Listing 7.9: Backward、梯度裁剪、AdamW 与分段计时

#### 7.3.2 三层正确性证据

第一层是整个 Epoch 的设备 Batch 身份。同步 Loader 和预取 Loader 按同一 Batch 计划交付 512 个 Batch，逐批比较 input\_ids、attention\_mask 和 labels；不一致数为 0/512，容差为 0。这一层可以发现双缓冲覆盖顺序、遗漏 Batch 或重复 Batch 的错误。

第二层是整 Epoch 训练轨迹。两个模型从相同权重和随机状态出发，各执行 512 个完整 Step。首步 Loss 均为 4.102053642272949，末步均为 1.7510268688201904；512 个逐步 Loss 的不一致数为 0。比较脚本还对每步 gradient\_norm\_before\_clip 做精确相等断言，512 步全部通过。这里的"逐位一致"来自相同设备 Tensor、相同 FP32 计算路径和同一步体，不是把一个宽容差当成相同。同一对照在 L = 384 下又完整重跑一次：0/512 Batch 不一致，首步 Loss 4.1608357429504395、末步 1.8605318069458008，512 步零不一致，说明结论不绑定单一长度。

第三层是 Worker 韧性。CPU Smoke Test 确认队列实际深度不超过配置上界；注入的物化异常通过 check\_error 回到主线程，RuntimeError 的 cause 保留原始异常。这层不检查数值等价，它检查异步生产者不会静默越界或失败。

#### 7.3.3 数据窗口与端到端吞吐

表 7.1 汇总 3 次重复的均值，每次有 508 个测量 Step。Step Time 一行先对每次求 P50，再对 3 个 P50 取均值；数据窗口按逐 Step 均值再对重复取均值，并在表中列出两个分量。

**表 7.1：同步与预取路径在 RTX 3080 Ti 上的三次重复均值**

| 指标 | 同步路径 | 预取路径 |
| --- | --- | --- |
| Step Time P50 | 226.8 ms | 226.8 ms |
| 数据窗口（next\_batch 全程） | 1.003 ms | 1.056 ms |
| 阻塞拷贝或事件剩余 | 0.879 ms | 0.005 ms |
| 物化或队列等待 | 0.111 ms | 0.016 ms |
| 有效监督 Token/s | 1289.3 | 1290.1 |
| Forward / Backward / Optimizer | 60.4 / 97.2 / 69.6 ms | 60.4 / 97.2 / 69.6 ms |
| 峰值 allocated 显存 | 10.35 GiB | 10.35 GiB |

重叠机制工作的直接证据是设备端等待的塌缩。同步路径每步要等 0.879 ms 的阻塞 H2D 完成；预取路径的事件剩余只有 0.005 ms，队列等待 0.016 ms。这说明第 (k+1) 批的拷贝几乎已全部在第 (k) 步计算期间完成，Worker 也能在主线程取数前把 Batch 放入队列——式 7.3 描述的覆盖真实发生了。

但是表中的数据窗口整体并没有缩小。预取路径的 next\_batch 在等待事件和取队首之后，还要在同一测量窗口内向拷贝流提交下一批的三个 non\_blocking 拷贝并记录事件；这段宿主端提交成本约 1 ms，与同步路径被隐藏的阻塞拷贝同一量级。也就是说，被移出关键路径的是设备端的 DMA 等待，而不是数据路径的全部宿主成本；两种口径的边界在计时小节已写明，混用会得出错误结论。

端到端吞吐给出了零结果。两条路径的 Step P50 舍入到 0.1 ms 后都是 226.8 ms；吞吐均值为 1289.3 对 1290.1 有效监督 Token/s，差 0.8 Token/s。同一路径 3 次重复本身的波动更大：同步路径三次重复为 1274.4、1285.2、1308.2 Token/s，最大最小差 33.8 Token/s。均值差远小于这个运行间尺度，本次实验不支持预取提高当前端到端吞吐，也不支持它使吞吐下降。

峰值 allocated 显存两条路径都是 10.35 GiB，峰值 reserved 约 11.3 GiB，已贴近 12GB 卡的上限。这也解释了本章为什么以 B = 1 作为正式配置：B = 4、L = 512 的 FP32 配置在这张卡上无法容纳。Pinned Memory 位于宿主端，不反映在 CUDA allocated 指标中；Host RSS 受路径交替顺序和进程保留分配影响，本章不给出精确的 Pinned 增量，可确定的只是队列槽位上限为 2。

#### 7.3.4 预取起效的条件估计

式 7.9 可以直接用于运行前判断。先在同步路径上把数据准备和 H2D 单独计时，再除以同口径的 Step Time。本章这个比例是 0.44%：即使把整个数据窗口清零，Step Time 的变化也在测量波动之内；再加上提交下一批拷贝的宿主成本仍留在窗口里，可改善空间进一步收窄。若数据侧已接近计算时间的可观比例，式 7.3 才显示出大的隐藏空间。

本章 README 列出了三类可能条件：大语料上的在线 Tokenize、未缓存分词器，以及更小模型造成的更短计算 Step。它们分别增大分子或缩小分母。按第 06 章的外推框架，数据侧进入百毫秒量级后，预取才可能对端到端时间具有可观影响。这些条件在本章的 512 条短样本、带缓存 Shard 数据路径和 Qwen3-0.6B FP32 Step 中没有出现，百毫秒数据侧也未实测。

#### 7.3.5 失败记录与结论边界

本章没有 OOM 或 Benchmark 失败配置记录。需要保留的负结果有两个：一是数据窗口整体没有缩小，宿主端提交成本替代了设备端阻塞等待；二是端到端吞吐差值（0.8 Token/s）小于同路径重复波动（最大最小差 33.8 Token/s）。Worker 异常注入是有意的韧性测试，不是实验故障；它证明异步生产者失败时主线程会收到原因，而不是永久等待。

可以推广三条机制性结论。第一，Worker 预取、Pinned Memory、独立拷贝流和完成事件可以在不改变 Batch 内容和训练步体的前提下，把设备端数据等待压到微秒量级；512 个设备 Batch 逐位一致、512 步 Loss 与梯度范数逐位一致是当前实现的机器验证。第二，重叠收益的上限是同步路径原本暴露的数据时间；先测数据侧占比，再决定是否引入预取。第三，事件依赖、Pinned 源缓冲生命期、有界队列和异常传播是这条异步路径的安全条件，它们不能用"大多数时候来得及"代替。

测量数字的适用范围更窄。1.003 ms、1.056 ms、0.005 ms、226.8 ms、1289.3/1290.1 Token/s 和 10.35 GiB 只对应当前 Token Shard 实现、sft\_mini\_512.jsonl 前 512 条、单 Worker、队列深度 2、B = 1、L = 512、Qwen3-0.6B、FP32、TF32 关闭、Eager Attention 和这台 RTX 3080 Ti，且每个配置只测了 3 次重复。百毫秒数据侧的起效条件只是外推，本章未实测。多 Worker/多进程、CUDA Graph、Pinned Memory 池化、更大队列深度、BF16、梯度累积和分布式训练也都未实测。

还有一项源码级边界需要单独保留。当前实现调用 Event.synchronize()，由主机端等待当前拷贝。README 的调度约定则写作计算流 wait\_event。本章按源码解释实测路径，并把 wait\_event 作为流间依赖的理论形式；二者不应在 API 语义上写成同一个操作。

![[Assets/7f614095e956987d1fd237b24a630c8c_MD5.jpg|Image]]![[Assets/8f109ef8ff81f03909cbd890da631dc0_MD5.jpg|Image]]![[Assets/38e8a2a27a6765cd6359af5cec89e158_MD5.jpg|Image]]![[Assets/07ca6c4649cc387298c879ae0681464b_MD5.jpg|Image]]![[Assets/c061429e777fdd436acd3803f8d40c97_MD5.jpg|Image]]![[Assets/c6c321464dd67ca4996f58265a0b7aa6_MD5.jpg|Image]]![[Assets/4e41a33506d2f7647c7627630bc96d54_MD5.jpg|Image]]![[Assets/9d2bc5783e6f431f6064410ca8a6ce2c_MD5.jpg|Image]]![[Assets/62bee992fcb48b6c5214b8999c478085_MD5.jpg|Image]]![[Assets/20beb7659376e8a16b0eeb00392913cb_MD5.jpg|Image]]![[Assets/d3288a9b95b500a99e85200d1f065056_MD5.jpg|Image]]![[Assets/223adf0f3599334a4142e620acaacdfb_MD5.jpg|Image]]![[Assets/10aebbdb741fac4ea2b684d78f68d827_MD5.jpg|Image]]![[Assets/16d35f888533205ff42271ec4b164b43_MD5.jpg|Image]]![[Assets/5385761c5687919fec201c18477696a5_MD5.jpg|Image]]![[Assets/4e8230cffe62ee41b5e204f3172086f8_MD5.jpg|Image]]![[Assets/77737077beced53730a3340fbf451a63_MD5.jpg|Image]]

第 06 章已经把 Chat Template 和 Tokenize 移出了训练热路径，每个 Batch 可以直接从离线 Token Shard 读取。但是，Shard 寻址与校验、右 Padding 组批和 Hostto-Device（H2D）拷贝仍然可能占在 GPU 计算之前。  
本章不再改数据内容或组批策略，只把“先准备完再计算”改成跨 Step 错拍：当前 Batch 计算时，Worker 准备未来 Batch，独立 CUDA Stream 同时搬运下一 Batch。进一步提升训练的吞吐。  
#大模型 #人工智能 #AIInfra

识别 19,418 字 · 本次未扣积分 · 积分余额 1200

AI整理设置可以[点此调整](https://my.bijitongbu.site/settings)

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/a5d97bd7-0e66-41f4-af40-db16f118e566?u=https%3A%2F%2Fwww.xiaohongshu.com%2Fdiscovery%2Fitem%2F6ac0eb2f0000000015011f3b%3Fapp_platform%3Dios%26app_version%3D9.48%26share_from_user_hidden%3Dtrue%26xsec_source%3Dapp_share%26type%3Dnormal%26xsec_token%3DCBFt9Lr8FChRpJVJxYz1sLCQc3YQO2PKRt9Ty6npKfHD0%3D%26author_share%3D1%26xhsshare%3DWeixinSession%26shareRedId%3DN0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8%26apptime%3D1791036139%26share_id%3D27ea0c4218744f28815409f4f616b41d%26track_code%3D7XijSRVuFj6&s=vtoa)