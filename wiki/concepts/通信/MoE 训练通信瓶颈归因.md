---
title: MoE 训练通信瓶颈归因
tags: [AI-Infra, 通信, 训练, MoE, Profile]
aliases: [通信归因, Communication Attribution, MoE 训练通信占比, 按并行维度归因]
status: active
last_reviewed: 2026-09-28
sources:
  - raw/PDFs/2607.20145v3.pdf
  - https://arxiv.org/abs/2607.20145
---

# MoE 训练通信瓶颈归因

一句话定义:把训练一步里的通信延迟**按"诱发它的并行维度"归属**(TP+DP 归约类 / PP 点对点 / EP AllToAllV),再看它占通信与占全量的两个分母——由此得出的排序是"场景函数"而非模型属性,昇腾万亿 MoE 训练实测显示 **All-to-All 只占通信的 14.5%,远不是瓶颈**。

## 核心要点

- **归因方法(可直接复制)**:对 profile 的所有 rank 聚合,把每个 collective / P2P 原语归属到诱发它的并行维度——专家并行(AllToAllV token dispatch/combine)、流水线并行(级间激活与梯度的 Send/Receive)、张量/数据并行(层内归约与分片参数/梯度交换的 AllReduce、AllGather、ReduceScatter);然后同时报「占通信 %」与「占全量 %」两个分母。来源:SLAI T-Rex 论文表 1(§2.1)。
- **一手实测(DeepSeek-V4-Pro 1.6T,Ascend 910C,GBS=1024)**:通信占**总设备 kernel 时间的 52.2%(40.76 s)**,内部排序为

  | 并行维度 | 原语 | 延迟 (s) | 占通信 | 占全量 |
  |---|---|---|---|---|
  | Tensor / Data (TP+DP) | AllReduce, AllGather, ReduceScatter | 19.71 | **48.4%** | 25.2% |
  | Pipeline (PP) | Send, Receive (P2P) | 14.95 | 36.7% | 19.2% |
  | Expert (EP) | AllToAllV(MoE dispatch/combine) | 5.91 | **14.5%** | 7.6% |
  | Misc. | Broadcast, others | 0.18 | 0.4% | 0.2% |

- **与推理侧叙事方向相反**:本库主线([[wiki/concepts/推理/MoE 通信]]、[[wiki/concepts/论文/DeepEP 通信内核]]、[[wiki/concepts/论文/NCCL EP]])以「MoE 的瓶颈是 All-to-All」为中心。两者不矛盾,**差异是场景函数**:① 消息尺寸——训练 GBS=1024 的 A2A 是大消息(带宽受限、被高速互联高效吸收),Decode 的 A2A 是小消息(延迟受限,才需要 low-latency 模式);② 原语频次——训练每层有 TP AllReduce + 分片参数 AG/RS + 梯度 AllReduce,频次远高于每 MoE 层 2 次 A2A;③ 拓扑域——超节点把 EP 组整个放进高速 scale-up 域,跨节点 A2A 才是推理侧痛点。
- **PP 的 36.7% 主要是"接收侧阻塞"**:论文明确该部分「driven largely by receive-side stalls that reflect stage-level bubbles and load imbalance」——即 PP 通信时间里相当一部分不是链路传输,而是**级间负载不均与 bubble 的投影**。把它当作纯带宽问题去优化会走偏。
- **"暴露占比"与"绝对成本"是两个独立轴**:同一论文把端到端延迟拆为 Computing 41% / **Communication (not overlapped) 38%** / Pipeline bubble 7% / NPU idle 15%。38% 的未重叠通信若被完全遮蔽,等效于把计算占比推到近 79%,而**通信本身一分未变**。NCCL 侧绝大多数工作优化的是绝对成本(算法/协议/channel/symmetric kernel),这条轴常被忽略。
- **由此推出的优先级准则**:先问「这个通信能不能不存在」(并行组定义层,如 Parallel Folding 让 ETP 的 AG/RS 直接消失),再问「能不能重叠」(调度层),最后才问「能不能更快」(kernel/协议层)。实测的 MFU 阶梯与此一致:优化并行 11.67%→25.80%(+14.13 pp),NPU-CPU 协同 +1.20 pp,kernel 优化 +7.22 pp——**最大一块来自并行/通信编排,不是 kernel**。
- **元数据同步是通信栈的一等成本**:MoE dispatch 的 per-expert split sizes 要等路由完成才能确定,在 `before_ep_alltoall` 处造成一次阻塞式 D2H 同步,昇腾实测约 **393 µs NPU 空闲**。它与"通信慢"无关,是"为准备一次通信而做的 host-device 往返"。两条解法路线:**掩盖**(把与路由无关的共享专家前移填坑)与**消除**(设备发起,见 [[wiki/concepts/论文/GIN 设备发起网络通信]]、[[wiki/concepts/通信/NCCL Device API]])。

## 判据模板(用于自己的 profile)

1. 采集一步内全部 collective / P2P 记录,标注所属并行组(TP/DP/PP/EP/CP)。
2. 算三个数:通信 / 总设备时间、各维度 / 通信、各维度 / 总时间。
3. 对最大项追问:**它是链路传输、还是等待(接收侧阻塞 / bubble / 同步)?**
4. 对第二大项追问:**它能不能通过改并行组定义而不存在?**
5. 只有当某原语既占大头、又无法删除、又无法重叠时,才进入 kernel/协议优化。

## 与其他概念的关系

- 一手来源:[[wiki/concepts/论文/SLAI T-Rex Ascend 后训练]](表 1、图 2、图 5、§2.2)
- 对照场景:[[wiki/concepts/推理/MoE 通信]](推理侧 All-to-All 叙事)、[[wiki/concepts/论文/DeepEP 通信内核]]、[[wiki/concepts/论文/NCCL EP]]
- 原语:[[wiki/concepts/通信/AllReduce]]、[[wiki/concepts/通信/集合通信原语]]
- 拓扑前提:[[wiki/concepts/通信/卡间互联与超节点]](「高频通信留高速域」原则的实证)
- 调度后果:[[wiki/concepts/论文/DualPipe 流水线调度]](其收益前提正是本卡第 3 条)
- 并行维度:[[wiki/concepts/训练/张量并行]]、[[wiki/concepts/训练/流水线并行]]、[[wiki/concepts/训练/专家并行 EP]]、[[wiki/concepts/训练/数据并行]]
- 计时工具:[[wiki/concepts/通信/nccl-tests AllReduce 端到端流程]]、[[wiki/concepts/通信/AGxLL_R Kernel 阶段完成时间测量]]

## 应用/示例

- **昇腾万亿 MoE 训练**:见上表,EP A2A 仅 14.5%,故团队放弃 DualPipeV 改用 VPP(去压主导的流水线 bubble)。
- **GPU 侧待测**:H100/H800 8× 单机 TP=8 + EP 组合下,梯度 AllReduce 与 A2A 谁占大头?库内尚无同格式的归因表,这是本卡列出的第一个可自做实验。

## 待深挖(知识缺口)

- GPU + NCCL 上复现这张归因表(需把 ProcessGroup 的 collective 打点与并行组绑定),验证「TP+DP 归约 > PP P2P > EP A2A」是否也成立,还是昇腾特有
- PP 接收侧阻塞与真实级间 bubble 的拆分:36.7% 里有多少是链路时间
- Parallel Folding 消除 ETP AG/RS 的**定量**通信量对比(论文只给定性结论)
- 掩盖 vs 消除 393 µs D2H 同步的适用边界:若没有共享专家、或共享专家路径很重,前移技巧是否失效
- 设备发起路线(NCCL Device API / GIN)在训练侧(而非推理侧)的实测收益
- 昇腾 HCCL 分层环 AllReduce 的算法与实测带宽/延迟(论文图 3 点名 Hierarchical Ring AllReduce (HCCL) 但正文无细节)
