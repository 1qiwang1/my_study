---
author: asueeer
source: 微信公众号
url: https://mp.weixin.qq.com/s?__biz=MzIxNTUyMzE3NA==&mid=2247485377&idx=1&sn=f1adbb05b0aa1a20bb0cc0aa813a2562&chksm=969dee768a765a57e62d60493fbbc40f89b02c55c50ce68690612e371eea762bb41eff713475&mpshare=1&scene=1&srcid=0904huKg3pptPpFJojUQBcj3&sharer_shareinfo=854f5fe3766be7a04bb4e175fb6deca3&sharer_shareinfo_first=854f5fe3766be7a04bb4e175fb6deca3#rd
saved: 2026-09-04 15:02:40
tags:
  - 笔记同步助手
id: b3f86821-83aa-4b78-998b-1dda0eb48f5b
---

公众号名称：马拉卡的小课堂

作者名称：asueeer

发布时间：2026-09-02 18:37

**材料来源**:NSDI '26、OSDI '26 program,统计口径为两会中与 AI/LLM 系统直接相关的论文,跨会合并。

**目的**:梳理当前 AI 系统研究的主题分布与成熟度,为方向选择提供参考依据。

---

## 一、主题聚类

将两会相关论文按研究主题归类,共八个方向。

### 1\. RL / Post-Training 基础设施

后训练(RLHF、RLVR、reasoning RL)正从训练流程中的一个阶段,逐渐独立为一类专门的系统问题。

代表工作:

-   NSDI:RollPacker(long-tail rollout 处理)、DistRS(reward service 解耦)、RLBoost(抢占式云资源用于 RL)、MARS(多任务 agentic RL 解耦调度)、Weave(RL 协同调度)
    
-   OSDI:RLux(宏观到微观的 flow 转换)、DynaRL(动态调度)、GroupMind(group-aware 同步)、RobustRL(基于角色的容错)
    

核心问题:rollout 长尾、generation/training 资源利用率低、reward 服务难以解耦、同步开销大、异构 actor/learner 调度、抢占容错。子领域整体仍处于早期阶段,尚无收敛方案。

### 2\. LLM Serving 调度与 SLO 保障

代表工作:

-   NSDI:FastServe(iteration-level 抢占)、JITServe(信息不精确下的 SLO 保障)、HydraServe(serverless 冷启动)、Libra(负载动态分区)、FlexLLM(推理与微调 co-serving)
    
-   OSDI:Chimera(多模型 GPU 内存管理)、BatchGen(batch inference)、Simple is Better(请求调度)、以及一整个 Resource-Efficient LLM Serving session
    

核心问题:SLO 保障、长尾延迟、冷启动、多模型/多租户资源共享。这是论文数量最多、研究历史最长的方向。

### 3\. KV Cache 与长上下文

代表工作:

-   OSDI:Contextra(分层 context caching)、ECHO(KV offloading + 预取)、No Buffer No Bottleneck(zero-copy offload)
    
-   NSDI:DroidSpeak(跨微调变体 KV 共享)、Cortex(语义感知缓存)、SYMPHONY(compute-memory 解耦)、ZipLLM(模型存储压缩)
    

核心问题:长上下文下显存占用增长、offload 的带宽与拷贝开销、跨请求/跨模型的缓存复用。

### 4\. MoE 系统

代表工作:

-   NSDI:SYMI(model/optimizer state 解耦训练)、SwiftEP(buffer fusion 推理)、MuxTune(多任务微调复用)、Sparse Checkpointing for MoE
    
-   OSDI:Tessera(万亿参数异构 pipeline)、UEP(可移植专家并行通信)
    

核心问题:专家并行通信瓶颈、专家负载不均、大规模 state 的 checkpoint 开销。

### 5\. 大规模训练可靠性与静默错误(SDC)

代表工作:

-   OSDI 设有独立 session"Training Reliability and Silent Errors":SDCs in the Wild(生产环境 SDC 诊断)、Safeguarding LLM Training(3500 万 GPU 小时级在线检测)、OpGuard(bitwise alignment 调试)
    
-   NSDI:FLARE(千卡集群异常诊断)、EROICA(在线性能排障)、Checkmate(零开销 checkpoint)、Attack of the Bubbles(straggler 容忍 pipeline)
    

核心问题:千卡/万卡规模下 SDC 与 straggler 的定位难度、checkpoint 与恢复开销、系统可观测性。

### 6\. 集合通信与 AI 网络 Fabric

代表工作:

-   NSDI:ForestColl(异构 fabric 最优 collective)、FAST(all-to-all 调度)、HeteCCL(异构集群 collective)、Matryoshka(超大规模 DCN 设计,Meta)、Arcadia(跨层网络仿真,Meta)
    
-   OSDI:UEP、An Extensible Software Transport Layer for ML、Syncopate(计算通信重叠)
    

核心问题:异构网络/GPU 下的通信调度优化、计算与通信的重叠、AI 专用传输层设计。

### 7\. Agentic AI 基础设施

代表工作:

-   OSDI:SystemX(agentic workflow orchestration,微软)、StriaTrace(在线推理追踪)
    
-   NSDI:Agentix(将 LLM agent 作为通用程序的 serving engine,Berkeley + DeepMind)、AVA(agentic video analytics)
    

核心问题:agent 工作负载(多轮交互、工具调用、长尾任务、持续状态)与传统 serving 的负载特征不同,目前尚无成熟的编排与资源管理方案。相关论文数量最少。

### 8\. 集群调度、异构资源与成本

代表工作:

-   OSDI:Heterogeneity at Hyperscale(生产 AI 集群特征分析,阿里 + 港科大)、Quota Marketplace(训练资源动态定价,Google)、Hardware Lifecycle-Aware Power Planning(Meta)、Arceus(训练能耗)、Continuum(中断可恢复训练 runtime)
    

核心问题:混代 GPU 异构管理、功耗与能耗优化、抢占与可恢复训练、资源定价与分配机制。

---

## 二、方向对比

按论文密集度、成熟度、拥挤度、业界需求四个维度汇总:

| 方向 | 论文量 | 成熟度 | 拥挤度 | 业界刚需 |
| --- | --- | --- | --- | --- |
| RL / Post-training infra | 高(9+) | 低 | 中 | 高 |
| 训练可靠性 / SDC | 中(8) | 中 | 中 | 高 |
| LLM serving 调度 | 高(10+) | 高 | 高 | 中 |
| KV cache / 长上下文 | 中(7) | 中高 | 高 | 中 |
| MoE 系统 | 中(7) | 中 | 中 | 中 |
| 集合通信 / AI fabric | 中(8) | 中 | 中 | 中 |
| Agentic infra | 少(4) | 极低 | 低 | 中(上升中) |

**几点解读**:

-   LLM Serving 调度论文数量最多,同时成熟度也最高,说明该方向已被充分研究,新增工作大多是在既有问题上做增量优化。
    
-   RL / Post-training infra 论文数量同样处于高位,但成熟度低,说明这是一个论文产出快、但系统方案远未收敛的方向,子问题仍在被逐一提出和探索。
    
-   Agentic infra 论文数量最少,成熟度也最低,反映的是这一负载模式刚刚被系统学界纳入研究视野,尚未形成成体系的方案。
    

---

## 三、方向研判

### RL / Post-Training 基础设施

判断依据:

1.  **需求端**:reasoning 模型的训练范式使 RL 后训练成为主流大模型公司训练流程中的常规环节,而非可选项。
    
2.  **系统问题的开放程度**:目前已公开的论文覆盖了 rollout 调度、reward 服务解耦、异构资源利用、多任务调度、容错等多个子问题,但彼此之间尚未形成统一框架,说明该领域仍处于问题定义和局部方案探索阶段。
    
3.  **学界关注度**:一年内两个顶会合计产出近 10 篇相关论文,表明该方向已获得系统研究社区的认可,但相较于 LLM Serving 方向,尚未出现"多篇论文竞争同一子问题"的饱和迹象。
    

### Agentic AI 基础设施(备选方向一)

Agent 负载的特征(多轮交互、工具调用、长尾任务、持续状态管理)与传统单次请求式 serving 存在本质差异。目前公开论文数量少,说明该方向仍处于问题定义阶段,系统方案的设计空间较大。

### 大规模训练可靠性 / SDC 检测(备选方向二)

该方向的特点是问题明确、痛点真实,但对研究者的资源要求较高——相关工作(如 3500 万 GPU 小时级的检测数据)通常依赖大规模生产集群才能产出。适合具备相应生产环境或平台资源的团队切入。

---

## 四、小结

三个维度可以作为方向选择的参考框架:

-   **论文密集度**反映研究关注度,但需结合成熟度判断是否已进入红海。
    
-   **成熟度**反映问题的开放程度,成熟度低意味着系统方案空间大,但也意味着方向本身可能尚未被充分验证。
    
-   **业界刚需**反映方向是否有真实的产业驱动力,而非纯学术兴趣。
    

综合来看,RL / Post-training infra 在三者上的组合较为均衡:需求真实、问题开放、尚未饱和。Agentic infra 和训练可靠性 / SDC 则分别代表了更早期、更蓝海的方向,与更成熟、更依赖资源门槛的方向。

  

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/f13bcb37_1788505359097?u=https%3A%2F%2Fmp.weixin.qq.com%2Fs%3F__biz%3DMzIxNTUyMzE3NA%3D%3D%26mid%3D2247485377%26idx%3D1%26sn%3Df1adbb05b0aa1a20bb0cc0aa813a2562%26chksm%3D969dee768a765a57e62d60493fbbc40f89b02c55c50ce68690612e371eea762bb41eff713475%26mpshare%3D1%26scene%3D1%26srcid%3D0904huKg3pptPpFJojUQBcj3%26sharer_shareinfo%3D854f5fe3766be7a04bb4e175fb6deca3%26sharer_shareinfo_first%3D854f5fe3766be7a04bb4e175fb6deca3%23rd&s=obsidian)