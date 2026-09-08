---
author: 走向人工智能世界
source: 微信公众号
url: https://mp.weixin.qq.com/s?__biz=MzY5MTI0NzE4Mw==&mid=2247484216&idx=1&sn=eca65f05dee906ad75c96fc9ea13f987&chksm=f52f40047a871d9e3920d25bb46e0d885de6e216107a99bebd51736a057ffc364cd25dfb628a&mpshare=1&scene=1&srcid=0907oHsBVNnsobiougbNZUlK&sharer_shareinfo=797ad720ea2fc5396b8af5900ba4f8fd&sharer_shareinfo_first=797ad720ea2fc5396b8af5900ba4f8fd#rd
saved: 2026-09-07 14:01:22
tags:
  - 笔记同步助手
id: 8946c00a-55af-4ac9-aee2-3db889b00763
---

公众号名称：走向人工智能世界

作者名称：

发布时间：2026-08-16 06:00

PD 分离即**预填充‑解码解耦推理架构**，不是拆分模型权重，而是把大模型推理两个阶段：Prefill（预填充）、Decode（解码），做**执行层、资源层、部署层解耦**，把两类完全不同特征的负载部署到相互独立的集群上，中间传输 KV Cache 中间状态，实现算力硬件与业务负载精准匹配。

**Prefill**：处理用户输入完整 Prompt，批量矩阵计算，**计算密集型**； **Decode**：自回归逐 Token 生成输出，反复读取 KV Cache，**显存带宽密集型**。

## 一、传统混合部署的核心痛点

传统架构 Prefill、Decode 跑在同一组 GPU 上，同一套硬件既要扛大矩阵计算，又要扛高频访存，天然矛盾：

1.  **头阻塞问题**：长 Prompt 的 Prefill 计算耗时久，会抢占 GPU 资源，阻塞正在进行的 Decode 生成任务，造成字间延迟 TPOT 抖动、P99 长尾延迟恶化。
    
2.  **硬件资源错配**：Prefill 吃算力，Decode 吃显存带宽；同一张卡无法同时对两类负载做到最优，GPU 纸面利用率高，但**有效吞吐 Goodput 低**，大量算力闲置浪费。
    
3.  **扩缩容耦合**：Prefill 请求暴涨和 Decode 会话并发上涨，必须整体扩容集群，无法针对性扩容，成本浪费严重。
    
4.  **长上下文场景放大矛盾**：上下文越长，KV Cache 体积越大，Decode 显存压力急剧上升，混合部署下抖动、OOM 风险显著上升。
    

## 二、PD 分离核心原理与完整工作流程

整体架构分为三大组件：**Prefill 集群（KV 生产者）、Decode 集群（KV 消费者）、调度路由与 KV Cache 传输组件**。

1.  用户请求到达网关，路由分发至**Prefill 节点**；
    
2.  Prefill 节点完成全部输入 Prompt 的前向计算，生成完整每一层的 KV Cache；
    
3.  通过 RDMA/NVLink 高速网络，把 KV Cache 块传输到目标 Decode 节点；
    

关键：传输的是 KV Cache 中间状态，**不传输原始 Prompt、不传输模型权重**，传输延迟必须控制在几十 ms 级别，否则抵消 PD 收益。

4.  Decode 节点拿到 KV Cache，接管后续全部自回归生成，逐 Token 输出给用户；
    
5.  生成结束后 Decode 节点释放 KV Cache 显存，接收下一轮会话任务。
    

重要区分：模型权重在 Prefill、Decode 集群都完整加载；PD 分离只拆分**任务执行链路**，不切分模型参数张量，区别于张量并行 TP、流水线并行 PP。

## 三、分层架构

1.  **硬件层**：异构硬件选型
    

1.  Prefill 节点：优先高 FP 算力 GPU，侧重 TFLOPS，处理大批量矩阵运算；
    
2.  Decode 节点：优先大显存、高显存带宽硬件，算力要求更低，可使用性价比推理卡。
    

3.  **推理引擎层**：支持 disaggregated prefill 能力，实现 KV Cache 块管理、块表 BlockTable、零拷贝传输接口，vLLM、SGLang、MindIE、DistServe 均已支持该能力。
    
4.  **KV 传输层**：RDMA、NVLink、高速以太网；高级方案引入**分布式 KV 缓存池**（Mooncake），KV Cache 不直接点对点拷贝，写入共享缓存池，Decode 按需拉取，支持会话迁移、KV 复用、落盘 SSD 扩容缓存容量。
    
5.  **调度控制平面**：请求网关、PD 调度器；完成请求路由、P/D 实例服务发现、负载感知调度、P/D 实例配比管理、故障处理、SLO 管控。
    
6.  **业务应用层**：对外兼容标准 OpenAI 接口，上层业务无感知 PD 分离架构。
    

## 四、PD 分离的核心收益

1.  **消除头阻塞，SLO 显著优化**Prefill 任务不会抢占 Decode 的 GPU 资源，TTFT（首 token 延迟）、TPOT（单 token 生成耗时）同时优化，长尾 P99 延迟大幅改善，线上服务质量更稳定。
    
2.  **硬件资源精准匹配，降低推理成本**Prefill 少量高端算力卡；Decode 使用大量高带宽性价比卡。实测场景可实现**成本下降 30‑40%，有效吞吐提升 20‑50%**，长上下文场景收益最高，部分场景吞吐提升数倍。
    
3.  **独立弹性扩缩容**业务 Prompt 变长、长输入变多，只扩容 Prefill 池；对话并发上涨、会话变长，只扩容 Decode 池；无需整体集群扩缩，适配流量潮汐变化。生产常用 P/D 实例配比 1:2～1:4，根据业务流量调优。
    
4.  **会话能力增强**依托分布式 KV Cache 池，支持会话跨 Decode 节点迁移；可实现 KV Cache 持久化、会话暂停恢复，对 AI 智能体长任务、超长对话场景非常友好。
    
5.  **异构算力集群盘活**可以把不同型号、不同代际算力卡分别分配给 P、D 角色，充分利用存量硬件，跨集群 PDD 架构甚至可以跨数据中心调度异构算力资源。
    

## 五、PD 分离关键技术挑战与工程难点

PD 分离不是零成本方案，会引入架构复杂度，生产落地主要面临以下问题：

1.  **KV Cache 传输开销：**KV Cache 体积随上下文长度线性膨胀；上万 token 上下文，KV Cache 可达数 GB。普通以太网传输延迟高，会直接拉高 TTFT。生产环境必须 RDMA 高速网络，否则收益被传输开销抵消。
    

**优化手段**：KV Cache 分块传输、分布式 KV 共享池、Prefix Cache 前 缀缓存复用、压缩 KV Cache。

2.  **调度复杂度显著上升：**需要同时维护两套集群的负载状态，需要感知 Prefill 队列长度、Decode 显存占用、KV 缓存池水位；需要做负载均衡、会话亲和、故障转移；普通 K8s 原生调度无法直接满足，需要专门 PD 调度组件。
    
3.  **故障域放大：**Prefill、传输链路、Decode 任意环节故障，整个会话失败；需要会话重试、KV 缓存备份、故障熔断、降级策略。
    
4.  **资源配比调优难度：**P/D 实例配比不是固定值，业务流量发生变化（短 prompt 变多 / 长 prompt 暴涨），配比需要动态调整；静态配比容易出现一边集群空闲、一边打满。高级方案支持基于 SLO 指标自动动态调 P/D 副本数。
    
5.  **分布式 KV 缓存池带来额外开销：**Mooncake 一类方案把 KV Cache 下沉到内存 / SSD，极大扩展上下文容量，但会引入缓存读写延迟、内存、磁盘资源开销，需要权衡命中率与延迟。
    

## 六、主流开源与工业实现

1.  **Mooncake（月之暗面 Kimi）**：业界标杆 PD 分离系统，以分布式 KV Cache 池为核心，KV Cache 可下沉 DRAM/SSD，擅长百万级超长上下文，真实线上大规模落地。
    
2.  **vLLM Disaggregated Prefill**：开源推理引擎原生支持，点对点 KV Cache 传输，适合中小规模集群。
    
3.  **NVIDIA Dynamo**：英伟达官方 PD 调度框架，面向 GPU 集群，支持 KV Router、前缀缓存，生产部署 72B 等大模型案例较多。
    
4.  **DistServe**：学术界经典 PD 分离原型，提出 Goodput 优先调度策略。
    
5.  **无问芯穹 PDD 跨集群异构 PD**：WAIC2026 发布，P‑RLD‑MD 三级接力，解决广域网跨机房 PD 分离，最大化异构算力利用。
    
6.  **华为 MindIE、CANN LLM‑DataDist**：昇腾 NPU 生态 PD 分离实现，支持国产算力 PD 部署。
    
7.  **AIBrix（字节）**：云原生分布式推理框架，K8s 生态，支持 PD 分离云原生编排。
    

## 七、典型适用场景与不适合场景

### 适合 PD 分离场景

1.  **在线大模型服务、Chat 类业务**：并发会话量大，长短 Prompt 混合流量；
    
2.  **超长上下文业务**：文档解析、知识库问答、AI 智能体长任务，上下文 8K‑1M；
    
3.  **流量潮汐明显**：白天并发会话暴涨，晚间大量长 Prompt 批量处理；
    
4.  **硬件异构混合集群**：多代际 GPU/NPU 混用，希望充分利用存量推理硬件；
    
5.  **智能体 Agent 推理场景**：多次工具调用，多轮长上下文会话，会话可迁移。
    

### 不适合 / 收益有限场景

1.  **纯批量离线推理**：全部是长 Prompt，生成 token 很短，几乎没有 Decode 并发，PD 收益很小；
    
2.  **小规模部署（几卡以内）**：架构复杂度带来运维代价大于性能收益；
    
3.  **网络条件很差，无 RDMA 高速网络环境**，KV Cache 传输延迟过高，抵消 PD 收益。
    

## 八、PD 分离与 AI 智能体（Agent）的结合价值

AI 智能体大量多轮工具调用、多子任务循环，上下文持续膨胀，会话生命周期长，PD 分离对 Agent Infra 有独特价值：

1.  Prefill 集群高效处理每次工具返回后重新 Prefill 计算；
    
2.  Decode 集群承载大量并行 Agent 会话，分布式 KV Cache 池支持 Agent 会话暂停、迁移、断点恢复；
    
3.  P/D 独立扩缩，应对 Agent 任务爆发式的并发；
    
4.  配合 Agent Harness 运行底座，形成完整智能体推理服务栈。
    

## 九、未来演进方向

1.  **动态 PD 混合**：不完全物理硬隔离，部分 GPU 可动态切换 Prefill/Decode 角色，应对流量剧烈波动；
    
2.  **跨集群广域 PD（PDD）**：利用广域以太网，调度多地异构算力，打破单机房算力边界；
    
3.  **KV Cache 深度优化**：KV 压缩、KV 预取、前缀缓存进一步降低传输带宽压力；
    
4.  **云原生标准化 PD 编排**：K8s 生态完善 PD 调度、扩缩容、故障自愈，降低 PD 落地门槛；
    
5.  **与 MoE 模型深度适配**：MoE 模型 Prefill/Decode 负载差异更大，PD 分离会成为 MoE 线上推理重要底座。
    

## 总结

PD 分离本质是**负载感知的推理系统架构创新**，不是模型算法层面优化，通过解耦计算密集 Prefill 与访存密集 Decode，实现硬件、负载、业务三者匹配。它是当前长上下文大模型、大规模在线服务、AI 智能体基础设施的关键底座，但有明确网络、运维成本开销，需要结合业务流量特征权衡是否落地。

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/c824589d_1788760880503?u=https%3A%2F%2Fmp.weixin.qq.com%2Fs%3F__biz%3DMzY5MTI0NzE4Mw%3D%3D%26mid%3D2247484216%26idx%3D1%26sn%3Deca65f05dee906ad75c96fc9ea13f987%26chksm%3Df52f40047a871d9e3920d25bb46e0d885de6e216107a99bebd51736a057ffc364cd25dfb628a%26mpshare%3D1%26scene%3D1%26srcid%3D0907oHsBVNnsobiougbNZUlK%26sharer_shareinfo%3D797ad720ea2fc5396b8af5900ba4f8fd%26sharer_shareinfo_first%3D797ad720ea2fc5396b8af5900ba4f8fd%23rd&s=obsidian)