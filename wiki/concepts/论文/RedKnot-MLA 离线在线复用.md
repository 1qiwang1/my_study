---
title: RedKnot-MLA 离线在线复用
tags: [AI-Infra, 推理, 论文]
aliases: [RedKnot, MLA-Off, MLA-Online, 多头离线在线复用, non-prefix KV reuse]
status: active
last_reviewed: 2026-09-28
sources:
  - raw/PDFs/2609.07008v1.pdf
  - https://arxiv.org/abs/2609.07008
  - output/论文精读/RedKnot-MLA-论文精读-2026-09-28.md
---

# RedKnot-MLA 离线在线复用

一句话定义:面向 MLA 结构(单个 packed latent KV 流暴露多个逻辑 Q 头)的**非前缀 KV 复用**方案——把不可变文档离线在规范位置 0 上算好,保留可认证的 Local 头贡献(MLA-Off),服务时用查询侧 RoPE 重定位把文档搬回请求位置,只重算少量 Global 头和受保护的 Local token 行(MLA-Online),两路在共享输出投影前合并。

## 核心要点

- **MLA 打破了按头复用所需的物理边界**:MLA 用一条 packed latent KV 流承载许多逻辑查询头,显存高效,但常规"逐头缓存复用"假设的 per-head cache 边界不存在了。RedKnot-MLA 的立场是:**packed MLA latent 永不切分**(只分页一次),分解的对象从"缓存"换成**逻辑头的输出贡献**
- **精确线性恒等式是全方案的地基**(§2.1,式 1–4):Local/Global 是**执行角色而非物理 KV 头类型**;因第一输出投影 $W_a$ **无偏置**且头通道不交叉,可切成 $W_{a,L}/W_{a,G}$,令 $z_{\text{off}}=W_{a,L}R^{-1}(O_L)$、$z_{\text{online}}=W_{a,G}R^{-1}(O_G)$、$z=z_{\text{off}}+z_{\text{online}}$、$y=W_b z$。合并点必须在**跨头混合的 $W_b$ 之前**。近似只在"Local 状态被还原到已变化的请求上下文"时引入
- **离线路径(MLA-Off,§2.2)**:每个**不可变文档**独立 token 化、首个内容 token 位于**规范位置 0**,故 artifact 与文档在请求中的排列顺序无关。artifact 保留原生 packed latent + 投影后 Local 贡献 + Indexer/控制器元数据 + 边界元数据 + **证书**(绑定 checkpoint hash、tokens、profile、**TP 几何**、代际),不可变且代际原子
- **正确性协议先于集合通信**:任何在线请求除非**所有 TP rank 验证同一证书**否则不得消费 artifact;缺层/token-profile 不匹配/代际过期/TP 几何不兼容/rank 不一致,都在**进入任何 reuse 专用集合通信之前**显式回退全量重算
- **在线位置恢复靠 RoPE 正交性**(§2.3,式 5):$\langle R(p_q)q, R(p_k+\Delta_i)k\rangle=\langle R(p_q-\Delta_i)q, R(p_k)k\rangle$,故只需把查询旋转 $-\Delta_i$、对规范 latent 直接做注意力、再恢复输出相位,用数值稳定的 log-sum-exp 分段合并;**不重写也不物理拼接任何 latent cache**
- **受保护 token 行集合**(§2.3,式 6):$A = Q \cup N \cup D \cup B_{128} \cup I_{\text{top}} \cup T_{32K}$,即查询行、新增行、脏行、每个重定位段首尾各 128 行、由**当前请求内重算的**原生 Indexer 选出的行、最近 32K 尾部。固定控制器可把活跃预算扩到候选行的 10%/20%/25%;$A$ 上的缓存 Local 值被**替换**而非重复计入
- **自适应稀疏 MoE 只是支撑路径**(§2.4,式 7–8):用归一化的 $\hat p_j$ 决定保留 fanout $K_t=\min\{k\in\{3,4,5,6\}:\sum_{j\le k}\hat p_j\ge\tau\}$;被执行的专家**保留原始 router 权重不重归一化**,共享专家始终保留,fence 层始终原生 Top-6。头行/token 行/专家 fanout 三类节省**互相重叠,绝不能作为独立百分比相加**
- **配置几何**(§3.1,式 9):首尾各 3 层为全量重算 fence;中间每 8 个逻辑头一组保留 1 个 Global、7 个 Local。Flash-0731 为 3F–37R–3F(43 层)、56/8 头,上界 **75.29%**;Pro-0813 为 3F–55R–3F(61 层)、112/16 头,上界 **78.89%**。【论文结论】这是**资格上界**,不是整模型 FLOP 或时间节省
- **TP8 快路径**(§3.2):artifact 按"层组 × TP rank × 投影输出通道区间"存放;专用 CUDA stream 预取未来层组、**device event 而非 host 轮询**守护消费;把 RoPE 视图 + Global 头与受保护行注意力 + 切片 $W_a$ + Local 还原 + 按行替换**融合**为一段连续投影态,$W_b$ 只跑一次。明确把"额外的 TP barrier"与 HBM 物化、scatter/gather 并列为会抹掉算术收益的开销
- **四个不可互换的账本**(§3 末尾,3.2 之后、§4 之前,论文未设 3.3 小节):逻辑头行节省 / 物理 token 行节省 / 解析式主算子算术节省 / 实测 wall-clock。认证计数器让任何静默回退可见,回退臂的结果会被直接拒绝
- **实测(必须按证据等级读)**:
  - 运行环境:8×NVIDIA H200,TP=8、DP=CP=PP=1,DeepSeek-V4-Flash,PyTorch 2.9.1 + CUDA 12.8、FlashMLA 1.0.0、SGL Kernel 0.3.20;每长度 15 条冻结记录(10 短答案 + 5 长输出)
  - 热 artifact TTFT 加速 64K/128K/256K/440K = **2.91×/3.20×/2.02×/3.84×**【归档诊断,非同一扫描,非单调是预期的】
  - 256K 三数据集配对 v6:2WikiMQA ΔF1 +0.0000、HotpotQA +0.1250、MultiFieldQA-en **−0.0281**;等权聚合 F1 0.5723→0.6047、EM 0.4167→0.4583;均值热 TTFT 1.76×、物理 token 行节省 78.3%、主算子账本 78.7–79.5%(均值 79.1%)。MultiField 的 2.81 点下降**使论文不能声称普适的"损失小于一分"**
  - 约 2.0× 的 256K 热 artifact QPS 为**作者报告、初步**(并发 trace 未随包发布);归档串行请求率 1.40× 因两臂输出 110 vs 84 token 而**不是公平 QPS 替代**
  - 冷 artifact 0.80–0.99×、有效算力节省 59.00→72.06%、质量保留 99.7–99.9% 三组数字分别是**模型投影/解析外推/设计目标**,均非实测
  - 仅 MoE 的孤立实验:50 个 8K 样本 K3 使聚合 F1 0.5905→0.5793(95% CI [−0.0800, +0.0569] 跨 0),5 条 256K prompt prefill 14.918→13.885 s(1.074×)——证明长上下文 TTFT 由头+token 行省略驱动,而非专家剪枝

## 与其他概念的关系

- 对象模型:[[DeepSeek-V4]]、[[DeepSeek-V4.1-Flash]]、[[MLA 多头潜在注意力]]
- 缓存机制:[[wiki/concepts/推理/KV Cache]]、[[长上下文 KV Cache 压缩]]
- 同族复用路线:[[跨层 KV 复用与索引复用]](沿层维度而非头维度)、[[FlashMemory LSA 前瞻稀疏注意力]]
- 服务场景:[[Mooncake 解耦推理架构]]、[[PD 分离]](非前缀复用的价值在文档级缓存命中时最大)
- 对照方法:[[SGLang 推理框架]](RadixAttention 的前缀树复用)
- 支撑路径:[[MoE 通信]]
- 精读全文:[[output/论文精读/RedKnot-MLA-论文精读-2026-09-28]]

## 应用/示例

- 复现入口:`RedKnot/test/srt/redknot/run_deepseek_v4_flash_reproduction.sh`,跑 64K/128K/256K/440K 四套 suite,并排打印两臂输出与 TTFT + 解析账本;脚本用 release lock 防两个 TP8 owner,校验环境与数据 hash
- 每条记录绑定 checkpoint/profile hash、token hash、段偏移、artifact 代际、活跃行策略、专家 fanout、预热与重复次数、计时范围、回退计数器与生成文本
- 适用前提:**文档不可变**且跨请求重复出现;位置修复只需查询侧旋转,故段数增加不带来 latent 重写成本

## 待深挖(知识缺口)

- ~~56/8 与 112/16 的 Local/Global 划分如何确定~~ → 2026-09-28 精读确认:原文只给出**结构性规则**(每 8 头一组保留 1 个 Global,与原生输出分组对齐),**未说明**哪些头被判定为"文档稳定"、是否由离线 profiler 搜索得到。仍属缺口,需查 RedKnot 本体 arXiv:2606.06256
- 位置修复(RoPE 重定位)的数值误差在超长位置(>256K)下的累积——本文只给恒等式,未做误差测量
- 与非前缀复用正交的技术(块复用、KV 量化、稀疏注意力索引)叠加后的净收益,论文未测
- 生产流量下 artifact **命中率**与期望收益的关系:冷启动 0.80–0.99× 是模型投影且无实测,若复用率低则方案可能劣于全量重算
- 质量样本规模:每数据集 n=10、EM 步长 0.125,单条翻转即可解释 ±0.125 的涨跌,跨数据集"泛化"结论证据不足
- 证书中绑定 **TP 几何**意味着同一 artifact 不能跨不同并行度实例复用,这会限制分层 KV 池化场景的命中率(论文未讨论)
