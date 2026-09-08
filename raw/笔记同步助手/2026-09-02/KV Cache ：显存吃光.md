---
author: 大菠萝AI
source: AI整理 - 小红书
url: https://www.xiaohongshu.com/discovery/item/6a5b67e3000000001d022af2?app_platform=ios&app_version=9.44.1&share_from_user_hidden=true&xsec_source=app_share&type=normal&xsec_token=CBDNJcUFmuBR-N_TlkFXBC-fxGyI8TZCsB-nHM5lnjT0k=&author_share=1&xhsshare=WeixinSession&shareRedId=N0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8&apptime=1788280830&share_id=1ec3ad196773499e9f4efa26689dd74d&code=2x0D6vq0Ro8
saved: 2026-09-02 00:43:38
tags:
  - 笔记同步助手
id: 13eee8dc-5b6f-4681-8b2e-3fe9aa51b5b8
---

# KV Cache ：显存吃光

KV Cache : 显存吃光

先给一个数：LLaMA-2-7B，每生成一个 token，KV Cache 要占 512 KB；LLaMA-2-70B，只要 320 KB。

模型小 10 倍，缓存反而大 60%。我第一次算出来，也以为自己按错了计算器。

没按错，但显存优化的每一刀该往哪下？

拆 Flash Attention，讲的是"草稿不落库"，S、P 两张中间表，存不如算，扔。KV Cache 是同一个问题的另一半：K、V 也是中间结果，但它存着只占线性空间，不存的话每一步都要平方级重算，算不如存，留。

### 一、每一步利弊

自回归生成，每步拿当前 token 的 Q，对所有历史 token 的 K、V 算注意力。不缓存，第 t 步要把前面 t-1 个 token 的 K、V 重算一遍，整段下来 O(t²)：

生成 1000 个 token，要重算约 50 万个 token 位置的 K、V。缓存之后每步只算新 token 这一个，1000 次收工，省 500 倍。

显存这边，每生成一个 token，K、V 就多存一份，随长度线性涨，请求结束才释放。带宽那边更隐蔽：decode 每走一步，都要把全部历史 K、V 从显存搬进计算单元过一遍。上一篇说的"搬运税"，很大一块就是它：今天存下的每个字节，后面每步都要再搬一次。

存的时候吃显存，用的时候吃带宽。

生成第 t 个 token 时发生了什么（以 LLaMA-2-70B 为例）

HBM 显存

模型权重 140 GB 固定不变

每一步：搬全部权重 + 全部历史 K/V

GPU 计算单元

拿当前 token 的 Q

对全部历史 K、V 算注意力

KV Cache

K, V, K, V, K, V₁……K₁, V₂₁

算力大量闲置（带宽受限）

只写回新 token 的 K、V（+320 KB）

供一（显存）：每生成 1 个 token，多存 320 KB，随序列长度线性增长，请求结束才释放

像二（带宽）：存下的每个字节，后面每一步都要再搬一次

经常被问：为什么只缓存 K、V，不缓存 Q？

第 t 步只需要当前 token 的 Q 去查所有历史的 K、V；而历史 token 的 Q，在它自己那一步用完就没用了，存它没有意义。K、V 不一样，后面每一步都要查。

### 二、一个 token 缺多少：动手算

KV Cache = 2 × 层数 × 序列长度 × KV 头数 × head\_dim × 每元素字节数

（2 是 K 和 V 各一份）

LLaMA-2-70B，FP16，80 层，GQA、8 个 KV 头，head\_dim 128：

-   每 token：2 × 80 × 8 × 128 × 2 = 320 KB
-   一条 4096 的请求：1.34 GB
-   batch 32：43 GB

开头那个 7B 的数，同一个公式：它没上 GQA，32 个 KV 头全存，2 × 32 × 32 × 128 × 2 = 512 KB。

所以那句流传很广的"KV Cache 接近甚至超过模型参数"，不能整句背。70B 上不成立：权重 140 GB，43 GB 只占三成；7B 上倒是真的，权重才 14 GB，batch 32、序列 4096 的 KV Cache 有 68 GB，是权重的近 5 倍。决定 KV Cache 大小的是层数、KV 头数这几个架构参数，和模型总参数量没有直接关系。

"KV Cache 超过模型参数"只在 7B 上成立 FP16，batch 32，序列长度 4096，单位 GB

| 模型 | 权重 | KV Cache |
| --- | --- | --- |
| LLaMA-2-7B（MHA，32 个 KV 头） | 14 GB | 68 GB |
| LLaMA-2-70B（GQA，8 个 KV 头） | 140 GB | 43 GB |

每 token/7B = 2×32层×32头×128×2B = 512 KB / 70B = 2×80层×8头×128×2B = 320 KB，决定缓存大小的层数和 KV 头数，不是模型总参数量

这么算在长上下文下会失控。上下文拉到 128K（拿 Llama-3.1-70B 算，层数、KV 头数、head\_dim 和 2 代 70B 一模一样），单条请求 43 GB，过去一整个 batch 的量，现在一条就占完了。

顺着算下去还能解释一件事：为什么显存总是比算力先耗尽。权重固定、激活不大，弹性全在 KV Cache，能同时服务多少请求基本就是"剩余显存÷每请求 KV"。而 decode 本来就是带宽受限，算力大把闲着。按一台 8 卡 A100 整机算，640 GB 刨掉 140 GB 权重，4K 上下文能塞三百多条请求，128K 只剩十来条——算力其实一直是闲的，卡死并发的是显存。

同一台机器，上下文长度怎么吃掉并发 8 卡 A100（640 GB），LLaMA 2/3.1-70B，刨掉 140 GB 权重，剩余显存。每请求 KV = 并发上限

-   上下文 4K：每请求 KV 1.34 GB，≈ 370 条
-   上下文 128K：每请求 KV 43 GB，≈ 11 条

decode 本来被带宽受限、算力闲着——先耗尽的不是算力，是装 KV 的显存，不是算不动，是塞不进

### 三、架构的解法：少存几份，或者换个东西存

KV 占用的系数是 KV 头数，第一类解法就是砍头数。

MHA，64 个 Q 头配 64 组 K/V，全存。GQA 让每 8 个 Q 头共享一组，64 组变 8 组，占用直接除以 8，表达能力只让出一点，LLaMA-2-70B 和 LLaMA-3 全系都选了它。MQA 砍到底，所有 Q 头共享一组，最省，但精度伤得明显，新出的大模型基

本弃用。三者占用之比,就是 KV 头数之比:64 : 8 : 1。

这里的原因就是推理太贵,预训练才改的架构。KV 头数训练时定死,上线之后推理团队改不了架构,只能在存法和精度上想办法。

MLA(DeepSeek-V2/V3)是第二类解法:不存 K、V 本身。每个 token 只存 576 个数,一个 512 维的压缩向量装内容,外加 64 维单独拆出来的位置通道,用的时候再投影恢复。每 token 每层 1152 字节,同头数的 MHA 是 65536 字节,差 57 倍;比主流 GQA 的存法还小三倍多,表达能力反而追平 MHA。

### 架构差多少:每 token 每层的 KV 占用

FP16,head\_dim 128;MHA/GQA/MQA 按 64 个 Q 头计,MLA 按 DeepSeek 实际规格

| 方案 | 占用 |
| --- | --- |
| MHA | 64 组 KV 全存 |
| GQA-8 | 4,096 字节 = 1/16 |
| MLA (DeepSeek-V2/V3) | 不存 K、V 本身,每 token 只存 512 维压缩向量 + 64 维位置通道,共 576 个数 × 2 字节 |
| MQA | 512 字节 = 1/128,但精度损失明显,新模型基本弃用 |

MLA 恢复 K、V 要多算,这个开销 DeepSeek-V3 用矩阵吸收处理掉了:把恢复用的投影矩阵预先合并进 Q 侧和输出投影,decode 时不显式恢复 K、V。那 64 维位置通道为什么要单独拆?因为 RoPE 的旋转矩阵随 token 位置变,夹在两个投影矩阵中间,不是一个固定矩阵,合并不了,只能单独走一路。

另外 MLA 得动训练:原生方案要预训练就集成;现成的 GQA 模型硬转,有 TransMLA 这类做法,但要再喂几十亿 token 微调,纯推理侧白嫖不了。

### 四、系统的解法:PagedAttention,换个方式

架构定了,KV 占用的总量就定了,但记账方式还能差出几成空间。

vLLM 之前的通行做法,是给每个请求按最大可能长度预分配一段连续显存。请求实际生成多长事先不知道,预留的大块用不满;请求长短不一,分配释放几轮后显存全是窟窿。vLLM 论文里算过:老一代系统,真正装着 token 的 KV 显存只有两到四成,剩下六到八成占着的是空气。

PagedAttention 把操作系统的虚拟内存分页搬了过来:KV Cache 切成固定大小的块(block),一张块表记录逻辑块到物理块的映射,物理显存不需要连续。用多少分多少块,碎片只剩最后一个没填满的块。vLLM 一战成名,最大的功劳就是这个。要说清它省的是什么:KV 总量一分没少,省的是浪费,省出来的空间拿去塞更多请求,换到手的是吞吐,单条请求并不会因此变快。

#### PagedAttention:换个记账方式,浪费就没了

左:按最大长度预分配连续显存;右:切块 + 块表映射,物理上不必连续

**传统预分配**

-   请求 A / 请求 B / 请求 C
-   虚线部分 = 占着显存的空气
-   vLLM 论文实测:真正装着 token 的只有两到四成

**切块 + 块表**

-   用多少分多少块,利用率逼近 100%
-   3 个请求共享 1K token 单级时,KV 计算量 4.6K → 2.6K,省 43%
-   代价:块间接寻址要改 attention kernel,访存多一跳(vAttention 用 GPU 虚拟内存换开这一步)

虚线:请求 B 与 A 共享同一段 System Prompt,指向同一批物理块(引用计数 = 2),K/V 只算一次。

块要开多大,这里有笔具体的账。同一条 100 token 的序列,block=8 浪费 4 个槽位,block=16 浪费 12 个,block=64 浪费 28 个。块越小越省显存,但块表越长、间接寻址越碎,attention kernel 的效率往下掉——vLLM 那个 `--block-size` 参数调的就是这对矛盾。

它也不是免费的:块间接寻址要改 attention kernel,访存多一跳。后来的 vAttention 就是冲这个来的,借 GPU 虚拟内存让逻辑地址连续,kernel 不用动。

块表还带来一个副产品:物理块可以被多个请求引用。3 个请求共享同一段 1K token 的 System Prompt、各带 530 来 token 的独立内容,公共前缀的 K、V 只算一次,KV 计算量从 4.6K token 降到 2.6K,省 43%。这条线往深走是前缀缓存和 RadixAttention,留到下篇。

### 五、还是不够:量化,和三条退路

量化是最后一刀。把 cache 里的 K、V 从 FP16 压到 FP8/INT8,显存和每步的搬运量直接减半,精度几乎不掉;压到 INT4 再省一半,精度开始明显掉。有个细节:K 比 V 娇贵。K 的量化误差过了 softmax 会被放大,而且 K 有明显的通道级离群值,所以 K 通常按 channel 量化,V 按 token 量化就够。

都做完还塞不下,剩三条退路:

-   **offload**:把暂时不用的 KV 换出到 CPU 内存,要用换回来,代价是来回传输;
-   **重算**:干脆丢掉,要用重新跑一遍 prefill;
-   **淘汰**:按策略丢一部分,共享多的、前缀长的优先保。

一般 KV 块头大、中断时间短的场景适合换出,KV 不大、卡上算力有富余的,直接重算反而省事。怎么选是调度层的活,这里不细说。

### 最后

这篇的所有数字,你都可以自己验:打开常用模型的 `config.json`,把 `num_hidden_layers`、`num_key_value_heads`、`head_dim` 抄出来,套那一行公式,算单 token、单请求、目标并发下的 KV Cache。然后用 vLLM 起个服务,开着 `nvidia-smi` 把 batch 一档档往上加,看显存怎么被 KV 填满、到哪 OOM。启动日志里有一行 `#GPU blocks:`,那个数乘上 `block_size`、再乘每 token 的字节数,就是这张卡给 KV 留的全部压箱底。两边对上了,你才算真的过了一遍手。

![[Assets/62eddc9609ce0186ccc7922fdb565d8c_MD5.jpg|Image]]![[Assets/8ae4745a22556c1820171cf6834f81ef_MD5.jpg|Image]]![[Assets/3e5f896f0c2a551c2156619d76f38024_MD5.jpg|Image]]![[Assets/d89249bfa6af41eb5f14e3d7b93b2aff_MD5.jpg|Image]]![[Assets/fd1196143f83512cf5ca2e698dfa8453_MD5.jpg|Image]]![[Assets/593c93e4deeb09074d503791ff6aba02_MD5.jpg|Image]]![[Assets/0bc577f6882c02f5d10520edd8ff8168_MD5.jpg|Image]]![[Assets/066cc7f31bff05d2ff817ce727d587c7_MD5.jpg|Image]]![[Assets/d9de07ca9f28e3471dca4bb87c31ef62_MD5.jpg|Image]]![[Assets/aef2548e365256d2939a15c8ba89cb8c_MD5.jpg|Image]]

推理显存，它为什么合理、显存为什么总比算力先耗尽、GQA/MLA/PagedAttention 每一刀砍在哪？  
从一行公式开始动手验数字。  
  
#大模型 #LLM #推理优化 #算法 #算法实习 #VLLM #DeepSeek #秋招 #计算机面试

识别 4,907 字 · 本次未扣积分 · 积分余额 1200

AI整理设置可以[点此调整](https://my.bijitongbu.site/settings)

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/1433c33e-210b-4a76-a61d-85201b47bf80?u=https%3A%2F%2Fwww.xiaohongshu.com%2Fdiscovery%2Fitem%2F6a5b67e3000000001d022af2%3Fapp_platform%3Dios%26app_version%3D9.44.1%26share_from_user_hidden%3Dtrue%26xsec_source%3Dapp_share%26type%3Dnormal%26xsec_token%3DCBDNJcUFmuBR-N_TlkFXBC-fxGyI8TZCsB-nHM5lnjT0k%3D%26author_share%3D1%26xhsshare%3DWeixinSession%26shareRedId%3DN0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8%26apptime%3D1788280830%26share_id%3D1ec3ad196773499e9f4efa26689dd74d%26code%3D2x0D6vq0Ro8&s=vtoa)