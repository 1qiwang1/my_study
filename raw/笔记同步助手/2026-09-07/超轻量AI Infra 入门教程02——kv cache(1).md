---
author: 因式分解X
source: AI整理 - 小红书
url: https://www.xiaohongshu.com/discovery/item/6a8daf7c0000000025019729?app_platform=ios&app_version=9.45&share_from_user_hidden=true&xsec_source=app_share&type=normal&xsec_token=CBIXLzYHFAeE-yCyJAB14oc5SHiOWB-c1nKFMBCa5iIWM=&author_share=1&xhsshare=WeixinSession&shareRedId=N0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8&apptime=1788762033&share_id=3030eb66c48a4f12b53d4a4ca1721c49&code=5eqZOjh35WB
saved: 2026-09-07 14:24:56
tags:
  - 笔记同步助手
id: c496ffb6-18c9-4b0a-a907-72df82ed167f
---

# 超轻量AI Infra 入门教程02——kv cache(1)

## 超轻量 AI Infra 入门教程

### 推理篇·第 02 期：KV Cache（1/2）

#### 本期主要内容

1.  自回归 Decode 中的历史 Token 重复计算
2.  Qwen3-0.6B KV Cache 的原理与手写实现
3.  正确性、Decode 延迟与显存占用实验

一张 3080 Ti，LLM 推理全明白。

### 目录

#### 第一章 理论基础

1.1 本期要解决的问题  
1.2 Baseline 与 KV Cache 的执行差异  
1.3 重复计算发生在哪里  
1.4 Prefill 与 Decode  
1.5 Qwen3-0.6B 的 Cache 形状与 GQA  
1.6 Key 在哪个阶段写入 Cache  
1.7 KV Cache 的显存公式  
1.8 数学等价与浮点等价  
1.9 本期边界

#### 第二章 实现过程及核心源码

2.1 独立工程与公开边界  
2.2 统一模型接口  
2.3 Cache 的组织与校验  
2.4 Attention 中追加 K/V  
2.5 GQA 展开不能写回 Cache  
2.6 RoPE 位置与因果 Mask  
2.7 Baseline 与优化生成循环  
2.8 Cache 数据量与计时  
2.9 正确性验证方法  
2.10 常见实现错误

#### 第三章 实验测评

3.1 验证环境  
3.2 运行方式  
3.3 变量、计时口径与指标  
3.4 Smoke Test  
3.5 float32 正确性实验  
3.6 bfloat16 数值差异  
3.7 主性能实验结果  
3.8 16 Token 异常与交错复测  
3.9 显存结果  
3.10 负面与反直觉结果  
3.11 可以推广的机制性结论  
3.12 不能推广的测量性结论  
3.13 本期最终结论  
3.14 参考资料

v2.0  
技术实现与实验报告

### 第一章 理论基础

#### 1.1 本期要解决的问题

自回归语言模型每次只预测一个新 Token。没有 KV Cache 时，生成循环却会把不断增长的完整上下文重新送入模型。生成第 2 个 Token 时，Prompt 已经计算过一次；生成第 3 个 Token 时，Prompt 和 Token 1 又被重复计算。模型最终只读取最后一个位置的 Logits，历史位置重新产生的隐藏状态与 Logits 随即被丢弃。

**第 1 步**

Prompt  
完整前向  
预测 Token 1

**第 2 步**

Prompt  
Token 1  
完整前向  
预测 Token 2

**第 3 步**

Prompt  
Token 1  
Token 2  
完整前向  
预测 Token 3

浅黄色部分在每一步都被重复计算。

图 1.1 无 Cache 自回归生成中的历史 Token 重复计算

KV Cache 保存每一层历史 Token 已经计算出的 Key 和 Value。Prefill 仍处理完整 Prompt 并建立 Cache；进入 Decode 后，模型每次只接收最新 Token，同时读取此前保存的 K/V。本期只改变这一个核心变量：Decode 是否复用历史 K/V。批处理、Paged KV Cache、Cache 预分配、Prefix Cache 和请求调度均不在本期引入。

##### 本期实验假设

1.  float32 下，no-cache 与 KV Cache 应生成一致 Token，Logits 误差应处于浮点舍入范围内；
2.  KV Cache 不会减少 Prefill 对完整 Prompt 的计算；
3.  上下文变长后，KV Cache 应降低 Decode 延迟；
4.  KV Cache 的代价是显存占用随序列长度线性增长。

#### 1.2 Baseline 与 KV Cache 的执行差异

图 1.2 把两条 Decode 路径放在同一张图中。Baseline 每一步都执行完整序列前向；优化组先由 Prefill 建立初始 Cache，此后每轮只把最新 Token 送入模型。历史 K/V 从 Cache 读入，新产生的 K/V 再写回 Cache。两条路径使用相同权重与 greedy decoding，唯一变化是历史 K/V 是否复用。

##### no-cache

Prompt + 已生成 Token  
完整上下文  
28 层完整前向  
下一个 Token  
拼回完整上下文

##### KV Cache

Prefill 仅执行一次，并建立初始 Cache。

最新 Token  
单 Token 前向  
下一个 Token  
读取历史 K/V  
追加新 K/V  
每层历史 K/V Cache

下一轮只回送最新 Token。

图 1.2 Baseline 与 KV Cache 的受控对照路径

#### 1.3 重复计算发生在哪里

设当前序列长度为 (L)，模型层数为 (N\_l)，Query head 数为 (N\_q)，head dimension 为 (d\_h)。无 Cache 时，投影、归一化、MLP 与 LM Head 都再次处理 (L) 个位置；causal attention 为全部 Query 计算分数矩阵。忽略 batch 与常数项，一次前向的主要工作量可写为：

## \[ C\_{\\text{no-cache}}(L)

\\Theta(N\_l LC\_{\\text{token}}) + \\Theta(N\_l L^2 N\_q d\_h) + \\Theta(LHV) \\tag{1.1} \]

其中 (H) 是隐藏维度，(V) 是词表大小。当前教学实现会为全部位置计算词表 Logits，尽管生成循环只读取最后一个位置。

使用 KV Cache 后，Decode 只处理当前 Token。当前 Token 仍需经过投影、MLP 和输出投影；Attention 仍需让一个 Query 读取全部历史 Key。

因此，KV Cache 没有把 Decode 变成与上下文长度无关的常数复杂度。它省掉的是历史 Token 的模型层重复计算，并把当前步骤的 Attention 从"所有 Query 对所有 Key"缩减为"一个 Query 对全部 Key"。

本期使用 `torch.cat` 追加 K/V。每次追加还会复制历史 Tensor，包含一项随 L 增长的内存复制开销：

$$C\_{\\text{append}}(L) = \\Theta(L)$$

保留这个朴素实现是为了只研究"K/V 是否复用"。预分配和分页管理会同时引入新的数据结构与实验变量，将在后续期次单独讨论。

#### 1.4 Prefill 与 Decode

Prefill 与 Decode 使用相同模型权重，但输入形状和职责不同。设 Prompt 长度为 P，历史长度为 L：

**表 1.1　Prefill 与 Decode 的张量形状**

| 张量 | Prefill | Decode |
| --- | --- | --- |
| input\_ids | \[B, P\] | \[B, 1\] |
| Query | \[B, N\_q, P, d\_h\] | \[B, N\_q, 1, d\_h\] |
| 新增 Key/Value | \[B, N\_kv, P, d\_h\] | \[B, N\_kv, 1, d\_h\] |
| 参与 Attention 的 K/V 长度 | P | L + 1 |
| 输出用途 | 建立 Cache 并预测首个 Token | 追加 Cache 并预测下一 Token |

KV Cache 的主要收益不在 Prefill。Prefill 仍需完成完整 causal attention，并额外把每层 K/V 留在显存中。Decode 时只对最新 Token 计算新的 Q/K/V，但当前 Query 仍会读取全部历史 K/V。

阶段一：Prefill（仅一次），Prompt 长度 P，对完整序列做前向，写入 Prompt 的 K/V。 阶段二：Decode（逐 Token 重复），每轮追加更新后的 K/V，长度 P + 1，下一轮使用 Token 2 与长度 P + 1 的 K/V 进入 Decode 2；输入始终为 \[B, 1\]。

#### 1.5 Qwen3-0.6B 的 Cache 形状与 GQA

Qwen3-0.6B 使用 Grouped Query Attention（GQA）。与 Cache 直接相关的固定配置见表 1.2。

**表 1.2　Qwen3-0.6B 的 KV Cache 相关配置**

| 参数 | 数值 |
| --- | --- |
| Decoder Layer 数 N\_l | 28 |
| Query head 数 N\_q | 16 |
| Key/Value head 数 N\_kv | 8 |
| Head dimension d\_h | 128 |
| 性能实验 dtype | bfloat16 |
| 每元素字节数 b | 2 |

每层保存一对形状为 \[B, N\_kv, L, d\_h\] 的 Tensor。Cache 只保存 8 个原始 KV heads；Attention 计算前才把 K/V 按组展开到 16 个 Query heads。若把展开后的结果写回 Cache，显存会增加一倍，却没有增加新信息。

持久状态 \[B, 8, L, 128\]（保存 8 个原始 K/V heads），按 GQA 分组展开 repeat ×2 后得到临时计算视图 \[B, 16, L, 128\] 用于 Attention，不保存重复数据。

#### 1.6 Key 在哪个阶段写入 Cache

Qwen3 的 Query 和 Key 依次经过线性投影、按 head 拆分、Q/K RMSNorm、RoPE 与 Attention。本期把完成 Q/K RMSNorm 和 RoPE 后的 Key 写入 Cache；Value 在投影并拆分 head 后写入。历史 Key 因而已经带有各自的位置，后续 Decode 可直接读取。

若在 RoPE 前缓存 Key，读取历史 Cache 时还需按历史位置再次旋转；若错误地用当前 Token 的位置旋转全部历史 Key，Attention 会明显偏离 baseline。历史 Cache 长度为 L\_past 时，新 Token 的位置必须从该长度继续：

-   单 Token Decode 位于序列末尾，没有未来 Key，因果 Mask 全为 0；实现仍保留统一 Mask 生成逻辑，使 Prefill 与带历史的多 Token 输入可共用同一 Attention 路径。

#### 1.7 KV Cache 的显存公式

设 batch size 为 B，序列长度为 L，每个元素占 b 字节。K 和 V 各保存一份，理论数据量为：

$$M\_{KV} = 2BN\_lN\_{kv}Ld\_h \\tag{1.5}$$

Qwen3-0.6B 在 batch size 1、bfloat16 下，每 Token Cache 数据量为：

$$M\_{token} = 2 \\times 1 \\times 28 \\times 8 \\times 128 \\times 2 \\tag{1.6}$$

$$= 114688 \\text{ bytes} = 112 \\text{ KiB} \\tag{1.7}$$

这只计算 K/V Tensor 承载的数据，不等于 `torch.cuda.memory_allocated()` 或 `nvidia-smi` 显示的进程显存。模型权重、临时 Attention Tensor、Logits 与 allocator 保留空间均不在式 (1.7) 中。

#### 1.8 数学等价与浮点等价

在实数运算中，no-cache 与 KV Cache 对当前 Token 应得到相同结果；GPU 上的 bfloat16 不保证逐位相同。no-cache 的线性层通常接收 `[B, L, H]`，Cache Decode 接收 `[B, 1, H]`。矩阵形状变化可能使底层库采用不同 Kernel、分块方式与归约顺序。

浮点加法不满足结合律。PyTorch 数值精度文档也明确指出，数学等价的 batched computation 与 slice computation 不保证 bitwise identical。因此本期使用 float32 检查 Cache、RoPE 与 Mask 逻辑，用 bfloat16 测量性能；bfloat16 输出是否逐字一致不作为 Cache 正确性的唯一判据。

#### 1.9 本期边界

-   只处理 batch size 1、无 padding 的单请求，只实现 greedy decoding；
-   默认关闭 Qwen3 thinking；固定 Token 性能实验不经过聊天模板；
-   Cache 使用普通连续 Tensor 和 `torch.cat`；
-   不实现预分配、Block、分页、回收和跨请求复用；
-   不讨论 Continuous Batching、请求调度与服务吞吐；
-   实验只使用本期手写模型路径，不能代表成熟推理引擎的实现效率。

---

### 第二章 实现过程及核心源码

#### 2.1 独立工程与公开边界

第 02 期代码可独立安装运行，不从其他期导入模块。核心文件职责如下：

**表 2.1 第 02 期工程结构**

| 文件 | 作用 |
| --- | --- |
| `qwen3_model.py` | 手写模型、权重加载、no-cache 与 KV Cache 模型前向两条生成循环、CUDA 同步与延迟统计 |
| `generation.py` | 逐 Token Logits 与 greedy Token 正确性验证 |
| `compare_cache.py` | 固定长度输入、受控性能实验与 JSON 输出 |
| `benchmark.py` | 不下载真实权重的 CPU 小模型自检 |
| `smoke_test.py` | 可重复安装的完整依赖版本 |
| `requirements-lock.txt` | — |

本章公开直接解释 KV Cache 机制的核心代码。Tokenizer、全部模型组件、参数解析、错误处理和 JSON 序列化等辅助代码不完整展开；省略部分不影响本期机制成立，但代码清单不能单独替代完整工程。

#### 2.2 统一模型接口

模型前向增加 `past_key_values` 与 `use_cache`。无 Cache 时前者为 `None` 且后者为 `False`；Prefill 时前者为 `None` 且后者为 `True`；Decode 时两者都需要传入。

**代码清单 2.1 Causal LM 的统一前向接口**

```
class Qwen3ForCausalLM(nn.Module):
    def forward(self, input_ids, past_key_values=None, use_cache=False):
        hidden_states, present_key_values = self.model(
            input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(hidden_states)
        return logits, present_key_values
```

### 2.3 Cache 的组织与校验

past\_key\_values 是按 Decoder Layer 排列的列表，每层包含 (key, value)。所有层必须使用相同历史长度，且 shape 必须与 batch、KV heads 和 head dimension 一致。即使关闭 Cache，接口也返回二元组，调用方不需要为两条路径维护不同的返回格式。

代码清单 2.2 按层校验 KV Cache 的数量与形状

```
def validate_past_key_values(self, past_key_values, batch_size):
    if past_key_values is None:
        return 0
    if len(past_key_values) != len(self.layers):
        raise ValueError("past_key_values layer count mismatch")

    past_length = past_key_values[0][0].shape[2]
    prefix = (batch_size, self.config.num_key_value_heads)
    for layer_index, (key, value) in enumerate(past_key_values):
        expected = prefix + (past_length, self.config.head_dim)
        if tuple(key.shape) != expected or tuple(value.shape) != expected:
            raise ValueError("KV Cache shape mismatch")
    return past_length
```

Shape 校验能尽早发现层数、KV heads、序列维或 head dimension 错误，但不能替代数值对照：RoPE 位置错误通常不会触发 shape 异常。

### 2.4 Attention 中追加 K/V

Attention 先为当前输入计算 Q/K/V，对 Q/K 做 RMSNorm 与 RoPE，再沿序列维拼接历史 K/V。present\_key\_value 在 GQA 展开前保存。

代码清单 2.3 追加历史 K/V 并返回新 Cache

```
query, key = apply_rotary_embedding(query, key, cosine, sine)

if past_key_value is not None:
    past_key, past_value = past_key_value
    key = torch.cat((past_key, key), dim=2)
    value = torch.cat((past_value, value), dim=2)

present_key_value = (key, value) if use_cache else None
```

Cache 建立后不会修改历史位置，新 KV 只追加在序列维末尾。这个实现清楚展示状态变化，但 torch.cat 会造成重新分配和复制，不代表生产引擎的内存管理方式。

### 2.5 GQA 展开不能写回 Cache

Qwen3-0.6B 的 8 个 KV heads 需要对应 16 个 Query heads。展开只服务于当前 Attention。

代码清单 2.4 仅在 Attention 计算前展开 GQA

```
attention_key = repeat_key_value(key, self.num_key_value_groups)
attention_value = repeat_key_value(value, self.num_key_value_groups)

scores = torch.matmul(query, attention_key.transpose(2, 3))
scores = scores / math.sqrt(self.head_dim)
scores = scores + causal_mask
probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
attention_output = torch.matmul(probs, attention_value)
```

若返回 attention\_key 与 attention\_value 作为 Cache，每 Token 数据量会从 112 KiB 增至 224 KiB。

### 2.6 RoPE 位置与因果 Mask

模型从 Cache shape 读取 past\_length，据此生成当前位置与统一 causal mask。

代码清单 2.5 从历史长度继续位置编号

```
past_length = self.validate_past_key_values(
    past_key_values, batch_size
)

key_value_length = past_length + query_length

position_ids = torch.arange(
    past_length, key_value_length, device=input_ids.device
)

position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
cosine, sine = self.rotary_emb(position_ids, hidden_states.dtype)
```

承接上文「9」，继续整理。

### 2.7 Baseline 与优化生成循环

两段生成代码使用相同 greedy Token 选择，区别只在模型输入和 Cache 状态。

**代码清单 2.7 no-cache baseline：每步输入完整上下文**

```
generated_ids = input_ids

for step in range(max_new_tokens):
    logits, _ = model(
        generated_ids,
        past_key_values=None,
        use_cache=False,
    )
    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    generated_ids = torch.cat((generated_ids, next_token), dim=1)
```

**代码清单 2.8 KV Cache：Prefill 后每步只输入最新 Token**

```
generated_ids = input_ids
past_key_values = None
model_input = input_ids

for step in range(max_new_tokens):
    logits, past_key_values = model(
        model_input,
        past_key_values=past_key_values,
        use_cache=True,
    )
```

### 2.8 Cache 数据量与计时

Tensor 数据量由元素数量和元素字节数直接求和：

**代码清单 2.9 统计 K/V Tensor 的实际数据量**

```
def cache_size_bytes(past_key_values):
    if past_key_values is None:
        return 0
    return sum(
        key.numel() * key.element_size()
        + value.numel() * value.element_size()
        for key, value in past_key_values
    )
```

CUDA 默认异步执行。每次计时前后都同步，范围包含模型前向、GPU 上的 greedy Token 选择与同步开销，不包含 tokenizer、下载、模型加载、排队和网络。

**代码清单 2.10 单步模型计算计时边界**

```
torch.cuda.synchronize(device)
start_time = time.perf_counter()

logits, present_key_values = model(
    model_input,
    past_key_values=past_key_values,
    use_cache=use_cache,
)
next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

torch.cuda.synchronize(device)
elapsed_ms = (time.perf_counter() - start_time) * 1000
```

### 2.9 正确性验证方法

正确性程序在每一步执行两条路径：no-cache 使用当前完整上下文；KV Cache 使用最新 Token 和历史 Cache。程序比较最后位置的 Logits 与 argmax Token，并使用同一 Token 推进下一步。误差定义为：

$$ E\_{\\max} = \\max\_{v \\in V} \\left| z\_v^{\\text{no-cache}} - z\_v^{\\text{cache}} \\right|, $$

$$ E\_{\\text{mean}} = \\frac{1}{|V|} \\sum\_{v \\in V} \\left| z\_v^{\\text{no-cache}} - z\_v^{\\text{cache}} \\right|. \\tag{2.1} $$

float32 对照主要排查 Cache 内容、RoPE 位置和 Mask 错误；bfloat16 另行记录数值差异，不要求 bitwise identical。

### 2.10 常见实现错误

1.  Decode 的 position\_ids 从 0 重新开始，导致新 Token 使用错误 RoPE 位置；
2.  把 GQA 展开后的 16 个 heads 写入 Cache，使显存无意义翻倍；
3.  沿 head 维而非序列维拼接，或各层 Cache 长度不一致；
4.  用当前 Token 的位置重复旋转历史 Key；
5.  传入历史 Cache 却关闭 use\_cache，导致状态被静默丢弃；
6.  只比较最终文本，不比较逐步 Logits、Token 与 Cache 长度，难以定位首个错误步骤。

### 12

### 3.1 验证环境

#### 表 3.1 3080 Ti 参考环境

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3080 Ti 12GB |
| CPU / 内存 | Intel Xeon Gold 6226R / 31 GiB |
| 操作系统 | Ubuntu 22.04 |
| Python | 3.10.12 |
| GPU 驱动 / CUDA Runtime | 595.80 / 12.6 |
| PyTorch | 2.7.1+cu126 |
| 模型 | Qwen/Qwen3-0.6B |
| 模型 revision | c1899de289a04d12100db370d81485cdf75e47ca |
| 性能 / 正确性 dtype | bfloat16 / float32 |
| batch / 解码 | 1 / greedy decoding |

**实验结果适用范围** 本文性能数据只对表 3.1 与后续记录的输入、输出长度和计时边界负责。Qwen3-0.6B 较小，Python、CUDA Kernel Launch 和 Tensor 拼接开销占比较高；绝对延迟与加速倍数不能直接外推到 7B、32B、其他 GPU 或成熟推理引擎。

### 3.2 运行方式

从项目根目录创建独立环境并安装锁定依赖：

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r chapter_02/requirements-lock.txt
```

CPU 快速自检不下载真实权重，也不要求 GPU：

```
python chapter_02/smoke_test.py
```

逐 Token float32 正确性对照：

```
python chapter_02/compare_cache.py \
  --prompt "请用一句话介绍 KV Cache。" \
  --max-new-tokens 32 \
  --dtype float32
```

固定长度性能实验：

```
python chapter_02/benchmark.py \
  --prompt-lengths 16 64 256 512 1024 \
  --max-new-tokens 32 \
  --warmup 1 \
  --repeats 3 \
  --output chapter_02/benchmark-results.local.json
```

首次运行会下载固定 revision。也可以通过 `--model` 传入本地模型目录。性能实验默认关闭 EOS 提前停止并直接构造固定长度 Token IDs，不经过 tokenizer。

### 3.3 变量、计时口径与指标

#### 表 3.2 性能实验变量与控制条件

| 类型 | 内容 |
| --- | --- |
| 核心自变量 | no-cache / kv-cache |
| Prompt 长度 | 16、64、256、512、1024 Token |
| 输出长度 | 固定 32 Token，不因 EOS 提前停止 |
| 控制变量 | 模型、revision、dtype、batch、输入 IDs、greedy 解码、计时方式 |
| 随机性 | torch.manual\_seed(0)；不使用 temperature 与 top-p |
| warm-up / 正式重复 | 每种长度、每种模式 1 次 / 3 次 |
| 输出与网络 | 非流式，无服务、排队与网络 |
| tokenizer | 不进入性能实验路径，也不计时 |

第一个完整 Prompt 前向记为 Prefill，后续 31 次前向记为 Decode。每种模式、每个长度共有 $31 \\times 3 = 93$ 个 Decode ITL 样本。P50/P95 使用 nearest-rank 定义。报告 Prefill 均值、Decode 平均/P50/P95 ITL、端到端模型计算延迟、峰值已分配显存和最终 Cache Tensor 数据。

两组从相同合成 Token IDs 开始，各自 greedy 生成。bfloat16 下后续 Token 可能因数值舍入而分叉；对于 dense 模型，在序列长度相同的条件下，Token ID 内容不会改变矩阵 shape 与执行算子。性能实验控制计算形状与生成长度，输出一致性由 float32 实验单独检查。

### 3.4 Smoke Test

随机小模型 smoke test 覆盖 Prefill Logits 一致性、Cache 层数与 shape、理论数据量、单步 Decode、Cache 长度递增，以及"传入 Cache 却关闭 use\_cache"的参数检查。结果为：

```
smoke test passed
```

### 3.5 float32 正确性实验

三组 Prompt 均使用 non-thinking 聊天模板与 greedy decoding，结果见表 3.3。

#### 表 3.3 float32 逐 Token 对照结果

| Prompt | 最大长度 | 实际对比 Token | 一致 | 最大 Logits 误差 |
| --- | --- | --- | --- | --- |
| 请用一句话介绍 KV Cache。 | 32 | 26 (EOS) | 是 | 0.000055 |
| Explain prefill in one short sentence. | 16 | — | 是 | 0.000031 |
| 计算 17 乘以 23，只给出结果。 | 16 | 12 (EOS) | 是 | 0.000042 |

三组输入均未出现 Token 分叉，最大 Logits 误差处于 $10^{-5}$ 量级。结合 Cache shape、长度与 smoke test，未发现 K/V 内容、RoPE 位置或 causal mask 错误。

### 3.6 bfloat16 数值差异

第一组 Prompt 改用 bfloat16 后，两条路径在第 24 步出现 Token 分叉，分叉前所有步骤最大 Logits 绝对误差为 0.625。最大误差出现在第 19 步的一个非获胜 Token，其 Logit 分别为 2.9375 与 3.5625；当步获胜 Logit 为 28.2500，因此这个全词表极值没有改变第 19 步决策。

第 24 步决定 argmax 的两个候选只差 0.125：

#### 表 3.4 bfloat16 第 24 步候选 Logits

| 路径 | Token 105444 | Token 106689 | 选中 Token |
| --- | --- | --- | --- |
| no-cache | 19.750 | 19.625 | 105444 |
| KV Cache | 19.625 | 19.750 | 106689 |

![[Assets/8303146007ee0d3cc679eb39431b1fc5_MD5.jpg|Image]]![[Assets/42651426ed8ebfc7793c390223154065_MD5.jpg|Image]]![[Assets/8be217bd9d91325f767fa7905556b4f6_MD5.jpg|Image]]![[Assets/31fef5e26ba839b56c3a393cd97c503d_MD5.jpg|Image]]![[Assets/eb8679bee6bd7ad5b62b2df00cf8ba2d_MD5.jpg|Image]]![[Assets/af78ba5ebe1439ecfb0e2598ae29321e_MD5.jpg|Image]]![[Assets/bc9354d022d2aab6c1becbbd1fc2bb35_MD5.jpg|Image]]![[Assets/2f087fbc962ee3cc7b4a82c88b7cd3fe_MD5.jpg|Image]]![[Assets/4a95fb1ae94cea11bd8b37f4546c4534_MD5.jpg|Image]]![[Assets/fa19bbf8d6d20b76307b2e7620e35883_MD5.jpg|Image]]![[Assets/b1664dbfa09a5e06899692f4602f8271_MD5.jpg|Image]]![[Assets/d2e938dc448f38d83ce57363c2f5ca4d_MD5.jpg|Image]]![[Assets/6e3509348b96c38cc91f47eee799b424_MD5.jpg|Image]]![[Assets/b1afedb433ce068eeef4a3717fad33c0_MD5.jpg|Image]]![[Assets/34568266469ae71a37508732ae443059_MD5.jpg|Image]]![[Assets/e6035f0598c879371b9e7b06312af01e_MD5.jpg|Image]]![[Assets/379e2cceb0fc0627e43fec2790fd9ac4_MD5.jpg|Image]]![[Assets/80b97a32b6888b76672aa154d5b4a7c6_MD5.jpg|Image]]

本期是本系列的第二期，也是我认为最重要的一期。目前的AI Infra现状，可以用一句话粗略总结：  
  
Training is about parallelizing compute. Inference is about keeping cache hot.  
  
kv cache的重要性无需多言。  
#大模型 #kvcache #AIinfra

---

### 评论

-   **A**: 源代码放这里了  
    超轻量AI Infra 入门...
-   **B**: 可以拉个粉丝群来交流呢
    -   **A**: 我的粉丝太少了，还不能创建粉丝群\[捂脸R\]
    -   **B**: \[笑哭R\]好吧，那可以私聊
    -   **A**: 嗯嗯\[赞R\]
-   **C**: 文章的原PDF能给下不，小红书不方便看
    -   **A**: 可以的，我晚点发您
    -   **C**: 感谢感谢 有学习群的话 求拉 ai infra 学习者
    -   **A**: 发您了
-   **D**: 求发 pdf
    -   **A**: 晚一点发您。
-   **E**: 老规矩，源码呢？\[doge\]
    -   **A**: 稍等，刚刚发的被吞了\[捂脸R\]

识别 15,970 字 · 本次未扣积分 · 积分余额 1200

AI整理设置可以[点此调整](https://my.bijitongbu.site/settings)

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/f6516fb6-a94d-4f1c-930f-d8cb0ad6170d?u=https%3A%2F%2Fwww.xiaohongshu.com%2Fdiscovery%2Fitem%2F6a8daf7c0000000025019729%3Fapp_platform%3Dios%26app_version%3D9.45%26share_from_user_hidden%3Dtrue%26xsec_source%3Dapp_share%26type%3Dnormal%26xsec_token%3DCBIXLzYHFAeE-yCyJAB14oc5SHiOWB-c1nKFMBCa5iIWM%3D%26author_share%3D1%26xhsshare%3DWeixinSession%26shareRedId%3DN0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8%26apptime%3D1788762033%26share_id%3D3030eb66c48a4f12b53d4a4ca1721c49%26code%3D5eqZOjh35WB&s=vtoa)