---
title: "DeepEP 代码架构"
source: "https://wiki.ecosda.com/bin/view/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E4%BB%A3%E7%A0%81%E6%9E%B6%E6%9E%84/"
author:
  - "[[qianyiyi]]"
published:
created: 2026-08-24
description: "DeepEP 代码架构"
tags:
  - "clippings"
ingested: true
---
## V1与V2代码分布

V1 被保留为兼容实现，代码集中在带有 legacy 的目录中，适合理解旧版 low-latency/IBGDA 实现；V2 主要集中在 Elastic 相关目录中。

deep\_ep  
│  
deep\_ep.\_C / pybind

┌─────┴─────┐  
│ │  
V1 Legacy V2 Elastic  
Buffer ElasticBuffer  
│ │  
NVSHMEM NCCL Gin  
预编译 Kernel JIT Kernel

## 代码层级

从源码结构看，DeepEP 可以分成五层：

| 层级 | 主要源码 | 作用 |
| --- | --- | --- |
| Python API 层 | deep\_ep/\_\_init\_\_.py, deep\_ep/buffers/elastic.py, deep\_ep/buffers/legacy.py | 对外暴露 ElasticBuffer / Buffer，做参数检查、通信域管理、handle 缓存、event overlap 封装 |
| Pybind 绑定层 | csrc/python\_api.cpp | 注册 \_C 扩展接口，把 JIT、legacy buffer、elastic buffer 暴露给 Python |
| C++ Runtime 层 | csrc/elastic/buffer.hpp, csrc/legacy/buffer.hpp | 管理 buffer、workspace、NCCL/NVSHMEM context、stream、host mapped counters，并调度 kernel |
| Kernel Launch/JIT 层 | csrc/kernels/elastic/\*.hpp, csrc/jit/\* | 根据拓扑、hidden、topk、SM/QP、模式生成模板化 CUDA kernel 代码，编译并缓存 cubin |
| Device Impl/Backend 层 | deep\_ep/include/deep\_ep/impls/\*.cuh, csrc/kernels/backend/\*, deep\_ep/include/deep\_ep/common/\* | 真正的 GPU 通信实现、NCCL Gin put/get/signal、对称内存布局、barrier、TMA/ptx 工具 |

![1784618647850-637.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E4%BB%A3%E7%A0%81%E6%9E%B6%E6%9E%84/WebHome/1784618647850-637.png?rev=1.1)

## 调用关系

以 dispatch & combine 为例，展示相关代码调用流程：

用户/MoE 层  
\-> deep\_ep.ElasticBuffer.dispatch()  
\-> \_C.ElasticBuffer.dispatch()  
\-> deep\_ep::elastic::ElasticBuffer::dispatch()  
\-> launch\_dispatch()  
\-> dispatch\_impl 或 hybrid\_dispatch\_impl  
\-> launch\_dispatch\_copy\_epilogue()  
\-> 返回 recv\_x / recv\_topk\_idx / recv\_topk\_weights / EPHandle / EventOverlap

| 阶段 | 代码位置 | 说明 |
| --- | --- | --- |
| 自动配置 | elastic.py::dispatch() | num\_sms = get\_theoretical\_num\_sms()，num\_qps = get\_theoretical\_num\_qps() |
| cached handle | elastic.py::\_unpack\_handle() | decode 阶段可复用上一轮 routing metadata，跳过 layout 重算和 CPU sync |
| 参数校验 | csrc/elastic/buffer.hpp::dispatch() | 校验 tensor shape、dtype、contiguous、expert/rank 对齐 |
| metadata 分配 | csrc/elastic/buffer.hpp::dispatch() | 分配 prefix sum、expert count、slot index、hybrid metadata |
| 通信 kernel | launch\_dispatch() | direct 用 dispatch\_impl，hybrid 用 hybrid\_dispatch\_impl |
| receive count 获取 | host\_workspace\_layout | CPU sync 时轮询 mapped host workspace；无 CPU sync 时使用 worst-case |
| copy epilogue | launch\_dispatch\_copy\_epilogue() | 从 symmetric buffer 拷贝到输出 tensor，生成 recv\_src\_metadata |
| deterministic sort | EPHandle.deterministic\_sort() | 可选，对接收顺序敏感的数据做排序保证确定性 |

expert 输出  
\-> deep\_ep.ElasticBuffer.combine(x, handle)  
\-> \_C.ElasticBuffer.combine()  
\-> deep\_ep::elastic::ElasticBuffer::combine()  
\-> launch\_combine()  
\-> combine\_impl 或 hybrid\_combine\_impl  
\-> launch\_combine\_reduce\_epilogue()  
\-> 返回 combined\_x / combined\_topk\_weights / EventOverlap

| 阶段 | 代码位置 | 说明 |
| --- | --- | --- |
| 复用配置 | elastic.py::combine() | 默认复用 dispatch 时保存的 handle.num\_sms |
| 元数据校验 | csrc/elastic/buffer.hpp::combine() | 校验 src\_metadata、combined\_topk\_idx、prefix sum、hybrid metadata |
| push 阶段 | launch\_combine() | 将 expert 输出按源 token/源 rank 写到 reduction buffer |
| reduce epilogue | launch\_combine\_reduce\_epilogue() | 聚合 topk 输出、可处理 bias、生成 combined\_x |
| event 返回 | stream\_control\_epilogue() | 同 dispatch，支持 async + event wait |

![1784623664458-278.png](https://wiki.ecosda.com/bin/download/%E8%BD%AF%E4%BB%B6%E7%A0%94%E5%8F%91%E9%83%A8/%E5%90%84%E7%BB%84%E6%96%87%E6%A1%A3%E7%A9%BA%E9%97%B4/%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%BA%93/%E7%9F%A5%E8%AF%86%E7%A9%BA%E9%97%B4/DeepEP/DeepEP%20%E4%BB%A3%E7%A0%81%E6%9E%B6%E6%9E%84/WebHome/1784623664458-278.png?rev=1.1)