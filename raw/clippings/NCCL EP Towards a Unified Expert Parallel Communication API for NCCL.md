---
title: "NCCL EP: Towards a Unified Expert Parallel Communication API for NCCL"
source: "https://arxiv.org/abs/2603.13606"
author:
  - "[[Amos Goldman]]"
  - "[[Nimrod Boker]]"
  - "[[Maayan Sheraizin]]"
  - "[[Nimrod Admoni]]"
  - "[[Artem Polyakov]]"
  - "[[Subhadeep Bhattacharya]]"
  - "[[Fan Yu]]"
  - "[[Kai Sun]]"
  - "[[Georgios Theodorakis]]"
  - "[[Hsin-Chun Yin]]"
  - "[[Peter-Jan Gootzen]]"
  - "[[Aamir Shafi]]"
  - "[[Assaf Ravid]]"
  - "[[Salvatore Di Girolamo]]"
  - "[[James Dinan]]"
  - "[[Xiaofan Li]]"
  - "[[Manjunath Gorentla Venkata]]"
  - "[[Gil Bloch]]"
published:
created: 2026-08-23
description: "Abstract page for arXiv paper 2603.13606: NCCL EP: Towards a Unified Expert Parallel Communication API for NCCL"
tags:
  - "clippings"
ingested: true
---
## Computer Science > Distributed, Parallel, and Cluster Computing

## Title:NCCL EP: Towards a Unified Expert Parallel Communication API for NCCL

Authors:[Amos Goldman](https://arxiv.org/search/cs?searchtype=author&query=Goldman,+A), [Nimrod Boker](https://arxiv.org/search/cs?searchtype=author&query=Boker,+N), [Maayan Sheraizin](https://arxiv.org/search/cs?searchtype=author&query=Sheraizin,+M), [Nimrod Admoni](https://arxiv.org/search/cs?searchtype=author&query=Admoni,+N), [Artem Polyakov](https://arxiv.org/search/cs?searchtype=author&query=Polyakov,+A), [Subhadeep Bhattacharya](https://arxiv.org/search/cs?searchtype=author&query=Bhattacharya,+S), [Fan Yu](https://arxiv.org/search/cs?searchtype=author&query=Yu,+F), [Kai Sun](https://arxiv.org/search/cs?searchtype=author&query=Sun,+K), [Georgios Theodorakis](https://arxiv.org/search/cs?searchtype=author&query=Theodorakis,+G), [Hsin-Chun Yin](https://arxiv.org/search/cs?searchtype=author&query=Yin,+H), [Peter-Jan Gootzen](https://arxiv.org/search/cs?searchtype=author&query=Gootzen,+P), [Aamir Shafi](https://arxiv.org/search/cs?searchtype=author&query=Shafi,+A), [Assaf Ravid](https://arxiv.org/search/cs?searchtype=author&query=Ravid,+A), [Salvatore Di Girolamo](https://arxiv.org/search/cs?searchtype=author&query=Di+Girolamo,+S), [James Dinan](https://arxiv.org/search/cs?searchtype=author&query=Dinan,+J), [Xiaofan Li](https://arxiv.org/search/cs?searchtype=author&query=Li,+X), [Manjunath Gorentla Venkata](https://arxiv.org/search/cs?searchtype=author&query=Venkata,+M+G), [Gil Bloch](https://arxiv.org/search/cs?searchtype=author&query=Bloch,+G) (NVIDIA Corporation)

[View PDF](https://arxiv.org/pdf/2603.13606) [HTML (experimental)](https://arxiv.org/html/2603.13606v3)

> Abstract:Mixture-of-Experts (MoE) architectures have become essential for scaling large language models, driving the development of specialized device-initiated communication libraries such as DeepEP, Hybrid-EP, and others. These libraries demonstrate the performance benefits of GPU-initiated RDMA for MoE dispatch and combine operations.  
> This paper presents NCCL EP (Expert Parallelism), a ground-up MoE communication library built entirely on NCCL's Device API. NCCL EP provides unified ncclEpDispatch and ncclEpCombine primitives with both C and Python interfaces, supporting Low-Latency (LL) mode for inference decoding and High-Throughput (HT) mode for training and inference prefill. LL targets small batch sizes (1-128 tokens) using direct all-to-all RDMA+NVLink mesh connectivity with double-buffered communication for overlapping dispatch and combine phases. HT targets large batches (4096+ tokens) using hierarchical communication that aggregates tokens within NVLink domains before inter-node RDMA transmission. Both modes leverage Device API for both intra- and inter-node communications, taking advantage of its topology awareness and optimized GPU-initiated implementation.  
> We evaluate NCCL EP on an H100-based cluster across multi-node configurations, demonstrating competitive LL kernel performance and presenting end-to-end results with vLLM integration. By building MoE communication natively within NCCL, NCCL EP provides a supported path for expert parallelism on current and emerging NVIDIA platforms.

| Comments: |  |
| --- | --- |
| Subjects: | Distributed, Parallel, and Cluster Computing (cs.DC); Artificial Intelligence (cs.AI); Hardware Architecture (cs.AR); Machine Learning (cs.LG) |
| MSC classes: | 68W10, 68M10, 65Y05 |
| ACM classes: | C.2.1; C.2.4; C.1.2; C.1.4 |
| Cite as: | [arXiv:2603.13606](https://arxiv.org/abs/2603.13606) \[cs.DC\] |
|  | (or [arXiv:2603.13606v3](https://arxiv.org/abs/2603.13606v3) \[cs.DC\] for this version) |
|  | [https://doi.org/10.48550/arXiv.2603.13606](https://doi.org/10.48550/arXiv.2603.13606) |

## Submission history

From: Aamir Shafi \[[view email](https://arxiv.org/show-email/21c25338/2603.13606)\]  
**[\[v1\]](https://arxiv.org/abs/2603.13606v1)** Fri, 13 Mar 2026 21:28:22 UTC (16,630 KB)  
**[\[v2\]](https://arxiv.org/abs/2603.13606v2)** Tue, 24 Mar 2026 00:05:55 UTC (12,332 KB)  
**\[v3\]** Thu, 2 Apr 2026 13:25:06 UTC (12,329 KB)

[Which authors of this paper are endorsers?](https://arxiv.org/auth/show-endorsers/2603.13606) | Disable MathJax ([What is MathJax?](https://info.arxiv.org/help/mathjax.html))