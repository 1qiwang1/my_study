# AI-native Knowledge System｜AI Infra 版

面向 AI Infra 工程实践与长期研究的研究知识库，可直接作为 Obsidian vault 打开，也供 Agent 渐进式读取。

## 运行循环

```text
raw → sources → compile knowledge → research → outputs → distill durable findings → health check
```

### Compile 不是"做摘要"

新 raw 默认增量编译为 source notes，并让重要证据进入已有 knowledge owner，而不是机械生成摘要堆。详见 `Core/System/workflows/compile-topic.md`。

### Q&A 与 Health Check

- 复杂问答保存到 `Topics/ai-infra/outputs/qa/`，并记录 `knowledge_writeback`。
- Health Check 覆盖 consistency、completeness、connectivity、provenance、freshness、duplication、knowledge gaps，报告保存到 `outputs/health/`。
- Output 不自动等同于 canonical knowledge；长期发现通过 `distill-output-to-knowledge` 回写。

## Core model

- `Core/` — 可复用、跨主题长期有效的知识。
- `Topics/` — 每个主题拥有自己的证据、来源、问题、研究和产出。
- `Sidecar/` — 可重建的分类清单、索引、日志和工具，不是知识真源。

Ownership rule:

> Topic owns contextual knowledge. Core owns reusable knowledge. Raw owns evidence. Sidecar owns rebuildable machine state.

## 主题结构

当前主主题为 `Topics/ai-infra/`，子领域：

```text
compute         算力与集群
training        训练系统
inference       推理系统
mlops           平台与工具链
storage-network 存储与网络
cost            成本与容量
foundation      GPU / CUDA / 互联等底层机制
```

输入通道：Codex 工作产出、Web Clipper 博客/文档、论文 PDF、Quick Capture。
输出通道：结论性报告、设计文档、技术文章、分享材料、周报，并回写 Knowledge。

`Topics/self-media/` 保留为归档主题，用于以后产出图文并茂文档。

## First use

1. 用 Obsidian 打开本文件夹作为 vault。
2. 打开 `Start Here.md`。
3. 从 `Topics/ai-infra/` 开始处理真实内容。

Agent 读取顺序：

`AGENTS.md → Core/System/system.yaml → Topics/ai-infra/system/manifest.yaml → 索引 → 需要的笔记和证据`

不要一次性把整个 vault 塞进上下文。

## Safety model

低风险新增和维护可自动执行。删除、大幅改写、高影响 Core 合并、重要结论反转仍需走 `Core/System/policies/review-policy.md`。

## Sidecar

`Sidecar/` 只保存可重建的机器状态和 compile manifests。删除 `Sidecar/` 不得删除任何 canonical knowledge 或原始证据。
