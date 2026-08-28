# AI Infra 主题

AI 基础设施方向的工程实践、技术调研、实验证据与知识沉淀。

## 子领域

```text
compute         算力与集群
training        训练系统
inference       推理系统
mlops           平台与工具链
foundation      GPU / CUDA / 互联等底层机制
```

## 运行循环

```text
raw → sources → compile knowledge → research → outputs → distill durable findings → health check
```

## 结构

```text
Topics/ai-infra/
├── system/         主题清单与状态
├── raw/            原始材料（articles / papers / inbox / assets）
├── sources/        外部来源（articles / papers / official-docs / github）
├── knowledge/      综合知识（按子领域）
├── questions/      问题（backlog / to-research / answered / parked）
├── research/       调研、选型、实验、论文精读、复盘
└── outputs/        报告、设计文档、文章、周报、QA、健康报告、图文内容
```

> 空目录按需自动创建：文章、报告、实验等第一次出现时才建目录，平时目录树只显示有内容的部分。

## 输入输出

- 输入：Codex 工作产出、Web Clipper（`Core/System/templates/web-clipper/raw-article-ai-infra.json`）、论文 PDF、Quick Capture。
- 输出：结论性报告、设计文档、技术文章、分享材料、周报；长期发现回写 Knowledge。
