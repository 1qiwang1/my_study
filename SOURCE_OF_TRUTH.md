# 知识库导航

本文件告诉用户和 Agent：要找什么、去哪里找、多个版本以哪个为准。

## 快速查找

| 要找什么 | 去哪里 | 当前状态 |
| --- | --- | --- |
| AI Infra 总入口 | `Start Here.md` | AI Infra 版入口 |
| AI Infra 主题 | `Topics/ai-infra/README.md` | active |
| 可复用知识 | `Core/Concepts` / `Core/Methods` / `Core/Frameworks` | 按领域子目录 |
| 原始材料与收集箱 | `Topics/ai-infra/raw` | 证据和原始素材 |
| 资料与来源 | `Topics/ai-infra/sources` | 外部资料 |
| 问题 | `Topics/ai-infra/questions` | 待调研/调研中/已解答/暂缓 |
| 调研与实验 | `Topics/ai-infra/research` | survey / eval / experiment / paper |
| 复杂问答 | `Topics/ai-infra/outputs/qa` | 场景化 output |
| 健康报告 | `Topics/ai-infra/outputs/health` | 体检报告 |
| 输出物 | `Topics/ai-infra/outputs` | 报告/设计文档/文章/分享/周报 |
| 导航/MOC | `Core/Indexes/MOCs` | 专题导航 |
| 模板 | `Core/System/templates` | 对象创建模板 |
| 归档自媒体 | `Topics/self-media` | archived，图文内容素材 |

## 目录职责

| 目录 | 放什么 | 不放什么 |
| --- | --- | --- |
| `Core/` | 跨主题长期可复用的概念、方法、框架、共享来源 | 单次调研的过程稿、待发布草稿 |
| `Topics/ai-infra/raw/` | 原始素材、收集箱、PDF、图解、实验证据 | 经过综合的结论 |
| `Topics/ai-infra/sources/` | 外部文章、视频、论文、文档的 source notes | 用户原创的结论 |
| `Topics/ai-infra/questions/` | 待研究问题、已解答问题、暂缓问题 | 已完成交付的定稿 |
| `Topics/ai-infra/research/` | 调研、选型、实验、论文精读、复盘 | 平台发布链接本身 |
| `Topics/ai-infra/outputs/` | Q&A、报告、设计文档、文章、分享、周报等 | canonical knowledge |
| `Sidecar/` | 可重建的分类清单、日志、搜索/向量状态 | canonical knowledge |

## 版本与冲突规则

1. `Topics/ai-infra/research/` 中的调研/实验记录是过程级权威版本。
2. Output 产生 durable findings 时记录 `knowledge_writeback: pending`，并执行 `distill-output-to-knowledge`。
3. 同一知识提升到 Core 后，Topic 不再保留独立 duplicate canonical page。
4. 无法确认时保留冲突，并向用户询问，不擅自指定当前版本。

## 维护规则

- 新增关键权威文件、目录职责变化或发现版本冲突时更新本导航。
- 大批量移动后运行 Auto Router `scan → fix → doctor` 与 `Sidecar/tools/validate_kb.py`。
- 新 raw 进入后运行 Compile Topic，并更新 `Sidecar/manifests/ai-infra.compile-state.yaml`。
- 修改路由规则、schema、模板、工作流或主题清单后运行 Docs Sync `check` / `update`。
