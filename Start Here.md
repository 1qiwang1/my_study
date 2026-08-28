# Start Here｜AI Infra 版

这是一个以 AI 基础设施工程实践为主的研究知识库，由 AI 与人工共同维护。

## Navigation

- [[Core/Indexes/Core Index|Core Index]]
- [[Topics/ai-infra/README|AI Infra 主题]]
- [[Core/System/ontology|Knowledge Ontology]]
- [[Core/System/workflows/compile-topic|Compile Topic]]
- [[Core/System/workflows/research-question|Research Workflow]]
- [[Core/System/workflows/distill-output-to-knowledge|Output → Knowledge 回写]]
- [[Core/System/workflows/health-check|Health Check]]
- [[Core/System/workflows/generate-output|Generate Output Workflow]]
- [[Core/System/policies/evidence-policy|Evidence Policy]]
- [[Core/System/policies/review-policy|Review Policy]]
- [[SOURCE_OF_TRUTH|知识库导航]]

## 知识循环

```text
raw → sources → compile → knowledge → research → outputs → 回写长期知识 → health check
```

产出不只是回答一个问题。每次调研、实验或报告结束后，durable findings 应写回知识层并保留 provenance。

### 新资料进来时

执行 Compile Topic，让新证据进入已有知识结构，而不是逐篇堆摘要。

### 问了一个复杂问题时

把答案保存到 `Topics/ai-infra/outputs/qa/`，随后判断是否产生 durable findings；若有，执行 Output → Knowledge 回写。

### 定期维护时

执行 Health Check，把报告放入 `Topics/ai-infra/outputs/health/`。

## 新调研 / 实验

按 `research_type` 在 `Topics/ai-infra/research/` 下创建 survey / eval / experiment / paper 记录，更新对应 frontmatter 与链接；实验证据保留在 `raw/assets/projects/` 下。
