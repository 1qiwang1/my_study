# Q&A Artifact Schema

Q&A 是 `output` 的一个子类型，不是独立 canonical knowledge type。

```yaml
type: output
artifact_type: qa
id: output-qa-unique-slug
status: final
created: 2026-08-13
updated: 2026-08-13
owner: topic:topic-id
confidence: medium
question: "问题文本"
asked_at: 2026-08-13
source_ids: []
research_ids: []
knowledge_writeback: pending
knowledge_updates: []
writeback_date: null
```

## 允许值

- `status`: `draft`、`final`、`superseded`
- `knowledge_writeback`: `pending`、`completed`、`none`

## 正文建议结构

- `# 问题`
- `## TL;DR`
- `## 结论`
- `## 证据`
- `## 反例 / 冲突证据`
- `## 不确定性`
- `## 后续问题`
- `## Knowledge Writeback`

## 规则

- Q&A 中的重要事实仍需可追溯到 source/evidence。
- 不要把旧 Q&A 当作比 canonical knowledge 更高优先级的来源。
- 产生长期价值后，执行 `distill-output-to-knowledge` 工作流。
