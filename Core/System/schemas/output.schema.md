# Output Note Schema

```yaml
type: output
artifact_type: memo
id: output-unique-slug
status: draft
created: 2026-08-13
updated: 2026-08-13
owner: topic:topic-id
confidence: n/a
audience: self
format: memo
source_ids: []
research_ids: []
knowledge_writeback: pending
knowledge_updates: []
writeback_date: null
```

允许状态：`draft`、`final`、`superseded`。

常用 `artifact_type`：`qa`、`health_report`、`memo`、`report`、`visualization`、`content`。

`knowledge_writeback` 使用：`pending`、`completed`、`none`。

Output 是 research/delivery artifact，不是 canonical source of truth。生成 output 的过程中如果形成具有长期价值的新结论，必须执行 `distill-output-to-knowledge` 工作流，带着证据回写到正确的 research / knowledge owner。
