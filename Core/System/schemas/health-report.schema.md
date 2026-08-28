# Health Report Artifact Schema

Health Report 是 `output` 的一个子类型，用于记录知识库体检结果与建议修复项。

```yaml
type: output
artifact_type: health_report
id: output-health-YYYY-MM-DD-topic-id
status: final
created: 2026-08-13
updated: 2026-08-13
owner: topic:topic-id
confidence: n/a
scope: topic:topic-id
checks:
  - consistency
  - completeness
  - connectivity
  - provenance
  - freshness
  - duplication
  - knowledge_gaps
issues_found: 0
review_required_count: 0
```

## 正文建议结构

- `# Knowledge Health Report`
- `## Summary`
- `## Consistency`
- `## Completeness`
- `## Connectivity`
- `## Provenance`
- `## Freshness`
- `## Duplication`
- `## Knowledge Gaps`
- `## Recommended Actions`
- `## Requires Human Review`

Health Report 本身只记录诊断。任何需要 review 的破坏性修改都必须单独进入 review 流程。
