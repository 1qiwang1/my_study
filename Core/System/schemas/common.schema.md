# 通用 Frontmatter Schema

所有由系统管理的 typed Markdown notes 都应使用 YAML frontmatter。Canonical knowledge 与 output artifact 共用稳定 ID 和 ownership 规则，但它们的认识论地位不同。

必填公共字段示例：

```yaml
type: concept
id: concept-example
status: active
created: 2026-08-13
updated: 2026-08-13
owner: core
confidence: medium
```

规则：

- 即使标题或文件名改变，`id` 也必须保持稳定。
- `type` 必须属于系统支持的 note types。
- `status` 应使用该 type 对应 schema 允许的状态。
- `owner` 使用 `core` 或 `topic:<topic-id>`。
- `confidence` 使用 `low`、`medium`、`high` 或 `n/a`。
- 日期统一使用 ISO `YYYY-MM-DD`。
- 正文中使用 Obsidian links 做导航；ID 用作稳定的机器引用。
- `type: output` 必须额外指定 `artifact_type`。
- Q&A/Health Report 等 output 不自动成为 canonical knowledge。
