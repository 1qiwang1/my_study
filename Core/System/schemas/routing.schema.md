# Routing Schema

This schema defines the minimum metadata used by Auto Router. The physical file path is derived from these semantic fields.

## Topic objects

| Object | Required routing fields | Allowed values |
|---|---|---|
| Raw article | `type`, `topic`, `source_type` | `type: raw`, `source_type: article` |
| Raw inbox | `type`, `topic`, `inbox_type` | `idea`, `link`, `scratch` |
| Raw review queue | `type`, `topic`, `status` | `status: to-organize` |
| Source | `type`, `topic`, `source_type` | `article`, `community`, `github`, `official-doc`, `paper`, `product`, `report`, `video` |
| Source reading queue | `type`, `topic`, `status` | `status: to-read` |
| Knowledge | `type`, `topic` | `type: knowledge` |
| Question | `type`, `topic`, `status` | `backlog`, `parked`, `ready-to-produce`, `to-research` |
| Research | `type`, `topic`, `research_type`, `project` | `research_type: content-project`; `project` is the project directory name |
| Review | `type`, `topic`, `review_type` | `content-data`, `monthly`, `platform`, `user-feedback`, `viral-analysis` |
| Output | `type`, `topic`, `output_type` | `qa`, `report`, `visualization`, `health`, `content` |
| Content draft | `type`, `topic`, `status` | `type: content`, `status: draft` |
| Content project draft | `type`, `topic`, `artifact_type`, `status`, `project` | `type: output`, `artifact_type: content`, `status: draft`; project is the directory name |
| Published content | `type`, `topic`, `status`, `platform` | `status: published`; `xiaohongshu`, `wechat`, `channels` |

`topic` may be omitted when the file is already below `Topics/<topic>/`; the router can derive it from the path. New Agent-authored notes should still include `topic` explicitly.

## Review fields

Use these only when semantic routing is uncertain:

```yaml
routing_status: needs-review
routing_confidence: 0.71
routing_reason: "The note mixes source evidence and original analysis."
```

Do not automatically move an item based on semantic classification below `0.92` confidence.

## Core fields

Core is protected canonical ownership. A promotion must already have been approved before routing:

```yaml
scope: core
promotion_approved: true
core_kind: concept | entity | framework | method | shared-source | moc
core_domain: AI
```

`core_domain` is required only for Core targets that are configured with a domain subfolder.

## Sidecar rule

Normal knowledge Markdown must not be stored in `Sidecar/`. Sidecar is derived machine state.
