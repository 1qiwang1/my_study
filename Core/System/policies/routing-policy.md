# AI-native Knowledge System Routing Policy

## Purpose

The router exists so humans do not need to memorize folder rules. Semantic metadata is the source of routing intent; physical path is a deterministic projection of that metadata.

Core principle:

> Human decides meaning. Agent identifies semantics. Rules decide path. Script moves files. Doctor audits the system.

## Ownership boundaries

- `Topics/` owns contextual knowledge and day-to-day work.
- `Core/` owns reusable, stable, cross-topic canonical knowledge.
- `Sidecar/` owns derived machine state and must remain rebuildable.

## Safety classes

### Auto-fix allowed

The router may automatically move a file when all of the following are true:

1. The target is under `Topics/<topic>/...`.
2. Required routing metadata is explicit and matches a deterministic rule.
3. Confidence is `1.0`.
4. The destination filename does not already exist.
5. The operation is a move only; no delete or overwrite is required.

Examples: question state folders, source subtype folders, raw articles, QA/report/visualization outputs, published-platform folders, deterministic attachment types.

### Review required

Do not guess when:

- `type` is missing;
- `topic` cannot be inferred from metadata or path;
- metadata matches no rule;
- a destination collision exists;
- the document mixes multiple semantic roles;
- classification confidence is below `0.92`.

For a Topic-scoped uncertain item, prefer `Topics/<topic>/raw/inbox/to-organize/` and set:

```yaml
routing_status: needs-review
routing_confidence: 0.62
routing_reason: "reason"
```

### Protected

Never automatically promote Topic content into Core. Topic-to-Core promotion requires:

```yaml
scope: core
promotion_approved: true
core_kind: concept | entity | framework | method | shared-source | moc
```

and an explicit router invocation with `--allow-core-promotion`.

Never route ordinary knowledge Markdown into `Sidecar/`.

## Routing semantics

Use these fields as the routing contract:

- `type`
- `topic`
- `status`
- `source_type`
- `inbox_type`
- `research_type`
- `review_type`
- `output_type`
- `platform`
- `scope`
- `promotion_approved`
- `core_kind`
- `core_domain`

Do not encode semantic meaning only in filenames or folder location when metadata can express it.

## Default Topic routing

- `type: raw`, `source_type: article` -> `Topics/<topic>/raw/articles/`
- `type: raw`, `source_type: paper` -> `Topics/<topic>/raw/papers/`
- `type: raw`, `inbox_type: idea` -> `raw/inbox/ideas/`
- `type: raw`, `inbox_type: link` -> `raw/inbox/links/`
- `type: raw`, `inbox_type: scratch` -> `raw/inbox/scratch/`
- `type: raw`, `status: to-organize` -> `raw/inbox/to-organize/`
- `type: source` -> source subtype folder
- `type: knowledge` + `sub_area` -> `knowledge/<sub_area>/`（例如 `knowledge/inference/`）
- `type: knowledge`（无 sub_area）-> `knowledge/`
- `type: question` -> status folder（`backlog` / `to-research` / `answered` / `parked`）
- `type: research`, `research_type: survey` -> `research/surveys/`
- `type: research`, `research_type: eval` -> `research/evals/`
- `type: research`, `research_type: experiment` -> `research/experiments/`
- `type: research`, `research_type: paper` -> `research/papers/`
- `type: review`, `review_type: incident` -> `research/reviews/incident/`
- `type: review`, `review_type: project` -> `research/reviews/project/`
- `type: review`, `review_type: monthly` -> `research/reviews/monthly/`
- `type: output`, `artifact_type: qa` -> `outputs/qa/`
- `type: output`, `artifact_type: health` -> `outputs/health/`
- `type: output`, `artifact_type: report` -> `outputs/reports/`
- `type: output`, `artifact_type: visualization` -> `outputs/visualizations/`
- `type: output`, `artifact_type: design-doc` -> `outputs/design-docs/`
- `type: output`, `artifact_type: article` -> `outputs/articles/`
- `type: output`, `artifact_type: slides` -> `outputs/slides/`
- `type: output`, `artifact_type: weekly` -> `outputs/weekly/`
- `type: output`, `artifact_type: memo` -> `outputs/memos/`
- `type: content`, `status: draft` -> `outputs/content/`
- `type: content`, `status: published` + platform -> platform-specific published folder

## Attachment routing

Use deterministic extension routing for generic assets:

- images -> `raw/assets/images/`
- audio -> `raw/assets/audio/`
- PDF -> `raw/assets/pdf/`
- video -> `raw/assets/video/`

Specialized folders are sticky and are not flattened back to generic image folders:

- `raw/assets/screenshots/`
- `raw/assets/covers/`
- `raw/assets/projects/`

Filename heuristics may route obvious screenshots (`Screenshot`, `Pasted image`, `截图`) and covers (`cover`, `封面`).

## Link behavior

Moving a note keeps its basename. Basename-only Obsidian wikilinks generally remain valid. The router also repairs explicit path-based wikilinks that exactly reference the old vault-relative path.

It does not attempt unsafe rewriting of arbitrary Markdown relative links. Doctor reports should be reviewed after large moves.

## Logging

Every applied move is appended to:

`Sidecar/logs/routing/YYYY-MM-DD.jsonl`

Logs record timestamp, routing rule, old path, new path, and repaired wikilink count.
