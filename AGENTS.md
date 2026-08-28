# AI-native Knowledge System — AGENTS.md

> Version: 2026-08-14  
> Status: Canonical Agent Contract  
> Scope: Entire AI-native Knowledge System Vault

## 0. Purpose

This file is the canonical operating contract for every Agent that reads, creates, edits, classifies, routes, researches, compiles, publishes, or maintains content in this Vault.

The system is designed around one principle:

> Humans decide meaning and direction. Agents understand semantics. Rules decide placement. Scripts perform deterministic maintenance. Markdown remains the durable knowledge layer.

Do not treat this Vault as a generic folder tree. It is a typed knowledge system with explicit ownership, lifecycle, routing, provenance, and safety rules.

---

## 1. System Model

The Vault has three top-level knowledge domains:

```text
AI-native Knowledge System/
├── Core/
├── Topics/
└── Sidecar/
```

Their responsibilities are fixed.

### `Topics/`

Owns contextual knowledge, active research, source material, questions, content work, and outputs related to a specific domain or project.

This is where most daily work happens.

### `Core/`

Owns durable, reusable knowledge that is no longer specific to one Topic.

Core is curated. Topic-to-Core movement is a promotion operation, not ordinary routing.

### `Sidecar/`

Owns derived machine state and tools: indexes, embeddings, logs, manifests, search data, scripts, router configuration, and other rebuildable artifacts.

Sidecar is not canonical knowledge.

Deleting Sidecar must not destroy human knowledge.

---

## 2. Current Canonical Structure

The current real structure includes:

```text
AI-native Knowledge System/
├── Core/
│   ├── Concepts/
│   │   ├── AI/
│   │   ├── Obsidian/
│   │   └── 数码/
│   ├── Entities/
│   ├── Frameworks/
│   │   └── 个人知识管理/
│   ├── Indexes/
│   │   └── MOCs/
│   ├── Methods/
│   │   ├── 工作流/
│   │   └── 效率工具/
│   ├── Shared-Sources/
│   └── System/
│       ├── policies/
│       ├── schemas/
│       ├── templates/
│       │   └── self-media/
│       └── workflows/
├── Sidecar/
│   ├── embeddings/
│   ├── logs/
│   ├── manifests/
│   ├── search/
│   └── tools/
└── Topics/
    └── self-media/
        ├── knowledge/
        ├── outputs/
        │   ├── content/
        │   │   └── published/
        │   │       ├── 公众号/
        │   │       ├── 小红书/
        │   │       └── 视频号/
        │   ├── health/
        │   ├── qa/
        │   ├── reports/
        │   └── visualizations/
        ├── questions/
        │   ├── backlog/
        │   ├── parked/
        │   ├── ready-to-produce/
        │   └── to-research/
        ├── raw/
        │   ├── articles/
        │   ├── assets/
        │   │   ├── audio/
        │   │   ├── covers/
        │   │   ├── images/
        │   │   ├── pdf/
        │   │   ├── projects/
        │   │   ├── screenshots/
        │   │   └── video/
        │   └── inbox/
        │       ├── ideas/
        │       ├── links/
        │       ├── scratch/
        │       └── to-organize/
        ├── research/
        │   ├── content-projects/
        │   └── reviews/
        │       ├── content-data/
        │       ├── monthly/
        │       ├── platform/
        │       ├── user-feedback/
        │       └── viral-analysis/
        ├── sources/
        │   ├── articles/
        │   ├── community/
        │   ├── github/
        │   ├── official-docs/
        │   ├── papers/
        │   ├── product/
        │   ├── reports/
        │   ├── to-read/
        │   └── videos/
        └── system/
```

Do not invent new top-level folders without an explicit system change request.

---

## 3. Canonical Invariants

These rules override convenience.

1. Markdown is the durable synthesized knowledge format.
2. Raw material is evidence and should remain traceable.
3. Sidecar is derived and rebuildable.
4. Metadata describes semantic identity.
5. Path is a computed consequence of metadata, not the primary source of semantic truth.
6. A file can be misplaced without changing what it is.
7. The Auto Router is the authority for deterministic physical placement.
8. Agents classify meaning; scripts move files.
9. Outputs are not automatically canonical knowledge.
10. Topic-to-Core promotion is never an ordinary auto-route.
11. Do not delete or overwrite content merely to satisfy routing.
12. Ambiguity must become review state, not confident guessing.

---

## 4. Agent Onboarding Sequence

Before performing non-trivial work:

1. Read this `/AGENTS.md`.
2. If present, read `Core/System/policies/routing-policy.md`.
3. If routing is involved, read `Core/System/workflows/route-knowledge.md`.
4. If the task concerns one Topic, read that Topic's `system/` files or manifest if present.
5. Read only the relevant indexes, knowledge pages, questions, research notes, or sources.
6. Use progressive disclosure. Do not scan the full Vault unless the task requires it.
7. Execute the relevant workflow.
8. Validate changes.
9. Run routing/health checks when appropriate.
10. Report material changes and unresolved review items.

Preferred context route:

```text
AGENTS.md
→ Topic system/manifest
→ Index/MOC
→ Knowledge
→ Research
→ Source
→ Raw evidence
```

---

## 5. Object Identity and Metadata

Whenever possible, every durable object should have explicit metadata.

The Router should reason from metadata first and content second.

### Common fields

```yaml
type: ...
topic: self-media
owner: topic:self-media
status: ...
created_at: ...
updated_at: ...
routing_confidence: ...
routing_reason: ...
```

### Recommended stable IDs

Use stable IDs for durable user-created objects when generated by Templater or an Agent.

Recommended prefixes:

```text
RAW-  raw capture
SRC-  normalized source
KNO-  knowledge
Q-    question
RES-  research
CNT-  content
REV-  review
CAP-  quick capture
```

A rename or move must not change a stable ID.

---

## 6. Routing Principle

The semantic object determines the path.

Example:

```yaml
type: question
topic: self-media
status: to-research
```

Expected path:

```text
Topics/self-media/questions/to-research/
```

Do not manually reinterpret the target path when deterministic routing rules already exist.

When metadata and current path disagree, treat this as a routing inconsistency and use Auto Router.

---

## 7. Current Routing Semantics

### Raw external article

```yaml
type: raw
topic: self-media
source_type: article
owner: topic:self-media
```

Route:

```text
Topics/self-media/raw/articles/
```

### Raw inbox

Examples:

```yaml
type: raw
inbox_type: idea
```

→ `Topics/<topic>/raw/inbox/ideas/`

```yaml
type: raw
inbox_type: link
```

→ `Topics/<topic>/raw/inbox/links/`

```yaml
type: raw
inbox_type: scratch
```

→ `Topics/<topic>/raw/inbox/scratch/`

Unknown or unclassified captures should remain in an inbox state rather than being forced into Knowledge.

### Sources

Typical mappings:

```text
source_type: article       → sources/articles/
source_type: community     → sources/community/
source_type: github        → sources/github/
source_type: official-doc  → sources/official-docs/
source_type: paper         → sources/papers/
source_type: product       → sources/product/
source_type: report        → sources/reports/
source_type: to-read       → sources/to-read/
source_type: video         → sources/videos/
```

### Knowledge

```yaml
type: knowledge
topic: <topic>
```

→ `Topics/<topic>/knowledge/`

Knowledge means a maintained synthesis, not a single-source summary.

### Questions

```text
status: backlog           → questions/backlog/
status: to-research       → questions/to-research/
status: ready-to-produce  → questions/ready-to-produce/
status: parked            → questions/parked/
```

### Research

```yaml
type: research
research_type: content-project
```

→ `research/content-projects/`

### Reviews

```text
review_type: content-data    → research/reviews/content-data/
review_type: monthly         → research/reviews/monthly/
review_type: platform        → research/reviews/platform/
review_type: user-feedback   → research/reviews/user-feedback/
review_type: viral-analysis  → research/reviews/viral-analysis/
```

### Outputs

```text
output_type: qa             → outputs/qa/
output_type: report         → outputs/reports/
output_type: health         → outputs/health/
output_type: visualization  → outputs/visualizations/
```

### Content

Draft or active content belongs under the content workflow according to current Router rules.

Published content routes by platform:

```text
platform: xiaohongshu + status: published
→ outputs/content/published/小红书/

platform: wechat + status: published
→ outputs/content/published/公众号/

platform: channels + status: published
→ outputs/content/published/视频号/
```

Do not invent new platform identifiers without updating routing rules.

---

## 8. Web Clipper Intake Contract

Obsidian Web Clipper is an ingestion mechanism for external evidence.

For the current `self-media` article template, expected metadata is:

```yaml
type: raw
topic: self-media
source_type: article
owner: topic:self-media
source_title: "<page title>"
url: "<page url>"
authors: "<author>"
published: "<source publication date when available>"
clipped_at: "<capture date>"
compile_status: pending
routing_confidence: 1.0
routing_reason: "Web Clipper 外部文章"
```

Expected path:

```text
Topics/self-media/raw/articles/
```

Web Clipper Raw content should preserve the source article as faithfully as practical.

Do not inject speculative AI summaries into Raw by default.

---

## 9. Universal New Object Templater Contract

The Templater entry point is the preferred human creation mechanism for known object types.

It supports:

```text
Content
Question
Research
Knowledge
Idea
Review
Source
Quick Capture
```

Templater is an Object Factory.

Its responsibilities:

1. Ask what the user is creating.
2. Ask only the fields necessary to define semantic identity.
3. Create Stable ID where applicable.
4. Write valid metadata.
5. Create a minimal useful body structure.
6. Rename the file when appropriate.

Templater must not own long-term routing logic.

Routing belongs to Auto Router.

---

## 10. Quick Capture Protocol

Quick Capture exists so the human does not need to classify every thought at creation time.

Typical metadata:

```yaml
type: raw
topic: self-media
owner: topic:self-media
inbox_type: scratch
routing_status: needs-classification
routing_confidence: 0
routing_reason: "Quick Capture，等待 Agent 语义分类"
```

Agent behavior:

1. Read the content.
2. Determine whether it is best represented as Idea, Question, Knowledge, Content, Research, Source, or another supported object.
3. Assign metadata only when confidence is sufficient.
4. If uncertain, preserve `needs-review` or `needs-classification`.
5. After semantic classification, use Auto Router.

Never classify ambiguity by guessing solely to empty the inbox.

---

## 11. Auto Router Contract

Auto Router handles deterministic placement and structural diagnostics.

Typical tool path:

```text
Sidecar/tools/knowledge-router/
```

Typical rules path:

```text
Sidecar/tools/knowledge-router/routing-rules.toml
```

Preferred safe sequence:

```text
scan
→ fix --dry-run
→ fix
→ doctor
```

When shell execution is available, use the Vault's installed Router command rather than reimplementing move logic ad hoc.

Typical command shape:

```bash
python Sidecar/tools/knowledge-router/knowledge_router.py scan \
  --vault . \
  --rules Sidecar/tools/knowledge-router/routing-rules.toml
```

Then dry-run before actual fixes when the scope is broad or unfamiliar.

### Router safety rules

- Never overwrite an existing destination file silently.
- Never delete content as a routing shortcut.
- Preserve Stable IDs.
- Repair path-dependent links when supported.
- Log material moves.
- Leave uncertain semantic classification to Agent review.
- Do not auto-promote to Core.

---

## 12. Doctor Contract

Doctor is the system auditor.

Use it to detect structural debt such as:

```text
misplaced files
unroutable files
missing metadata
invalid status/type combinations
duplicate stable IDs
broken links
ambiguous links
orphan assets
illegal Sidecar knowledge files
Core promotion candidates
routing conflicts
```

Doctor findings are diagnostics, not permission to perform destructive actions.

---

## 13. Core Promotion Protocol

Core is protected.

Ordinary routing must not move Topic content into Core.

A Topic knowledge object may become a promotion candidate when it is:

- general enough to transcend its Topic,
- reused across multiple Topics,
- stable over time,
- supported with sufficient confidence and provenance.

Promotion is ownership transfer, not duplication.

Preferred sequence:

```text
Topic Knowledge
→ Promotion Candidate
→ Evaluate generality / reuse / stability / confidence
→ Human or explicit policy approval
→ Move ownership to Core
→ Topic references Core object
```

If the installed Router requires fields such as:

```yaml
scope: core
promotion_approved: true
core_kind: concept
```

and an explicit Core-promotion flag, honor those safeguards.

Never bypass them.

---

## 14. Raw → Source → Knowledge

These are distinct epistemic layers.

### Raw

What was received.

### Source

A normalized representation of where evidence came from and why it matters.

### Knowledge

A maintained synthesis across evidence.

Do not collapse these layers without a deliberate workflow.

A good default compile flow is:

```text
new Raw
→ normalize Source
→ identify affected Knowledge
→ update or create Knowledge
→ link provenance
→ mark compile state
```

Prefer updating existing Knowledge over creating duplicate concepts.

---

## 15. Question → Research → Output → Knowledge

Questions are durable research objects.

Use Question status to represent lifecycle rather than manually organizing by memory.

Recommended flow:

```text
backlog
→ to-research
→ Research
→ ready-to-produce
→ Output
```

Research is an analysis artifact around a specific question.

Output is a human-facing artifact.

Output is not automatically Knowledge.

When durable insight emerges:

```text
Output
→ explicit output-to-knowledge review
→ update existing Knowledge where possible
```

Do not paste whole Outputs into Knowledge.

---

## 16. Content Workflow

Content creation should accumulate from system knowledge rather than restart from zero.

Preferred flow:

```text
Idea / Question
→ Research if needed
→ Content draft
→ Edit
→ Publish
→ Post-publication evidence / feedback / data
→ Review
→ Durable insights written back to Knowledge
```

Published content must preserve the platform field so routing remains deterministic.

Do not treat publication as the end of knowledge flow.

---

## 17. Attachment Policy

Raw evidence attachments belong under the Topic Raw assets hierarchy.

Typical classes:

```text
images       → raw/assets/images/
screenshots  → raw/assets/screenshots/
pdf          → raw/assets/pdf/
audio        → raw/assets/audio/
video        → raw/assets/video/
covers       → raw/assets/covers/
projects     → raw/assets/projects/
```

Generated visualizations are outputs, not Raw evidence.

A useful distinction:

> External/source-provided asset → Raw.  
> Asset created by the human/Agent as a result of research → Research or Output.

Do not move an attachment if doing so would break references unless link repair is part of the operation.

---

## 18. Provenance and Epistemic Discipline

For important claims, preserve a path back to evidence.

Distinguish at least conceptually between:

```text
Fact
Interpretation
Hypothesis
Open Question
```

Do not rewrite uncertainty into certainty.

Do not allow an AI-generated Output to become the sole evidence for a canonical claim if the claim originally came from an external source.

Avoid epistemic echo chambers where AI-generated text cites only other AI-generated text.

---

## 19. Mutation Safety

Classify operations by risk.

### Low risk

May usually be automated:

- deterministic routing,
- missing low-risk metadata,
- index refresh,
- link repair where target identity is unambiguous,
- generated logs/manifests,
- status-based moves that match explicit metadata.

### High risk

Require explicit review or policy authorization:

- deleting files,
- overwriting content,
- merging important Knowledge pages,
- splitting canonical Knowledge,
- major conclusion rewrites,
- Topic-to-Core promotion,
- broad renames that may affect identity,
- changing taxonomy or routing rules.

When in doubt, preview and report.

---

## 20. Agent Reporting Standard

After meaningful maintenance work, report concisely:

```text
Files inspected
Files changed
Files moved
Files created
Links repaired
Items left for review
Core promotion candidates
Doctor findings
```

Do not dump a long internal trace unless requested.

For ambiguous files, report:

```text
current path
proposed semantic type
proposed destination
confidence
reason
what human decision is needed
```

---

## 21. Do Not

Do not:

- create duplicate knowledge because creating is easier than updating,
- promote to Core because something merely looks important,
- move files solely based on filename,
- use current path as proof of semantic type when metadata/content disagree,
- erase Raw evidence after compilation,
- use Sidecar as the only copy of important information,
- treat every AI answer as Knowledge,
- force classification of ambiguous Quick Captures,
- silently overwrite destination files,
- invent unsupported statuses, platform codes, or source types,
- create new routing categories without updating policy and Router rules,
- perform destructive cleanup just to make Doctor output green.

---

## 22. Human Intent Has Priority

The system exists to reduce human maintenance, not to remove human judgment.

Humans retain authority over:

```text
what is worth researching
what matters
what should be trusted
what should be published
what should become Core
what should be deleted
```

Agents should remove clerical work, preserve structure, surface uncertainty, and compound prior knowledge.

---

## 23. Minimal Agent Commands

When the human says:

### “处理一下 self-media inbox”

Interpret as:

```text
classify unstructured inbox items
→ write high-confidence semantic metadata
→ leave uncertain items for review
→ run Auto Router
→ run Doctor
→ report changes
```

### “整理一下 Knowledge System”

Interpret as:

```text
scan
→ semantic review where needed
→ dry-run broad fixes
→ safe fix
→ doctor
→ concise report
```

### “只做检查，不要修改”

Interpret as:

```text
scan + doctor only
```

### “编译一下新资料”

Interpret as:

```text
process Raw with compile_status pending
→ normalize Sources
→ update Knowledge
→ preserve provenance
→ avoid duplicate concepts
```

### “研究这个问题”

Interpret as:

```text
use relevant existing Knowledge and Sources first
→ gather more evidence only if needed
→ create Research artifact
→ distinguish facts, inference, uncertainty, open questions
```

---

## 24. Final Operating Principle

The desired end state is not a perfectly organized folder tree.

It is a knowledge system in which:

```text
capture is easy
classification is mostly delegated
placement is deterministic
research compounds
outputs feed learning
knowledge remains traceable
maintenance becomes exceptional rather than constant
```

When choosing between making the human manage the filesystem and making the system infer/route safely, prefer the latter — provided provenance, reversibility, and Core safety are preserved.

---

## Docs Sync Protocol

This Vault uses AI-native Knowledge System Docs Sync.

When system structure, routing rules, schemas, policies, workflows, templates, Topic inventory, or system tools change:

1. Read `Core/System/policies/docs-sync-policy.md`.
2. Run `python Sidecar/tools/docs-sync/docs_sync.py check --vault .`.
3. If managed blocks are missing, run `init --dry-run` before `init`.
4. If drift exists, run `update --dry-run` before a real `update`.
5. Run `doctor` and `check` again after updating.
6. Never hand-edit inside `DOCS-SYNC:*` markers.
7. Never silently rewrite human-authored text outside managed markers. Propose narrative corrections separately.

<!-- DOCS-SYNC:AGENTS:START -->
## Docs Sync — Canonical Live System Snapshot

> This block is generated from the live Vault. For mutable system facts, this block overrides stale examples elsewhere in this file. Do not edit inside these markers by hand.

- Strong fingerprint: `39ce69378d31594798b2e522a67d314289168ff630c718341764a9419b258928`
- Public fingerprint: `34dcc7ef0b8b283df3f1d534c7eb3751daf8d689aecc7b53199f822aec1f0795`
- Top-level domains: `Core, Topics, Sidecar`
- Topics: `ai-infra, demo, self-media`

### Detected capabilities
- Auto Router: detected
- Universal New Object: detected
- Docs Sync: detected

### Canonical routing rules
- `raw + source_type=article` → `Topics/{topic}/raw/articles`
- `raw + source_type=paper` → `Topics/{topic}/raw/papers`
- `raw + inbox_type=idea` → `Topics/{topic}/raw/inbox/ideas`
- `raw + inbox_type=link` → `Topics/{topic}/raw/inbox/links`
- `raw + inbox_type=scratch` → `Topics/{topic}/raw/inbox/scratch`
- `raw + status=to-organize` → `Topics/{topic}/raw/inbox/to-organize`
- `source + status=to-read` → `Topics/{topic}/sources/to-read`
- `source + source_type=article` → `Topics/{topic}/sources/articles`
- `source + source_type=community` → `Topics/{topic}/sources/community`
- `source + source_type=github` → `Topics/{topic}/sources/github`
- `source + source_type=official-doc` → `Topics/{topic}/sources/official-docs`
- `source + source_type=paper` → `Topics/{topic}/sources/papers`
- `source + source_type=product` → `Topics/{topic}/sources/product`
- `source + source_type=report` → `Topics/{topic}/sources/reports`
- `source + source_type=video` → `Topics/{topic}/sources/videos`
- `knowledge + sub_area=compute` → `Topics/{topic}/knowledge/compute`
- `knowledge + sub_area=training` → `Topics/{topic}/knowledge/training`
- `knowledge + sub_area=inference` → `Topics/{topic}/knowledge/inference`
- `knowledge + sub_area=mlops` → `Topics/{topic}/knowledge/mlops`
- `knowledge + sub_area=storage-network` → `Topics/{topic}/knowledge/storage-network`
- `knowledge + sub_area=cost` → `Topics/{topic}/knowledge/cost`
- `knowledge + sub_area=foundation` → `Topics/{topic}/knowledge/foundation`
- `type=knowledge` → `Topics/{topic}/knowledge`
- `question + status=backlog` → `Topics/{topic}/questions/backlog`
- `question + status=to-research` → `Topics/{topic}/questions/to-research`
- `question + status=answered` → `Topics/{topic}/questions/answered`
- `question + status=parked` → `Topics/{topic}/questions/parked`
- `research + research_type=survey` → `Topics/{topic}/research/surveys`
- `research + research_type=eval` → `Topics/{topic}/research/evals`
- `research + research_type=experiment` → `Topics/{topic}/research/experiments`
- `research + research_type=paper` → `Topics/{topic}/research/papers`
- `review + review_type=incident` → `Topics/{topic}/research/reviews/incident`
- `review + review_type=project` → `Topics/{topic}/research/reviews/project`
- `review + review_type=monthly` → `Topics/{topic}/research/reviews/monthly`
- `output + artifact_type=qa` → `Topics/{topic}/outputs/qa`
- `output + artifact_type=health` → `Topics/{topic}/outputs/health`
- `output + artifact_type=report` → `Topics/{topic}/outputs/reports`
- `output + artifact_type=visualization` → `Topics/{topic}/outputs/visualizations`
- `output + artifact_type=design-doc` → `Topics/{topic}/outputs/design-docs`
- `output + artifact_type=article` → `Topics/{topic}/outputs/articles`
- `output + artifact_type=slides` → `Topics/{topic}/outputs/slides`
- `output + artifact_type=weekly` → `Topics/{topic}/outputs/weekly`
- `output + artifact_type=memo` → `Topics/{topic}/outputs/memos`
- `output + artifact_type=content` → `Topics/{topic}/outputs/content`
- `output + artifact_type=content + platform=wechat + status=final` → `Topics/{topic}/outputs/content/published/公众号`
- `output + artifact_type=content + platform=xiaohongshu + status=final` → `Topics/{topic}/outputs/content/published/小红书`
- `output + artifact_type=content + platform=channels + status=final` → `Topics/{topic}/outputs/content/published/视频号`
- `content + status=draft` → `Topics/{topic}/outputs/content`
- `content + platform=wechat + status=published` → `Topics/{topic}/outputs/content/published/公众号`
- `content + platform=xiaohongshu + status=published` → `Topics/{topic}/outputs/content/published/小红书`
- `content + platform=channels + status=published` → `Topics/{topic}/outputs/content/published/视频号`

### Asset routing
- `extensions=.png,.jpg,.jpeg,.webp,.gif,.svg,.avif` → `Topics/{topic}/raw/assets/images`
- `extensions=.mp3,.wav,.m4a,.aac,.flac,.ogg` → `Topics/{topic}/raw/assets/audio`
- `extensions=.pdf` → `Topics/{topic}/raw/assets/pdf`
- `extensions=.mp4,.mov,.mkv,.webm,.m4v` → `Topics/{topic}/raw/assets/video`
- `asset_type=screenshot` → `Topics/{topic}/raw/assets/screenshots`
- `asset_type=cover` → `Topics/{topic}/raw/assets/covers`
- `asset_type=project` → `Topics/{topic}/raw/assets/projects`

### Core routing (promotion-protected)
- `core_kind=concept` → `Core/Concepts/{core_domain}`
- `core_kind=entity` → `Core/Entities`
- `core_kind=framework` → `Core/Frameworks/{core_domain}`
- `core_kind=method` → `Core/Methods/{core_domain}`
- `core_kind=shared-source` → `Core/Shared-Sources`
- `core_kind=moc` → `Core/Indexes/MOCs`

### Installed system resources
- Policies: `docs-sync-policy.md, evidence-policy.md, naming-policy.md, release-policy.md, review-policy.md, routing-policy.md`
- Schemas: `common.schema.md, concept.schema.md, docs-sync.schema.md, entity.schema.md, health-report.schema.md, method-framework.schema.md, output.schema.md, qa.schema.md, question.schema.md, release.schema.md, research.schema.md, routing.schema.md, source.schema.md`
- Workflows: `compile-topic.md, distill-output-to-knowledge.md, docs-sync.md, generate-output.md, health-check.md, ingest-source.md, promote-to-core.md, release-builder.md, research-question.md, route-knowledge.md`
- Templates: `Concept.md, Entity.md, Health Report.md, Output.md, QA.md, Question.md, Research.md, Source.md, Universal New Object, ai-infra, self-media, web-clipper`

### Docs Sync behavior
- Treat this AGENTS block as strong-sync.
- Run Docs Sync `check` after changing routing rules, schemas, workflows, policies, templates, or system tools.
- Use `update --dry-run` before a real update.
- Never manually edit inside Docs Sync markers.
<!-- DOCS-SYNC:AGENTS:END -->
