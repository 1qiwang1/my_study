# Workflow: Route Knowledge

## Objective

Place files according to semantic metadata while minimizing human folder maintenance and preventing destructive or epistemically significant automatic moves.

## Sequence

1. Read `Core/System/policies/routing-policy.md`.
2. Run Auto Router `scan`.
3. Accept deterministic `misplaced` findings as routing candidates.
4. For `unroutable` Markdown notes, inspect content and assign only routing-critical metadata.
5. If semantic confidence is below `0.92`, mark the note `needs-review`; do not force a destination.
6. Run `fix --dry-run`.
7. Resolve destination collisions before applying changes.
8. Run `fix` for deterministic Topic moves.
9. Run `doctor`.
10. Report exceptions to the human: review-needed items, conflicts, protected Core decisions, broken links, orphan assets, duplicate IDs.

## Commands

From the vault root:

```bash
python Sidecar/tools/knowledge-router/knowledge_router.py scan \
  --vault . \
  --rules Sidecar/tools/knowledge-router/routing-rules.toml
```

Preview fixes:

```bash
python Sidecar/tools/knowledge-router/knowledge_router.py fix \
  --vault . \
  --rules Sidecar/tools/knowledge-router/routing-rules.toml \
  --dry-run
```

Apply deterministic fixes:

```bash
python Sidecar/tools/knowledge-router/knowledge_router.py fix \
  --vault . \
  --rules Sidecar/tools/knowledge-router/routing-rules.toml
```

Audit:

```bash
python Sidecar/tools/knowledge-router/knowledge_router.py doctor \
  --vault . \
  --rules Sidecar/tools/knowledge-router/routing-rules.toml
```

## Protected operation

Topic-to-Core promotion is never part of ordinary routing. Use the existing promotion workflow first. Only after explicit approval may the router be invoked with `--allow-core-promotion`.
