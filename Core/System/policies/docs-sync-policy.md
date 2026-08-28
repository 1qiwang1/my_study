# Docs Sync Policy

## Purpose

Docs Sync keeps mutable system facts in `AGENTS.md` and the human user guide aligned with the live AI-native Knowledge System without turning either document into a fully machine-owned file.

## Sources of truth

Use this precedence for mutable facts:

1. `Sidecar/tools/knowledge-router/routing-rules.toml` for routing behavior.
2. The live Vault filesystem for installed Topics, policies, schemas, workflows, templates, and tools.
3. Docs Sync managed blocks for rendered documentation facts.
4. Human-authored examples outside managed blocks.

If a managed block conflicts with an older narrative example, the managed block wins for current mutable facts.

## Ownership

- `AGENTS.md` uses **strong sync**. Internal system changes can make it drift.
- `AI-native-Knowledge-System-用户使用指南.md` uses **weak sync**. Only user-visible system changes should change its managed block.
- Human-authored text outside Docs Sync markers is never script-owned.

## Managed markers

Agent contract:

```text
<!-- DOCS-SYNC:AGENTS:START -->
...
<!-- DOCS-SYNC:AGENTS:END -->
```

Human guide:

```text
<!-- DOCS-SYNC:USER-GUIDE:START -->
...
<!-- DOCS-SYNC:USER-GUIDE:END -->
```

Never hand-edit inside these markers. Change the actual system source, then re-run Docs Sync.

## Safety rules

1. Never delete either documentation file.
2. Never rewrite text outside managed markers.
3. Abort on malformed or duplicated markers.
4. Use `update --dry-run` before real updates after material system changes.
5. Create a timestamped backup before every real changed update.
6. Do not use Docs Sync to rewrite prose, philosophy, examples, or personal notes outside managed blocks.
7. If narrative text outside markers becomes materially misleading, create an Agent review item; do not silently rewrite it.
8. A failed or missing source must surface as Doctor error/warning rather than being guessed.

## Trigger conditions

Run `check` after changes to any of the following:

- Routing rules.
- Auto Router implementation.
- Schemas.
- Policies.
- Workflows.
- Templater / system templates.
- Topic inventory.
- Top-level system structure.
- Docs Sync itself.

## Human-facing drift

User-guide updates are intentionally weaker. Internal refactors that preserve routes and user-visible capabilities must not rewrite the user guide. New object types, new user workflows, new Topics, changed routes, or installed/removed user-facing capabilities may update its managed block.
