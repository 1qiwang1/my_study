# Workflow: Docs Sync

Use this workflow after modifying system structure, Router rules, schemas, policies, workflows, templates, Topic inventory, or system tools.

## 1. Doctor first

```bash
python Sidecar/tools/docs-sync/docs_sync.py doctor --vault .
```

Resolve malformed markers or missing canonical sources before updating.

## 2. Check drift

```bash
python Sidecar/tools/docs-sync/docs_sync.py check --vault .
```

Interpretation:

- `clean`: no action.
- `drift`: managed block differs from live system.
- `missing-managed-block`: run `init` once.
- `malformed-markers`: stop and repair manually.

## 3. First-time initialization

Always preview first:

```bash
python Sidecar/tools/docs-sync/docs_sync.py init --vault . --dry-run
```

Then initialize:

```bash
python Sidecar/tools/docs-sync/docs_sync.py init --vault .
```

This inserts managed blocks while preserving human text.

## 4. Update existing managed blocks

Preview:

```bash
python Sidecar/tools/docs-sync/docs_sync.py update --vault . --dry-run
```

Apply:

```bash
python Sidecar/tools/docs-sync/docs_sync.py update --vault .
```

A timestamped backup is written under `Sidecar/logs/docs-sync/backups/` before changed files are written.

## 5. Verify

```bash
python Sidecar/tools/docs-sync/docs_sync.py check --vault .
python Sidecar/tools/docs-sync/docs_sync.py doctor --vault .
```

Both must be clean/healthy before claiming synchronization is complete.

## 6. Narrative review

Docs Sync deliberately does not rewrite prose outside managed blocks. If an older example outside the markers is misleading, report it as a human/Agent review item and propose a manual edit separately.
