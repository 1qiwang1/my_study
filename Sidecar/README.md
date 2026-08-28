# Sidecar

Sidecar 保存机器导向、可重建的状态。它永远不是 canonical knowledge。

Expected future components:

- `index.db` — structured metadata / file index
- `graph.db` — optional graph representation
- `search/` — full-text or search-engine state
- `embeddings/` — vector index state
- `manifests/` — generated inventories/hashes、classification、compile state
- `logs/` — health checks, review proposals, agent operation logs
- `tools/` — rebuild/validation/search tools

## Invariant

Deleting Sidecar must never delete canonical knowledge or evidence. A rebuild should derive state from `Core/`, `Topics/`, and system configuration.

## Starter validator

Run from the vault root:

```bash
python3 Sidecar/tools/validate_kb.py
```

The validator checks the structural contract only; it is not a semantic/factual verifier.
