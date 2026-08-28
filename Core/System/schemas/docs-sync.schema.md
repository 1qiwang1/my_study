# Docs Sync Snapshot Schema

The canonical generated snapshot is written to:

```text
Sidecar/manifests/docs-sync-system-snapshot.json
```

Schema version: `1`.

```json
{
  "snapshot_schema": 1,
  "top_level": ["Core", "Topics", "Sidecar"],
  "topics": ["self-media"],
  "routing": {
    "version": 1,
    "rules": [],
    "asset_rules": [],
    "asset_metadata_rules": [],
    "core_rules": []
  },
  "capabilities": {
    "auto_router": true,
    "universal_new_object": true,
    "docs_sync": true
  },
  "inventory": {
    "templates": [],
    "policies": [],
    "schemas": [],
    "workflows": []
  },
  "internal_hashes": {},
  "public_fingerprint": "sha256",
  "strong_fingerprint": "sha256",
  "generated_at": "ISO-8601 timestamp"
}
```

## Fingerprints

`public_fingerprint` changes when user-visible system state changes: routes, Topic list, public capabilities, workflow/template inventory.

`strong_fingerprint` also incorporates policies, schemas, and internal implementation hashes. It is used by the Agent-facing strong-sync block.

## Document states

Docs Sync classifies a target document as:

- `clean`
- `drift`
- `missing-managed-block`
- `malformed-markers`
- `missing-file`
