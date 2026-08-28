# Release Manifest Schema

The release build manifest is written to:

```text
Sidecar/manifests/release-manifest.json
```

Schema version: `1`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "name": "AI-native Knowledge System Starter",
  "version": "2.0.0",
  "generated_at": "2026-08-14T10:00:00Z",
  "generator": "release-builder v1.0",
  "package_type": "starter-vault",
  "privacy_audit": {
    "passed": true,
    "scanned_files": 42,
    "violations_found": 0
  },
  "included_components": {
    "system_policies": 5,
    "system_schemas": 13,
    "system_workflows": 10,
    "system_templates": 10,
    "tools": ["knowledge-router", "docs-sync", "release-builder"],
    "demo_topic": "demo"
  },
  "sha256": "abcdef..."
}
```
