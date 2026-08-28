# Workflow: Release Builder

Use this workflow to build a 100% clean, privacy-safe Starter Vault package from this private Vault.

## 1. Audit and Doctor Pre-Check

Run the Privacy Doctor and system validator before building:

```bash
python Sidecar/tools/release-builder/release_builder.py doctor --vault .
```

## 2. Dry-Run Preview

Inspect what files will be extracted and what synthetic demo items will be created:

```bash
python Sidecar/tools/release-builder/release_builder.py build --vault . --dry-run
```

## 3. Full Production Build

Build the clean Starter Vault and package into a ZIP archive:

```bash
python Sidecar/tools/release-builder/release_builder.py build --vault . --output-dir dist/
```

## 4. Output Artifacts

The builder outputs:
1. `dist/AI-native-Knowledge-System-Starter/` — Ready-to-use clean Vault folder.
2. `dist/AI-native-Knowledge-System-Starter.zip` — Compressed release archive.
3. `dist/release-audit-report.json` — Verification & privacy audit report.
