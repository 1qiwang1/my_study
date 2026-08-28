# Release Policy

> Version: 2026-08-14  
> Status: Canonical Policy  
> Scope: AI-native Knowledge System Releases & Exports

## 1. Purpose

This policy governs the creation of public starter kits, distribution packages, and open-source exports derived from private AI-native Knowledge System vaults.

## 2. Core Rule: Allowlist-Only Generation

Never create a public release by blacklisting or deleting files from a private vault.

All releases must be constructed from scratch into an isolated build directory using an explicit **Allowlist**:

1. **Only allowed system files** are copied (`Core/System/**`, `Sidecar/tools/**`, root system contracts).
2. **All private knowledge, topics, sources, questions, and raw captures are excluded by default.**
3. **Logs, search databases, embeddings, and machine states are never exported.**
4. **All local machine paths, usernames, and credentials must be sanitized.**

## 3. Classification Matrix

| Component | Export Policy | Rationale |
| :--- | :---: | :--- |
| `Core/System/policies/` | ✅ Export | System rules & contracts |
| `Core/System/schemas/` | ✅ Export | System data models |
| `Core/System/workflows/` | ✅ Export | Agent workflows & SOPs |
| `Core/System/templates/` | ✅ Export | Universal object templates |
| `Sidecar/tools/` | ✅ Export | Open-source CLI tools |
| `AGENTS.md` (Sanitized) | ✅ Export | Canonical agent contract |
| `README.md` (Starter) | ✅ Export | Public onboarding guide |
| Clean `.obsidian/` | ✅ Export | Safe UI & Templater defaults |
| Synthetic Demo Data | ✅ Export | Fictional demonstration loop |
| `Core/Concepts/` | ❌ Do NOT export | Private durable knowledge |
| `Core/Methods/` | ❌ Do NOT export | Private personal methods |
| `Core/Frameworks/` | ❌ Do NOT export | Private frameworks |
| `Topics/*` (Real topics) | ❌ Do NOT export | Private research & evidence |
| `raw/` captures & assets | ❌ Do NOT export | Private evidence & clippings |
| `Sidecar/logs/` | ❌ Do NOT export | Private traces & execution logs |
| `Sidecar/embeddings/` | ❌ Do NOT export | Rebuildable vector state |
| `Sidecar/search/` | ❌ Do NOT export | Rebuildable index state |
| Local absolute paths | ❌ FORBIDDEN | Privacy leak |
| API keys / Credentials | ❌ FORBIDDEN | Security leak |

## 4. Privacy Doctor Invariant

Every build must pass an automated **Privacy Doctor** inspection before a release package or ZIP is finalized.

If any of the following patterns are detected in any exported file, the release **MUST BE ABORTED IMMEDIATELY**:

- Local home directories (`~
- Private usernames and iCloud container identifiers
- Email addresses and phone numbers
- API keys, secrets, tokens, bearer authorizations
- Unsanitized private URLs or personal identifiers
