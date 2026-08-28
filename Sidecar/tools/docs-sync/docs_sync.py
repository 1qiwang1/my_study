#!/usr/bin/env python3
"""AI-native Knowledge System Docs Sync.

Deterministically derives a live system snapshot and maintains small protected
regions in AGENTS.md and the human user guide. Human-authored text outside
managed markers is never rewritten.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import shutil
import sys
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

AGENTS_START = "<!-- DOCS-SYNC:AGENTS:START -->"
AGENTS_END = "<!-- DOCS-SYNC:AGENTS:END -->"
USER_START = "<!-- DOCS-SYNC:USER-GUIDE:START -->"
USER_END = "<!-- DOCS-SYNC:USER-GUIDE:END -->"


class DocsSyncError(RuntimeError):
    pass


class MarkerError(DocsSyncError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def file_hash(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise DocsSyncError(f"Config not found: {path}")
    with path.open("rb") as fh:
        config = tomllib.load(fh)
    required = ["agents_path", "user_guide_candidates", "routing_rules_path", "logs_dir", "snapshot_path"]
    missing = [k for k in required if k not in config]
    if missing:
        raise DocsSyncError(f"Config missing fields: {', '.join(missing)}")
    return config


def rel_files(base: Path, root: Path) -> list[str]:
    if not base.exists():
        return []
    items = []
    for p in base.rglob("*"):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.name in {".DS_Store", ".gitkeep"}:
            continue
        items.append(p.relative_to(root).as_posix())
    return sorted(items)


def _load_routing(vault: Path, config: dict[str, Any]) -> dict[str, Any]:
    path = vault / config["routing_rules_path"]
    if not path.exists():
        return {"version": None, "rules": [], "asset_rules": [], "asset_metadata_rules": [], "core_rules": []}
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    keys = ["rules", "asset_rules", "asset_metadata_rules", "core_rules"]
    result: dict[str, Any] = {"version": raw.get("version")}
    for key in keys:
        cleaned = []
        for rule in raw.get(key, []):
            cleaned.append({k: rule[k] for k in sorted(rule)})
        result[key] = cleaned
    return result


def _topic_names(vault: Path) -> list[str]:
    root = vault / "Topics"
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


def _template_names(vault: Path) -> list[str]:
    base = vault / "Core/System/templates"
    if not base.exists():
        return []
    names = set()
    for child in base.iterdir():
        if child.name.startswith("."):
            continue
        names.add(child.name)
    return sorted(names)


def _inventory_names(vault: Path, rel: str) -> list[str]:
    base = vault / rel
    if not base.exists():
        return []
    return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file() and p.name != ".gitkeep")


def _internal_hashes(vault: Path) -> dict[str, str]:
    candidates: list[Path] = []
    fixed = [
        vault / "Sidecar/tools/knowledge-router/knowledge_router.py",
        vault / "Sidecar/tools/knowledge-router/routing-rules.toml",
        vault / "Sidecar/tools/docs-sync/docs_sync.py",
        vault / "Sidecar/tools/docs-sync/docs-sync.toml",
    ]
    candidates.extend(p for p in fixed if p.exists())
    for rel in ["Core/System/policies", "Core/System/schemas", "Core/System/workflows", "Core/System/templates"]:
        base = vault / rel
        if base.exists():
            candidates.extend(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != ".gitkeep")
    result = {}
    for p in sorted(set(candidates)):
        result[p.relative_to(vault).as_posix()] = file_hash(p)
    return result


def build_snapshot(vault: Path, config: dict[str, Any]) -> dict[str, Any]:
    vault = vault.resolve()
    routing = _load_routing(vault, config)
    topics = _topic_names(vault)
    templates = _template_names(vault)
    policies = _inventory_names(vault, "Core/System/policies")
    schemas = _inventory_names(vault, "Core/System/schemas")
    workflows = _inventory_names(vault, "Core/System/workflows")
    capabilities = {
        "auto_router": (vault / "Sidecar/tools/knowledge-router/knowledge_router.py").exists()
        and (vault / config["routing_rules_path"]).exists(),
        "universal_new_object": (vault / "Core/System/templates/Universal New Object").exists(),
        "docs_sync": (vault / "Sidecar/tools/docs-sync/docs-sync.toml").exists(),
    }
    top_level = [name for name in ["Core", "Topics", "Sidecar"] if (vault / name).is_dir()]
    public_state = {
        "top_level": top_level,
        "topics": topics,
        "routing": routing,
        "capabilities": capabilities,
        "templates": templates,
        "workflows": workflows,
    }
    internal_hashes = _internal_hashes(vault)
    strong_state = {
        "public": public_state,
        "policies": policies,
        "schemas": schemas,
        "internal_hashes": internal_hashes,
    }
    snapshot = {
        "snapshot_schema": 1,
        "top_level": top_level,
        "topics": topics,
        "routing": routing,
        "capabilities": capabilities,
        "inventory": {
            "templates": templates,
            "policies": policies,
            "schemas": schemas,
            "workflows": workflows,
        },
        "internal_hashes": internal_hashes,
        "public_fingerprint": canonical_hash(public_state),
        "strong_fingerprint": canonical_hash(strong_state),
    }
    return snapshot


def _match_text(rule: dict[str, Any]) -> str:
    ignored = {"name", "target"}
    fields = [(k, rule[k]) for k in sorted(rule) if k not in ignored]
    type_pair = next(((k, v) for k, v in fields if k == "type"), None)
    others = [(k, v) for k, v in fields if k != "type"]
    parts: list[str] = []
    if type_pair:
        if others:
            parts.append(str(type_pair[1]))
        else:
            parts.append(f"type={type_pair[1]}")
    for key, value in others:
        if isinstance(value, list):
            value_text = ",".join(map(str, value))
        else:
            value_text = str(value)
        parts.append(f"{key}={value_text}")
    return " + ".join(parts) if parts else rule.get("name", "rule")


def _route_lines(rules: list[dict[str, Any]]) -> list[str]:
    return [f"- `{_match_text(r)}` → `{r.get('target', '')}`" for r in rules]


def render_agents_block(snapshot: dict[str, Any]) -> str:
    caps = snapshot["capabilities"]
    lines = [
        AGENTS_START,
        "## Docs Sync — Canonical Live System Snapshot",
        "",
        "> This block is generated from the live Vault. For mutable system facts, this block overrides stale examples elsewhere in this file. Do not edit inside these markers by hand.",
        "",
        f"- Strong fingerprint: `{snapshot['strong_fingerprint']}`",
        f"- Public fingerprint: `{snapshot['public_fingerprint']}`",
        f"- Top-level domains: `{', '.join(snapshot['top_level']) or 'none'}`",
        f"- Topics: `{', '.join(snapshot['topics']) or 'none'}`",
        "",
        "### Detected capabilities",
        f"- Auto Router: {'detected' if caps['auto_router'] else 'not detected'}",
        f"- Universal New Object: {'detected' if caps['universal_new_object'] else 'not detected'}",
        f"- Docs Sync: {'detected' if caps['docs_sync'] else 'not detected'}",
        "",
        "### Canonical routing rules",
    ]
    lines.extend(_route_lines(snapshot["routing"]["rules"]) or ["- No routing rules detected."])
    if snapshot["routing"]["asset_rules"] or snapshot["routing"]["asset_metadata_rules"]:
        lines += ["", "### Asset routing"]
        lines.extend(_route_lines(snapshot["routing"]["asset_rules"] + snapshot["routing"]["asset_metadata_rules"]))
    if snapshot["routing"]["core_rules"]:
        lines += ["", "### Core routing (promotion-protected)"]
        lines.extend(_route_lines(snapshot["routing"]["core_rules"]))
    inv = snapshot["inventory"]
    lines += [
        "",
        "### Installed system resources",
        f"- Policies: `{', '.join(inv['policies']) or 'none'}`",
        f"- Schemas: `{', '.join(inv['schemas']) or 'none'}`",
        f"- Workflows: `{', '.join(inv['workflows']) or 'none'}`",
        f"- Templates: `{', '.join(inv['templates']) or 'none'}`",
        "",
        "### Docs Sync behavior",
        "- Treat this AGENTS block as strong-sync.",
        "- Run Docs Sync `check` after changing routing rules, schemas, workflows, policies, templates, or system tools.",
        "- Use `update --dry-run` before a real update.",
        "- Never manually edit inside Docs Sync markers.",
        AGENTS_END,
    ]
    return "\n".join(lines)


def render_user_block(snapshot: dict[str, Any]) -> str:
    caps = snapshot["capabilities"]
    lines = [
        USER_START,
        "## 当前系统状态（Docs Sync 自动维护）",
        "",
        "> 这一小节由系统根据当前 Vault 自动生成。它只同步会影响你实际使用方式的公开事实；正文其他部分仍由人维护。",
        "",
        f"- Public fingerprint: `{snapshot['public_fingerprint']}`",
        f"- 当前 Topics：{', '.join(snapshot['topics']) or '暂无'}",
        f"- Auto Router：{'已检测到' if caps['auto_router'] else '未检测到'}",
        f"- Universal New Object：{'已检测到' if caps['universal_new_object'] else '未检测到'}",
        f"- Docs Sync：{'已检测到' if caps['docs_sync'] else '未检测到'}",
        "",
        "### 当前可自动归位的主要对象",
    ]
    lines.extend(_route_lines(snapshot["routing"]["rules"]) or ["- 暂未检测到 Routing Rules。"])
    if snapshot["inventory"]["templates"]:
        lines += ["", f"### 当前模板入口\n\n- {', '.join(snapshot['inventory']['templates'])}"]
    lines += ["", "> 如果这一节和正文中的旧示例冲突，以这一节和实际 Routing Rules 为准。", USER_END]
    return "\n".join(lines)


def _markers(kind: str) -> tuple[str, str]:
    if kind == "agents":
        return AGENTS_START, AGENTS_END
    if kind == "user":
        return USER_START, USER_END
    raise ValueError(f"Unknown document kind: {kind}")


def marker_state(text: str, kind: str) -> str:
    start, end = _markers(kind)
    sc = text.count(start)
    ec = text.count(end)
    if sc == 0 and ec == 0:
        return "missing"
    if sc != 1 or ec != 1:
        return "malformed"
    if text.index(start) > text.index(end):
        return "malformed"
    return "ok"


def managed_region(text: str, kind: str) -> str | None:
    state = marker_state(text, kind)
    if state == "missing":
        return None
    if state == "malformed":
        raise MarkerError(f"Malformed Docs Sync markers for {kind}")
    start, end = _markers(kind)
    a = text.index(start)
    b = text.index(end) + len(end)
    return text[a:b]


def _compose_document(text: str, kind: str, block: str, mode: str) -> str:
    state = marker_state(text, kind)
    if state == "malformed":
        raise MarkerError(f"Malformed Docs Sync markers for {kind}")
    if state == "missing":
        if mode != "init":
            raise MarkerError(f"Managed block missing for {kind}; run init first")
        base = text.rstrip()
        return (base + "\n\n" if base else "") + block + "\n"
    start, end = _markers(kind)
    a = text.index(start)
    b = text.index(end) + len(end)
    return text[:a] + block + text[b:]


def _unified_diff(path: Path, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"{path} (before)",
            tofile=f"{path} (after)",
        )
    )


def sync_document(path: Path, kind: str, block: str, mode: str, dry_run: bool) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "changed": False, "status": "missing-file", "diff": ""}
    before = path.read_text(encoding="utf-8")
    after = _compose_document(before, kind, block, mode)
    changed = before != after
    diff = _unified_diff(path, before, after) if changed else ""
    if changed and not dry_run:
        path.write_text(after, encoding="utf-8")
    return {"path": str(path), "changed": changed, "status": "changed" if changed else "clean", "diff": diff}


def resolve_user_guide(vault: Path, config: dict[str, Any]) -> tuple[Path | None, list[str]]:
    found = [vault / p for p in config.get("user_guide_candidates", []) if (vault / p).exists()]
    if len(found) == 1:
        return found[0], []
    if len(found) == 0:
        return None, ["User guide not found in configured candidates"]
    return None, ["Multiple user guides match configured candidates: " + ", ".join(p.relative_to(vault).as_posix() for p in found)]


def _check_one(path: Path | None, kind: str, expected: str) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"status": "missing-file", "path": None}
    text = path.read_text(encoding="utf-8")
    state = marker_state(text, kind)
    if state == "missing":
        return {"status": "missing-managed-block", "path": str(path)}
    if state == "malformed":
        return {"status": "malformed-markers", "path": str(path)}
    actual = managed_region(text, kind)
    return {"status": "clean" if actual == expected else "drift", "path": str(path)}


def run_check(vault: Path, config: dict[str, Any]) -> dict[str, Any]:
    snap = build_snapshot(vault, config)
    agents = vault / config["agents_path"]
    guide, warnings = resolve_user_guide(vault, config)
    return {
        "strong_fingerprint": snap["strong_fingerprint"],
        "public_fingerprint": snap["public_fingerprint"],
        "agents": _check_one(agents, "agents", render_agents_block(snap)),
        "user_guide": _check_one(guide, "user", render_user_block(snap)),
        "warnings": warnings,
    }


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def backup_file(vault: Path, path: Path, config: dict[str, Any], stamp: str) -> str:
    rel = path.relative_to(vault)
    dest = vault / config["logs_dir"] / "backups" / stamp / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    return dest.relative_to(vault).as_posix()


def write_snapshot(vault: Path, config: dict[str, Any], snapshot: dict[str, Any]) -> str:
    path = vault / config["snapshot_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(snapshot)
    payload["generated_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path.relative_to(vault).as_posix()


def run_init(vault: Path, config: dict[str, Any], dry_run: bool, include_user: bool = True) -> dict[str, Any]:
    snap = build_snapshot(vault, config)
    agents_path = vault / config["agents_path"]
    guide_path, warnings = resolve_user_guide(vault, config)
    backups: list[str] = []
    stamp = _timestamp()
    agents_preview = sync_document(agents_path, "agents", render_agents_block(snap), mode="init", dry_run=True)
    user_preview = None
    if include_user and guide_path:
        user_preview = sync_document(guide_path, "user", render_user_block(snap), mode="init", dry_run=True)
    if not dry_run:
        if agents_preview["changed"] and agents_path.exists():
            backups.append(backup_file(vault, agents_path, config, stamp))
        if user_preview and user_preview["changed"] and guide_path and guide_path.exists():
            backups.append(backup_file(vault, guide_path, config, stamp))
        agents_result = sync_document(agents_path, "agents", render_agents_block(snap), mode="init", dry_run=False)
        user_result = sync_document(guide_path, "user", render_user_block(snap), mode="init", dry_run=False) if include_user and guide_path else {"changed": False, "status": "skipped"}
        snapshot_path = write_snapshot(vault, config, snap)
    else:
        agents_result = agents_preview
        user_result = user_preview or {"changed": False, "status": "skipped"}
        snapshot_path = None
    return {"agents": agents_result, "user_guide": user_result, "backups": backups, "snapshot": snapshot_path, "warnings": warnings}


def run_update(vault: Path, config: dict[str, Any], dry_run: bool, include_user: bool = True, force_user: bool = False) -> dict[str, Any]:
    del force_user  # reserved for future narrative-assisted sync; managed block sync is deterministic.
    snap = build_snapshot(vault, config)
    agents_path = vault / config["agents_path"]
    guide_path, warnings = resolve_user_guide(vault, config)
    agents_preview = sync_document(agents_path, "agents", render_agents_block(snap), mode="update", dry_run=True)
    user_preview = None
    if include_user and guide_path:
        user_preview = sync_document(guide_path, "user", render_user_block(snap), mode="update", dry_run=True)
    backups: list[str] = []
    stamp = _timestamp()
    if not dry_run:
        if agents_preview["changed"]:
            backups.append(backup_file(vault, agents_path, config, stamp))
        if user_preview and user_preview["changed"] and guide_path:
            backups.append(backup_file(vault, guide_path, config, stamp))
        agents_result = sync_document(agents_path, "agents", render_agents_block(snap), mode="update", dry_run=False)
        user_result = sync_document(guide_path, "user", render_user_block(snap), mode="update", dry_run=False) if include_user and guide_path else {"changed": False, "status": "skipped"}
        snapshot_path = write_snapshot(vault, config, snap)
    else:
        agents_result = agents_preview
        user_result = user_preview or {"changed": False, "status": "skipped"}
        snapshot_path = None
    return {"agents": agents_result, "user_guide": user_result, "backups": backups, "snapshot": snapshot_path, "warnings": warnings}


def run_doctor(vault: Path, config: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    for label, rel in [
        ("AGENTS", config["agents_path"]),
        ("Routing rules", config["routing_rules_path"]),
    ]:
        if not (vault / rel).exists():
            errors.append(f"{label} missing: {rel}")
    guide, guide_warnings = resolve_user_guide(vault, config)
    warnings.extend(guide_warnings)
    checks = [(vault / config["agents_path"], "agents", "AGENTS")]
    if guide:
        checks.append((guide, "user", "User guide"))
    for path, kind, label in checks:
        if not path.exists():
            continue
        state = marker_state(path.read_text(encoding="utf-8"), kind)
        if state == "malformed":
            errors.append(f"{label} has malformed Docs Sync markers")
        elif state == "missing":
            warnings.append(f"{label} has no Docs Sync managed block; run init")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def _print_result(data: dict[str, Any], as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    for key, value in data.items():
        if isinstance(value, dict) and "status" in value:
            print(f"{key}: {value['status']}")
            if value.get("diff"):
                print(value["diff"])
        elif key in {"errors", "warnings", "backups"} and value:
            print(f"{key}:")
            for item in value:
                print(f"  - {item}")
        elif value not in (None, [], {}):
            print(f"{key}: {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AI-native Knowledge System Docs Sync")
    parser.add_argument("command", choices=["snapshot", "check", "init", "update", "doctor"])
    parser.add_argument("--vault", default=".")
    parser.add_argument("--config", default="Sidecar/tools/docs-sync/docs-sync.toml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-user-guide", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    vault = Path(args.vault).resolve()
    try:
        config = load_config(vault / args.config)
        if args.command == "snapshot":
            snap = build_snapshot(vault, config)
            path = None if args.dry_run else write_snapshot(vault, config, snap)
            result = {"snapshot": snap, "written": path}
        elif args.command == "check":
            result = run_check(vault, config)
        elif args.command == "init":
            result = run_init(vault, config, args.dry_run, include_user=not args.skip_user_guide)
        elif args.command == "update":
            result = run_update(vault, config, args.dry_run, include_user=not args.skip_user_guide)
        else:
            result = run_doctor(vault, config)
        _print_result(result, args.json)
        if args.command == "doctor" and not result.get("ok", False):
            return 2
        if args.command == "check":
            statuses = [result["agents"]["status"], result["user_guide"]["status"]]
            return 1 if any(s not in {"clean", "missing-file"} for s in statuses) else 0
        return 0
    except (DocsSyncError, MarkerError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f"Docs Sync error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
