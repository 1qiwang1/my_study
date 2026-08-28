#!/usr/bin/env python3
"""AI-native Knowledge System Auto Router.

Deterministic router for Obsidian vault files. The router never performs semantic
LLM classification. It reads routing-critical metadata, computes the expected
path, scans for violations, optionally moves high-confidence deterministic
cases, and runs doctor checks.

Python 3.11+ only; standard library dependencies only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
import tomllib

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.S)
WIKILINK_RE = re.compile(r"!?\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
ALLOWED_SIDECAR_MARKDOWN = {"README.md"}
ROUTING_METADATA_KEYS = {
    "type", "topic", "status", "source_type", "inbox_type", "research_type",
    "review_type", "output_type", "platform", "project", "asset_type", "scope",
    "promotion_approved", "promotion_candidate", "core_kind", "core_domain",
    "id", "stable_id", "routing_status", "routing_confidence", "routing_reason",
    "artifact_type", "sub_area",
}


@dataclass
class RouteDecision:
    path: str
    status: str
    expected_dir: str | None = None
    rule: str | None = None
    confidence: float = 0.0
    reason: str | None = None
    topic: str | None = None
    protected: bool = False


@dataclass
class MoveResult:
    old_path: str
    new_path: str | None
    status: str
    reason: str | None = None
    rule: str | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm_rel(path: Path) -> str:
    return path.as_posix().lstrip("./")


def load_rules(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if value in {"null", "Null", "NULL", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        body = value[1:-1].strip()
        if not body:
            return []
        return [parse_scalar(x) for x in body.split(",")]
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_frontmatter(text: str) -> tuple[dict[str, Any], re.Match[str] | None]:
    match = FRONTMATTER_RE.search(text)
    if not match:
        return {}, None
    data: dict[str, Any] = {}
    for raw in match.group(1).splitlines():
        if not raw.strip() or raw.lstrip().startswith("#") or ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            continue
        data[key] = parse_scalar(value)
    return data, match


def read_frontmatter(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".md":
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return {}
    data, _ = parse_frontmatter(text)
    return data


def yaml_scalar(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_.\-/]+", value):
        return value
    return json.dumps(value, ensure_ascii=False)


def annotate_frontmatter(path: Path, updates: dict[str, str]) -> None:
    text = path.read_text(encoding="utf-8")
    data, match = parse_frontmatter(text)
    if match:
        lines = match.group(1).splitlines()
        key_to_index: dict[str, int] = {}
        for i, line in enumerate(lines):
            if ":" in line:
                k = line.split(":", 1)[0].strip()
                if re.fullmatch(r"[A-Za-z0-9_-]+", k):
                    key_to_index[k] = i
        for key, value in updates.items():
            rendered = f"{key}: {yaml_scalar(value)}"
            if key in key_to_index:
                lines[key_to_index[key]] = rendered
            else:
                lines.append(rendered)
        new_front = "---\n" + "\n".join(lines) + "\n---\n"
        text = new_front + text[match.end():]
    else:
        lines = [f"{k}: {yaml_scalar(v)}" for k, v in updates.items()]
        text = "---\n" + "\n".join(lines) + "\n---\n\n" + text
    path.write_text(text, encoding="utf-8")


def derive_topic(rel: str, meta: dict[str, Any]) -> str | None:
    topic = meta.get("topic")
    if isinstance(topic, str) and topic.strip():
        return topic.strip()
    parts = PurePosixPath(rel).parts
    if len(parts) >= 2 and parts[0] == "Topics":
        return parts[1]
    return None


def is_ignored(rel: str, rules: dict[str, Any]) -> bool:
    name = PurePosixPath(rel).name
    settings = rules.get("settings", {})
    if name in set(settings.get("ignore_names", [])):
        return True
    for prefix in settings.get("ignore_prefixes", []):
        if rel == prefix.rstrip("/") or rel.startswith(prefix):
            return True
    return False


def rule_matches(meta: dict[str, Any], rule: dict[str, Any], special_keys: set[str]) -> bool:
    for key, expected in rule.items():
        if key in special_keys:
            continue
        actual = meta.get(key)
        if str(actual).strip().lower() != str(expected).strip().lower():
            return False
    return True


def render_target(template: str, values: dict[str, Any]) -> str | None:
    needed = set(re.findall(r"\{([^{}]+)\}", template))
    if any(not values.get(k) for k in needed):
        return None
    return template.format(**{k: str(v) for k, v in values.items()})


def resolve_target(rel: str, path: Path, rules: dict[str, Any], allow_core_promotion: bool = False) -> RouteDecision:
    if is_ignored(rel, rules):
        return RouteDecision(rel, "ignored", reason="structural/system file")

    if rel.startswith("Core/System/"):
        return RouteDecision(rel, "ignored", reason="Core system file", protected=True)
    if re.match(r"Topics/[^/]+/system/", rel):
        return RouteDecision(rel, "ignored", reason="Topic system file", protected=True)
    if rel.startswith("Sidecar/"):
        return RouteDecision(rel, "ignored", reason="Sidecar is machine-owned", protected=True)

    meta = read_frontmatter(path)
    topic = derive_topic(rel, meta)
    values = dict(meta)
    if topic:
        values["topic"] = topic

    # Core routing is deliberately protected. Files already in Core can be validated.
    # Files outside Core require both explicit approval metadata and a CLI flag.
    wants_core = str(meta.get("scope", "")).lower() == "core" or bool(meta.get("core_kind"))
    in_core = rel.startswith("Core/")
    if wants_core or in_core:
        if not in_core and not (allow_core_promotion and meta.get("promotion_approved") is True):
            return RouteDecision(
                rel, "protected", reason="Topic-to-Core promotion requires promotion_approved: true and --allow-core-promotion",
                topic=topic, protected=True,
            )
        for rule in rules.get("core_rules", []):
            if rule_matches(meta, rule, {"name", "target"}):
                target = render_target(rule["target"], values)
                if target is None:
                    return RouteDecision(rel, "unroutable", rule=rule["name"], reason="missing core_domain", protected=True)
                current = str(PurePosixPath(rel).parent)
                return RouteDecision(
                    rel, "correct" if current == target else "misplaced", target,
                    rule["name"], 1.0, topic=topic, protected=not allow_core_promotion,
                )
        if in_core:
            return RouteDecision(rel, "unroutable", reason="Core file lacks recognized core_kind metadata", protected=True)

    # Assets use deterministic extension rules plus conservative filename heuristics.
    # Specialized folders are sticky: a screenshot/cover/project already placed there
    # is not "simplified" back into generic images.
    if path.suffix.lower() != ".md" and topic:
        current = str(PurePosixPath(rel).parent)
        specialized = {
            f"Topics/{topic}/raw/assets/screenshots": "asset-screenshot",
            f"Topics/{topic}/raw/assets/covers": "asset-cover",
            f"Topics/{topic}/raw/assets/projects": "asset-project",
        }
        sticky = next((k for k in specialized if current == k or current.startswith(k + "/")), None)
        if sticky:
            return RouteDecision(rel, "correct", current, specialized[sticky], 1.0, topic=topic)

        lower_name = path.name.lower()
        screenshot_markers = ("screenshot", "screen shot", "pasted image", "截屏", "截图")
        if any(m in lower_name for m in screenshot_markers) and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            target = f"Topics/{topic}/raw/assets/screenshots"
            return RouteDecision(rel, "correct" if current == target else "misplaced", target, "asset-screenshot", 1.0, topic=topic)
        if ("cover" in lower_name or "封面" in lower_name) and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            target = f"Topics/{topic}/raw/assets/covers"
            return RouteDecision(rel, "correct" if current == target else "misplaced", target, "asset-cover", 1.0, topic=topic)
        if path.suffix.lower() in {".canvas", ".excalidraw", ".psd", ".ai", ".sketch", ".fig"}:
            target = f"Topics/{topic}/raw/assets/projects"
            return RouteDecision(rel, "correct" if current == target else "misplaced", target, "asset-project", 1.0, topic=topic)

        for rule in rules.get("asset_rules", []):
            if path.suffix.lower() in {x.lower() for x in rule.get("extensions", [])}:
                target = render_target(rule["target"], values)
                return RouteDecision(rel, "correct" if current == target else "misplaced", target, rule["name"], 1.0, topic=topic)
        return RouteDecision(rel, "unroutable", topic=topic, reason=f"unsupported asset extension {path.suffix.lower() or '<none>'}")

    if path.suffix.lower() != ".md":
        return RouteDecision(rel, "unroutable", reason="non-Markdown file has no Topic context")

    if not meta.get("type"):
        return RouteDecision(rel, "unroutable", topic=topic, reason="missing frontmatter field: type")
    if not topic:
        return RouteDecision(rel, "unroutable", reason="missing topic and path is not under Topics/<topic>")

    for rule in rules.get("rules", []):
        if rule_matches(meta, rule, {"name", "target"}):
            target = render_target(rule["target"], values)
            if target is None:
                return RouteDecision(rel, "unroutable", rule=rule["name"], topic=topic, reason="missing field required by target template")
            current = str(PurePosixPath(rel).parent)
            return RouteDecision(rel, "correct" if current == target else "misplaced", target, rule["name"], 1.0, topic=topic)

    return RouteDecision(rel, "unroutable", topic=topic, reason="metadata combination does not match any routing rule")


def iter_files(vault: Path) -> Iterable[Path]:
    for root, dirs, files in os.walk(vault):
        root_path = Path(root)
        rel_root = norm_rel(root_path.relative_to(vault)) if root_path != vault else ""
        dirs[:] = [d for d in dirs if d not in {".git", ".obsidian", "__pycache__"}]
        for name in files:
            p = root_path / name
            if p.is_symlink():
                continue
            yield p


def scan(vault: Path, rules: dict[str, Any], allow_core_promotion: bool = False) -> list[RouteDecision]:
    out: list[RouteDecision] = []
    for path in iter_files(vault):
        rel = norm_rel(path.relative_to(vault))
        decision = resolve_target(rel, path, rules, allow_core_promotion=allow_core_promotion)
        if decision.status != "ignored":
            out.append(decision)
    return out


def repair_path_wikilinks(vault: Path, old_rel: str, new_rel: str) -> int:
    old_no_ext = str(PurePosixPath(old_rel).with_suffix(""))
    new_no_ext = str(PurePosixPath(new_rel).with_suffix(""))
    if old_no_ext == new_no_ext:
        return 0
    changed = 0
    pattern = re.compile(r"(\!?\[\[)" + re.escape(old_no_ext) + r"(?=(?:#|\||\]\]))")
    for md in vault.rglob("*.md"):
        try:
            text = md.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        new_text, count = pattern.subn(r"\1" + new_no_ext, text)
        if count:
            md.write_text(new_text, encoding="utf-8")
            changed += count
    return changed


def write_log(vault: Path, record: dict[str, Any]) -> None:
    log_dir = vault / "Sidecar" / "logs" / "routing"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{datetime.now().strftime('%Y-%m-%d')}.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def apply_fixes(vault: Path, decisions: list[RouteDecision], min_confidence: float = 1.0,
                repair_wikilinks: bool = True, dry_run: bool = False) -> list[MoveResult]:
    results: list[MoveResult] = []
    for d in decisions:
        if d.status != "misplaced":
            continue
        if d.protected:
            results.append(MoveResult(d.path, None, "skipped", "protected path", d.rule))
            continue
        if d.confidence < min_confidence or not d.expected_dir:
            results.append(MoveResult(d.path, None, "skipped", "below confidence threshold", d.rule))
            continue
        src = vault / d.path
        dest_dir = vault / d.expected_dir
        dest = dest_dir / src.name
        if dest.exists() and dest.resolve() != src.resolve():
            results.append(MoveResult(d.path, norm_rel(dest.relative_to(vault)), "conflict", "target file already exists", d.rule))
            continue
        if dry_run:
            results.append(MoveResult(d.path, norm_rel(dest.relative_to(vault)), "would-move", rule=d.rule))
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        old_rel = d.path
        shutil.move(str(src), str(dest))
        new_rel = norm_rel(dest.relative_to(vault))
        repaired = repair_path_wikilinks(vault, old_rel, new_rel) if repair_wikilinks and src.suffix.lower() == ".md" else 0
        record = {
            "timestamp": utc_now(),
            "action": "move",
            "rule": d.rule,
            "old_path": old_rel,
            "new_path": new_rel,
            "wikilinks_repaired": repaired,
        }
        write_log(vault, record)
        results.append(MoveResult(old_rel, new_rel, "moved", f"wikilinks repaired: {repaired}", d.rule))
    return results


def build_note_index(vault: Path) -> tuple[set[str], dict[str, list[str]]]:
    paths: set[str] = set()
    basenames: dict[str, list[str]] = defaultdict(list)
    for p in iter_files(vault):
        rel = norm_rel(p.relative_to(vault))
        paths.add(rel)
        paths.add(str(PurePosixPath(rel).with_suffix("")))
        basenames[p.name].append(rel)
        basenames[p.stem].append(rel)
    return paths, basenames


def doctor(vault: Path, rules: dict[str, Any]) -> dict[str, Any]:
    decisions = scan(vault, rules)
    paths, basenames = build_note_index(vault)
    markdown_texts: dict[str, str] = {}
    duplicate_ids: dict[str, list[str]] = defaultdict(list)
    broken_links: list[dict[str, str]] = []
    ambiguous_links: list[dict[str, Any]] = []
    sidecar_violations: list[str] = []
    promotion_candidates: list[str] = []

    for p in iter_files(vault):
        rel = norm_rel(p.relative_to(vault))
        if rel.startswith("Sidecar/") and p.suffix.lower() == ".md" and p.name not in ALLOWED_SIDECAR_MARKDOWN:
            sidecar_violations.append(rel)
        if p.suffix.lower() != ".md":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        markdown_texts[rel] = text
        meta, _ = parse_frontmatter(text)
        stable = meta.get("stable_id") or meta.get("id")
        if stable:
            duplicate_ids[str(stable)].append(rel)
        if rel.startswith("Topics/") and meta.get("promotion_candidate") is True:
            promotion_candidates.append(rel)
        for target in WIKILINK_RE.findall(text):
            target = target.strip()
            if not target:
                continue
            if "/" in target:
                candidates = [target, target + ".md"] if not Path(target).suffix else [target]
                if not any(c in paths for c in candidates):
                    broken_links.append({"source": rel, "target": target})
            else:
                hits = basenames.get(target, []) + basenames.get(target + ".md", [])
                hits = sorted(set(hits))
                if not hits:
                    broken_links.append({"source": rel, "target": target})
                elif len(hits) > 1:
                    ambiguous_links.append({"source": rel, "target": target, "matches": hits[:10]})

    dupes = {k: v for k, v in duplicate_ids.items() if len(v) > 1}

    # Orphan asset check under Topics/*/raw/assets only.
    all_md = "\n".join(markdown_texts.values())
    orphan_assets: list[str] = []
    for p in iter_files(vault):
        rel = norm_rel(p.relative_to(vault))
        if "/raw/assets/" not in f"/{rel}" or p.suffix.lower() == ".md":
            continue
        if p.name not in all_md and rel not in all_md:
            orphan_assets.append(rel)

    counts = Counter(d.status for d in decisions)
    return {
        "generated_at": utc_now(),
        "summary": dict(counts),
        "misplaced": [asdict(d) for d in decisions if d.status == "misplaced"],
        "unroutable": [asdict(d) for d in decisions if d.status == "unroutable"],
        "protected": [asdict(d) for d in decisions if d.status == "protected"],
        "duplicate_ids": dupes,
        "broken_wikilinks": broken_links,
        "ambiguous_wikilinks": ambiguous_links,
        "orphan_assets": orphan_assets,
        "sidecar_markdown_violations": sidecar_violations,
        "promotion_candidates": promotion_candidates,
    }


def print_scan(decisions: list[RouteDecision]) -> None:
    counts = Counter(d.status for d in decisions)
    print("AI-native Knowledge Router scan")
    print("  " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for d in decisions:
        if d.status in {"misplaced", "unroutable", "protected"}:
            arrow = f" -> {d.expected_dir}/" if d.expected_dir else ""
            print(f"[{d.status.upper()}] {d.path}{arrow}")
            if d.reason:
                print(f"  reason: {d.reason}")
            if d.rule:
                print(f"  rule: {d.rule}")


def print_moves(results: list[MoveResult]) -> None:
    if not results:
        print("No deterministic moves required.")
        return
    for r in results:
        arrow = f" -> {r.new_path}" if r.new_path else ""
        print(f"[{r.status.upper()}] {r.old_path}{arrow}")
        if r.reason:
            print(f"  {r.reason}")


def print_doctor(report: dict[str, Any]) -> None:
    print("AI-native Knowledge Router doctor")
    print("Routing summary:", json.dumps(report["summary"], ensure_ascii=False))
    fields = [
        ("misplaced", "Misplaced files"),
        ("unroutable", "Needs semantic review"),
        ("protected", "Protected routing decisions"),
        ("duplicate_ids", "Duplicate IDs"),
        ("broken_wikilinks", "Broken wikilinks"),
        ("ambiguous_wikilinks", "Ambiguous wikilinks"),
        ("orphan_assets", "Orphan assets"),
        ("sidecar_markdown_violations", "Sidecar markdown violations"),
        ("promotion_candidates", "Core promotion candidates"),
    ]
    for key, label in fields:
        value = report[key]
        n = len(value)
        print(f"{label}: {n}")
        if n and key in {"orphan_assets", "sidecar_markdown_violations", "promotion_candidates"}:
            for item in value[:20]:
                print(f"  - {item}")


def default_rules_path() -> Path:
    local_rules = Path(__file__).resolve().parent / "routing-rules.toml"
    if local_rules.exists():
        return local_rules
    return Path(__file__).resolve().parent.parent / "assets" / "routing-rules.toml"


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--vault", type=Path, default=Path.cwd(), help="Vault root; default: current directory")
    parser.add_argument("--rules", type=Path, default=default_rules_path(), help="Routing rules TOML")
    parser.add_argument("--json-out", type=Path, help="Also write machine-readable JSON report")


def write_json(path: Path | None, payload: Any) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="knowledge-router")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Check current paths without moving anything")
    add_common(p_scan)
    p_scan.add_argument("--allow-core-promotion", action="store_true")

    p_fix = sub.add_parser("fix", help="Move deterministic misplaced files; never deletes")
    add_common(p_fix)
    p_fix.add_argument("--min-confidence", type=float, default=1.0)
    p_fix.add_argument("--allow-core-promotion", action="store_true")
    p_fix.add_argument("--no-repair-wikilinks", action="store_true")
    p_fix.add_argument("--dry-run", action="store_true")

    p_doc = sub.add_parser("doctor", help="Run routing and vault health checks")
    add_common(p_doc)

    p_ann = sub.add_parser("annotate", help="Safely set routing frontmatter fields on one Markdown file")
    p_ann.add_argument("file", type=Path)
    p_ann.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    p_watch = sub.add_parser("watch", help="Continuously apply deterministic fixes; semantic review still requires an Agent")
    add_common(p_watch)
    p_watch.add_argument("--interval", type=float, default=10.0)
    p_watch.add_argument("--min-confidence", type=float, default=1.0)

    args = parser.parse_args(argv)

    if args.command == "annotate":
        updates: dict[str, str] = {}
        for item in args.set:
            if "=" not in item:
                parser.error(f"invalid --set value: {item!r}; expected KEY=VALUE")
            key, value = item.split("=", 1)
            if key not in ROUTING_METADATA_KEYS:
                parser.error(f"unsupported routing field: {key}")
            updates[key] = value
        if not args.file.exists() or args.file.suffix.lower() != ".md":
            parser.error("annotate requires an existing Markdown file")
        annotate_frontmatter(args.file, updates)
        print(f"Updated routing metadata: {args.file}")
        return 0

    vault = args.vault.resolve()
    if not vault.exists() or not vault.is_dir():
        parser.error(f"vault does not exist: {vault}")
    rules = load_rules(args.rules.resolve())

    if args.command == "scan":
        decisions = scan(vault, rules, allow_core_promotion=args.allow_core_promotion)
        print_scan(decisions)
        write_json(args.json_out, [asdict(d) for d in decisions])
        return 0

    if args.command == "fix":
        decisions = scan(vault, rules, allow_core_promotion=args.allow_core_promotion)
        results = apply_fixes(
            vault, decisions, min_confidence=args.min_confidence,
            repair_wikilinks=not args.no_repair_wikilinks,
            dry_run=args.dry_run,
        )
        print_moves(results)
        write_json(args.json_out, [asdict(r) for r in results])
        return 0 if not any(r.status == "conflict" for r in results) else 2

    if args.command == "doctor":
        report = doctor(vault, rules)
        print_doctor(report)
        write_json(args.json_out, report)
        return 0

    if args.command == "watch":
        print(f"Watching {vault} every {args.interval:g}s. Ctrl-C to stop.")
        try:
            while True:
                decisions = scan(vault, rules)
                results = apply_fixes(vault, decisions, min_confidence=args.min_confidence)
                moved = sum(1 for r in results if r.status == "moved")
                if moved:
                    print(f"[{datetime.now().isoformat(timespec='seconds')}] moved={moved}")
                time.sleep(max(1.0, args.interval))
        except KeyboardInterrupt:
            print("Stopped.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
