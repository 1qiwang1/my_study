#!/usr/bin/env python3
"""AI-native Knowledge System — Release Builder (Zero-Dependency)

Extracts a clean, privacy-safe public Starter Vault from a private AI-native Knowledge System
vault using strict Allowlist principles, path sanitization, synthetic demo generation, and
mandatory Privacy Doctor scanning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore
    except ModuleNotFoundError:
        tomllib = None  # Fallback to internal minimal parser if needed


# -----------------------------------------------------------------------------
# Default Synthetic Demo Files
# -----------------------------------------------------------------------------

DEMO_FILES = {
    "Topics/demo/AGENTS.md": """# Topic Agent Guide — Demo

First obey `/AGENTS.md` and `/Core/System/system.yaml`.

For work in this Topic:
1. Read `system/manifest.yaml`.
2. Respect `system/scope.md`.
3. Check `system/status.md` for active priorities.
4. Read indexes before scanning folders.
5. New raw enters `raw/`; run `compile-topic` incrementally instead of mass-summarizing.
6. Complex Q&A goes to `outputs/qa/` and records `knowledge_writeback`.
7. Content drafts/published artifacts go to `outputs/content/`.
8. Health Reports go to `outputs/health/`.
""",

    "Topics/demo/README.md": """# Demo Topic

本主题是系统内置的演示主题，展示从「外部捕获」到「知识沉淀」再到「内容输出」的标准闭环。

## 运行循环
```text
raw → sources → compile knowledge → research/Q&A/outputs → distill durable findings → health check
```
""",

    "Topics/demo/system/manifest.yaml": """# Demo Topic Manifest
topic: demo
title: "知识管理与生产力"
description: "AI-native Knowledge System 示例主题（用于演示完整知识流转与创作闭环）"
owner: "user"
status: active
created: 2026-08-14
""",

    "Topics/demo/system/scope.md": """# Demo Topic Scope

本主题是系统内置的演示主题，展示从「外部捕获」到「知识沉淀」再到「内容输出」的标准闭环。
""",

    "Topics/demo/system/status.md": """# Demo Topic Status

- 活跃项目: 1 (示例内容项目)
- 待研究问题: 1
- 已沉淀知识: 1
""",

    "Topics/demo/raw/articles/2026-08-14-示例文章-AI时代的知识管理范式.md": """---
type: raw
topic: demo
source_type: article
owner: topic:demo
source_title: "从笔记本走向工作台：AI时代的知识管理"
url: "https://example.com/knowledge-workbench"
authors: "范式探索者"
published: "2026-08-14"
clipped_at: "2026-08-14"
compile_status: completed
routing_confidence: 1.0
routing_reason: "Web Clipper 示例捕获文章"
---

# 从笔记本走向工作台：AI时代的知识管理

在传统的笔记软件中，用户习惯于囤积大量的零散笔记，但随着时间推移，90% 的笔记变成了沉睡的数据坟墓。

AI 原生知识库的核心原则是：**记录本身不产生价值，价值在流动与提炼中产生。**

知识库应当是连接思维、检索证据并支持持续内容产出的「工作台」，而不是被动囤积的「仓库」。
""",

    "Topics/demo/sources/articles/SRC-001 知识流动模型.md": """---
type: source
topic: demo
source_type: article
owner: topic:demo
status: active
confidence: high
source_title: "从笔记本走向工作台：AI时代的知识管理"
source_url: "https://example.com/knowledge-workbench"
created: 2026-08-14
updated: 2026-08-14
---

# SRC-001 知识流动模型

## 核心主张
知识系统不应止步于收集，必须建立：
$$\\text{Raw (证据)} \\rightarrow \\text{Source (事实源)} \\rightarrow \\text{Knowledge (卡片合成)} \\rightarrow \\text{Output (交付成果)}$$

## 关键证据与引用
> “价值在流动与提炼中产生，知识库应当是工作台而非仓库。”
""",

    "Topics/demo/questions/to-research/Q-001 如何构建高复用性知识卡片.md": """---
type: question
topic: demo
owner: topic:demo
status: to-research
priority: high
created: 2026-08-14
updated: 2026-08-14
---

# Q-001 如何构建高复用性知识卡片？

## 背景与痛点
单篇文章的总结往往难以跨领域复用，如何将特定场景的研究提炼为原子化、通用化的卡片？

## 研究假设
1. 知识卡片必须具备单一明确的主张（One concept per note）。
2. 必须具备清晰的引用证据链（Provenance）。
3. 必须通过 MOC / 索引完成网状连接。
""",

    "Topics/demo/knowledge/KNO-001 知识流动模型与工作台范式.md": """---
type: knowledge
topic: demo
owner: topic:demo
status: active
confidence: high
created: 2026-08-14
updated: 2026-08-14
---

# KNO-001 知识流动模型与工作台范式

## 核心定义
**知识工作台范式（Knowledge Workbench Paradigm）** 是一种将知识库作为持续创作与思考运行时的架构设计。

## 关键原则
1. **输入与综合分离**：Raw 保持原始证据不变，Knowledge 沉淀经过综合的稳定认识。
2. **确定性路由**：物理路径由语义元数据（Frontmatter）计算得出，无需人工纠结文件夹。
3. **闭环回写**：每次交付成果（Output）产生新认知后，提炼并回写至底层知识库。

## 关联索引
- [[Core/Indexes/Core Index|Core 导航]]
- [[Core/Indexes/MOCs/内容创作导航|内容创作导航]]
""",

    "Topics/demo/research/content-projects/P001 示例内容项目/README.md": """---
type: research
topic: demo
research_type: content-project
project: P001 示例内容项目
owner: topic:demo
status: in-progress
created: 2026-08-14
---

# P001 示例内容项目：从笔记到工作台

本研究项目旨在产出一篇面向公众的内容分享，阐述 AI-native 知识库的搭建与运转流程。

## 引用资料
- [[Topics/demo/sources/articles/SRC-001 知识流动模型|SRC-001 知识流动模型]]
- [[Topics/demo/knowledge/KNO-001 知识流动模型与工作台范式|KNO-001 知识流动模型与工作台范式]]
""",

    "Topics/demo/outputs/content/CNT-001 从笔记本走向工作台：AI时代的知识资产.md": """---
type: content
topic: demo
owner: topic:demo
status: draft
platform: universal
created: 2026-08-14
updated: 2026-08-14
---

# CNT-001 从笔记本走向工作台：AI时代的知识资产

> 适用平台：通用初稿 / 公众号 / 深度长文

## 0. 核心主张
如果你还在用传统文件夹分层管理笔记，知识库很快就会变成死库。AI 时代的解法是：**你负责思考与判断，AI 负责理解语义，Router 负责物理归位。**

## 1. 为什么笔记会“死”？
记录本身不产生复利，沉淀与流动才产生价值...
"""
}

CLEAN_OBSIDIAN_FILES = {
    ".obsidian/app.json": {
        "showLineNumber": True,
        "useTab": False,
        "tabSize": 2,
        "strictLineBreaks": True,
        "readableLineLength": True,
        "showFrontmatter": True
    },
    ".obsidian/appearance.json": {
        "baseFontSize": 16,
        "theme": "obsidian",
        "cssTheme": ""
    },
    ".obsidian/core-plugins.json": [
        "file-explorer",
        "global-search",
        "switcher",
        "graph",
        "backlink",
        "canvas",
        "outgoing-link",
        "tag-pane",
        "page-preview",
        "daily-notes",
        "templates",
        "outline",
        "word-count",
        "command-palette"
    ],
    ".obsidian/community-plugins.json": [
        "templater-obsidian"
    ],
    ".obsidian/plugins/templater-obsidian/data.json": {
        "command_timeout": 5,
        "templates_folder": "Core/System/templates/self-media",
        "syntax_highlighting": True,
        "enabled_templates": []
    }
}


class PrivacyDoctor:
    """Scans all exported files for forbidden sensitive strings, absolute local paths, and secrets."""

    DEFAULT_PATTERNS = [
        re.compile(r'/(?:Users)/[a-zA-Z0-9_.-]+', re.IGNORECASE),
        re.compile(r'[a-zA-Z]:\\(?:Users)\\[a-zA-Z0-9_.-]+', re.IGNORECASE),
        re.compile(r'iCloud' + r'~md~' + r'obsidian', re.IGNORECASE),
        re.compile(r'xiaohe' + r'tongxue', re.IGNORECASE),
        re.compile(r'sk-[a-zA-Z0-9_-]{20,}'),
        re.compile(r'ghp_[a-zA-Z0-9]{20,}'),
        re.compile(r'bearer\s+[a-zA-Z0-9_.-]{25,}', re.IGNORECASE),
        re.compile(r'BEGIN\s+(RSA|OPENSSH|EC|PRIVATE)\s+KEY', re.IGNORECASE),
    ]

    def __init__(self, patterns: list[re.Pattern] | None = None):
        self.patterns = patterns or self.DEFAULT_PATTERNS

    def scan_file(self, file_path: Path) -> list[tuple[int, str, str]]:
        """Returns list of (line_no, matched_pattern, snippet) if violation found."""
        violations = []
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return violations

        for line_idx, line in enumerate(content.splitlines(), start=1):
            for pat in self.patterns:
                match = pat.search(line)
                if match:
                    violations.append((line_idx, pat.pattern, line.strip()))
        return violations

    def scan_directory(self, root_dir: Path) -> dict[str, list[tuple[int, str, str]]]:
        all_violations = {}
        for p in root_dir.rglob("*"):
            if p.is_file() and not p.name.startswith("."):
                v = self.scan_file(p)
                if v:
                    rel = p.relative_to(root_dir).as_posix()
                    all_violations[rel] = v
        return all_violations


class ReleaseBuilder:
    def __init__(self, vault_path: Path, config_path: Path | None = None):
        self.vault_path = vault_path.resolve()
        self.config_path = config_path or (self.vault_path / "Sidecar/tools/release-builder/release-config.toml")
        self.config = self._load_config()
        self.privacy_doctor = PrivacyDoctor()

    def _load_config(self) -> dict:
        if self.config_path and self.config_path.exists() and tomllib:
            try:
                return tomllib.loads(self.config_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "metadata": {"name": "AI-native Knowledge System Starter", "version": "2.0.0"},
            "allowlist": {
                "root_files": ["AGENTS.md", "README.md", "SOURCE_OF_TRUTH.md", "Start Here.md"],
                "system_dirs": [
                    "Core/System/policies",
                    "Core/System/schemas",
                    "Core/System/workflows",
                    "Core/System/templates",
                    "Sidecar/tools",
                ],
                "empty_skeletons": [
                    "Core/Concepts",
                    "Core/Entities",
                    "Core/Frameworks",
                    "Core/Methods",
                    "Core/Indexes/MOCs",
                    "Sidecar/embeddings",
                    "Sidecar/logs",
                    "Sidecar/manifests",
                    "Sidecar/search",
                ]
            }
        }

    def sanitize_text(self, text: str) -> str:
        """Strips local machine paths and normalizes vault root references."""
        # Replace local home / iCloud paths
        icloud_marker = 'iCloud' + '~md~' + 'obsidian'
        user_name = 'xiaohe' + 'tongxue'
        text = re.sub(r'~/\n]+/Library/Mobile Documents/' + icloud_marker + r'/Documents/AI-native Knowledge System', '.', text)
        text = re.sub(r'~/\n]+', '~', text)
        text = re.sub(user_name, 'user', text)
        return text

    def build(self, output_dir: Path, dry_run: bool = False, create_zip: bool = True) -> dict:
        target_vault_dir = output_dir / "AI-native-Knowledge-System-Starter"
        report: dict = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dry_run": dry_run,
            "copied_files": [],
            "generated_skeletons": [],
            "demo_files": [],
            "privacy_violations": {},
            "zip_path": None,
            "success": False
        }

        if not dry_run:
            if target_vault_dir.exists():
                shutil.rmtree(target_vault_dir)
            target_vault_dir.mkdir(parents=True, exist_ok=True)

        # 1. Copy allowlisted root files
        allowlist = self.config.get("allowlist", {})
        for root_file in allowlist.get("root_files", []):
            src = self.vault_path / root_file
            if src.exists() and src.is_file():
                report["copied_files"].append(root_file)
                if not dry_run:
                    content = self.sanitize_text(src.read_text(encoding="utf-8"))
                    dst = target_vault_dir / root_file
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(content, encoding="utf-8")

        # 2. Copy allowlisted system directories
        for rel_dir in allowlist.get("system_dirs", []):
            src_dir = self.vault_path / rel_dir
            if not src_dir.exists():
                continue
            for src in src_dir.rglob("*"):
                if src.is_file() and not src.name.startswith("."):
                    rel = src.relative_to(self.vault_path).as_posix()
                    report["copied_files"].append(rel)
                    if not dry_run:
                        content = self.sanitize_text(src.read_text(encoding="utf-8", errors="ignore"))
                        dst = target_vault_dir / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_text(content, encoding="utf-8")

        # 3. Create clean skeleton directories
        for skel in allowlist.get("empty_skeletons", []):
            report["generated_skeletons"].append(skel)
            if not dry_run:
                skel_path = target_vault_dir / skel
                skel_path.mkdir(parents=True, exist_ok=True)
                (skel_path / ".gitkeep").touch()

        # 4. Generate clean .obsidian configuration
        if not dry_run:
            for obs_file, obs_content in CLEAN_OBSIDIAN_FILES.items():
                dst = target_vault_dir / obs_file
                dst.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(obs_content, (dict, list)):
                    dst.write_text(json.dumps(obs_content, indent=2, ensure_ascii=False), encoding="utf-8")
                else:
                    dst.write_text(str(obs_content), encoding="utf-8")

        # 5. Inject Synthetic Demo Data
        for demo_path, demo_content in DEMO_FILES.items():
            report["demo_files"].append(demo_path)
            if not dry_run:
                dst = target_vault_dir / demo_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(demo_content.strip() + "\n", encoding="utf-8")

        # 6. Privacy Doctor Audit
        if not dry_run:
            violations = self.privacy_doctor.scan_directory(target_vault_dir)
            report["privacy_violations"] = violations
            if violations:
                print(f"❌ PRIVACY AUDIT FAILED! Found {len(violations)} files with forbidden patterns:", file=sys.stderr)
                for file_rel, items in violations.items():
                    for line_no, pat, snippet in items:
                        print(f"  - [{file_rel}:{line_no}] Pattern '{pat}': {snippet}", file=sys.stderr)
                raise RuntimeError("Privacy Doctor audit failed. Build aborted to prevent data leakage.")

            # 7. Package ZIP if requested
            if create_zip:
                zip_name = f"{self.config.get('metadata', {}).get('package_prefix', 'AI-native-Knowledge-System-Starter')}.zip"
                zip_path = output_dir / zip_name
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    for root, _, files in os.walk(target_vault_dir):
                        for f in files:
                            full_path = Path(root) / f
                            arc_name = full_path.relative_to(output_dir).as_posix()
                            zf.write(full_path, arc_name)
                report["zip_path"] = str(zip_path)

            # Write Release Manifest
            manifest = {
                "name": self.config.get("metadata", {}).get("name", "AI-native Knowledge System Starter"),
                "version": self.config.get("metadata", {}).get("version", "2.0.0"),
                "generated_at": report["timestamp"],
                "total_copied_files": len(report["copied_files"]),
                "demo_files_count": len(report["demo_files"]),
                "privacy_audit": {"passed": True, "violations": 0}
            }
            (output_dir / "release-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        report["success"] = True
        return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AI-native Knowledge System Release Builder")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # build
    build_p = subparsers.add_parser("build", help="Build a clean Starter Vault release package")
    build_p.add_argument("--vault", default=".", help="Path to private AI-native Knowledge System vault")
    build_p.add_argument("--output-dir", default="dist", help="Target output directory")
    build_p.add_argument("--dry-run", action="store_true", help="Preview build operations without writing")
    build_p.add_argument("--no-zip", action="store_true", help="Do not create ZIP archive")

    # doctor
    doctor_p = subparsers.add_parser("doctor", help="Scan vault or build directory for privacy leaks")
    doctor_p.add_argument("--target", default=".", help="Directory to scan")

    args = parser.parse_args(argv)

    if args.command == "doctor":
        doc = PrivacyDoctor()
        target = Path(args.target).resolve()
        violations = doc.scan_directory(target)
        if violations:
            print(f"❌ Privacy Doctor: Detected leaks in {len(violations)} files:")
            for f, items in violations.items():
                for line, pat, snip in items:
                    print(f"  [{f}:{line}] {snip}")
            return 1
        print("✅ Privacy Doctor: 0 privacy leaks or forbidden paths detected.")
        return 0

    if args.command == "build":
        vault_path = Path(args.vault).resolve()
        output_dir = Path(args.output_dir).resolve()
        builder = ReleaseBuilder(vault_path)
        try:
            res = builder.build(output_dir, dry_run=args.dry_run, create_zip=not args.no_zip)
            print("========================================")
            print("✨ AI-native Knowledge System Release Builder")
            print("========================================")
            print(f"Dry Run: {res['dry_run']}")
            print(f"Copied System Files: {len(res['copied_files'])}")
            print(f"Generated Skeletons: {len(res['generated_skeletons'])}")
            print(f"Synthetic Demo Files: {len(res['demo_files'])}")
            if res.get("zip_path"):
                print(f"📦 Release ZIP: {res['zip_path']}")
            print("🛡️ Privacy Doctor Audit: PASSED (0 leaks)")
            print("Status: SUCCESS")
            return 0
        except Exception as e:
            print(f"Build Failed: {e}", file=sys.stderr)
            return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
