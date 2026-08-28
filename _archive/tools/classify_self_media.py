#!/usr/bin/env python3
"""Classify legacy self-media vault files into the Knowledge-System layout."""
from __future__ import annotations

import json
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOPIC = ROOT / "Topics" / "self-media"
MANIFEST = ROOT / "Sidecar" / "manifests" / "classification.json"

NEW_ROOTS = {"Core", "Topics", "Sidecar", ".obsidian"}
NEW_ROOT_FILES = {
    "README.md",
    "AGENTS.md",
    "CLAUDE.md",
    "SOURCE_OF_TRUTH.md",
    "Start Here.md",
}

CORE_KNOWLEDGE_MAP = {
    "AI": ("Core/Concepts/AI", "concept"),
    "Obsidian": ("Core/Concepts/Obsidian", "concept"),
    "数码": ("Core/Concepts/数码", "concept"),
    "工作流": ("Core/Methods/工作流", "method"),
    "效率工具": ("Core/Methods/效率工具", "method"),
    "个人知识管理": ("Core/Frameworks/个人知识管理", "framework"),
}

SOURCES_MAP = {
    "文章": "articles",
    "视频": "videos",
    "论文": "papers",
    "官方文档": "official-docs",
    "GitHub": "github",
    "Reddit与社区": "community",
    "待阅读": "to-read",
    "产品资料": "product",
    "数据与报告": "reports",
}

QUESTIONS_MAP = {
    "待评估": "backlog",
    "待研究": "to-research",
    "准备制作": "ready-to-produce",
    "暂缓": "parked",
}

ASSETS_MAP = {
    "截图": "screenshots",
    "PDF": "pdf",
    "封面": "covers",
    "音频": "audio",
    "视频": "video",
    "内容项目素材": "projects",
    "图片": "images",
}

INBOX_MAP = {
    "临时想法": "ideas",
    "待处理链接": "links",
    "待整理资料": "to-organize",
    "随手记录": "scratch",
}

REVIEW_MAP = {
    "内容数据": "content-data",
    "平台复盘": "platform",
    "月度复盘": "monthly",
    "爆款分析": "viral-analysis",
    "用户反馈": "user-feedback",
}

PATH_REPLACEMENTS = [
    ('10 知识库/AI', 'Core/Concepts/AI'),
    ('10 知识库/Obsidian', 'Core/Concepts/Obsidian'),
    ('10 知识库/效率工具', 'Core/Methods/效率工具'),
    ('10 知识库/数码', 'Core/Concepts/数码'),
    ('10 知识库/工作流', 'Core/Methods/工作流'),
    ('10 知识库/个人知识管理', 'Core/Frameworks/个人知识管理'),
    ('10 知识库', 'Core/Concepts'),
    ('20 资料库', 'Topics/self-media/sources'),
    ('30 选题库', 'Topics/self-media/questions'),
    ('40 内容项目', 'Topics/self-media/research/content-projects'),
    ('50 发布记录', 'Topics/self-media/outputs/content/published'),
    ('60 素材库', 'Topics/self-media/raw/assets'),
    ('70 数据与复盘', 'Topics/self-media/research/reviews'),
    ('80 导航与专题', 'Core/Indexes/MOCs'),
    ('90 模板', 'Core/System/templates/self-media'),
    ('00 收集箱', 'Topics/self-media/raw/inbox'),
]


def translate(path: Path) -> Path | None:
    parts = path.parts
    top = parts[0]

    if top == "80 导航与专题":
        return ROOT / "Core" / "Indexes" / "MOCs" / path.name
    if top == "90 模板":
        return ROOT / "Core" / "System" / "templates" / "self-media" / path.name
    if top == "50 发布记录":
        platform = parts[1] if len(parts) > 1 else "published"
        return TOPIC / "outputs" / "content" / "published" / platform / path.name
    if top == "40 内容项目":
        project = parts[1] if len(parts) > 1 else "content-project"
        return TOPIC / "research" / "content-projects" / project / path.name
    if top == "00 收集箱":
        sub = INBOX_MAP.get(parts[1], parts[1]) if len(parts) > 1 else ""
        return TOPIC / "raw" / "inbox" / sub / path.name
    if top == "60 素材库":
        sub = ASSETS_MAP.get(parts[1], parts[1]) if len(parts) > 1 else ""
        return TOPIC / "raw" / "assets" / sub / path.name
    if top == "10 知识库":
        sub = parts[1] if len(parts) > 1 else ""
        target, _ = CORE_KNOWLEDGE_MAP.get(sub, (f"Core/Concepts/{sub}" if sub else "Core/Concepts", "concept"))
        return ROOT / target / path.name
    if top == "20 资料库":
        sub = SOURCES_MAP.get(parts[1], parts[1]) if len(parts) > 1 else ""
        return TOPIC / "sources" / sub / path.name
    if top == "30 选题库":
        sub = QUESTIONS_MAP.get(parts[1], parts[1]) if len(parts) > 1 else ""
        return TOPIC / "questions" / sub / path.name
    if top == "70 数据与复盘":
        sub = REVIEW_MAP.get(parts[1], parts[1]) if len(parts) > 1 else ""
        return TOPIC / "research" / "reviews" / sub / path.name
    return None


def update_paths(text: str) -> str:
    updated = text
    for old, new in PATH_REPLACEMENTS:
        updated = updated.replace(old, new)
    return updated


def candidate_notes() -> list[Path]:
    notes = []
    for md in ROOT.rglob("*.md"):
        rel = md.relative_to(ROOT)
        if rel.parts[0] in NEW_ROOTS:
            continue
        if rel.name in NEW_ROOT_FILES:
            continue
        notes.append(md)
    return notes


def main() -> int:
    apply = "--apply" in sys.argv
    planned = []
    for md in candidate_notes():
        dest = translate(md.relative_to(ROOT))
        if dest is None:
            continue
        planned.append((md, dest))

    print(f"Found {len(planned)} legacy Markdown files to classify.")
    if not apply:
        print("Dry run. Add --apply to move files.")
        for md, dest in planned:
            print(f"  {md.relative_to(ROOT)} -> {dest.relative_to(ROOT)}")
        return 0

    entries = []
    for md, dest in planned:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            print(f"SKIP existing target: {dest.relative_to(ROOT)}")
            continue
        original_text = md.read_text(encoding="utf-8")
        updated_text = update_paths(original_text)
        if updated_text != original_text:
            md.write_text(updated_text, encoding="utf-8")
        shutil.move(str(md), str(dest))
        entries.append(
            {
                "from": str(md.relative_to(ROOT)),
                "to": str(dest.relative_to(ROOT)),
                "classified_at": date.today().isoformat(),
            }
        )

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(
            {
                "generated": date.today().isoformat(),
                "root": str(ROOT),
                "entries": entries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Moved {len(entries)} files.")
    print(f"Manifest: {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
