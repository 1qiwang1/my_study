#!/usr/bin/env python3
"""Knowledge System V2 Vault 的零依赖结构校验器。"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]

REQUIRED = [
    'AGENTS.md',
    'README.md',
    'Start Here.md',
    'Core',
    'Core/System/system.yaml',
    'Core/System/ontology.md',
    'Core/System/schemas',
    'Core/System/schemas/qa.schema.md',
    'Core/System/schemas/health-report.schema.md',
    'Core/System/workflows',
    'Core/System/workflows/compile-topic.md',
    'Core/System/workflows/distill-output-to-knowledge.md',
    'Core/System/workflows/health-check.md',
    'Core/System/policies',
    'Core/Indexes/Core Index.md',
    'Topics',
    'Sidecar',
    'Sidecar/README.md',
]

TOPIC_REQUIRED = [
    'AGENTS.md',
    'README.md',
    'raw',
    'sources',
    'knowledge',
    'questions',
    'research',
    'outputs',
    'outputs/qa',
    'outputs/health',
    'outputs/reports',
    'outputs/visualizations',
    'outputs/content',
    'system/manifest.yaml',
    'system/scope.md',
    'system/status.md',
]

ALLOWED_TYPES = {'raw', 'source', 'knowledge', 'concept', 'entity', 'method', 'framework', 'review', 'question', 'research', 'output', 'content'}
ALLOWED_ARTIFACT_TYPES = {'qa', 'health', 'health_report', 'memo', 'report', 'visualization', 'content', 'design-doc', 'article', 'slides', 'weekly'}
ALLOWED_WRITEBACK = {'pending', 'completed', 'none'}


def frontmatter(text: str):
    if not text.startswith('---\n'):
        return None
    end = text.find('\n---\n', 4)
    if end == -1:
        return None
    block = text[4:end]
    data = {}
    for line in block.splitlines():
        if not line or line.startswith(' ') or line.startswith('\t') or ':' not in line:
            continue
        key, value = line.split(':', 1)
        data[key.strip()] = value.strip().strip('"\'')
    return data


def main():
    errors = []
    warnings = []

    archived_topics = set()
    sys_yaml = ROOT / 'Core/System/system.yaml'
    if sys_yaml.exists():
        text = sys_yaml.read_text(encoding='utf-8')
        for m in re.finditer(r'^\s{2}(\S+):\n\s+id: (\S+)\n\s+path: (\S+)\n\s+status: (\S+)', text, re.M):
            topic_id, status = m.group(2), m.group(4)
            if status == 'archived':
                archived_topics.add(topic_id)

    for rel in REQUIRED:
        if not (ROOT / rel).exists():
            errors.append(f'缺少必需路径: {rel}')

    topics_root = ROOT / 'Topics'
    if topics_root.exists():
        for topic in sorted(p for p in topics_root.iterdir() if p.is_dir()):
            if topic.name in archived_topics:
                continue
            for rel in TOPIC_REQUIRED:
                if not (topic / rel).exists():
                    errors.append(f'{topic.name}: 缺少 {rel}')

    ids = {}
    output_count = 0
    qa_count = 0
    for md in ROOT.rglob('*.md'):
        if '.obsidian' in md.parts or ('Core' in md.parts and 'System' in md.parts and 'templates' in md.parts):
            continue
        text = md.read_text(encoding='utf-8', errors='replace')
        fm = frontmatter(text)
        if not fm:
            continue

        note_type = fm.get('type')
        if note_type and note_type not in ALLOWED_TYPES:
            errors.append(f'{md.relative_to(ROOT)}: 不支持的 type {note_type!r}')

        note_id = fm.get('id')
        if note_id:
            if note_id in ids:
                errors.append(f'重复 ID {note_id!r}: {ids[note_id]} 与 {md.relative_to(ROOT)}')
            else:
                ids[note_id] = md.relative_to(ROOT)

        if note_type and not fm.get('owner'):
            errors.append(f'{md.relative_to(ROOT)}: typed note 缺少 owner')

        if note_type == 'output':
            output_count += 1
            artifact_type = fm.get('artifact_type')
            if not artifact_type:
                errors.append(f'{md.relative_to(ROOT)}: V2 output 缺少 artifact_type')
            elif artifact_type not in ALLOWED_ARTIFACT_TYPES:
                errors.append(f'{md.relative_to(ROOT)}: 不支持的 artifact_type {artifact_type!r}')

            writeback = fm.get('knowledge_writeback')
            if writeback and writeback not in ALLOWED_WRITEBACK:
                errors.append(f'{md.relative_to(ROOT)}: knowledge_writeback 值无效 {writeback!r}')

            if artifact_type == 'qa':
                qa_count += 1
                if not fm.get('question'):
                    errors.append(f'{md.relative_to(ROOT)}: Q&A 缺少 question')
                if not writeback:
                    errors.append(f'{md.relative_to(ROOT)}: Q&A 缺少 knowledge_writeback')

        for target in re.findall(r'\[\[([^\]|#]+)', text):
            target = target.strip()
            # 只验证显式路径链接。Obsidian basename links 可能由 Vault 解析，故跳过。
            if '/' not in target:
                continue
            candidate = ROOT / target
            if candidate.suffix.lower() != '.md':
                candidate = candidate.with_suffix('.md')
            if not candidate.exists():
                warnings.append(f'{md.relative_to(ROOT)}: 无法解析的路径链接 [[{target}]]')

    print(f'Knowledge System 根目录: {ROOT}')
    print('协议版本: V2')
    print(f'发现 stable note IDs: {len(ids)}')
    print(f'发现 outputs: {output_count}（其中 Q&A: {qa_count}）')
    if warnings:
        print(f'警告: {len(warnings)}')
        for w in warnings:
            print('警告:', w)
    if errors:
        print(f'错误: {len(errors)}')
        for e in errors:
            print('错误:', e)
        return 1
    print('错误: 0')
    print('结构校验: 通过')
    return 0


if __name__ == '__main__':
    sys.exit(main())
