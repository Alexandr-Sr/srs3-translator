from __future__ import annotations

from pathlib import Path
from typing import List

from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.source.text_file_knowledge_source import TextFileKnowledgeSource

DEFAULT_KNOWLEDGE_FILES = [
    "glossary_university.txt",
    "translation_rules.txt",
]


def build_knowledge_sources(project_root: str | Path, extra_content: str = ""):
    project_root = Path(project_root)
    sources = []
    text_paths = [rel for rel in DEFAULT_KNOWLEDGE_FILES if (project_root / "knowledge" / rel).exists()]
    if text_paths:
        sources.append(TextFileKnowledgeSource(file_paths=text_paths))
    if extra_content.strip():
        sources.append(StringKnowledgeSource(content=extra_content.strip()))
    return sources


def load_knowledge_text(project_root: str | Path) -> str:
    project_root = Path(project_root)
    chunks = []
    for rel in DEFAULT_KNOWLEDGE_FILES:
        p = project_root / "knowledge" / rel
        if p.exists():
            chunks.append(f"### {p.name}\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(chunks)