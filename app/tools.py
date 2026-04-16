

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Type

from crewai.tools import BaseTool, tool
from pydantic import BaseModel, Field


class ParseTextInput(BaseModel):
    text: str = Field(..., description="Transcript text to parse")
    max_terms: int = Field(default=25, description="Maximum number of candidate terms to return")


class GlossaryCheckInput(BaseModel):
    transcript_text: str = Field(..., description="Transcript text to inspect")
    glossary_text: str = Field(..., description="Glossary or knowledge base text")
    memory_text: str = Field(default="", description="Persistent memory summary with confirmed terms")


class TermSuggestInput(BaseModel):
    ambiguous_terms: List[str] = Field(..., description="List of ambiguous terms")
    glossary_text: str = Field(..., description="Glossary text used for suggestions")


@tool("text_parser")
def text_parser(text: str, max_terms: int = 25) -> str:
    """Extract a clean lecture outline, abbreviations, and candidate domain terms from raw transcript text."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    words = re.findall(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\-]+", cleaned)
    counter = Counter(w.lower() for w in words if len(w) > 4)
    candidate_terms = [w for w, _ in counter.most_common(max_terms)]
    abbreviations = sorted(set(re.findall(r"\b[A-Z]{2,}\b", text)))
    sections = []
    for idx, sent in enumerate(sentences[:8], start=1):
        sections.append(f"{idx}. {sent[:180]}")
    return json.dumps(
        {
            "sentences_preview": sections,
            "candidate_terms": candidate_terms,
            "abbreviations": abbreviations,
            "word_count": len(words),
        },
        ensure_ascii=False,
        indent=2,
    )


@tool("glossary_consistency_checker")
def glossary_consistency_checker(transcript_text: str, glossary_text: str, memory_text: str = "") -> str:
    """Compare transcript terms against the approved glossary and persistent memory."""
    glossary_lines = [line.strip() for line in glossary_text.splitlines() if line.strip()]
    glossary_map = {}
    for line in glossary_lines:
        if "=" in line:
            k, v = line.split("=", 1)
        elif "—" in line:
            k, v = line.split("—", 1)
        elif ":" in line:
            k, v = line.split(":", 1)
        else:
            continue
        glossary_map[k.strip().lower()] = v.strip()

    transcript_terms = set(re.findall(r"\b[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\-]{3,}\b", transcript_text.lower()))
    memory_pairs = {}
    for line in memory_text.splitlines():
        if "→" in line:
            k, v = line.split("→", 1)
            memory_pairs[k.strip().lower()] = v.strip()
        elif "=" in line:
            k, v = line.split("=", 1)
            memory_pairs[k.strip().lower()] = v.strip()

    recognized, ambiguous, missing = [], [], []
    for term in sorted(transcript_terms):
        if term in glossary_map or term in memory_pairs:
            recognized.append(term)
        elif term.isalpha() and len(term) > 7:
            ambiguous.append(term)
        elif term in {"lecture", "course", "summary", "model"}:
            missing.append(term)

    risk = "high" if len(ambiguous) >= 5 else "medium" if ambiguous else "low"
    return json.dumps(
        {
            "recognized_terms": recognized[:40],
            "ambiguous_terms": ambiguous[:40],
            "missing_terms": missing[:20],
            "glossary_size": len(glossary_map),
            "risk_level": risk,
        },
        ensure_ascii=False,
        indent=2,
    )

class TermSuggestToolInput(BaseModel):
    ambiguous_terms: List[str] = Field(..., description="List of ambiguous terms")
    glossary_text: str = Field(..., description="Glossary text used for suggestions")


class TermOptionGeneratorTool(BaseTool):
    name: str = "term_option_generator"
    description: str = "Suggest translation options for ambiguous terms using the glossary context."
    args_schema: Type[BaseModel] = TermSuggestToolInput

    def _run(self, ambiguous_terms: List[str], glossary_text: str) -> str:
        glossary_lines = [line.strip() for line in glossary_text.splitlines() if line.strip()]
        known_pairs = []
        for line in glossary_lines:
            if "=" in line:
                known_pairs.append(line)
            elif "—" in line:
                known_pairs.append(line)
            elif ":" in line:
                known_pairs.append(line)

        suggestions = []
        for term in ambiguous_terms[:12]:
            if known_pairs:
                suggestions.append(f"{term}: варианты — {known_pairs[0]}")
            else:
                suggestions.append(f"{term}: требуется ручное подтверждение")
        return "\n".join(suggestions)


def build_custom_tool_bundle() -> List[BaseTool]:
    return [text_parser, glossary_consistency_checker, TermOptionGeneratorTool()]