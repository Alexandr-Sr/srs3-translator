from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class LectureStructure(BaseModel):
    title: str = Field(description="Lecture title or inferred topic")
    language: str = Field(default="en", description="Source language")
    sections: List[str] = Field(default_factory=list, description="Main lecture sections")
    key_terms: List[str] = Field(default_factory=list, description="Candidate terms mentioned in the transcript")
    abbreviations: List[str] = Field(default_factory=list, description="Detected abbreviations or acronyms")
    uncertainty_notes: List[str] = Field(default_factory=list, description="Anything uncertain during extraction")


class TermAudit(BaseModel):
    recognized_terms: List[str] = Field(default_factory=list, description="Terms found in the approved glossary")
    ambiguous_terms: List[str] = Field(default_factory=list, description="Terms not confidently mapped")
    missing_terms: List[str] = Field(default_factory=list, description="Potentially important terms absent from glossary")
    glossary_matches: List[str] = Field(default_factory=list, description="Term -> glossary mapping notes")
    risk_level: str = Field(default="low", description="low / medium / high")


class ClarificationPlan(BaseModel):
    needed: bool = Field(description="Whether clarification is needed")
    questions: List[str] = Field(default_factory=list, description="Questions for the human reviewer")
    options: List[str] = Field(default_factory=list, description="Proposed translation options for ambiguous terms")
    recommendation: str = Field(default="", description="Recommended action for the reviewer")


class TranslationDraft(BaseModel):
    russian_summary: str = Field(description="Localized Russian educational summary")
    term_table: List[str] = Field(default_factory=list, description="Bullet-style term translation table in text form")
    reviewer_notes: List[str] = Field(default_factory=list, description="Notes for HITL review")
    publication_ready: bool = Field(default=False, description="Whether draft is ready for publication")
    unresolved_items: List[str] = Field(default_factory=list, description="Items still needing human confirmation")
