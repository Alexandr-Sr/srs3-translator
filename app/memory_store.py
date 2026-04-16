from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Any


@dataclass
class MemoryRecord:
    course_id: str
    confirmed_terms: Dict[str, str]
    preferred_tone: str
    notes: List[str]


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.save(MemoryRecord(course_id="default", confirmed_terms={}, preferred_tone="академический", notes=[]))

    def load(self) -> MemoryRecord:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return MemoryRecord(
            course_id=data.get("course_id", "default"),
            confirmed_terms=data.get("confirmed_terms", {}),
            preferred_tone=data.get("preferred_tone", "академический"),
            notes=data.get("notes", []),
        )

    def save(self, record: MemoryRecord) -> None:
        self.path.write_text(json.dumps(asdict(record), ensure_ascii=False, indent=2), encoding="utf-8")

    def recall_summary(self) -> str:
        record = self.load()
        confirmed = ", ".join(f"{k}→{v}" for k, v in record.confirmed_terms.items()) or "пока нет подтверждённых терминов"
        notes = "; ".join(record.notes[-5:]) if record.notes else "нет заметок"
        return (
            f"Course ID: {record.course_id}\n"
            f"Preferred tone: {record.preferred_tone}\n"
            f"Confirmed terms: {confirmed}\n"
            f"Recent notes: {notes}"
        )

    def update_from_review(self, course_id: str, term_pairs: Dict[str, str], note: str) -> MemoryRecord:
        current = self.load()
        merged_terms = dict(current.confirmed_terms)
        merged_terms.update(term_pairs)
        notes = list(current.notes)
        if note.strip():
            notes.append(note.strip())
        updated = MemoryRecord(
            course_id=course_id or current.course_id,
            confirmed_terms=merged_terms,
            preferred_tone=current.preferred_tone,
            notes=notes,
        )
        self.save(updated)
        return updated
