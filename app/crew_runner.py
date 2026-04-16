from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tasks.conditional_task import ConditionalTask
from crewai.tasks.task_output import TaskOutput
from pydantic import BaseModel, Field

from .memory_store import MemoryStore
from .tools import build_custom_tool_bundle


STOPWORDS = {
    "augmented",
    "generation",
    "retrieval",
    "knowledge",
    "explains",
    "preserve",
    "terminology",
    "translated",
    "semantic",
    "stitching",
    "adapter",
    "lightweight",
    "model",
    "lecture",
    "summary",
    "content",
    "discussion",
    "explanation",
    "векторных",
    "выравнивания",
    "генерации",
    "контенте",
    "обсуждение",
    "объяснение",
    "переведенном",
    "представлений",
    "сохранение",
    "терминов",
    "терминологии",
    "токенизации",
    "адаптером",
    "легковесным",
    "пользовательским",
    "семантического",
    "сшивания",
    "concepts",
    "comparison",
    "preserved",
    "base",
    "knowledge base",
    "retrieval augmented generation",
}


class CrewRunResult(BaseModel):
    structure: Dict[str, Any] = Field(default_factory=dict)
    audit: Dict[str, Any] = Field(default_factory=dict)
    clarification: Optional[Dict[str, Any]] = None
    draft: Dict[str, Any] = Field(default_factory=dict)
    final_review: Dict[str, Any] = Field(default_factory=dict)
    memory_snapshot: str = ""
    tool_log: List[str] = Field(default_factory=list)
    conditional_triggered: bool = False


class TranscriptLocalizationCrew:
    def __init__(self, project_root: str | Path, gemini_api_key: str | None = None):
        self.project_root = Path(project_root)
        self.memory_store = MemoryStore(self.project_root / "data" / "memory.json")

        api_key = gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Не найден GEMINI_API_KEY или GOOGLE_API_KEY в .env")

        self.llm = LLM(
            model="gemini/gemini-2.5-flash",
            api_key=api_key,
            temperature=0.2,
        )
        self.tools = build_custom_tool_bundle()

    def _cfg(self, cfg: Dict[str, Dict[str, str]], block: str, key: str, default: str) -> str:
        value = cfg.get(block, {}).get(key, "")
        return value.strip() if isinstance(value, str) and value.strip() else default

    def _agents(self, cfg: Dict[str, Dict[str, str]]):
        parser = Agent(
            role=self._cfg(cfg, "parser", "role", "Аналитик транскрипта"),
            goal=self._cfg(cfg, "parser", "goal", "Выделять структуру лекции и термины"),
            backstory=self._cfg(
                cfg,
                "parser",
                "backstory",
                "Специалист по анализу учебных транскриптов и выделению ключевых сущностей.",
            ),
            llm=self.llm,
            tools=self.tools,
            verbose=True,
        )

        analyst = Agent(
            role=self._cfg(cfg, "analyst", "role", "Эксперт по глоссарию"),
            goal=self._cfg(cfg, "analyst", "goal", "Сопоставлять термины с утверждённым глоссарием"),
            backstory=self._cfg(
                cfg,
                "analyst",
                "backstory",
                "Проверяет терминологию, фиксирует спорные места и оценивает риск.",
            ),
            llm=self.llm,
            tools=self.tools,
            verbose=True,
        )

        resolver = Agent(
            role=self._cfg(cfg, "resolver", "role", "Координатор уточнений"),
            goal=self._cfg(cfg, "resolver", "goal", "Формировать уточняющие вопросы и варианты перевода"),
            backstory=self._cfg(
                cfg,
                "resolver",
                "backstory",
                "Подготавливает список вопросов для ручного подтверждения спорных терминов.",
            ),
            llm=self.llm,
            tools=self.tools,
            verbose=True,
        )

        writer = Agent(
            role=self._cfg(cfg, "writer", "role", "Генератор учебной локализации"),
            goal=self._cfg(cfg, "writer", "goal", "Собирать итоговый русскоязычный учебный текст"),
            backstory=self._cfg(
                cfg,
                "writer",
                "backstory",
                "Пишет учебные локализации, сохраняет стиль и помечает спорные места.",
            ),
            llm=self.llm,
            tools=self.tools,
            verbose=True,
        )

        return parser, analyst, resolver, writer

    def _load_local_knowledge_text(self) -> str:
        knowledge_dir = self.project_root / "knowledge"
        if not knowledge_dir.exists():
            return ""

        parts: List[str] = []
        for path in sorted(knowledge_dir.glob("*.txt")):
            try:
                txt = path.read_text(encoding="utf-8").strip()
            except Exception:
                continue
            if txt:
                parts.append(f"### {path.name}\n{txt}")

        return "\n\n".join(parts)

    @staticmethod
    def _safe_json(payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return payload

        text = str(payload).strip()
        candidates = [text]
        if "{" in text and "}" in text:
            candidates.append(text[text.find("{") : text.rfind("}") + 1])
        if "[" in text and "]" in text:
            candidates.append(text[text.find("[") : text.rfind("]") + 1])

        for candidate in candidates:
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
                return {"value": obj}
            except Exception:
                continue

        return {"text": text}

    @staticmethod
    def _normalize_term(term: str) -> str:
        term = term.strip().lower()
        term = re.sub(r"^[^\wа-яА-ЯёЁ]+|[^\wа-яА-ЯёЁ]+$", "", term, flags=re.UNICODE)
        term = re.sub(r"\s+", " ", term)
        return term

    @staticmethod
    def _parse_glossary_entries(glossary_text: str) -> List[Tuple[str, str]]:
        entries: List[Tuple[str, str]] = []
        for line in glossary_text.splitlines():
            line = line.strip()
            if not line:
                continue

            if "=" in line:
                left, right = line.split("=", 1)
            elif "—" in line:
                left, right = line.split("—", 1)
            elif ":" in line:
                left, right = line.split(":", 1)
            else:
                continue

            left = left.strip()
            right = right.strip()
            if left and right:
                entries.append((left, right))
        return entries

    @staticmethod
    def _term_in_text(text: str, term: str) -> bool:
        term = term.strip()
        if not term:
            return False
        escaped = re.escape(term)
        return re.search(rf"(?<!\w){escaped}(?!\w)", text, flags=re.IGNORECASE) is not None

    def _extract_glossary_matches(self, glossary_text: str, transcript_text: str) -> List[Dict[str, Any]]:
        matches: List[Dict[str, Any]] = []
        seen = set()

        for term, translation in self._parse_glossary_entries(glossary_text):
            nterm = self._normalize_term(term)
            if not nterm or nterm in seen:
                continue
            if self._term_in_text(transcript_text, term):
                matches.append(
                    {
                        "term": term,
                        "translation": translation,
                        "status": "confirmed",
                    }
                )
                seen.add(nterm)

        return matches

    def _is_noise_term(self, term: str, glossary_terms_lower: set[str]) -> bool:
        nterm = self._normalize_term(term)
        if not nterm:
            return True
        if nterm in STOPWORDS:
            return True
        if nterm in glossary_terms_lower:
            return False
        if " " in nterm or "-" in nterm:
            return False
        return True

    def _filter_ambiguous_terms(self, terms: Sequence[Any], glossary_terms_lower: set[str]) -> List[Dict[str, Any]]:
        filtered: List[Dict[str, Any]] = []
        seen = set()

        for item in terms or []:
            if isinstance(item, dict):
                term = str(item.get("term", "")).strip()
                translation = str(item.get("translation", term)).strip()
                note = str(item.get("note", "")).strip()
            else:
                term = str(item).strip()
                translation = term
                note = ""

            nterm = self._normalize_term(term)
            if not nterm or nterm in seen:
                continue

            if self._is_noise_term(term, glossary_terms_lower):
                continue

            filtered.append(
                {
                    "term": term,
                    "translation": translation or term,
                    "note": note or "Термин отсутствует в глоссарии.",
                    "status": "ambiguous",
                }
            )
            seen.add(nterm)

        return filtered

    def _filter_unresolved_items(self, items: Sequence[Any], glossary_terms_lower: set[str]) -> List[Dict[str, Any]]:
        filtered: List[Dict[str, Any]] = []
        seen = set()

        for item in items or []:
            if isinstance(item, dict):
                term = str(item.get("term", "")).strip()
                question = str(item.get("question", "")).strip()
                options = item.get("options", [])
                recommended_action = str(item.get("recommended_action", "")).strip()
            else:
                term = str(item).strip()
                question = ""
                options = []
                recommended_action = ""

            nterm = self._normalize_term(term)
            if not nterm or nterm in seen:
                continue

            if self._is_noise_term(term, glossary_terms_lower):
                continue

            filtered.append(
                {
                    "term": term,
                    "question": question,
                    "options": options,
                    "recommended_action": recommended_action,
                }
            )
            seen.add(nterm)

        return filtered

    def _build_term_table(
        self,
        recognized_terms: Sequence[Any],
        ambiguous_terms: Sequence[Any],
        glossary_terms_lower: set[str],
    ) -> List[Dict[str, Any]]:
        table: List[Dict[str, Any]] = []
        seen = set()

        for item in recognized_terms or []:
            if isinstance(item, dict):
                term = str(item.get("term", "")).strip()
                translation = str(item.get("translation", "")).strip()
                status = str(item.get("status", "confirmed")).strip().lower()
                note = str(item.get("note", "")).strip()
            else:
                term = str(item).strip()
                translation = term
                status = "confirmed"
                note = ""

            nterm = self._normalize_term(term)
            if not nterm or nterm in seen:
                continue

            if self._is_noise_term(term, glossary_terms_lower) and nterm not in glossary_terms_lower:
                continue

            table.append(
                {
                    "term": term,
                    "translation": translation or term,
                    "status": status if status else "confirmed",
                    **({"note": note} if note else {}),
                }
            )
            seen.add(nterm)

        for item in ambiguous_terms or []:
            if isinstance(item, dict):
                term = str(item.get("term", "")).strip()
                translation = str(item.get("translation", term)).strip()
                note = str(item.get("note", "Термин отсутствует в глоссарии.")).strip()
            else:
                term = str(item).strip()
                translation = term
                note = "Термин отсутствует в глоссарии."

            nterm = self._normalize_term(term)
            if not nterm or nterm in seen:
                continue

            if self._is_noise_term(term, glossary_terms_lower):
                continue

            table.append(
                {
                    "term": term,
                    "translation": translation or term,
                    "status": "ambiguous",
                    "note": note,
                }
            )
            seen.add(nterm)

        return table

    @staticmethod
    def _merge_notes(*notes: Any) -> List[str]:
        merged: List[str] = []
        seen = set()

        for block in notes:
            if not block:
                continue

            items = block if isinstance(block, list) else [block]
            for item in items:
                if isinstance(item, dict):
                    text = (
                        str(item.get("note", "")).strip()
                        or str(item.get("question", "")).strip()
                        or str(item.get("recommended_action", "")).strip()
                    )
                else:
                    text = str(item).strip()

                if not text:
                    continue

                key = text.lower()
                if key in seen:
                    continue

                merged.append(text)
                seen.add(key)

        return merged

    @staticmethod
    def _extract_confirmed_pairs(glossary_text: str, transcript_text: str) -> Dict[str, str]:
        pairs: Dict[str, str] = {}

        for line in glossary_text.splitlines():
            line = line.strip()
            if not line:
                continue

            if "=" in line:
                k, v = line.split("=", 1)
            elif "—" in line:
                k, v = line.split("—", 1)
            elif ":" in line:
                k, v = line.split(":", 1)
            else:
                continue

            k = k.strip()
            v = v.strip()
            if not k or not v:
                continue

            if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", transcript_text, flags=re.IGNORECASE):
                pairs[k] = v

        return pairs

    def run(
        self,
        transcript_text: str,
        glossary_text: str,
        course_id: str,
        agent_cfg: Dict[str, Dict[str, str]],
        task_cfg: Dict[str, str],
        reviewer_notes: str = "",
    ) -> CrewRunResult:
        memory_summary = self.memory_store.recall_summary()
        knowledge_text = self._load_local_knowledge_text()

        parser, analyst, resolver, writer = self._agents(agent_cfg)

        glossary_entries = self._parse_glossary_entries(glossary_text)
        glossary_terms_lower = {
            self._normalize_term(k) for k, _ in glossary_entries if self._normalize_term(k)
        }

        conditional_state = {"triggered": False}

        task1 = Task(
            description=task_cfg.get(
                "task1_description",
                f"""
Ты получаешь транскрипт англоязычной лекции и глоссарий университета.

Задача:
1) Выделить структуру лекции.
2) Отметить ключевые термины и аббревиатуры.
3) Вернуть строгий JSON.
4) Не считать терминами обычные служебные слова, общеупотребительные глаголы, прилагательные и морфологические формы.
5) Для доменной области оставлять только реальные термины и устойчивые словосочетания.

Курс: {course_id}

Память системы:
{memory_summary}

Knowledge:
{knowledge_text}

Транскрипт:
{transcript_text[:12000]}

Глоссарий:
{glossary_text[:8000]}
""",
            ),
            expected_output=task_cfg.get(
                "task1_expected_output",
                "JSON with lecture structure, candidate terms, abbreviations, and uncertainty notes.",
            ),
            agent=parser,
        )

        task2 = Task(
            description=task_cfg.get(
                "task2_description",
                f"""
Сопоставь термины из транскрипта с утверждённым глоссарием и учти memory.

Правила:
- возвращай только доменные термины и устойчивые словосочетания;
- не включай обычные слова, служебные формы и случайные морфологические окончания;
- если слово встречается отдельно, но не является реальным термином из глоссария, не помечай его как ambiguous;
- для ML-англицизмов допустимо оставлять оригинал в скобках;
- если term состоит из одного слова и его нет в глоссарии, почти всегда считать его шумом.

Определи:
- какие термины подтверждены,
- какие спорны,
- какие отсутствуют в глоссарии,
- какой уровень риска у перевода.

Память системы:
{memory_summary}

Knowledge:
{knowledge_text}

Глоссарий:
{glossary_text[:9000]}
""",
            ),
            expected_output=task_cfg.get(
                "task2_expected_output",
                "JSON audit with recognized_terms, ambiguous_terms, missing_terms and risk level.",
            ),
            agent=analyst,
        )

        def need_clarification(output: TaskOutput) -> bool:
            raw = getattr(output, "raw", "") or getattr(output, "json_dict", None) or str(output)
            data = self._safe_json(raw)

            ambiguous_raw = data.get("ambiguous_terms") or data.get("uncertain_terms") or []
            filtered_ambiguous = self._filter_ambiguous_terms(ambiguous_raw, glossary_terms_lower)

            risk = str(data.get("risk_level", "low")).lower()
            triggered = bool(filtered_ambiguous) or risk in {"medium", "high"}

            if triggered:
                conditional_state["triggered"] = True

            return triggered

        conditional_task = ConditionalTask(
            description=task_cfg.get(
                "clarification_description",
                f"""
Если найдены только реально спорные доменные термины или риск выше low, подготовь список уточнений для человека.

Сформулируй:
- вопросы,
- варианты перевода,
- рекомендуемое действие.

Не включай в список обычные слова, случайные формы и шумовые токены.

Входной контекст:
- Транскрипт
- Глоссарий
- memory

Пользовательские заметки:
{reviewer_notes}
""",
            ),
            expected_output=task_cfg.get(
                "clarification_expected_output",
                "JSON clarification plan with questions and options.",
            ),
            condition=need_clarification,
            agent=resolver,
        )

        task4 = Task(
            description=task_cfg.get(
                "final_description",
                f"""
Сделай русскоязычную учебную локализацию лекции.

Правила:
- используй только согласованные термины,
- если есть спорные места, пометь их отдельным списком,
- сохраняй учебный, понятный академический стиль,
- не добавляй в список спорных обычные слова и морфологические формы,
- подготовь итог, который можно показать после ручной проверки.

Память системы:
{memory_summary}

Knowledge:
{knowledge_text}

Отзывы человека:
{reviewer_notes}
""",
            ),
            expected_output=task_cfg.get(
                "task4_expected_output",
                "JSON with Russian summary, term table, reviewer notes, unresolved items and publication status.",
            ),
            agent=writer,
            human_input=False,
        )

        crew = Crew(
            agents=[parser, analyst, resolver, writer],
            tasks=[task1, task2, conditional_task, task4],
            verbose=True,
            process=Process.sequential,
        )

        result = crew.kickoff(
            inputs={
                "transcript": transcript_text,
                "glossary": glossary_text,
                "course_id": course_id,
            }
        )

        task_outputs = getattr(result, "tasks_output", None) or []

        structure: Dict[str, Any] = {}
        audit: Dict[str, Any] = {}
        clarification: Optional[Dict[str, Any]] = None
        draft: Dict[str, Any] = {}
        final_review: Dict[str, Any] = {}

        collected_text = str(result)

        if task_outputs:
            for idx, item in enumerate(task_outputs):
                txt = getattr(item, "raw", None)

                if not txt:
                    json_dict = getattr(item, "json_dict", None)
                    if json_dict is not None:
                        txt = json.dumps(json_dict, ensure_ascii=False)
                    else:
                        pyd = getattr(item, "pydantic", None)
                        if pyd is not None:
                            try:
                                txt = pyd.model_dump_json(ensure_ascii=False)
                            except TypeError:
                                txt = pyd.model_dump_json()
                        else:
                            txt = str(item)

                parsed = self._safe_json(txt)

                if idx == 0:
                    structure = parsed
                elif idx == 1:
                    audit = parsed
                elif idx == 2:
                    clarification = parsed
                else:
                    draft = parsed

        if not structure:
            structure = self._safe_json(collected_text)
        if not audit:
            audit = self._safe_json(collected_text)
        if not draft:
            draft = self._safe_json(collected_text)

        recognized_terms_raw = audit.get("recognized_terms") or draft.get("term_table") or []
        ambiguous_terms_raw = audit.get("ambiguous_terms") or draft.get("ambiguous_terms") or []
        missing_terms_raw = audit.get("missing_terms") or draft.get("missing_terms") or []

        recognized_terms = []
        for item in recognized_terms_raw if isinstance(recognized_terms_raw, list) else [recognized_terms_raw]:
            if isinstance(item, dict):
                term = str(item.get("term", "")).strip()
                translation = str(item.get("translation", "")).strip()
                status = str(item.get("status", "confirmed")).strip().lower()
                note = str(item.get("note", "")).strip()
            else:
                term = str(item).strip()
                translation = term
                status = "confirmed"
                note = ""

            if not term:
                continue
            if self._is_noise_term(term, glossary_terms_lower) and self._normalize_term(term) not in glossary_terms_lower:
                continue

            recognized_terms.append(
                {
                    "term": term,
                    "translation": translation or term,
                    "status": status if status else "confirmed",
                    **({"note": note} if note else {}),
                }
            )

        glossary_matches = self._extract_glossary_matches(glossary_text, transcript_text)
        seen_terms = {self._normalize_term(x["term"]) for x in recognized_terms}
        for item in glossary_matches:
            nterm = self._normalize_term(item["term"])
            if nterm not in seen_terms:
                recognized_terms.append(item)
                seen_terms.add(nterm)

        filtered_ambiguous = self._filter_ambiguous_terms(ambiguous_terms_raw, glossary_terms_lower)

        clarification_items = []
        if isinstance(clarification, dict):
            for key in ("clarification_plan", "unresolved_items", "questions"):
                candidate = clarification.get(key)
                if isinstance(candidate, list):
                    clarification_items = candidate
                    break

        filtered_unresolved = self._filter_unresolved_items(clarification_items, glossary_terms_lower)

        term_table = self._build_term_table(recognized_terms, filtered_ambiguous, glossary_terms_lower)

        russian_summary = (
            draft.get("russian_summary")
            or draft.get("summary")
            or draft.get("text")
            or draft.get("content")
            or ""
        )

        publication_status = draft.get("publication_status")
        if not publication_status:
            publication_status = "pending_review" if filtered_unresolved else "ready"

        reviewer_note_candidates: List[Any] = []
        if isinstance(draft.get("reviewer_notes"), list):
            reviewer_note_candidates.extend(draft.get("reviewer_notes"))
        elif draft.get("reviewer_notes"):
            reviewer_note_candidates.append(draft.get("reviewer_notes"))

        reviewer_notes_clean = self._merge_notes(
            reviewer_notes,
            draft.get("reviewer_notes"),
            clarification,
            reviewer_note_candidates,
        )

        final_review = {
            "russian_summary": russian_summary if isinstance(russian_summary, (str, dict, list)) else str(russian_summary),
            "term_table": term_table,
            "reviewer_notes": reviewer_notes_clean,
            "unresolved_items": filtered_unresolved,
            "publication_status": publication_status,
        }

        approved_pairs = self._extract_confirmed_pairs(glossary_text, transcript_text)
        self.memory_store.update_from_review(
            course_id=course_id,
            term_pairs=approved_pairs,
            note=(reviewer_notes or "").strip() or "Авто-запуск без дополнительных комментариев.",
        )

        return CrewRunResult(
            structure=structure or {},
            audit={
                **audit,
                "recognized_terms": recognized_terms,
                "ambiguous_terms": filtered_ambiguous,
                "missing_terms": missing_terms_raw if isinstance(missing_terms_raw, list) else [missing_terms_raw] if missing_terms_raw else [],
            },
            clarification=clarification,
            draft=draft or {},
            final_review=final_review,
            memory_snapshot=self.memory_store.recall_summary(),
            tool_log=[
                "text_parser",
                "glossary_consistency_checker",
                "term_option_generator",
            ],
            conditional_triggered=conditional_state["triggered"] or bool(filtered_unresolved),
        )