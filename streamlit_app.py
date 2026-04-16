from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import streamlit as st
from dotenv import load_dotenv

from app.crew_runner import TranscriptLocalizationCrew

load_dotenv()

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def safe_read_text(path: Path, default: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return default


DEFAULT_AGENTS = {
    "parser": {
        "role": "Лингвист-аналитик",
        "goal": "Выделять структуру лекции, ключевые термины и аббревиатуры",
        "backstory": "Специалист по учебным транскриптам, умеет быстро находить смысловые блоки и термины.",
    },
    "analyst": {
        "role": "Эксперт по глоссарию",
        "goal": "Сверять термины с утверждённым глоссарием и оценивать риск",
        "backstory": "Работает в учебном отделе и следит за терминологической согласованностью курса.",
    },
    "resolver": {
        "role": "Куратор уточнений",
        "goal": "Предлагать варианты для спорных терминов и вопросы человеку",
        "backstory": "Проводит ручную валидацию там, где автоматизация недостаточно уверена.",
    },
    "writer": {
        "role": "Генератор учебной локализации",
        "goal": "Создавать русскоязычное summary с учётом правил и подтверждённых терминов",
        "backstory": "Пишет аккуратно, академично и без лишней вольности в переводе.",
    },
}

DEFAULT_TASKS = {
    "task1": "Извлечь структуру лекции, ключевые термины и аббревиатуры.",
    "task2": "Сопоставить термины с глоссарием и оценить риск.",
    "task3": "Подготовить уточнения для спорных терминов.",
    "task4": "Собрать финальный русскоязычный учебный вариант.",
}

DEFAULT_GLOSSARY = safe_read_text(PROJECT_ROOT / "knowledge" / "glossary_university.txt")
DEFAULT_RULES = safe_read_text(PROJECT_ROOT / "knowledge" / "translation_rules.txt")


st.set_page_config(page_title="CrewAI Localization Lab", layout="wide")
st.title("Проектирование и реализация прикладной мультиагентной системы")
st.caption("Ассистент локализации учебного видеоконтента на CrewAI + Gemini + Streamlit")


def read_uploaded_file(uploaded) -> str:
    if uploaded is None:
        return ""

    suffix = Path(uploaded.name).suffix.lower()
    raw = uploaded.getvalue()

    if suffix == ".txt":
        return raw.decode("utf-8", errors="ignore")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            import io

            reader = PdfReader(io.BytesIO(raw))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            return f"[Ошибка чтения PDF: {exc}]"

    if suffix == ".docx":
        try:
            import io
            from docx import Document

            doc = Document(io.BytesIO(raw))
            return "\n".join(p.text for p in doc.paragraphs)
        except Exception as exc:
            return f"[Ошибка чтения DOCX: {exc}]"

    return raw.decode("utf-8", errors="ignore")


def build_glossary_text(knowledge_mode: str, custom_knowledge_file) -> str:
    if knowledge_mode == "Встроенный университетский глоссарий":
        return DEFAULT_GLOSSARY + "\n\n" + DEFAULT_RULES

    if custom_knowledge_file is not None:
        try:
            return custom_knowledge_file.getvalue().decode("utf-8", errors="ignore")
        except Exception:
            return DEFAULT_GLOSSARY + "\n\n" + DEFAULT_RULES

    return DEFAULT_GLOSSARY + "\n\n" + DEFAULT_RULES


def pretty_json(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except Exception:
        return str(value)


def render_final_review(final_review: Dict[str, Any]) -> None:
    st.subheader("Итоговый ответ")

    summary = final_review.get("russian_summary", "")
    if isinstance(summary, dict):
        title = summary.get("title")
        if title:
            st.markdown(f"**{title}**")

        sections = summary.get("sections") or summary.get("blocks") or []
        if sections:
            for section in sections:
                heading = section.get("heading") or section.get("title") or "Раздел"
                content = section.get("content", "")
                st.markdown(f"**{heading}**")
                st.write(content)
        else:
            st.write(summary)
    else:
        st.write(summary)

    term_table = final_review.get("term_table", [])
    if term_table:
        st.markdown("**Термины**")
        for item in term_table:
            if isinstance(item, dict):
                term = item.get("term", "")
                translation = item.get("translation", "")
                status = item.get("status", "")
                note = item.get("note", "")
                line = f"- {term} → {translation} ({status})"
                if note:
                    line += f" — {note}"
                st.markdown(line)
            else:
                st.markdown(f"- {item}")

    unresolved = final_review.get("unresolved_items", [])
    if unresolved:
        st.markdown("**Требуют уточнения**")
        for item in unresolved:
            if isinstance(item, dict):
                term = item.get("term", "")
                question = item.get("question", "")
                st.markdown(f"- **{term}**: {question}")
            else:
                st.markdown(f"- {item}")

    reviewer_notes = final_review.get("reviewer_notes", [])
    if reviewer_notes:
        st.markdown("**Примечания ревьюера**")
        for note in reviewer_notes:
            st.markdown(f"- {note}")

    publication_status = final_review.get("publication_status", "")
    if publication_status:
        st.caption(f"Статус публикации: {publication_status}")


left, middle, right = st.columns([1.1, 1.1, 1.2])

with left:
    st.subheader("1. Конфигурация агентов")
    for key, data in DEFAULT_AGENTS.items():
        with st.expander(data["role"], expanded=(key == "parser")):
            data["role"] = st.text_input(f"Role::{key}", value=data["role"], key=f"role_{key}")
            data["goal"] = st.text_area(
                f"Goal::{key}", value=data["goal"], key=f"goal_{key}", height=80
            )
            data["backstory"] = st.text_area(
                f"Backstory::{key}", value=data["backstory"], key=f"backstory_{key}", height=90
            )

with middle:
    st.subheader("2. Конфигурация задач")
    for key, default_text in DEFAULT_TASKS.items():
        DEFAULT_TASKS[key] = st.text_area(
            key, value=default_text, key=f"task_{key}", height=70
        )

    st.markdown("---")
    st.subheader("Knowledge source")
    knowledge_mode = st.radio(
        "Выбор базы знаний",
        ["Встроенный университетский глоссарий", "Загрузить свой knowledge-файл"],
        index=0,
        horizontal=False,
    )
    custom_knowledge_file = None
    if knowledge_mode == "Загрузить свой knowledge-файл":
        custom_knowledge_file = st.file_uploader(
            "Загрузите .txt с глоссарием или правилами",
            type=["txt"],
            key="knowledge_uploader",
        )

with right:
    st.subheader("3. Входные данные")
    transcript_file = st.file_uploader(
        "Загрузите транскрипт",
        type=["txt", "pdf", "docx"],
        key="transcript_uploader",
    )
    transcript_text = st.text_area("Или вставьте транскрипт вручную", height=180)
    course_id = st.text_input("Course ID", value="CS-301")
    reviewer_notes = st.text_area(
        "Заметки человека для HITL",
        placeholder="Например: оставить термин 'embedding' без перевода",
    )
    use_sample = st.checkbox("Подставить демонстрационный пример", value=True)

st.markdown("---")
run_btn = st.button("Запустить экипаж", type="primary")


if run_btn:
    if use_sample and not transcript_text and transcript_file is None:
        sample_path = PROJECT_ROOT / "samples" / "transcript_example_ambiguous.txt"
        transcript_text = safe_read_text(sample_path)

    if transcript_file is not None:
        transcript_text = read_uploaded_file(transcript_file)

    glossary_text = build_glossary_text(knowledge_mode, custom_knowledge_file)

    if not transcript_text.strip():
        st.error("Нужно загрузить или вставить транскрипт.")
        st.stop()

    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if not gemini_key:
        st.warning("GEMINI_API_KEY не найден в окружении. Добавьте его в .env для реального запуска.")

    runner = TranscriptLocalizationCrew(PROJECT_ROOT, gemini_api_key=gemini_key)

    with st.spinner("Запуск CrewAI..."):
        result = runner.run(
            transcript_text=transcript_text,
            glossary_text=glossary_text,
            course_id=course_id,
            agent_cfg=DEFAULT_AGENTS,
            task_cfg=DEFAULT_TASKS,
            reviewer_notes=reviewer_notes,
        )

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Промежуточная логика")
        st.write(
            "ConditionalTask сработала:"
            if result.conditional_triggered
            else "ConditionalTask не сработала"
        )

        with st.expander("Показать audit", expanded=False):
            st.json(result.audit)

        if result.clarification:
            with st.expander("Показать уточнения", expanded=False):
                st.json(result.clarification)

    with col_b:
        st.subheader("HITL")
        st.info(
            "Этот этап стоит перед публикацией: пользователь видит черновик, оставляет замечания и подтверждает финальную версию."
        )
        with st.expander("Черновой итог", expanded=False):
            st.code(pretty_json(result.draft), language="json")

    render_final_review(result.final_review)

    with st.expander("Tool usage", expanded=False):
        st.code("\n".join(result.tool_log), language="text")

    with st.expander("Memory snapshot", expanded=False):
        st.code(result.memory_snapshot, language="text")

    with st.expander("Knowledge preview", expanded=False):
        st.text_area("Knowledge loaded", value=glossary_text[:6000], height=180)