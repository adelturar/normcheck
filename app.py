"""Веб-интерфейс NormCheck.  Запуск:  streamlit run app.py"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from normcheck.checker import check_document
from normcheck.config import settings
from normcheck.embeddings import make_embedder
from normcheck.extract import extract_claims
from normcheck.index import NormIndex
from normcheck.llm import make_llm
from normcheck.loaders import load_text
from normcheck.norms import split_clauses
from normcheck.report import ICONS, to_json, to_markdown

ROOT = Path(__file__).parent
DEMO = ROOT / "examples" / "demo"
REAL_NORMS = sorted((ROOT / "data" / "norms").glob("*.pdf"))
REAL_PROJECT = ROOT / "examples" / "real" / "project_real.md"
SOURCES = ["Учебное демо", "Реальные нормы РК (СП РК 4.04-106, СН РК 4.04-07)", "Свои файлы"]


@st.cache_resource(show_spinner=False)
def build_index(paths: tuple[str, ...], offline: bool) -> NormIndex:
    """Индекс кэшируется: эмбеддинги сотен пунктов не пересчитываются при каждом клике."""
    clauses = []
    for p in map(Path, paths):
        clauses += split_clauses(load_text(p), source=p.stem.replace("_", " "))
    return NormIndex.build(clauses, make_embedder(offline=offline))

st.set_page_config(page_title="NormCheck", page_icon="📐", layout="wide")
st.title("📐 NormCheck")
st.caption("RAG-проверка проектной документации на соответствие строительным нормам")


def _save_upload(upload) -> Path:
    tmp = Path(tempfile.mkdtemp()) / upload.name
    tmp.write_bytes(upload.getvalue())
    return tmp


with st.sidebar:
    st.header("Настройки")
    offline = st.toggle("Офлайн-режим (без Gemini)", value=not settings.has_gemini,
                        disabled=not settings.has_gemini,
                        help="Без ключа: TF-IDF-поиск и эвристика, без вердиктов.")
    k = st.slider("Пунктов норм в контексте (top-k)", 1, 8, settings.top_k)
    source = st.radio("Данные", SOURCES, index=0)
    if source == SOURCES[1] and not REAL_NORMS:
        st.warning("PDF норм не найдены. Запустите scripts/download_norms.sh")
    if not settings.has_gemini:
        st.info("Добавьте GEMINI_API_KEY в файл .env, чтобы получить вердикты.")

col1, col2 = st.columns(2)
norm_files = col1.file_uploader("Нормативы (PDF/MD/TXT)", accept_multiple_files=True,
                                type=["pdf", "md", "txt"], disabled=source != SOURCES[2])
project_file = col2.file_uploader("Проектный документ", type=["pdf", "md", "txt"],
                                  disabled=source == SOURCES[0])

if st.button("Проверить", type="primary"):
    if source == SOURCES[0]:
        norm_paths, project_path = [DEMO / "norms_demo.md"], DEMO / "project_demo.md"
    elif source == SOURCES[1] and REAL_NORMS:
        norm_paths = REAL_NORMS
        project_path = _save_upload(project_file) if project_file else REAL_PROJECT
    elif source == SOURCES[2] and norm_files and project_file:
        norm_paths, project_path = [_save_upload(f) for f in norm_files], _save_upload(project_file)
    else:
        st.error("Не хватает файлов: загрузите нормативы и проектный документ.")
        st.stop()

    try:
        with st.status("Проверка…", expanded=True) as status:
            index = build_index(tuple(str(p) for p in norm_paths), offline)
            clauses = index.clauses
            st.write(f"Нормы: {len(clauses)} пунктов, индекс {index.embedder.name}")

            llm = None if offline else make_llm()
            claims = extract_claims(load_text(project_path), llm)
            st.write(f"Извлечено проектных решений: {len(claims)}")

            bar = st.progress(0.0)
            findings = check_document(claims, index, llm, k=k,
                                      progress=lambda i, n: bar.progress(i / n))
            status.update(label="Готово", state="complete")
    except (ValueError, RuntimeError) as err:
        st.error(str(err))
        st.stop()

    viol = [f for f in findings if f.verdict == "violation"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Проектных решений", len(findings))
    m2.metric("Нарушений", len(viol))
    m3.metric("Пунктов норм", len(clauses))

    for f in findings:
        with st.expander(f"{ICONS.get(f.verdict, '')} {f.claim.id} · {f.verdict_label} · "
                         f"{f.claim.text[:90]}", expanded=f.verdict == "violation"):
            st.markdown(f"**В проекте:** «{f.claim.quote}»")
            if f.clause_ref:
                st.markdown(f"**{f.clause_ref}:** {f.clause_text}")
            st.markdown(f"**Вывод:** {f.explanation}")
            st.caption("Найденные пункты: " + ", ".join(
                f"п. {h.clause.id} ({h.score:.2f})" for h in f.retrieved))

    norms = sorted({c.source for c in clauses})
    st.download_button("Скачать заключение (.md)",
                       to_markdown(findings, project_path.stem, norms), "report.md")
    st.download_button("Скачать JSON", to_json(findings), "report.json")
