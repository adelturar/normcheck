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

DEMO = Path(__file__).parent / "examples" / "demo"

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
    use_demo = st.checkbox("Использовать демо-данные", value=True)
    if not settings.has_gemini:
        st.info("Добавьте GEMINI_API_KEY в файл .env, чтобы получить вердикты.")

col1, col2 = st.columns(2)
norm_files = col1.file_uploader("Нормативы (PDF/MD/TXT)", accept_multiple_files=True,
                                type=["pdf", "md", "txt"], disabled=use_demo)
project_file = col2.file_uploader("Проектный документ", type=["pdf", "md", "txt"],
                                  disabled=use_demo)

if st.button("Проверить", type="primary"):
    if use_demo:
        norm_paths, project_path = [DEMO / "norms_demo.md"], DEMO / "project_demo.md"
    elif norm_files and project_file:
        norm_paths, project_path = [_save_upload(f) for f in norm_files], _save_upload(project_file)
    else:
        st.error("Загрузите нормативы и проектный документ или включите демо-данные.")
        st.stop()

    try:
        with st.status("Проверка…", expanded=True) as status:
            clauses = []
            for p in norm_paths:
                clauses += split_clauses(load_text(p), source=p.stem.replace("_", " "))
            st.write(f"Нормы разбиты на {len(clauses)} пунктов")
            index = NormIndex.build(clauses, make_embedder(offline=offline))
            st.write(f"Индекс построен ({index.embedder.name})")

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
