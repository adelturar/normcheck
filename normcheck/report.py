"""Отчёт о замечаниях в Markdown и JSON."""
from __future__ import annotations

import json
from collections import Counter
from datetime import date

from .checker import VERDICTS, Finding

ICONS = {"violation": "❌", "compliant": "✅", "insufficient_data": "⚠️",
         "not_applicable": "➖", "needs_review": "🔍"}


def to_markdown(findings: list[Finding], project_name: str, norms: list[str]) -> str:
    counts = Counter(f.verdict for f in findings)
    lines = [
        f"# Заключение NormCheck: {project_name}",
        "",
        f"Дата: {date.today():%d.%m.%Y}  ",
        f"Нормативная база: {', '.join(norms)}  ",
        f"Проверено проектных решений: **{len(findings)}**",
        "",
        "| Итог | Кол-во |",
        "|---|---|",
    ]
    lines += [f"| {ICONS[v]} {VERDICTS[v]} | {counts[v]} |" for v in VERDICTS if counts[v]]
    lines += ["", "> Автоматическая предварительная проверка. Итоговое решение принимает эксперт.", ""]

    for f in findings:
        lines += [
            f"## {ICONS.get(f.verdict, '')} {f.claim.id}. {f.verdict_label}",
            "",
            f"**В проекте:** «{f.claim.quote}»",
            "",
        ]
        if f.clause_ref:
            lines += [f"**Норма ({f.clause_ref}):** {f.clause_text}", ""]
        lines += [f"**Вывод:** {f.explanation}", ""]
        if f.verdict != "needs_review" and f.confidence:
            lines += [f"_Уверенность модели: {f.confidence:.0%}_", ""]
    return "\n".join(lines)


def to_json(findings: list[Finding]) -> str:
    data = [{
        "claim": f.claim.to_dict(), "verdict": f.verdict, "explanation": f.explanation,
        "clause_ref": f.clause_ref, "confidence": f.confidence,
        "retrieved": [{"ref": h.clause.ref, "score": round(h.score, 4)} for h in f.retrieved],
    } for f in findings]
    return json.dumps(data, ensure_ascii=False, indent=2)
