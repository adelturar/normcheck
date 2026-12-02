"""Разбиение текста норматива на пункты (чанки).

Нормы (СН РК, СП РК, ПУЭ) структурированы нумерованными пунктами вида
«4.2.3 Текст требования...». Поэтому чанкинг идёт не по фиксированному
количеству символов, а по границам пунктов: один пункт = одно требование =
один чанк. Так ссылка в отчёте всегда указывает на конкретный пункт.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

# «4.2», «4.2.3», «4.2.3.1» в начале строки, затем пробел/точка и текст
CLAUSE_RE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,3}){1,4})\.?\s+(\S.*)$")
# Заголовок раздела: «4 Электроснабжение» / «Раздел 4. Электроснабжение»
SECTION_RE = re.compile(r"^\s*(?:Раздел\s+)?(\d{1,2})\.?\s+([А-ЯЁA-Z][^.]{2,80})$")
PAGE_RE = re.compile(r"^\[стр\. (\d+)\]$")
MAX_CLAUSE_CHARS = 1500


@dataclass
class Clause:
    id: str            # «4.2.3»
    text: str          # полный текст пункта
    source: str        # название документа, например «СН РК 4.04-07-2019»
    section: str = ""  # заголовок раздела для контекста
    page: int | None = None

    @property
    def ref(self) -> str:
        return f"{self.source}, п. {self.id}"

    def to_dict(self) -> dict:
        return asdict(self)

    def embedding_text(self) -> str:
        """Текст для эмбеддинга: раздел даёт модели контекст."""
        prefix = f"{self.section}. " if self.section else ""
        return f"{prefix}{self.text}"


def split_clauses(text: str, source: str) -> list[Clause]:
    clauses: list[Clause] = []
    section = ""
    page: int | None = None
    current: Clause | None = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := PAGE_RE.match(line):
            page = int(m.group(1))
            continue
        if m := CLAUSE_RE.match(line):
            current = Clause(id=m.group(1), text=m.group(2), source=source,
                             section=section, page=page)
            clauses.append(current)
            continue
        if m := SECTION_RE.match(line):
            section = f"{m.group(1)} {m.group(2).strip()}"
            current = None
            continue
        if line.startswith("#"):  # markdown-заголовок
            section = line.lstrip("# ").strip()
            current = None
            continue
        if current is not None:  # продолжение пункта (перенос строки в PDF)
            sep = "" if current.text.endswith("-") else " "
            current.text = current.text.rstrip("-") + sep + line

    for c in clauses:
        c.text = re.sub(r"\s+", " ", c.text).strip()[:MAX_CLAUSE_CHARS]
    return _dedupe([c for c in clauses if len(c.text) >= 15])


def _dedupe(clauses: list[Clause]) -> list[Clause]:
    """Номера в оглавлении дублируют пункты — оставляем самый длинный вариант."""
    best: dict[tuple[str, str], Clause] = {}
    for c in clauses:
        key = (c.source, c.id)
        if key not in best or len(c.text) > len(best[key].text):
            best[key] = c
    order = {id(c): i for i, c in enumerate(clauses)}
    return sorted(best.values(), key=lambda c: order[id(c)])
