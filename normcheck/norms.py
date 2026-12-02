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
# «*» перед номером — пункт изменён (так помечают в редакциях норм РК)
CLAUSE_RE = re.compile(r"^\s*\*?(\d{1,2}(?:\.\d{1,3}){1,4})\.?\s+(\S.*)$")
# Заголовок раздела: «4 Электроснабжение» / «Раздел 4. Электроснабжение»
SECTION_RE = re.compile(r"^\s*(?:Раздел\s+)?(\d{1,2})\.?\s+([А-ЯЁA-Z][^.]{2,80})$")
PAGE_RE = re.compile(r"^\[стр\. (\d+)\]$")
TOC_RE = re.compile(r"\.{5,}|…{2,}")  # строки оглавления: «Требования …………… 12»
KAZAKH_CHARS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
MAX_CLAUSE_CHARS = 1500


def detect_language(text: str) -> str:
    """Нормы РК издаются на двух языках с одинаковой нумерацией пунктов.
    Казахский текст отличаем по специфическим буквам (ә, ғ, қ, ң, ө, ұ, ү, һ, і)."""
    letters = sum(ch.isalpha() for ch in text) or 1
    kz = sum(ch in KAZAKH_CHARS for ch in text)
    return "kk" if kz / letters > 0.01 else "ru"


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


def split_clauses(text: str, source: str, language: str | None = "ru") -> list[Clause]:
    """language: оставить пункты только на этом языке ("ru" / "kk"); None — все."""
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
        if (m := SECTION_RE.match(line)) and _is_heading(m.group(2)):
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
    kept = [c for c in clauses if len(c.text) >= 15 and not TOC_RE.search(c.text)]
    if language:
        kept = [c for c in kept if detect_language(c.text) == language]
    return _dedupe(kept)


def _is_heading(title: str) -> bool:
    """Заголовок раздела: «4 ЭЛЕКТРОСНАБЖЕНИЕ» или «4 Внутренние сети».
    Строки таблиц («12 Шахты лифтов - -») отсекаем по прочеркам и цифрам."""
    t = title.strip()
    if re.search(r"\s-(\s|$)|\d", t):
        return False
    letters = [ch for ch in t if ch.isalpha()]
    upper = sum(ch.isupper() for ch in letters) / max(1, len(letters))
    return upper > 0.7 or len(t.split()) <= 8


def _dedupe(clauses: list[Clause]) -> list[Clause]:
    """Номера в оглавлении дублируют пункты — оставляем самый длинный вариант."""
    best: dict[tuple[str, str], Clause] = {}
    for c in clauses:
        key = (c.source, c.id)
        if key not in best or len(c.text) > len(best[key].text):
            best[key] = c
    order = {id(c): i for i, c in enumerate(clauses)}
    return sorted(best.values(), key=lambda c: order[id(c)])
