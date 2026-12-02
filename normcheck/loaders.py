"""Чтение входных документов: PDF, Markdown, TXT."""
from __future__ import annotations

from pathlib import Path


def load_text(path: str | Path) -> str:
    """Возвращает текст документа. Для PDF — постранично, с маркерами страниц."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Неподдерживаемый формат: {suffix} (нужен .pdf, .md или .txt)")


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(f"[стр. {i}]\n{text}")
    full = "\n".join(pages)
    if len(full.strip()) < 50 * max(1, len(reader.pages)) // 10:
        raise ValueError(
            f"{path.name}: в PDF почти нет текстового слоя — вероятно, это скан. "
            "Нужно сначала распознать его (OCR), например через ocrmypdf."
        )
    return full
