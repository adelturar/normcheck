"""Командная строка.

  python -m normcheck index  norms/*.pdf --out index/
  python -m normcheck check  project.pdf --index index/ --out report.md
  python -m normcheck eval   project.pdf --index index/ --labels labels.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import settings


def _source_name(path: Path) -> str:
    """«SN_RK_4.04-07-2019.pdf» → «SN RK 4.04-07-2019»."""
    return path.stem.replace("_", " ")


def cmd_index(args) -> None:
    from .embeddings import make_embedder
    from .index import NormIndex
    from .loaders import load_text
    from .norms import split_clauses

    clauses = []
    for p in map(Path, args.norms):
        found = split_clauses(load_text(p), source=_source_name(p))
        print(f"  {p.name}: {len(found)} пунктов")
        clauses += found
    embedder = make_embedder(offline=args.offline)
    index = NormIndex.build(clauses, embedder)
    index.save(args.out)
    print(f"Индекс: {len(clauses)} пунктов, эмбеддер {embedder.name} → {args.out}")


def _run_check(args):
    from .checker import check_document
    from .extract import extract_claims
    from .index import NormIndex
    from .llm import make_llm
    from .loaders import load_text

    index = NormIndex.load(args.index)
    llm = None if args.offline else make_llm()
    if llm is None:
        print("⚠️  GEMINI_API_KEY не задан или включён --offline: только поиск, без вердиктов.")
    claims = extract_claims(load_text(args.project), llm)
    print(f"Найдено проектных решений: {len(claims)}")
    findings = check_document(claims, index, llm, k=args.k,
                              progress=lambda i, n: print(f"\r  проверено {i}/{n}", end=""))
    print()
    return index, findings


def cmd_check(args) -> None:
    from .report import to_json, to_markdown

    index, findings = _run_check(args)
    norms = sorted({c.source for c in index.clauses})
    out = Path(args.out)
    out.write_text(to_markdown(findings, Path(args.project).stem, norms), encoding="utf-8")
    out.with_suffix(".json").write_text(to_json(findings), encoding="utf-8")
    n_viol = sum(f.verdict == "violation" for f in findings)
    print(f"Нарушений: {n_viol}. Отчёт: {out} (+ {out.with_suffix('.json').name})")


def cmd_eval(args) -> None:
    from .evaluate import detection_metrics, load_labels, retrieval_recall
    from .index import NormIndex

    labels = load_labels(args.labels)
    index = NormIndex.load(args.index)
    result = {"embedder": index.embedder.name}
    for k in sorted({1, args.k}):
        result[f"retrieval@{k}"] = retrieval_recall(index, labels, k)
        print(f"Retrieval Recall@{k}: {result[f'retrieval@{k}']['recall_at_k']:.0%}")

    def save():
        if args.out:
            Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")

    save()  # метрики поиска сохраняются, даже если LLM-часть упадёт
    if args.retrieval_only:
        return
    _, findings = _run_check(args)
    if any(f.verdict != "needs_review" for f in findings):
        d = result["detection"] = detection_metrics(findings, labels)
        print(f"Нарушения — precision {d['precision']:.0%}, recall {d['recall']:.0%}, "
              f"F1 {d['f1']:.2f}, верный пункт {d['clause_accuracy']:.0%}")
        save()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="normcheck", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="построить индекс норм")
    pi.add_argument("norms", nargs="+", help="PDF/MD/TXT файлы норм")
    pi.add_argument("--out", default="index")
    pi.add_argument("--offline", action="store_true", help="TF-IDF вместо Gemini")
    pi.set_defaults(func=cmd_index)

    for name, func, help_ in [("check", cmd_check, "проверить проект"),
                              ("eval", cmd_eval, "оценить качество на разметке")]:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("project", help="проектный документ (PDF/MD/TXT)")
        sp.add_argument("--index", default="index")
        sp.add_argument("--k", type=int, default=settings.top_k)
        sp.add_argument("--offline", action="store_true", help="без LLM")
        sp.set_defaults(func=func)
    sub.choices["check"].add_argument("--out", default="report.md")
    sub.choices["eval"].add_argument("--labels", required=True)
    sub.choices["eval"].add_argument("--out", default="")
    sub.choices["eval"].add_argument("--retrieval-only", action="store_true")

    args = p.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, RuntimeError, FileNotFoundError) as err:
        sys.exit(f"Ошибка: {err}")


if __name__ == "__main__":
    main()
