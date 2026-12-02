from normcheck.norms import split_clauses

PDF_LIKE = """[стр. 3]
4 Внутренние электрические сети
4.1 Сечение медных жил проводников розеточной
сети должно быть не менее 2,5 мм².
4.2 Применение алюмини-
евых проводов не допускается в квартирах.
[стр. 4]
5 Электроустановочные устройства
5.1 Розетки устанавливают на высоте не более 1 м от пола.
"""


def test_clauses_are_split_by_numbering():
    clauses = split_clauses(PDF_LIKE, source="СН РК X")
    assert [c.id for c in clauses] == ["4.1", "4.2", "5.1"]


def test_line_breaks_and_hyphens_are_joined():
    c = split_clauses(PDF_LIKE, source="СН РК X")
    assert c[0].text.endswith("не менее 2,5 мм².")
    assert "алюминиевых" in c[1].text


def test_section_and_page_are_tracked():
    c = split_clauses(PDF_LIKE, source="СН РК X")
    assert c[0].section.startswith("4 Внутренние")
    assert c[2].section.startswith("5 Электроустановочные")
    assert (c[0].page, c[2].page) == (3, 4)
    assert c[2].ref == "СН РК X, п. 5.1"


def test_table_of_contents_duplicates_are_removed():
    text = "4.1 Общие требования\n" + PDF_LIKE
    ids = [c.id for c in split_clauses(text, source="X")]
    assert ids.count("4.1") == 1


def test_demo_file(demo_dir):
    from normcheck.loaders import load_text

    clauses = split_clauses(load_text(demo_dir / "norms_demo.md"), source="Demo")
    assert len(clauses) == 20
