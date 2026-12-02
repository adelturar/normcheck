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


def test_amended_clause_marker_and_table_rows():
    text = ("15 УСТРОЙСТВО СЕТЕЙ\n15.50 Розетки в сети аварийного освещения не допускаются.\n"
            "*15.51 В ванных комнатах розетки подключают через УЗО 30 мА.\n"
            "12 Шахты лифтов - -\n")
    c = split_clauses(text, source="X")
    assert [x.id for x in c] == ["15.50", "15.51"]
    assert c[1].section.startswith("15 УСТРОЙСТВО")


def test_bilingual_document_keeps_russian():
    text = ("4.1 Розеткалар еденнен 1 м биіктікте орнатылуы тиіс, қабырғаға бекітіледі.\n"
            "4.1 Розетки устанавливаются на высоте не более 1 м от пола.\n")
    c = split_clauses(text, source="X")
    assert len(c) == 1 and c[0].text.startswith("Розетки")
    assert split_clauses(text, source="X", language="kk")[0].text.startswith("Розеткалар")


def test_table_of_contents_lines_are_dropped():
    c = split_clauses("7.6 Требования к прокладке в трубах ........................ 12\n", source="X")
    assert c == []
