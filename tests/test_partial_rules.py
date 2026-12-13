from trueparse.reconstruction.partial_rules import partial_rule_grids


def test_partial_rules_require_occupied_cells_and_physical_separators():
    # Four rows, three columns: independent of the two-column real-world example.
    words = [
        {"x0": x, "x1": x + 12, "top": y, "bottom": y + 6}
        for y in (11, 24, 44, 64)
        for x in (23, 77, 131)
    ]
    edges = [
        {"orientation": "h", "top": y, "x0": x, "x1": x + 50}
        for y in (40, 60)
        for x in (20, 74, 128)
    ]
    ends = [{"orientation": "h", "top": y, "x0": 20, "x1": 70} for y in (20, 80)]
    grids = list(partial_rule_grids(ends + edges, words))
    assert len(grids) == 1 and len(grids[0].cells) == 12
    assert not list(partial_rule_grids([], words))
    assert not list(partial_rule_grids(ends + edges, words[:-1]))
    assert not list(
        partial_rule_grids(ends + edges, words + [{"x0": 50, "x1": 100, "top": 30, "bottom": 36}])
    )


def test_public_parser_preserves_ruled_and_partially_ruled_tables_on_same_page():
    from io import BytesIO

    from reportlab.pdfgen.canvas import Canvas

    from trueparse import Parser

    data = BytesIO()
    canvas = Canvas(data, pagesize=(300, 300))
    for y in (250, 270, 290):
        canvas.line(20, y, 140, y)
    for x in (20, 80, 140):
        canvas.line(x, 250, x, 290)
    canvas.setFont("Helvetica", 8)
    for y in (255, 275):
        for x in (24, 84):
            canvas.drawString(x, y, "Grid")
    for y in (150, 110):
        canvas.line(20, y, 70, y)
    for x in (20, 74):
        canvas.line(x, 130, x + 50, 130)
        for y in (153, 135, 115):
            canvas.drawString(x + 3, y, "Label")
    canvas.save()
    with Parser() as parser:
        tables = parser.parse(data.getvalue()).document.pages[0].tables
    assert sorted((t.row_count, t.column_count) for t in tables) == [(2, 2), (3, 2)]
    assert set(tables[0].source_word_indices).isdisjoint(tables[1].source_word_indices)
