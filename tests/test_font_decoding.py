"""Verify font evidence, ambiguity refusal and the decoder boundary."""

from io import BytesIO
from types import SimpleNamespace

import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from pdfminer.pdffont import PDFUnicodeNotDefined
from pdfminer.pdfinterp import PDFResourceManager
from pdfminer.pdftypes import PDFStream
from pdfminer.psparser import LIT

from trueparse.backends.font_decoding import EmbeddedFontManager, glyph_signature


def program(codes, *, width=600, outline_width=400):
    builder = FontBuilder(1000, isTTF=True)
    builder.setupGlyphOrder([".notdef", "letter"])
    builder.setupCharacterMap({code: "letter" for code in codes})
    blank = TTGlyphPen(None).glyph()
    pen = TTGlyphPen(None)
    pen.moveTo((0, 0))
    pen.lineTo((outline_width, 0))
    pen.lineTo((0, 700))
    pen.closePath()
    builder.setupGlyf({".notdef": blank, "letter": pen.glyph()})
    builder.setupHorizontalMetrics({".notdef": (600, 0), "letter": (width, 0)})
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    builder.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
    builder.setupPost()
    output = BytesIO()
    builder.save(output)
    return PDFStream({}, output.getvalue())


def setup_manager(donors):
    manager = EmbeddedFontManager()
    source = program([])
    descriptor = {"FontName": LIT("Test"), "FontFile2": source}
    manager._donors["Test"] = {id(donor): donor for donor in donors}
    return manager, descriptor


def test_matching_embedded_glyph_recovers_unicode():
    manager, descriptor = setup_manager([program([ord("F")])])
    try:
        evidence = manager._recover(descriptor, 1)
        assert evidence["unicode"] == "F"
        assert len(evidence["glyph_sha256"]) == 64
        assert evidence["source_font_sha256"] != evidence["donor_font_sha256"]
        assert manager._recover(descriptor, 10) is None
    finally:
        manager.close()


@pytest.mark.parametrize("options", [{"width": 601}, {"outline_width": 401}])
def test_name_and_glyph_id_without_identical_metrics_and_outline_are_insufficient(options):
    manager, descriptor = setup_manager([program([ord("F")], **options)])
    try:
        assert manager._recover(descriptor, 1) is None
    finally:
        manager.close()


def test_conflicting_donors_are_not_guessed():
    manager, descriptor = setup_manager([program([ord("F")]), program([ord("Y")])])
    try:
        assert manager._recover(descriptor, 1) is None
    finally:
        manager.close()


def test_composite_signature_includes_referenced_outlines():
    from fontTools.ttLib import TTFont

    with (
        TTFont(BytesIO(program([70]).get_data())) as first,
        TTFont(BytesIO(program([70]).get_data())) as second,
    ):
        second["glyf"]["letter"].coordinates[0] = (10, 0)
        for font in (first, second):
            pen = TTGlyphPen(font.getGlyphSet())
            pen.addComponent("letter", (1, 0, 0, 1, 0, 0))
            font["glyf"][".notdef"] = pen.glyph()
        assert first["glyf"][".notdef"].compile(first["glyf"]) == second["glyf"][".notdef"].compile(
            second["glyf"]
        )
        assert glyph_signature(first, ".notdef") != glyph_signature(second, ".notdef")


def test_space_aliases_share_a_word_boundary():
    manager, descriptor = setup_manager([program([32, 160])])
    try:
        assert manager._recover(descriptor, 1)["unicode"] == " "
    finally:
        manager.close()


def test_existing_unicode_wins_and_unsupported_cid_mapping_is_not_wrapped(monkeypatch):
    manager, descriptor = setup_manager([program([ord("F")])])

    def original(cid):
        if cid == 1:
            return "X"
        raise PDFUnicodeNotDefined("Test", cid)

    font = SimpleNamespace(to_unichr=original)
    monkeypatch.setattr(PDFResourceManager, "get_font", lambda *args: font)
    spec = {
        "Subtype": LIT("CIDFontType2"),
        "Encoding": LIT("Identity-H"),
        "CIDToGIDMap": LIT("Identity"),
        "FontDescriptor": descriptor,
    }
    try:
        decoded = manager.get_font(1, spec)
        assert decoded.to_unichr(1) == "X"
        with pytest.raises(PDFUnicodeNotDefined):
            decoded.to_unichr(99)
        assert not manager.recoveries
        other = SimpleNamespace(to_unichr=original)
        monkeypatch.setattr(PDFResourceManager, "get_font", lambda *args: other)
        spec["CIDToGIDMap"] = PDFStream({}, b"\x00\x02")
        assert manager.get_font(2, spec).to_unichr is original
    finally:
        manager.close()


def test_missing_unicode_recovers_at_decoder_and_records_page(monkeypatch):
    manager, descriptor = setup_manager([program([ord("F")])])

    def missing(cid):
        raise PDFUnicodeNotDefined("Test", cid)

    font = SimpleNamespace(to_unichr=missing)
    monkeypatch.setattr(PDFResourceManager, "get_font", lambda *args: font)
    manager.page_number = 7
    try:
        decoded = manager.get_font(
            1,
            {
                "Subtype": LIT("CIDFontType2"),
                "Encoding": LIT("Identity-H"),
                "CIDToGIDMap": LIT("Identity"),
                "FontDescriptor": descriptor,
            },
        )
        assert decoded.to_unichr(1) == "F"
        assert list(manager.recoveries.values())[0]["page_number"] == 7
    finally:
        manager.close()


def test_real_pdf_missing_unicode_is_recovered_before_word_extraction():
    import json

    from trueparse import ExportSpec, Parser
    from trueparse.ir import Document
    from trueparse.result import ParseResult

    def stream(data):
        return f"<< /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"

    descriptor = (
        b"<< /Type /FontDescriptor /FontName /Test /Flags 32 /FontBBox [0 0 600 800] "
        b"/ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 "
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R /Donor 8 0 R >> >> /Contents 11 0 R >>",
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Test /Encoding /Identity-H "
        b"/DescendantFonts [5 0 R] >>",
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Test /CIDToGIDMap /Identity "
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
        b"/FontDescriptor 6 0 R /W [1 [600]] >>",
        descriptor + b"7 0 R >>",
        stream(program([]).get_data()),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /Test /Encoding /WinAnsiEncoding "
        b"/FontDescriptor 9 0 R /FirstChar 70 /LastChar 70 /Widths [600] >>",
        descriptor + b"10 0 R >>",
        stream(program([70]).get_data()),
        stream(b"BT /F1 12 Tf 72 720 Td <0001> Tj ET"),
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    )
    with Parser() as parser:
        result = parser.parse(bytes(pdf))
    assert [word.text for word in result.document.pages[0].words] == ["F"]
    evidence = json.loads(result.document.manifest["font_recoveries"])
    assert evidence[0]["unicode"] == "F" and evidence[0]["page_number"] == 1
    restored = Document.model_validate_json(result.render(ExportSpec(view="layout")))
    assert ParseResult(restored).render(ExportSpec(format="markdown")) == result.render(
        ExportSpec(format="markdown")
    )
