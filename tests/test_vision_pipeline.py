import json

import pytest

from trueparse import ExportSpec, ParseConfig, Parser
from trueparse.backends.visual import VisionBackend
from trueparse.exceptions import PartialResultError
from trueparse.reconstruction.vision_tables import reconstruct_vision_table


def test_vision_preserves_all_failed_status(monkeypatch, pdf_bytes):
    from trueparse.backends.native import NativeBackend

    original = NativeBackend.parse

    def failed(self, source, **kwargs):
        result = original(self, source, **kwargs)
        for page in result.document.pages:
            page.status = "failed"
        result.document.status = "failed"
        return result

    def unavailable(*args):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(NativeBackend, "parse", failed)
    monkeypatch.setattr("trueparse.backends.visual.DocLayoutDetector", unavailable)
    result = VisionBackend(ParseConfig(), None).parse(pdf_bytes)
    assert result.document.status == "failed"


def table(response):
    return reconstruct_vision_table(response, region_id="p0:region0", bbox=(0, 0, 100, 100))


def test_model_table_preserves_spans_entities_and_no_invented_coordinates():
    result = table(
        '<table><tr><th rowspan="2">A &amp; B</th><td>10</td></tr>'
        "<tr><td><b>20</b><br>USD</td></tr></table>"
    )
    assert (result.row_count, result.column_count) == (2, 2)
    assert result.cells[0].row_span == 2
    assert [c.raw_text for c in result.cells] == ["A & B", "10", "20\nUSD"]
    assert all(c.bbox is None and not c.source_word_indices for c in result.cells)
    assert result.header_status == "not_inferred"


@pytest.mark.parametrize(
    "response",
    [
        "<table><tr><td>1</td><td>2</td></tr><tr><td>3</td></tr></table>",
        '<table><tr><td rowspan="501">x</td></tr></table>',
        "<table><tr><td>x",
        "<table><tr><td><table></table></td></tr></table>",
        "<table><tr><td><script>alert(1)</script></td></tr></table>",
        "<table></table>",
        '<table><tr><td rowspan="2">x</td></tr></table>',
        "<table><tr><td>1</td></tr></table><table><tr><td>2</td></tr></table>",
    ],
)
def test_invalid_model_tables_abstain(response):
    with pytest.raises(ValueError):
        table(response)


def test_model_load_failure_retains_native_evidence(monkeypatch, pdf_bytes):
    def unavailable(*args):
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr("trueparse.backends.visual.DocLayoutDetector", unavailable)
    expected = Parser().parse(pdf_bytes)
    result = VisionBackend(ParseConfig(), None).parse(pdf_bytes)
    assert result.document.pages[0].words == expected.document.pages[0].words
    assert result.document.status == "partial"
    assert result.document.pages[0].issues[-1].code == "LAYOUT_MODEL_FAILED"
    with pytest.raises(PartialResultError):
        VisionBackend(ParseConfig(errors="strict"), None).parse(pdf_bytes)


def test_detector_failure_uses_full_page_and_preserves_native_alternative(monkeypatch, pdf_bytes):
    class Detector:
        def __init__(self, *args):
            pass

        def detect(self, image):
            raise RuntimeError("detector failed")

        def close(self):
            pass

    monkeypatch.setattr("trueparse.backends.visual.DocLayoutDetector", Detector)
    result = VisionBackend(ParseConfig(), None).parse(pdf_bytes)
    page = result.document.pages[0]
    assert "LAYOUT_DETECTION_FAILED" in {i.code for i in page.issues}
    assert not page.visual_elements
    assert page.words
    rendered = json.loads(result.render(ExportSpec(format="json", view="text")))
    assert "alternative recognition" not in rendered["pages"][0]["text"]
