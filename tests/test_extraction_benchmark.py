import json

import pytest

from tools.benchmark_extraction import benchmark, compare


def test_native_reference_and_regression(tmp_path, pdf_bytes):
    source = tmp_path / "fixture.pdf"
    source.write_bytes(pdf_bytes)
    truth = {"1": "Revenue: (1,234.50) USD", "2": "Second page."}
    runs = benchmark(source, "native", None, tmp_path, truth)
    assert runs["first"]["text_hashes"] == runs["reused"]["text_hashes"]
    for run in runs.values():
        assert run["exact_matches"] == 2
        assert run["status"] == "complete"
    report = {
        "mode": "native",
        "pages": None,
        "config": {},
        "references": {},
        "documents": {"fixture": runs},
    }
    current = json.loads(json.dumps(report))
    changed = current["documents"]["fixture"]["reused"]
    changed["text_hashes"].pop("2")
    changed["status"] = "partial"
    changed["exact_matches"] = 1
    diff = compare(report, current)["fixture"]["reused"]
    assert diff["changed_pages"] == ["2"]
    assert diff["status_changed"]
    assert diff["exact_matches_delta"] == -1
    current["mode"] = "docling"
    with pytest.raises(ValueError, match="mode"):
        compare(report, current)
