import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from trueparse import ExportSpec, Parser


def test_markdown_preserves_literals_without_creating_markup():
    from trueparse.exporters import escape_markdown

    assert escape_markdown("R&D $61.5 Non-GAAP") == "R&D $61.5 Non-GAAP"
    assert escape_markdown("&copy; <script>") == "&amp;copy; &lt;script\\>"
    assert escape_markdown("1. item\n- item") == "1\\. item\n\\- item"


@pytest.mark.parametrize("format", ["txt", "xml"])
def test_unknown_formats_are_rejected(format):
    with pytest.raises(ValidationError):
        ExportSpec(format=format)


def test_json_views_preserve_status_and_content(pdf_bytes):
    result = Parser().parse(pdf_bytes)
    layout = json.loads(result.render(ExportSpec(view="layout")))
    structured = json.loads(result.render(ExportSpec(view="structured")))
    text = json.loads(result.render(ExportSpec(view="text")))
    assert layout == json.loads(result.render())
    assert (
        structured["pages"][0]["elements"][0]["text"] == layout["pages"][0]["blocks"][0]["raw_text"]
    )
    assert "Revenue" in text["pages"][0]["text"]
    for view in (structured, text):
        assert view["source_sha256"] == layout["source_sha256"]
        assert view["status"] == layout["status"]
        assert "words" not in view["pages"][0]
    assert "geometry" in text["omissions"]
    assert "geometry" not in structured["omissions"]
    assert structured["pages"][0]["width"] == layout["pages"][0]["width"]


def test_markdown_cannot_accept_json_view():
    with pytest.raises(ValidationError):
        ExportSpec(format="markdown", view="layout")


def test_cli_writes_plain_text(tmp_path, pdf_bytes):
    source = tmp_path / "source.pdf"
    source.write_bytes(pdf_bytes)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "trueparse",
            "parse",
            str(source),
            "--format",
            "text",
            "--output",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "Revenue" in (tmp_path / "0001-source.txt").read_text(encoding="utf-8")
