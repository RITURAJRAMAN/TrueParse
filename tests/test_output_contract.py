import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from trueparse import ExportSpec, Parser


@pytest.mark.parametrize("format", ["text", "txt", "csv", "html", "xml"])
def test_only_markdown_and_json_formats_are_accepted(format):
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


def test_cli_rejects_plain_text():
    result = subprocess.run(
        [sys.executable, "-m", "trueparse", "parse", "unused.pdf", "--format", "text"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "invalid choice" in result.stderr
