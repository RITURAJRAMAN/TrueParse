import json

import pytest

from trueparse import ExportSpec
from trueparse.backends.glm import choose_page
from trueparse.ir import Document, Page, TextBlock
from trueparse.result import ParseResult

SOURCE = "Volatility political macroeconomic inflation spending liquidity sanctions compliance uncertainty customers delivery continuity outlook adverse international policies"


def observation(text, status="partial"):
    block = TextBlock(id="block", raw_text=text, bbox=(0, 0, 500, 100), source_word_indices=[0])
    page = Page(
        index=0,
        width=600,
        height=800,
        rotation=0,
        status=status,
        blocks=[block],
        content_blocks=[block],
    )
    return Document(
        source_sha256="a" * 64,
        page_count=1,
        selected_page_numbers=[1],
        status=status,
        manifest={},
        pages=[page],
    )


def test_whole_page_fallback_recovers_omission_without_changing_original():
    primary = observation("Technology innovation transformation software platforms")
    fallback = observation(SOURCE)
    chosen, evidence = choose_page(primary, fallback, fallback.pages[0])
    assert chosen is fallback and evidence["fallback_selected"]
    assert primary.pages[0].blocks[0].raw_text.startswith("Technology")
    assert evidence["primary_omissions"] and not evidence["fallback_omissions"]


def test_failed_or_less_complete_fallback_is_not_selected():
    primary = observation(SOURCE)
    failed = observation("", status="failed")
    assert choose_page(primary, failed, primary.pages[0])[0] is primary
    less_complete = observation("Technology innovation")
    assert choose_page(primary, less_complete, primary.pages[0])[0] is primary


def test_collection_exports_selected_graph_and_retains_alternative():
    primary, selected = observation("Missing content"), observation(SOURCE)
    root = selected.model_copy(
        update={
            "schema_version": "0.3.0",
            "provider_schema": "document_collection",
            "provider_document": {
                "pages": [
                    {
                        "page_number": 1,
                        "selected_document": selected.model_dump(mode="json"),
                        "alternatives": [primary.model_dump(mode="json")],
                    }
                ]
            },
        }
    )
    markdown = ParseResult(root).render(ExportSpec(format="markdown"))
    assert "Volatility" in markdown and "Missing content" not in markdown
    layout = json.loads(ParseResult(root).render())
    assert layout["provider_document"]["pages"][0]["alternatives"]
    root.provider_document["pages"][0]["selected_document"]["source_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="provenance"):
        ParseResult(root).render(ExportSpec(format="markdown"))


def test_preparation_fetches_only_primary_and_declared_fallback(monkeypatch, tmp_path):
    from trueparse.models import ModelManager

    calls = []

    def primary(root, **kwargs):
        calls.append(("glm", kwargs))
        return object()

    def fallback(root, **kwargs):
        calls.append(("docling", kwargs))
        return object()

    monkeypatch.setattr("trueparse.backends.glm.prepare_bundle", primary)
    monkeypatch.setattr("trueparse.backends.docling.prepare_bundle", fallback)
    profiles = ModelManager(tmp_path, device="cuda", offline=True).prepare("glmocr")
    assert set(profiles) == {"glmocr_pipeline", "docling"}
    assert calls == [
        ("glm", {"device": "cuda", "offline": True}),
        ("docling", {"device": "cpu", "offline": True}),
    ]


def test_document_level_provider_error_blocks_fallback():
    from trueparse.ir import Issue

    primary, fallback = observation("Incomplete"), observation(SOURCE)
    fallback.issues.append(Issue(code="UPSTREAM_PIPELINE_ERROR", message="Conversion error"))
    selected, evidence = choose_page(primary, fallback, fallback.pages[0])
    assert selected is primary
    assert evidence["fallback_errors"] == 1
