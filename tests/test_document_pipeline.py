import json

import pytest
from pydantic import ValidationError

from trueparse import ExportSpec
from trueparse.backends.docling import BUNDLE_ID, prepare_bundle, remap_page_numbers
from trueparse.exceptions import BackendUnavailableError
from trueparse.ir import Document
from trueparse.result import ParseResult


def provider_document():
    return Document(
        schema_version="0.3.0",
        provider_schema="docling_document",
        provider_document={
            "body": {"children": [{"$ref": "#/tables/0"}]},
            "tables": [
                {
                    "data": {
                        "num_rows": 2,
                        "num_cols": 2,
                        "table_cells": [{"text": "merged", "col_span": 2}],
                    }
                }
            ],
        },
        source_sha256="a" * 64,
        page_count=1,
        selected_page_numbers=[1],
        status="partial",
        extraction_scope="upstream_document",
        reading_order="provider_defined",
        manifest={},
        pages=[],
    )


def test_provider_graph_roundtrips_without_flattening_or_optional_runtime():
    document = provider_document()
    serialized = ParseResult(document).render(ExportSpec(view="layout"))
    restored = Document.model_validate_json(serialized)
    assert restored.provider_document == document.provider_document
    assert json.loads(serialized)["provider_document"]["body"]["children"] == [
        {"$ref": "#/tables/0"}
    ]


def test_provider_contract_rejects_half_initialized_payload():
    value = provider_document().model_dump()
    value["provider_document"] = None
    with pytest.raises(ValidationError, match="together"):
        Document.model_validate(value)


def test_provider_page_mapping_preserves_references_and_original_numbers():
    payload = {
        "pages": {"1": {"page_no": 1}, "2": {"page_no": 2}},
        "texts": [{"self_ref": "#/texts/0", "prov": [{"page_no": 2, "bbox": {"l": 3}}]}],
    }
    remap_page_numbers(payload, {1: 55, 2: 181})
    assert payload["pages"] == {"55": {"page_no": 55}, "181": {"page_no": 181}}
    assert payload["texts"][0]["prov"][0]["page_no"] == 181
    assert payload["texts"][0]["self_ref"] == "#/texts/0"


def test_offline_docling_does_not_attempt_preparation(monkeypatch, tmp_path):
    monkeypatch.setattr("trueparse.backends.docling.require_docling", lambda: None)
    with pytest.raises(BackendUnavailableError, match="offline"):
        prepare_bundle(tmp_path, device="cpu", offline=True)
    assert not list(tmp_path.iterdir())


def test_prepared_bundle_checks_identity_and_bytes(monkeypatch, tmp_path):
    import hashlib

    from trueparse.backends.artifacts import ModelManifest
    from trueparse.backends.docling import ENGINE_VERSION

    monkeypatch.setattr("trueparse.backends.docling.require_docling", lambda: None)
    root = tmp_path / "docling" / ENGINE_VERSION
    root.mkdir(parents=True)
    (root / "model.bin").write_bytes(b"verified fixture")
    manifest = ModelManifest(
        model_id=BUNDLE_ID,
        revision="a" * 64,
        license="fixture",
        files=[{"path": "model.bin", "sha256": hashlib.sha256(b"verified fixture").hexdigest()}],
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    profile = prepare_bundle(tmp_path, device="cpu", offline=True)
    assert profile.inventory() == manifest
    (root / "model.bin").write_bytes(b"changed")
    with pytest.raises(BackendUnavailableError, match="checksum"):
        prepare_bundle(tmp_path, device="cpu", offline=True)
