import json

import pytest
from PIL import Image

from tools.review_outputs import append_document
from trueparse import ExportSpec
from trueparse.backends.paddle_codec import decode_image, encode_image, omit_image_data
from trueparse.ir import Document, Issue, Page
from trueparse.result import ParseResult


def document(number):
    return Document(
        schema_version="0.3.0",
        provider_schema="paddleocr_vl",
        provider_document={
            "pages": [
                {
                    "page_number": number,
                    "document": {
                        "result": {
                            "model_settings": {},
                            "parsing_res_list": [
                                {"block_label": "text", "block_content": f"Page {number}"}
                            ],
                        }
                    },
                }
            ]
        },
        source_sha256="a" * 64,
        page_count=200,
        selected_page_numbers=[number],
        status="partial",
        manifest={},
        pages=[Page(index=number - 1, width=10, height=10, rotation=0)],
    )


def test_saved_paddle_graph_can_export_json_without_loading_models():
    result = ParseResult(document(55))
    result.document.pages[0].issues.append(
        Issue(code="MODEL_COVERAGE_UNVERIFIED", message="Check page", page_index=54)
    )
    layout = json.loads(result.render(ExportSpec(view="layout")))
    structured = json.loads(result.render(ExportSpec(view="structured")))
    text = json.loads(result.render(ExportSpec(view="text")))
    assert layout["provider_document"] == structured["document"]
    for output in (layout, structured, text):
        assert output["schema_version"] == "0.4.0"
        assert output["pages"][0]["issues"][0]["severity"] == "error"
    assert text["pages"][0]["text"] == "Page 55"


def test_checkpoint_append_retains_every_provider_page():
    first, second = document(55), document(69)
    result = append_document(first, second)
    assert [p["page_number"] for p in result.provider_document["pages"]] == [55, 69]
    assert [p.index for p in result.pages] == [54, 68]
    with pytest.raises(ValueError, match="duplicate"):
        append_document(result, document(55))


def test_embedded_image_roundtrip_and_metadata_omission():
    with Image.new("RGB", (3, 2), (12, 34, 56)) as image:
        encoded = encode_image({"path": "figure.png", "img": image})
    decoded = decode_image(encoded)
    try:
        assert decoded["img"].getpixel((0, 0)) == (12, 34, 56)
    finally:
        decoded["img"].close()
    snapshot = {"block_assets": [{"image": encoded}], "images_in_doc": []}
    metadata = omit_image_data(snapshot)
    assert decode_image(metadata["block_assets"][0]["image"]) is None
    assert encoded["data_uri"].startswith("data:image/png;base64,")
    with pytest.raises(ValueError, match="embedded PNG"):
        decode_image({"path": "file", "data_uri": "file:///private.png"})


@pytest.mark.parametrize(
    ("device", "native_bf16", "expected"),
    [("cpu", False, "float32"), ("cuda", False, "float16"), ("cuda", True, "bfloat16")],
)
def test_pipeline_preserves_margins_and_uses_native_precision(
    monkeypatch, tmp_path, device, native_bf16, expected
):
    import sys
    from types import SimpleNamespace

    from trueparse.backends import paddle

    settings = {}

    def create(**kwargs):
        settings.update(kwargs)
        return SimpleNamespace(
            paddlex_pipeline=SimpleNamespace(_pipeline=SimpleNamespace(layout_det_model=object()))
        )

    monkeypatch.setattr(paddle, "require_sdk", lambda: None)
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCRVL=create))
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference",
        SimpleNamespace(load_pipeline_config=lambda name: {"SubModules": {"VLRecognition": {}}}),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_bf16_supported=lambda *, including_emulation: native_bf16,
            )
        ),
    )
    paddle.PaddleRuntime(SimpleNamespace(device=device, root=tmp_path))
    assert settings["markdown_ignore_labels"] == []
    assert (
        settings["paddlex_config"]["SubModules"]["VLRecognition"]["engine_config"]["dtype"]
        == expected
    )
