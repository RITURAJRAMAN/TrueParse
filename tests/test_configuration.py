import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from trueparse import ParseConfig
from trueparse.config import LEGACY_DEFAULTS, upgrade_saved_options
from trueparse.server import create_app


def test_legacy_defaults_only_accepted_when_reading_saved_config():
    original = {**LEGACY_DEFAULTS, "tables": "off"}
    with pytest.raises(ValidationError):
        ParseConfig.model_validate(original)
    assert ParseConfig.model_validate(upgrade_saved_options(original)) == ParseConfig(tables="off")
    with pytest.raises(ValidationError):
        ParseConfig.model_validate(upgrade_saved_options({"vision_mode": "always"}))
    assert not set(LEGACY_DEFAULTS).intersection(ParseConfig.model_fields)


def test_ocr_config_defaults():
    cfg = ParseConfig()
    assert cfg.render_max_pixels == 4_000_000
    assert cfg.ocr_engine == "auto"
    assert cfg.ocr_dpi == 150
    assert cfg.ocr_workers == 0
    assert cfg.force_ocr is False


def test_http_schema_and_config_match_sdk(tmp_path, pdf_bytes):
    app = create_app(tmp_path, start_worker=False)
    with TestClient(app) as client:
        caps = client.get("/v1/capabilities").json()
        assert caps["ir_version"] == "0.4.0"
        assert caps["mode_schemas"] == {"native": "0.4.0"}
        for options in (LEGACY_DEFAULTS, {"max_pages": ParseConfig().max_pages + 1}):
            response = client.post(
                "/v1/jobs",
                files={"file": ("report.pdf", pdf_bytes)},
                data={"options": json.dumps(options)},
            )
            assert response.status_code == 422
