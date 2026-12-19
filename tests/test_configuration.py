import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from trueparse import ParseConfig
from trueparse.config import LEGACY_DEFAULTS, upgrade_saved_options
from trueparse.exceptions import InputError
from trueparse.jobs import JobStore
from trueparse.server import create_app


def test_legacy_defaults_only_accepted_when_reading_saved_config():
    original = {**LEGACY_DEFAULTS, "tables": "off"}
    with pytest.raises(ValidationError):
        ParseConfig.model_validate(original)
    assert ParseConfig.model_validate(upgrade_saved_options(original)) == ParseConfig(tables="off")
    with pytest.raises(ValidationError):
        ParseConfig.model_validate(upgrade_saved_options({"vision_mode": "always"}))
    assert not set(LEGACY_DEFAULTS).intersection(ParseConfig.model_fields)


@pytest.mark.parametrize("mode", ["glmocr", "paddleocr"])
def test_incompatible_options_rejected_before_storage(tmp_path, pdf_bytes, mode):
    config = ParseConfig(tables="off")
    store = JobStore(tmp_path, enabled_modes=[mode])
    with pytest.raises(InputError, match="cannot disable table"):
        store.submit([("report.pdf", pdf_bytes)], config, mode=mode)
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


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
