from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .exceptions import InputError
from .limits import DEFAULT_FILE_BYTES, DEFAULT_PAGES
from .presets import Mode, validate_mode

# Only used to read pre-0.4 artifacts and reproduce existing submission hashes.
LEGACY_DEFAULTS = {"vision_mode": "auto", "vision_max_tokens": 2048, "vision_region_timeout": 120}
DEFAULT_AUTO_OCR_MAX_PAGES = 8


def upgrade_saved_options(options: dict) -> dict:
    if not isinstance(options, dict):
        raise ValueError("Expected a configuration object")
    return {
        key: value
        for key, value in options.items()
        if key not in LEGACY_DEFAULTS or value != LEGACY_DEFAULTS[key]
    }


class ParseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_file_bytes: int = Field(default=DEFAULT_FILE_BYTES, ge=1, le=1024 * 1024 * 1024)
    max_pages: int = Field(default=DEFAULT_PAGES, ge=1, le=10000)
    errors: Literal["continue", "strict"] = "continue"
    tables: Literal["off", "ruled", "auto"] = "ruled"
    table_headers: Literal["off", "conservative"] = "conservative"
    render_max_pixels: int = Field(default=8_000_000, ge=10000, le=16_000_000)
    image_assets: Literal["off", "metadata", "embedded"] = "metadata"
    auto_ocr_max_pages: int = Field(default=DEFAULT_AUTO_OCR_MAX_PAGES, ge=0, le=100)
    docling_language: Literal["en", "ch"] = "en"

    def validate_for_mode(self, mode: Mode) -> None:
        validate_mode(mode)
        if mode in {"glmocr", "paddleocr"} and self.tables == "off":
            raise InputError(
                f"{mode} cannot disable table recognition; use native or docling instead."
            )


EXPORT_MEDIA_TYPES = {
    "json": "application/json",
    "markdown": "text/markdown",
    "text": "text/plain",
    "csv": "text/csv",
    "html": "text/html",
    "jsonl": "application/x-ndjson",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}
ExportFormat = Literal["json", "markdown", "text", "csv", "html", "jsonl", "xlsx"]


class ExportSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format: ExportFormat = "json"
    view: Literal["layout", "structured", "text"] | None = None
    include_repeated_margins: bool = True
    table_id: str | None = None

    @model_validator(mode="after")
    def validate_view(self):
        if self.format != "json" and self.view is not None:
            raise ValueError("view applies only to JSON output")
        if self.table_id is not None and self.format not in {"csv", "xlsx"}:
            raise ValueError("table_id applies only to CSV or XLSX")
        if not self.include_repeated_margins and (
            self.format in {"csv", "xlsx"} or (self.format == "json" and self.view != "text")
        ):
            raise ValueError("Repeated margin filtering requires a text export")
        return self
