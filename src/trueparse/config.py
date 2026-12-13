from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ParseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_file_bytes: int = Field(default=32 * 1024 * 1024, ge=1, le=1024 * 1024 * 1024)
    max_pages: int = Field(default=500, ge=1, le=10000)
    errors: Literal["continue", "strict"] = "continue"
    tables: Literal["off", "ruled"] = "ruled"
    table_headers: Literal["off", "conservative"] = "conservative"
    vision_mode: Literal["auto", "always"] = "auto"
    vision_max_tokens: int = Field(default=2048, ge=32, le=16384)
    vision_region_timeout: int = Field(default=120, ge=1, le=600)
    render_max_pixels: int = Field(default=8_000_000, ge=10000, le=16_000_000)
    image_assets: Literal["off", "metadata", "embedded"] = "metadata"

    def validate_for_mode(self, mode):
        if (
            self.vision_mode != "auto"
            or self.vision_max_tokens != 2048
            or self.vision_region_timeout != 120
        ):
            raise ValueError(
                "Legacy region-recognizer options do not apply to current parsing modes."
            )
        if mode in {"glmocr", "paddleocr"} and self.tables == "off":
            raise ValueError(
                f"{mode} cannot disable table recognition; use native or docling instead."
            )


class ExportSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["json", "markdown"] = "json"
    view: Literal["layout", "structured", "text"] | None = None

    @model_validator(mode="after")
    def validate_view(self):
        if self.format != "json" and self.view is not None:
            raise ValueError("view applies only to JSON output")
        return self
