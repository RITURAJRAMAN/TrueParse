"""Shared OCR recognizer protocol and typed in-memory page/block payloads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

from ..ir import Issue


@dataclass(frozen=True)
class PageImage:
    """Rendered PDF page passed directly as an RGB uint8 array (no PNG/base64 round-trip)."""

    page_number: int
    page_index: int
    width_points: float
    height_points: float
    rotation: int
    render_scale: float
    rgb: np.ndarray


@dataclass(frozen=True)
class OCRBlock:
    """Single recognized layout region on a page."""

    id: str
    index: int
    label: str
    bbox_pixels: tuple[float, float, float, float]
    bbox_points: tuple[float, float, float, float]
    confidence: float
    content_markdown: str
    content_text: str
    content_html: str | None = None
    quad_points: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class OCRPageResult:
    """Recognition result for a single page."""

    page_number: int
    blocks: list[OCRBlock] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    engine_name: str = ""
    elapsed_seconds: float = 0.0


class Recognizer(Protocol):
    """Hardware-matched batched OCR recognizer contract."""

    def parse_pages(self, pages: list[PageImage]) -> list[OCRPageResult]: ...

    def close(self) -> None: ...
