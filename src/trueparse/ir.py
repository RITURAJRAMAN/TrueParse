from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .issues import IssueSeverity, issue_severity

SCHEMA_VERSION = "0.4.0"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Issue(Record):
    code: str
    message: str
    page_index: int | None = None
    severity: IssueSeverity = Field(
        default_factory=lambda data: issue_severity(data.get("code", ""))
    )


class ExtractionCoverage(Record):
    scope: str
    requested_pages: list[int]
    complete_pages: list[int]
    partial_pages: list[int]
    failed_pages: list[int]
    missing_pages: list[int]


class ProcessingStatistics(Record):
    issue_counts: dict[IssueSeverity, int]
    parse_seconds: float | None = Field(default=None, ge=0)


class BackendProvenance(Record):
    source_sha256: str
    provider_schema: str | None
    manifest: dict[str, str]


class TextSpan(Record):
    text: str
    bold: bool = False
    italic: bool = False
    source_word_indices: list[int] = Field(default_factory=list)


class TextBlock(Record):
    id: str
    type: Literal["text"] = "text"
    role: Literal[
        "line",
        "paragraph",
        "heading",
        "list_item",
        "caption",
        "page_number",
        "page_header",
        "page_footer",
        "footnote",
    ] = "line"
    heading_level: int | None = Field(default=None, ge=1, le=6)
    repeated_margin: Literal["header", "footer"] | None = None
    source_block_ids: list[str] = Field(default_factory=list)
    spans: list[TextSpan] = Field(default_factory=list)
    raw_text: str
    normalized_text: str | None = None
    normalizations: list["NumericJoin | GlyphJoin"] = Field(default_factory=list)
    bbox: tuple[float, float, float, float]
    source_word_indices: list[int]
    method: Literal["native_pdfplumber"] = "native_pdfplumber"

    @property
    def display_text(self) -> str:
        return self.normalized_text if self.normalized_text is not None else self.raw_text


class NormalizationEdit(Record):
    source_word_indices: list[int]
    raw_text: str
    normalized_text: str
    font_name: str
    font_size: float
    observed_advance: float


class NumericJoin(NormalizationEdit):
    kind: Literal["zero_width_digit_join"]
    inferred_digit_width: float


class GlyphJoin(NormalizationEdit):
    kind: Literal["zero_width_letter_join"]
    inferred_letter_width: float
    width_source: Literal["observed_repetition", "embedded_font"] = "observed_repetition"


class Word(Record):
    index: int
    text: str
    bbox: tuple[float, float, float, float]
    font_name: str | None = None
    font_size: float | None = None
    crop_visibility: Literal["inside", "outside", "clipped"] | None = None


class TableCell(Record):
    id: str
    row: int = Field(ge=0)
    column: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)
    bbox: tuple[float, float, float, float] | None
    raw_text: str
    normalized_text: str | None = None
    normalizations: list[NumericJoin | GlyphJoin] = Field(default_factory=list)
    source_word_indices: list[int]
    role: Literal["unknown", "column_header", "row_header", "data"] = "unknown"
    column_header_ids: list[str] = Field(default_factory=list)
    row_header_ids: list[str] = Field(default_factory=list)

    @property
    def display_text(self) -> str:
        return self.normalized_text if self.normalized_text is not None else self.raw_text


class HeaderInference(Record):
    rule: Literal["bold_numeric_columns_v1"] = "bold_numeric_columns_v1"
    source_word_indices: list[int]
    font_names: list[str]
    signals: list[str]


class Table(Record):
    id: str
    type: Literal["table"] = "table"
    bbox: tuple[float, float, float, float]
    row_count: int = Field(ge=1, le=500)
    column_count: int = Field(ge=1, le=100)
    cells: list[TableCell]
    source_word_indices: list[int]
    source_block_ids: list[str] = Field(default_factory=list)
    method: Literal["pdfplumber_ruled", "geometric_borderless", "vision_table"] = "pdfplumber_ruled"
    source_region_id: str | None = None
    continues_table_id: str | None = None
    header_status: Literal["not_inferred", "heuristic"] = "not_inferred"
    header_rows: list[int] = Field(default_factory=list)
    header_evidence: HeaderInference | None = None

    @model_validator(mode="after")
    def validate_grid(self):
        if self.row_count * self.column_count > 10000:
            raise ValueError("Table exceeds grid budget")
        occupied = set()
        for cell in self.cells:
            if (
                cell.row + cell.row_span > self.row_count
                or cell.column + cell.col_span > self.column_count
            ):
                raise ValueError("Cell span extends outside table")
            for row in range(cell.row, cell.row + cell.row_span):
                for column in range(cell.column, cell.column + cell.col_span):
                    if (row, column) in occupied:
                        raise ValueError("Overlapping cells")
                    occupied.add((row, column))
        if len(occupied) != self.row_count * self.column_count:
            raise ValueError("Grid contains uncovered slots")
        indices = [index for cell in self.cells for index in cell.source_word_indices]
        if len(set(indices)) != len(indices) or sorted(indices) != sorted(self.source_word_indices):
            raise ValueError("Cell assignments must preserve table words exactly once")
        by_id = {cell.id: cell for cell in self.cells}
        if len(by_id) != len(self.cells):
            raise ValueError("Cell IDs must be unique")
        if (
            self.header_rows != list(range(len(self.header_rows)))
            or len(self.header_rows) >= self.row_count
        ):
            raise ValueError("Header rows must be a proper contiguous prefix")
        if self.header_status == "not_inferred":
            if (
                self.header_rows
                or self.header_evidence
                or any(
                    cell.role != "unknown" or cell.column_header_ids or cell.row_header_ids
                    for cell in self.cells
                )
            ):
                raise ValueError("Uninferred headers cannot carry semantic assignments")
        elif not self.header_rows or self.header_evidence is None:
            raise ValueError("Inferred headers require row and evidence records")
        if self.header_evidence and not set(self.header_evidence.source_word_indices) <= set(
            indices
        ):
            raise ValueError("Header evidence must refer to table words")
        for cell in self.cells:
            if cell.role == "column_header" and cell.row + cell.row_span > len(self.header_rows):
                raise ValueError("A column header cannot extend into body rows")
            for field, role in (
                ("column_header_ids", "column_header"),
                ("row_header_ids", "row_header"),
            ):
                references = getattr(cell, field)
                if len(set(references)) != len(references):
                    raise ValueError("Duplicate header references")
                for reference in references:
                    header = by_id.get(reference)
                    if header is None or header.id == cell.id or header.role != role:
                        raise ValueError("Invalid header reference")
                    if role == "column_header":
                        if header.row + header.row_span > cell.row or not (
                            header.column < cell.column + cell.col_span
                            and cell.column < header.column + header.col_span
                        ):
                            raise ValueError("Column header geometry does not match target")
                    elif not (
                        header.row <= cell.row < header.row + header.row_span
                        and header.column + header.col_span <= cell.column
                    ):
                        raise ValueError("Row header geometry does not match target")
        return self


class VisualElement(Record):
    id: str
    type: Literal["recognition", "figure", "layout_region"]
    role: str
    bbox: tuple[float, float, float, float]
    text: str = ""
    raw_response: str | None = None
    method: str
    selected: bool = True
    verified: bool = False
    source_word_indices: list[int] = Field(default_factory=list)
    data_uri: str | None = None
    details: dict[str, str | int | float | bool] = Field(default_factory=dict)


class Page(Record):
    index: int
    width: float
    height: float
    rotation: int
    crop_bbox: tuple[float, float, float, float] | None = None
    status: Literal["complete", "partial", "failed"] = "complete"
    coordinate_space: Literal["rotated_mediabox_top_left_points", "provider_defined"] = (
        "rotated_mediabox_top_left_points"
    )
    words: list[Word] = Field(default_factory=list)
    blocks: list[TextBlock] = Field(default_factory=list)
    content_blocks: list[TextBlock] = Field(default_factory=list)
    reading_order: list[str] = Field(default_factory=list)
    structure_method: str | None = None
    column_gutters: list[float] = Field(default_factory=list)
    horizontal_rules: list[tuple[float, float, float, float]] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    visual_elements: list[VisualElement] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)


class Document(Record):
    issues: list[Issue] = Field(default_factory=list)
    schema_version: Literal["0.1.0", "0.2.0", "0.3.0", "0.4.0"] = SCHEMA_VERSION
    provider_schema: (
        Literal["docling_document", "paddleocr_vl", "glmocr_sdk", "document_collection"] | None
    ) = None
    provider_document: dict | None = None
    source_sha256: str
    page_count: int
    selected_page_numbers: list[int]
    status: Literal["complete", "partial", "failed"]
    extraction_scope: Literal[
        "native_text_only",
        "native_text_and_ruled_tables",
        "native_text_and_tables",
        "model_assisted",
        "upstream_document",
    ] = "native_text_only"
    reading_order: Literal[
        "geometric_lines_unverified", "layout_regions_heuristic", "provider_defined"
    ] = "geometric_lines_unverified"
    manifest: dict[str, str]
    pages: list[Page]

    @model_validator(mode="after")
    def validate_provider(self):
        if (self.provider_schema is None) != (self.provider_document is None):
            raise ValueError("Provider schema and document must be supplied together")
        if self.provider_schema is not None and self.schema_version in ("0.1.0", "0.2.0"):
            raise ValueError("Provider documents require schema 0.3.0 or later")
        # Legacy issues acquire severity on read. Preserve historical outcomes.
        self.schema_version = SCHEMA_VERSION
        return self
