"""Provider-preserving page selection, including explicit fallback provenance."""

import json

from ..config import ExportSpec
from ..ir import Document
from ..result import ParseResult


def selected_documents(document):
    entries = document.provider_document["pages"]
    if [entry["page_number"] for entry in entries] != document.selected_page_numbers:
        raise ValueError("Selected page collection does not match document inventory")
    for entry in entries:
        selected = Document.model_validate(entry["selected_document"])
        if selected.provider_schema == "document_collection":
            raise ValueError("Nested provider collections are not supported")
        if (
            selected.source_sha256 != document.source_sha256
            or selected.page_count != document.page_count
            or selected.selected_page_numbers != [entry["page_number"]]
        ):
            raise ValueError("Selected provider document has inconsistent source provenance")
        yield selected


def render_provider(document, spec):
    selected = list(selected_documents(document))
    if spec.format == "markdown":
        return "\n\n".join(ParseResult(child).render(spec) for child in selected)
    if spec.view in {None, "layout"}:
        return document.model_dump_json(indent=2) + "\n"
    result = {
        "schema_version": document.schema_version,
        "view": spec.view,
        "source_sha256": document.source_sha256,
        "status": document.status,
        "page_count": document.page_count,
        "selected_page_numbers": document.selected_page_numbers,
        "provider_schema": document.provider_schema,
        "manifest": document.manifest,
    }
    if spec.view == "structured":
        result["document"] = document.provider_document
        result["omissions"] = []
    else:
        result["pages"] = [
            page
            for child in selected
            for page in json.loads(ParseResult(child).render(ExportSpec(view="text")))["pages"]
        ]
        result["omissions"] = [
            "geometry",
            "document_hierarchy",
            "table_topology",
            "images",
            "alternative_observations",
        ]
    return json.dumps(result, ensure_ascii=False, indent=2) + "\n"
