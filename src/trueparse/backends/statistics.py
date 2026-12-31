"""Counts from the selected provider graph, excluding alternative observations."""


def table_count(document):
    payload = document.provider_document
    if document.provider_schema == "document_collection":
        from .collection import selected_documents

        return sum(table_count(child) for child in selected_documents(document))
    if document.provider_schema == "trueparse_ocr_v1":
        return sum(
            block.get("label") == "table"
            for page in payload.get("pages", [])
            for block in page.get("blocks", [])
        )
    return sum(len(page.tables) for page in document.pages)
