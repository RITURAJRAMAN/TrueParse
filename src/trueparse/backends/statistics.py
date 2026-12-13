"""Counts from the selected provider graph, excluding alternative observations."""


def table_count(document):
    payload = document.provider_document
    if document.provider_schema == "document_collection":
        from .collection import selected_documents

        return sum(table_count(child) for child in selected_documents(document))
    if document.provider_schema == "docling_document":
        return len(payload.get("tables", []))
    if document.provider_schema == "paddleocr_vl":
        return sum(
            block["block_label"] == "table"
            for page in payload["pages"]
            for block in page["document"]["result"]["parsing_res_list"]
        )
    if document.provider_schema == "glmocr_sdk":
        return sum(
            region["label"] == "table"
            for page in payload["pages"]
            for regions in page["document"]["json_result"]
            for region in regions
        )
    return sum(len(page.tables) for page in document.pages)
