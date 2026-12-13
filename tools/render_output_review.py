"""Build a local source/Markdown comparison from saved layout JSON; no inference.

Requires pdfplumber and markdown-it-py in the review environment. The generated
HTML is a review artifact, not an additional TrueParse export format.
"""

import argparse
import hashlib
import html
import json
from pathlib import Path

import pdfplumber
from markdown_it import MarkdownIt

from trueparse import ExportSpec
from trueparse.ir import Document
from trueparse.result import ParseResult


def page_markdown(document, number):
    page = next(page for page in document.pages if page.index + 1 == number)
    subset = document.model_copy(deep=True)
    subset.pages = [page]
    subset.selected_page_numbers = [number]
    if subset.provider_schema in {"paddleocr_vl", "glmocr_sdk", "document_collection"}:
        subset.provider_document["pages"] = [
            entry for entry in subset.provider_document["pages"] if entry["page_number"] == number
        ]
    elif subset.provider_schema is not None:
        raise ValueError("Use a page-specific provider export for this review")
    return ParseResult(subset).render(ExportSpec(format="markdown"))


def build(pdf_path, folders, output):
    source_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    documents = {}
    for folder in folders:
        document = Document.model_validate_json(
            (folder / "document-layout.json").read_text(encoding="utf-8")
        )
        if document.source_sha256 != source_hash:
            raise ValueError(f"Source mismatch: {folder}")
        if folder.name in documents:
            raise ValueError(f"Duplicate mode: {folder.name}")
        documents[folder.name] = document
    numbers = sorted({p.index + 1 for doc in documents.values() for p in doc.pages})
    output.mkdir(parents=True, exist_ok=True)
    renderer = MarkdownIt("commonmark", {"html": True}).enable("table")
    styles = """
        body {font:15px/1.55 system-ui;margin:24px;color:#182230}
        table {border-collapse:collapse;font-size:12px;width:100%}
        td,th {border:1px solid #bbc4ce;padding:5px;vertical-align:top}
        img {max-width:100%;height:auto} h1,h2,h3 {line-height:1.25}
        pre {white-space:pre-wrap} p {overflow-wrap:anywhere}
    """
    sections = []
    with pdfplumber.open(pdf_path) as pdf:
        for number in numbers:
            image_name = f"source-{number:03d}.png"
            image_path = output / image_name
            pdf.pages[number - 1].to_image(resolution=110).save(image_path)
            for mode, document in documents.items():
                if number not in document.selected_page_numbers:
                    continue
                markdown = page_markdown(document, number)
                page = next(p for p in document.pages if p.index + 1 == number)
                frame = (
                    '<!doctype html><meta charset="utf-8">'
                    '<meta http-equiv="Content-Security-Policy" '
                    'content="default-src &#39;none&#39;; img-src data:; '
                    'style-src &#39;unsafe-inline&#39;">'
                    f"<style>{styles}</style>{renderer.render(markdown)}"
                )
                issues = ", ".join(issue.code for issue in page.issues) or "No reported issues"
                sections.append(
                    f'<section data-page="{number}" data-mode="{html.escape(mode)}" hidden>'
                    f"<p>{html.escape(mode)} · source PDF page {number} · "
                    f"{html.escape(page.status)} · {html.escape(issues)}</p>"
                    '<div class="comparison"><div><h2>Source PDF</h2>'
                    f'<img src="{image_name}" alt="Source PDF page {number}"></div>'
                    "<div><h2>Markdown rebuilt from saved JSON</h2>"
                    f'<iframe sandbox="" title="Parsed page {number}" '
                    f'srcdoc="{html.escape(frame, quote=True)}"></iframe></div></div></section>'
                )
    modes = "".join(f"<option>{html.escape(mode)}</option>" for mode in documents)
    pages = "".join(f"<option>{number}</option>" for number in numbers)
    content = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>TrueParse output review</title><style>"
        "body{font:15px system-ui;margin:20px;background:#f4f6f8;color:#182230}"
        "header{position:sticky;top:0;background:#f4f6f8;padding:12px;z-index:1}"
        "select{padding:8px;margin:0 20px 0 8px}.comparison{display:grid;"
        "grid-template-columns:1fr 1fr;gap:18px}.comparison>div{min-width:0;"
        "background:white;padding:12px}.comparison img{width:100%}"
        "iframe{width:100%;height:1250px;border:0}h2{font-size:17px}"
        "@media(max-width:800px){.comparison{grid-template-columns:1fr}}"
        "</style><header><h1>TrueParse: source and parsed output</h1>"
        "<p>Compare content, reading order, headings and tables. Markdown reflows the "
        "page; this is not a claim of pixel-identical reproduction.</p>"
        f'<label>Mode<select id="mode">{modes}</select></label>'
        f'<label>PDF page<select id="page">{pages}</select></label>'
        '</header><p id="missing" hidden>This mode has no saved output for this page.</p>'
        + "".join(sections)
        + '<script>function show(){let found=false;document.querySelectorAll("section")'
        '.forEach(s=>{s.hidden=s.dataset.mode!==document.getElementById("mode").value'
        '||s.dataset.page!==document.getElementById("page").value;found ||= !s.hidden;});'
        'document.getElementById("missing").hidden=found;}'
        'document.querySelectorAll("select").forEach(s=>s.addEventListener("change",show));'
        "show();</script></html>"
    )
    target = output / "index.html"
    target.write_text(content, encoding="utf-8")
    (output / "review-manifest.json").write_text(
        json.dumps(
            {
                "source_sha256": source_hash,
                "pages": numbers,
                "modes": list(documents),
                "inference_repeated": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return target


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("folders", nargs="+", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(build(args.pdf, args.folders, args.output))


if __name__ == "__main__":
    main()
