"""Exercise actual configured models through the public parser and all export views."""

import argparse
import io
import json
import os
from pathlib import Path

from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from verification_support import recognition_image

from trueparse import ExportSpec, Parser
from trueparse.backends.statistics import table_count


def main():
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument("model", choices=["glm-ocr", "paddleocr-vl-1.6", "doclayout-yolo"])
    args_parser.add_argument("--pdf", type=Path)
    args_parser.add_argument("--page", type=int, default=1)
    args = args_parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    folder = Path("output/model-validation") / args.model
    if args.pdf:
        folder = folder / f"{args.pdf.stem}-page-{args.page}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.pdf:
        source = args.pdf
    else:
        buffer = io.BytesIO()
        canvas = Canvas(buffer, pagesize=(800, 300))
        with recognition_image() as image:
            canvas.drawImage(ImageReader(image), 0, 0, 800, 300)
        canvas.save()
        source = buffer.getvalue()
    mode = {"glm-ocr": "glmocr", "paddleocr-vl-1.6": "paddleocr", "doclayout-yolo": "zeroocr"}[
        args.model
    ]
    with Parser(cache_dir=".models", offline=True) as parser:
        result = parser.parse(source, mode=mode, page_numbers=[args.page])
        runtime_ids = {key: id(value) for key, value in parser._cache.entries.items()}
        if not args.pdf:
            repeated = parser.parse(source, mode=mode, page_numbers=[args.page])
            assert repeated.render(ExportSpec(format="json", view="text")) == result.render(
                ExportSpec(format="json", view="text")
            )
            assert runtime_ids == {key: id(value) for key, value in parser._cache.entries.items()}
            assert parser.parse(source).document.manifest["mode"] == "native"
    for view in ("layout", "structured", "text"):
        result.export(ExportSpec(format="json", view=view), folder / f"document-{view}.json")
    result.export(ExportSpec(format="markdown"), folder / "document.md")
    page = result.document.pages[0]
    output = json.loads(result.render(ExportSpec(format="json", view="text")))["pages"][0]["text"]
    if not args.pdf and args.model != "doclayout-yolo":
        assert "123.45" in output and "ABC2026" in output, output
        assert output.count("123.45") == 1, output
    if args.model == "doclayout-yolo":
        assert page.visual_elements, "No layout regions produced"
    print(
        json.dumps(
            {
                "model": args.model,
                "status": result.document.status,
                "native_visual_elements": len(page.visual_elements),
                "tables": table_count(result.document),
                "issues": [issue.code for issue in page.issues],
                "output_characters": len(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
