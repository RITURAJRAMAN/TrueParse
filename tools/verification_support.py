"""Shared fixtures and configurable paths for maintainer verification commands."""

import argparse
import re
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def recognition_image():
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (800, 300), "white")
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = (
        ImageFont.truetype(str(font_path), 32)
        if font_path.exists()
        else ImageFont.load_default(size=32)
    )
    draw = ImageDraw.Draw(image)
    draw.text((30, 50), "Invoice total 123.45 USD", fill="black", font=font)
    draw.text((30, 120), "Reference ABC2026", fill="black", font=font)
    try:
        yield image
    finally:
        image.close()


def regression_paths(kind):
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=Path("output/pdf/real-corpus-2026-11-20"))
    parser.add_argument("--input", type=Path, default=Path("data/InputPDF"))
    parser.add_argument(
        "--output", type=Path, default=Path(f"output/pdf/{kind}-regression-2026-11-21")
    )
    return parser.parse_args()


def current_wheel(project, dist):
    # The two manifests use literal versions. Avoid requiring tomllib on Python 3.10.
    text = (project / "pyproject.toml").read_text(encoding="utf-8-sig")
    section = re.search(r"(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)", text).group(1)

    def value(key):
        return re.search(rf'(?m)^{key}\s*=\s*"([^"]+)"', section).group(1)

    name, version = value("name").replace("-", "_"), value("version")
    wheel = dist / f"{name}-{version}-py3-none-any.whl"
    if not wheel.is_file():
        raise FileNotFoundError(f"Build the current {name} wheel first: {wheel}")
    return wheel
