"""Install built wheels into temporary clean venvs; verify import and parse behavior."""

import json
import os
import subprocess
import tempfile
import venv
from pathlib import Path

from verification_support import current_wheel

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, timeout=180)


def main():
    from reportlab.pdfgen.canvas import Canvas

    with tempfile.TemporaryDirectory(prefix="trueparse-wheel-") as temporary:
        directory = Path(temporary)
        source = directory / "input.pdf"
        canvas = Canvas(str(source))
        canvas.drawString(72, 720, "Installed wheel works.")
        canvas.save()
        for name, wheel, script in (
            (
                "engine",
                current_wheel(ROOT, ROOT / "dist"),
                "import sys; from trueparse import Parser; "
                "assert 'fastapi' not in sys.modules; "
                "r=Parser().parse('input.pdf'); "
                "assert r.document.pages[0].blocks[0].raw_text == 'Installed wheel works.'",
            ),
            (
                "client",
                current_wheel(ROOT / "packages/client", ROOT / "dist/client"),
                "import importlib.util; import trueparse_client; "
                "assert importlib.util.find_spec('trueparse') is None; "
                "assert importlib.util.find_spec('pdfplumber') is None; "
                "assert importlib.util.find_spec('fastapi') is None",
            ),
        ):
            environment = directory / name
            venv.EnvBuilder(with_pip=True).create(environment)
            python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            run(str(python), "-m", "pip", "install", "--quiet", str(wheel), cwd=directory)
            run(str(python), "-c", script, cwd=directory)
            print(json.dumps({"distribution": name, "wheel_smoke": "passed"}), flush=True)


if __name__ == "__main__":
    main()
