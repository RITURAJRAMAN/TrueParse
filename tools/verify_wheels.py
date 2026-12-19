"""Install built wheels into temporary clean venvs; verify import and parse behavior."""

import argparse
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

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--client-dist", type=Path, default=ROOT / "dist/client")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="trueparse-wheel-") as temporary:
        directory = Path(temporary)
        source = directory / "input.pdf"
        canvas = Canvas(str(source))
        canvas.drawString(72, 720, "Installed wheel works.")
        canvas.save()
        for name, wheel, script in (
            (
                "engine",
                current_wheel(ROOT, args.engine_dist.resolve()),
                "import sys; from trueparse import ExportSpec, Parser; "
                "assert 'fastapi' not in sys.modules; "
                "r=Parser().parse('input.pdf'); "
                "assert r.document.schema_version == '0.4.0'; "
                "assert r.render(ExportSpec(format='text')).strip() == 'Installed wheel works.'",
            ),
            (
                "client",
                current_wheel(ROOT / "packages/client", args.client_dist.resolve()),
                "import importlib.util; from trueparse_client import APIError, TrueParseClient; "
                "assert callable(TrueParseClient.download); "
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
