# Contributing to TrueParse

Thanks for contributing to TrueParse. Please keep changes small, well-tested, and aligned with the repository's offline, MIT-licensed architecture.

## 1. Clone or update your local repository

First-time setup (clone directly, or clone your fork if you don't have push access):

```sh
git clone https://github.com/RITURAJRAMAN/TrueParse.git
cd TrueParse
```

If you already cloned the repository, sync `main` before starting new work:

```sh
git checkout main
git pull --ff-only origin main
```

## 2. Create a new branch

Never commit directly to `main`. Branch from the latest `main` using a descriptive name (for example `fix/...`, `feat/...`, or `docs/...`):

```sh
git checkout -b fix/short-description
```

## 3. Set up the development environment

Requires Python `3.10+` (CI tests `3.10`, `3.12`, and `3.14` on Linux, Windows, and macOS).

```sh
python -m venv .venv
```

Activate the virtual environment:

- **macOS / Linux:** `source .venv/bin/activate`
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`

Install the engine, client package, and dev tools (matches CI):

```sh
python -m pip install -e ".[server,dev,xlsx]" -e ./packages/client
```

If you are changing OCR code, also install the CPU OCR extra:

```sh
python -m pip install -e ".[ocr-cpu,dev]"
```

## 4. Make changes and run checks

Keep these invariants intact:

- Default `native` parsing must stay free of ML imports.
- `trueparse.backends.onnx_ocr` must stay free of `torch` and `paddle` imports.
- Offline mode (`offline=True` / `HF_HUB_OFFLINE=1`) must not make network calls when models are cached.
- Preserve existing `0.4.0` schema contracts unless explicitly discussed in an issue.
- Only add MIT/Apache-2.0-compatible dependencies.

Before committing, run the same checks CI runs:

```sh
python -m ruff check src tests packages/client tools
python -m ruff format --check src tests packages/client tools
python -m pytest -q
```

If you changed OCR code, also run:

```sh
python -m pytest tests/test_onnx_ocr.py tests/test_ocr_router.py tests/test_vlm_ocr.py -q
python -c "import sys; import trueparse.backends.onnx_ocr; assert 'torch' not in sys.modules and 'paddle' not in sys.modules"
```

If you changed packaging, exports, or client interfaces, also verify clean wheel builds:

```sh
python -m build
python -m build packages/client --outdir dist/client
python tools/verify_wheels.py
```

## 5. Commit and push your branch

Review your diff, stage only intended files, commit with a clear message, and push your branch:

```sh
git status
git diff
git add <files>
git commit -m "Describe the change clearly"
git push -u origin fix/short-description
```

## 6. Open a pull request

1. Open [github.com/RITURAJRAMAN/TrueParse](https://github.com/RITURAJRAMAN/TrueParse) (or your fork) and select **Compare & pull request** targeting `main`.
2. Summarize:
   - What changed and why
   - Any behavioral, schema, or dependency impact
   - Which commands/tests you ran (and any platform-specific limits, such as Linux CUDA vs Windows CPU)
3. Wait for the CI matrix (`test`, `onnx-ocr`, `container-smoke`) to pass and address review feedback with follow-up commits on the same branch.

Once merged, update your local `main` and remove the finished branch:

```sh
git checkout main
git pull --ff-only origin main
git branch -d fix/short-description
```

## Reporting issues

Open an issue at [github.com/RITURAJRAMAN/TrueParse/issues](https://github.com/RITURAJRAMAN/TrueParse/issues) with your OS, Python version, TrueParse mode (`native` or `ocr`), and minimal reproduction steps. Do not attach private or confidential PDFs.
