"""Atomic, verified cache lifecycle shared by complete document pipelines."""

import hashlib
import json
import os
from pathlib import Path

from ..exceptions import BackendUnavailableError
from ..hashing import sha256_file
from .artifacts import ModelManifest
from .runtime import ModelProfile


def prepare_pipeline_bundle(
    cache_root, *, name, bundle_version, model_id, license_text, device, offline, download
):
    from filelock import FileLock

    parent = Path(cache_root).resolve() / name
    target = parent / bundle_version

    def verified():
        profile = ModelProfile(root=target, device=device)
        manifest = profile.inventory()
        if manifest.model_id != model_id:
            raise BackendUnavailableError(f"{name} bundle identity mismatch")
        manifest.verify(target)
        return profile.bind_inventory(manifest)

    if (target / "manifest.json").is_file():
        return verified()
    if offline:
        raise BackendUnavailableError(
            f"{name} assets are not prepared; offline mode forbids downloads"
        )
    parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(parent / "prepare.lock"), timeout=1800):
        if (target / "manifest.json").is_file():
            return verified()
        if target.exists():
            raise BackendUnavailableError(
                f"Incomplete {name} bundle exists; move it aside before preparing again"
            )
        staging = parent / f".partial-{bundle_version}"
        staging.mkdir(parents=True, exist_ok=True)
        download(staging)
        files = [
            {"path": path.relative_to(staging).as_posix(), "sha256": sha256_file(path)}
            for path in sorted(staging.rglob("*"))
            if path.is_file()
            and ".cache" not in path.relative_to(staging).parts
            and path.name != "manifest.json"
        ]
        if not files:
            raise BackendUnavailableError("Upstream preparation returned no model assets")
        revision = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        manifest = ModelManifest(
            model_id=model_id, revision=revision, license=license_text, files=files
        )
        (staging / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        manifest.verify(staging)
        os.replace(staging, target)
        return verified()
