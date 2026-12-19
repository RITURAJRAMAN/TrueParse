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
    cache_root,
    *,
    name,
    bundle_version,
    model_id,
    license_text,
    device,
    offline,
    download,
    components=None,
    pinned_files=None,
):
    from filelock import FileLock

    cache_root = Path(cache_root).resolve()
    parent = cache_root / name
    target = parent / bundle_version

    def check_location(root):
        if root.resolve() != root:
            raise BackendUnavailableError(
                f"{name} bundle directory must reside directly in its cache."
            )

    def verified(root=target):
        check_location(root)
        profile = ModelProfile(root=root, device=device)
        manifest = profile.inventory()
        if manifest.model_id != model_id:
            raise BackendUnavailableError(f"{name} bundle identity mismatch")
        inventory = {entry.path: entry.sha256 for entry in manifest.files}
        if pinned_files and any(
            inventory.get(path) != digest for path, digest in pinned_files.items()
        ):
            raise BackendUnavailableError(f"{name} bundle pinned asset checksum mismatch")
        manifest.verify(root)
        if components is not None:
            if "components.json" not in inventory:
                raise BackendUnavailableError(f"{name} bundle component provenance is missing")
            try:
                recorded = json.loads((root / "components.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise BackendUnavailableError(
                    f"{name} bundle component provenance is missing or invalid"
                ) from error
            if recorded != components:
                raise BackendUnavailableError(f"{name} bundle component provenance mismatch")
        return profile.bind_inventory(manifest)

    check_location(target)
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
        check_location(staging)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            download(staging)
        except Exception as error:
            raise BackendUnavailableError(
                f"Could not prepare {name} bundle. Partial files remain at {staging}; "
                "retry preparation or remove the partial directory. For Xet issues, "
                "use trueparse prepare --no-xet."
            ) from error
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
        profile = verified(staging)
        os.replace(staging, target)
        return ModelProfile(root=target, device=device).bind_inventory(profile.inventory())
