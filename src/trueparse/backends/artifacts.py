"""Local-only model inventory validation; this module never downloads artifacts."""

import hashlib
from pathlib import Path, PurePosixPath, PureWindowsPath

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..exceptions import BackendUnavailableError
from ..hashing import sha256_file


class ModelFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        # Validate both syntaxes regardless of the deployment OS.
        windows, posix = PureWindowsPath(value), PurePosixPath(value)
        if (
            windows.drive
            or windows.root
            or posix.is_absolute()
            or ".." in windows.parts
            or ".." in posix.parts
            or ":" in value
        ):
            raise ValueError("Model files must use relative paths within the artifact root.")
        return value.replace("\\", "/")


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    license: str = Field(min_length=1)
    files: tuple[ModelFile, ...] = Field(min_length=1)

    @field_validator("files")
    @classmethod
    def unique_paths(cls, value):
        paths = [item.path.casefold() for item in value]
        if len(paths) != len(set(paths)):
            raise ValueError("Model manifest paths must be unique.")
        return value

    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()

    def verify(self, root: Path) -> None:
        root = root.resolve()
        for item in self.files:
            path = (root / item.path).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise BackendUnavailableError(
                    "Required local model artifact is missing or outside its root."
                )
            if sha256_file(path) != item.sha256:
                raise BackendUnavailableError("Local model artifact checksum mismatch.")
