"""Operator-owned runtime profiles. Job requests never supply model paths."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, PrivateAttr, field_validator

from .artifacts import ModelFile, ModelManifest


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    root: Path
    manifest: str = "manifest.json"
    device: Literal["cpu", "cuda", "auto"] = "auto"
    checkpoint: str | None = None
    _verified_inventory: ModelManifest | None = PrivateAttr(default=None)

    def bind_inventory(self, manifest):
        """Freeze provenance to the inventory whose bytes were verified."""
        self._verified_inventory = manifest.model_copy(deep=True)
        return self

    @field_validator("manifest", "checkpoint")
    @classmethod
    def local_relative(cls, value):
        return ModelFile.relative_path(value) if value is not None else None

    def inventory(self):
        if self._verified_inventory is not None:
            return self._verified_inventory
        root = self.root.resolve()
        path = (root / self.manifest).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Manifest escaped model root")
        return ModelManifest.model_validate_json(path.read_text(encoding="utf-8-sig"))
