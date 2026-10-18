from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from modeling.pydantic_config import (
    LatentGenerationConfig,
    ModelConfig,
)

DEPENDENCY_MANIFEST_FILENAME = "external_dependencies.json"
DEPENDENCY_MANIFEST_SCHEMA_VERSION = 2
_METADATA_FILENAMES = (
    "config.json",
    "llm_config.json",
    "vit_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_local_path(reference: str) -> bool:
    return (
        os.path.exists(reference)
        or os.path.isabs(reference)
        or reference.startswith(".")
    )


def _local_dependency(
    role: str,
    reference: str,
    *,
    required_files: tuple[str, ...] = (),
) -> dict[str, Any]:
    path = Path(reference)
    if not path.exists():
        raise FileNotFoundError(f"external dependency {role!r} does not exist: {path}")
    if path.is_file():
        return {
            "role": role,
            "kind": "local_file",
            "reference": str(path),
            "files": {
                path.name: {"size": path.stat().st_size, "sha256": _sha256(path)}
            },
        }

    missing = [name for name in required_files if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"external dependency {role!r} at {path} is missing: " + ", ".join(missing)
        )
    filenames = sorted(
        set(required_files).union(
            name for name in _METADATA_FILENAMES if (path / name).is_file()
        )
    )
    files = {}
    for name in filenames:
        file_path = path / name
        files[name] = {
            "size": file_path.stat().st_size,
            "sha256": _sha256(file_path),
        }
    return {
        "role": role,
        "kind": "local_directory",
        "reference": str(path),
        "files": files,
    }


def _dependency(
    role: str,
    reference: str,
    *,
    required_files: tuple[str, ...] = (),
) -> dict[str, Any]:
    if _is_local_path(reference):
        return _local_dependency(
            role,
            reference,
            required_files=required_files,
        )
    return {
        "role": role,
        "kind": "external_reference",
        "reference": reference,
        "revision": None,
        "files": {},
    }


def build_external_dependency_manifest(model_config: ModelConfig) -> dict[str, Any]:

    required = (
        "config.json"
        if model_config.backbone.type == "neo_qwen3"
        else "llm_config.json"
    )
    dependencies: list[dict[str, Any]] = [
        _dependency(
            "model_architecture",
            model_config.model_path,
            required_files=(required,),
        )
    ]
    dependencies.append(_dependency("tokenizer", model_config.tokenizer_path))
    if isinstance(model_config.generation, LatentGenerationConfig):
        dependencies.append(
            _dependency("generation_vae", model_config.generation.vae_path)
        )
    return {
        "schema_version": DEPENDENCY_MANIFEST_SCHEMA_VERSION,
        "policy": "external_dependencies",
        "dependencies": dependencies,
    }


def validate_external_dependency_manifest(
    checkpoint_dir: str | os.PathLike[str],
    model_config: ModelConfig,
) -> None:
    path = Path(checkpoint_dir) / DEPENDENCY_MANIFEST_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint dependency manifest is missing: {path}")
    with path.open(encoding="utf-8") as handle:
        saved = json.load(handle)
    if (
        saved.get("schema_version") != DEPENDENCY_MANIFEST_SCHEMA_VERSION
        or saved.get("policy") != "external_dependencies"
    ):
        raise ValueError(f"unsupported checkpoint dependency manifest: {path}")

    current = build_external_dependency_manifest(model_config)

    def content_identity(manifest: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                key: value
                for key, value in dependency.items()
                if key != "reference" or dependency["kind"] == "external_reference"
            }
            for dependency in manifest["dependencies"]
        ]

    if content_identity(current) != content_identity(saved):
        raise ValueError(
            "checkpoint external dependencies changed since save; "
            f"manifest validation failed: {path}"
        )
