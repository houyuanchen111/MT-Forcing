from __future__ import annotations

import os
from typing import Any

import yaml

RUNTIME_METADATA_FILENAME = "runtime_metadata.yaml"
RUNTIME_METADATA_SCHEMA_VERSION = 1
RUNTIME_METADATA_VERSIONS = {
    "schema_version": RUNTIME_METADATA_SCHEMA_VERSION,
    "model_config_schema_version": 1,
    "dataset_config_schema_version": 5,
    "multimodal_protocol_schema_version": 5,
    "condition_dropout_protocol_schema_version": 2,
    "inference_sampling_schema_version": 2,
}


def validate_runtime_metadata_manifest(checkpoint_dir: str) -> dict[str, Any]:
    path = os.path.join(checkpoint_dir, RUNTIME_METADATA_FILENAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "checkpoint predates the versioned inference runtime metadata boundary: "
            f"missing {path}"
        )
    with open(path, encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"runtime metadata manifest must be a mapping: {path}")
    for field, expected in RUNTIME_METADATA_VERSIONS.items():
        actual = values.get(field)
        if actual != expected:
            raise ValueError(
                f"unsupported {field}={actual!r}; expected {expected!r} in {path}"
            )
    return values
