from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch import nn

_REBUILDABLE_MODEL_BUFFER_SUFFIXES = (
    "latent_pos_embed.pos_embed",
    "vit_pos_embed.pos_embed",
    "rope.cos_h",
    "rope.sin_h",
    "rope.cos_w",
    "rope.sin_w",
)
_ACTIVATION_CHECKPOINT_WRAPPER_SEGMENT = "_checkpoint_wrapped_module"
_PEFT_BASE_LAYER_SEGMENT = "base_layer"


def canonicalize_checkpoint_parameter_name(name: str) -> str:

    return ".".join(
        segment
        for segment in name.split(".")
        if segment
        not in (_ACTIVATION_CHECKPOINT_WRAPPER_SEGMENT, _PEFT_BASE_LAYER_SEGMENT)
    )


def is_rebuildable_model_buffer(key: str) -> bool:

    return any(key.endswith(suffix) for suffix in _REBUILDABLE_MODEL_BUFFER_SUFFIXES)


def _resolve_indexed_safetensors_files(
    checkpoint_dir: str,
    index_path: str,
) -> tuple[str, ...]:
    with open(index_path, encoding="utf-8") as handle:
        index = json.load(handle)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(
            f"safetensors index {index_path!r} must contain a non-empty weight_map"
        )
    indexed_shard_names = tuple(weight_map.values())
    if not all(
        isinstance(name, str) and name.endswith(".safetensors")
        for name in indexed_shard_names
    ):
        raise ValueError(
            f"safetensors index {index_path!r} contains an invalid shard name"
        )
    shard_paths = tuple(
        os.path.join(checkpoint_dir, name) for name in sorted(set(indexed_shard_names))
    )
    missing_paths = [path for path in shard_paths if not os.path.isfile(path)]
    if missing_paths:
        raise FileNotFoundError(
            f"safetensors index {index_path!r} references missing shard "
            f"{missing_paths[0]!r}"
        )
    return shard_paths


def resolve_safetensors_files(weight_path: str) -> tuple[str, ...]:

    if os.path.isfile(weight_path):
        if not weight_path.endswith(".safetensors"):
            raise ValueError(f"model weight file must be safetensors: {weight_path}")
        return (weight_path,)

    if os.path.isdir(weight_path):
        index_path = os.path.join(weight_path, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            return _resolve_indexed_safetensors_files(weight_path, index_path)
        shard_paths = tuple(
            os.path.join(weight_path, name)
            for name in sorted(os.listdir(weight_path))
            if name.endswith(".safetensors")
            and os.path.isfile(os.path.join(weight_path, name))
        )
        if not shard_paths:
            raise FileNotFoundError(
                f"weight directory contains no safetensors files: {weight_path}"
            )
        return shard_paths

    checkpoint_dir = os.path.dirname(weight_path)
    if os.path.basename(weight_path) == "model.safetensors":
        index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            return _resolve_indexed_safetensors_files(checkpoint_dir, index_path)
    raise FileNotFoundError(weight_path)


def checkpoint_tensor_keys(weight_path: str) -> frozenset[str]:

    from safetensors import safe_open

    key_sources: dict[str, str] = {}
    for shard_path in resolve_safetensors_files(weight_path):
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                previous_source = key_sources.get(key)
                if previous_source is not None:
                    raise ValueError(
                        f"duplicate tensor key {key!r} in safetensors files "
                        f"{previous_source!r} and {shard_path!r}"
                    )
                key_sources[key] = shard_path
    return frozenset(key_sources)


def validate_safetensors_checkpoint_keys(
    model: nn.Module,
    weight_path: str,
    *,
    allow_missing_lora: bool = False,
) -> None:

    checkpoint_keys = {
        canonicalize_checkpoint_parameter_name(key)
        for key in checkpoint_tensor_keys(weight_path)
        if not is_rebuildable_model_buffer(key)
    }
    model_keys = {
        canonicalize_checkpoint_parameter_name(key) for key in model.state_dict()
    }
    missing = sorted(
        key
        for key in model_keys.difference(checkpoint_keys)
        if not is_rebuildable_model_buffer(key)
        and not (allow_missing_lora and (".lora_A." in key or ".lora_B." in key))
    )
    unexpected = sorted(checkpoint_keys.difference(model_keys))
    if not missing and not unexpected:
        from safetensors import safe_open

        model_state = {
            canonicalize_checkpoint_parameter_name(key): tensor
            for key, tensor in model.state_dict().items()
        }
        for shard_path in resolve_safetensors_files(weight_path):
            with safe_open(shard_path, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    name = canonicalize_checkpoint_parameter_name(key)
                    if is_rebuildable_model_buffer(name):
                        continue
                    shape = tuple(handle.get_slice(key).get_shape())
                    if shape != tuple(model_state[name].shape):
                        raise RuntimeError(
                            f"checkpoint tensor {key!r} has shape {shape}; "
                            f"model requires {tuple(model_state[name].shape)}"
                        )
        return

    details = []
    if missing:
        details.append("missing keys: " + ", ".join(missing))
    if unexpected:
        details.append("unexpected keys: " + ", ".join(unexpected))
    raise RuntimeError(
        f"checkpoint {weight_path!r} is incompatible with "
        f"{type(model).__name__}: " + "; ".join(details)
    )


def load_safetensors_checkpoint(
    weight_path: str,
) -> dict[str, torch.Tensor]:

    from safetensors.torch import load_file

    state_dict: dict[str, torch.Tensor] = {}
    key_sources: dict[str, str] = {}
    for shard_path in resolve_safetensors_files(weight_path):
        shard_state_dict = load_file(shard_path, device="cpu")
        duplicate_keys = sorted(state_dict.keys() & shard_state_dict.keys())
        if duplicate_keys:
            duplicate = duplicate_keys[0]
            raise ValueError(
                f"duplicate tensor key {duplicate!r} in safetensors files "
                f"{key_sources[duplicate]!r} and {shard_path!r}"
            )
        state_dict.update(shard_state_dict)
        key_sources.update({key: shard_path for key in shard_state_dict})
    return state_dict


def resolve_inference_weights_path(weight_path: str) -> str:
    path = Path(weight_path)
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError(f"model weight file must be safetensors: {path}")
        return str(path)
    if not path.is_dir():
        raise FileNotFoundError(f"model weight path does not exist: {path}")

    role_dirs = [
        path / role for role in ("generator", "model") if (path / role).is_dir()
    ]
    if len(role_dirs) > 1:
        raise ValueError(
            f"ambiguous checkpoint roles at {path}; select the generator/model role explicitly"
        )
    if role_dirs:
        return resolve_inference_weights_path(str(role_dirs[0]))
    if (path / "model.safetensors.index.json").is_file():
        return str(path)
    weight_files = sorted(path.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(
            f"weight directory contains no safetensors files: {path}"
        )
    if len(weight_files) > 1:
        raise ValueError(
            f"weight directory contains multiple safetensors files: {path}; "
            "set model.weight_path to the exact file to test"
        )
    return str(weight_files[0])
