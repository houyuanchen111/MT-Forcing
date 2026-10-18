from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import torch
import yaml

from inference.dual_stream_adapter import DualStreamModelAdapter
from modeling.checkpoint_weights import resolve_inference_weights_path
from utils.multimodal_protocol import ImageProtocolPlan

if TYPE_CHECKING:
    from data.pydantic_config import DatasetConfig
    from modeling.pydantic_config import ModelConfig


ConfigT = TypeVar("ConfigT")


@dataclass(frozen=True)
class LoadedInferenceRuntime:

    adapter: DualStreamModelAdapter
    model_config: ModelConfig
    dataset_config: DatasetConfig
    codec_device: torch.device | None
    codec_reserved_bytes: int


_MEMORY_UNITS = {
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "KIB": 2**10,
    "MIB": 2**20,
    "GIB": 2**30,
}


def _memory_size_bytes(value: str | int) -> int:
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("memory size must be positive")
        return value
    normalized = value.strip().upper()
    for unit in sorted(_MEMORY_UNITS, key=len, reverse=True):
        if normalized.endswith(unit):
            number = float(normalized[: -len(unit)])
            result = int(number * _MEMORY_UNITS[unit])
            if result <= 0:
                break
            return result
    raise ValueError(f"unsupported memory size {value!r}")


def _module_bfloat16_storage_bytes(module: torch.nn.Module | None) -> int:
    if module is None:
        return 0
    total = 0
    for tensor in (*module.parameters(), *module.buffers()):
        element_size = 2 if tensor.is_floating_point() else tensor.element_size()
        total += tensor.numel() * element_size
    return total


def _resolve_codec_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("codec device must be 'cpu' or 'cuda[:index]'")
    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError(
                f"codec CUDA device index {index} is outside the available range"
            )
        device = torch.device("cuda", index)
    return device


def _load_pydantic_config(path: str, config_type: type[ConfigT]) -> ConfigT:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint runtime metadata is missing: {path}")
    with open(path, encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    return config_type.model_validate(values)


def _runtime_model_values(model_config: ModelConfig) -> dict[str, Any]:
    return model_config.model_dump(
        mode="json",
        exclude={"weight_path"},
    )


def _runtime_dataset_values(dataset_config: DatasetConfig) -> dict[str, Any]:
    return {
        "packing": {"rope_type": dataset_config.packing.rope_type},
        "protocol": dataset_config.protocol.model_dump(mode="json"),
        "image_transform": dataset_config.image_transform.model_dump(mode="json"),
    }


def _first_config_difference(
    configured: Any,
    checkpoint: Any,
    *,
    path: str,
) -> str | None:
    if isinstance(configured, dict) and isinstance(checkpoint, dict):
        keys = sorted(set(configured).union(checkpoint))
        for key in keys:
            child_path = f"{path}.{key}" if path else key
            if key not in configured:
                return f"{child_path} is missing from the inference YAML"
            if key not in checkpoint:
                return f"{child_path} is missing from the checkpoint metadata"
            difference = _first_config_difference(
                configured[key],
                checkpoint[key],
                path=child_path,
            )
            if difference is not None:
                return difference
        return None
    if configured != checkpoint:
        return (
            f"{path}: inference YAML has {configured!r}, checkpoint has {checkpoint!r}"
        )
    return None


def _require_matching_runtime_config(
    configured: dict[str, Any],
    checkpoint: dict[str, Any],
    *,
    name: str,
) -> None:
    difference = _first_config_difference(configured, checkpoint, path=name)
    if difference is not None:
        raise ValueError(
            f"inference YAML and checkpoint {name} are inconsistent: {difference}"
        )


def _resolve_runtime_configs(
    checkpoint_dir: str,
    *,
    configured_model: ModelConfig,
    configured_dataset: DatasetConfig,
    checkpoint_runtime_metadata: Literal["validate", "ignore"],
) -> tuple[ModelConfig, DatasetConfig]:
    if checkpoint_runtime_metadata not in {"validate", "ignore"}:
        raise ValueError(
            "checkpoint runtime metadata policy must be 'validate' or 'ignore'"
        )

    from data.pydantic_config import DatasetConfig
    from modeling.checkpoint_dependencies import (
        DEPENDENCY_MANIFEST_FILENAME,
        validate_external_dependency_manifest,
    )
    from modeling.pydantic_config import ModelConfig
    from modeling.runtime_metadata import (
        RUNTIME_METADATA_FILENAME,
        validate_runtime_metadata_manifest,
    )

    metadata_paths = {
        "model_config.yaml": os.path.join(checkpoint_dir, "model_config.yaml"),
        "dataset_config.yaml": os.path.join(checkpoint_dir, "dataset_config.yaml"),
        RUNTIME_METADATA_FILENAME: os.path.join(
            checkpoint_dir, RUNTIME_METADATA_FILENAME
        ),
    }
    present = {name for name, path in metadata_paths.items() if os.path.isfile(path)}
    has_checkpoint_metadata = len(present) == len(metadata_paths)
    if checkpoint_runtime_metadata == "ignore":
        model_config = configured_model
        dataset_config = configured_dataset
    else:
        if present and not has_checkpoint_metadata:
            missing = sorted(set(metadata_paths) - present)
            raise FileNotFoundError(
                "checkpoint runtime metadata is incomplete; missing: "
                + ", ".join(missing)
            )
        if has_checkpoint_metadata:
            validate_runtime_metadata_manifest(checkpoint_dir)
            checkpoint_model = _load_pydantic_config(
                metadata_paths["model_config.yaml"], ModelConfig
            )
            checkpoint_dataset = _load_pydantic_config(
                metadata_paths["dataset_config.yaml"], DatasetConfig
            )
            _require_matching_runtime_config(
                _runtime_model_values(configured_model),
                _runtime_model_values(checkpoint_model),
                name="model config",
            )
            _require_matching_runtime_config(
                _runtime_dataset_values(configured_dataset),
                _runtime_dataset_values(checkpoint_dataset),
                name="dataset config",
            )
            model_config = checkpoint_model
            dataset_config = checkpoint_dataset
        else:
            model_config = configured_model
            dataset_config = configured_dataset

    dependency_manifest = os.path.join(checkpoint_dir, DEPENDENCY_MANIFEST_FILENAME)
    if has_checkpoint_metadata or os.path.isfile(dependency_manifest):
        validate_external_dependency_manifest(checkpoint_dir, model_config)
    return model_config, dataset_config


def _build_model_adapter(
    weight_path: str,
    *,
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    max_memory_per_gpu: str | None = None,
    offload_folder: str = "offload",
    codec_device: str = "cuda:0",
    base_weight_path: str | None = None,
) -> tuple[DualStreamModelAdapter, torch.device | None, int]:

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for dual-stream inference")
    from utils.flash_attention import require_attention_backend

    require_attention_backend()

    from accelerate import (
        infer_auto_device_map,
        init_empty_weights,
        load_checkpoint_and_dispatch,
    )

    from data.transforms import ImageTransform
    from modeling.checkpoint_weights import (
        canonicalize_checkpoint_parameter_name,
        checkpoint_tensor_keys,
        load_safetensors_checkpoint,
        validate_safetensors_checkpoint_keys,
    )
    from modeling.generation_runtime_resources import GenerationRuntimeResources
    from modeling.lora import merge_lora_state_dict
    from modeling.model_builder import build_model, build_model_tokenizer

    runtime_resources = (
        GenerationRuntimeResources.setup(model_config, dataset_config)
        if model_config.capabilities.generation
        else None
    )
    resolved_codec_device = (
        _resolve_codec_device(codec_device) if runtime_resources is not None else None
    )
    codec_reserved_bytes = (
        _module_bfloat16_storage_bytes(runtime_resources.representation_codec.vae_model)
        if runtime_resources is not None and resolved_codec_device.type == "cuda"
        else 0
    )
    max_memory = (
        {
            index: _memory_size_bytes(max_memory_per_gpu)
            for index in range(torch.cuda.device_count())
        }
        if max_memory_per_gpu is not None
        else {
            index: int(torch.cuda.get_device_properties(index).total_memory * 0.9)
            for index in range(torch.cuda.device_count())
        }
    )
    if resolved_codec_device is not None and resolved_codec_device.type == "cuda":
        codec_index = resolved_codec_device.index
        if codec_reserved_bytes >= max_memory[codec_index]:
            raise ValueError(
                "codec storage does not fit in its CUDA memory budget: "
                f"{codec_reserved_bytes} >= {max_memory[codec_index]} bytes"
            )
        max_memory[codec_index] -= codec_reserved_bytes
    with init_empty_weights():
        model = build_model(
            model_config,
            dataset_config,
            generation_token_layout=(
                runtime_resources.representation_codec.token_layout
                if runtime_resources is not None
                else None
            ),
        )

    weights_path = resolve_inference_weights_path(weight_path)
    base_weights_path = (
        resolve_inference_weights_path(base_weight_path)
        if base_weight_path is not None
        else None
    )
    adapter_only = base_weights_path is not None and all(
        ".lora_A." in key or ".lora_B." in key
        for key in checkpoint_tensor_keys(weights_path)
    )
    if adapter_only:
        raw_adapter_state = load_safetensors_checkpoint(weights_path)
        adapter_state = merge_lora_state_dict(
            {},
            {
                canonicalize_checkpoint_parameter_name(name): tensor
                for name, tensor in raw_adapter_state.items()
            },
        )
        expected_lora = {
            canonicalize_checkpoint_parameter_name(name)
            for name in model.state_dict()
            if ".lora_A." in name or ".lora_B." in name
        }
        missing_lora = sorted(expected_lora.difference(adapter_state))
        unexpected_lora = sorted(set(adapter_state).difference(expected_lora))
        if missing_lora or unexpected_lora:
            raise RuntimeError(
                "LoRA inference checkpoint is incomplete or incompatible: "
                f"missing={missing_lora}, unexpected={unexpected_lora}"
            )
        missing, unexpected = model.load_state_dict(
            adapter_state,
            strict=False,
            assign=True,
        )
        missing_lora = [name for name in missing if ".lora_" in name]
        if unexpected or missing_lora:
            raise RuntimeError(
                "LoRA inference checkpoint does not match the configured model: "
                f"missing={missing_lora}, unexpected={unexpected}"
            )

    module_placements = (
        "language_model.embed_tokens",
        "vision_model",
        "vision_model_mot_gen",
        "vae2llm",
        "time_embedder",
        "interval_embedder",
        "noise_scale_embedder",
        "fm_head",
        "lm_head",
    )
    no_split = ["NeoMoTDecoderLayer"]
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        no_split_module_classes=no_split,
        dtype=torch.bfloat16,
    )
    module_names = dict(model.named_modules())
    for name in module_placements:
        if name in module_names:
            device_map[name] = "cuda:0"

    dispatch_path = base_weights_path if adapter_only else weights_path
    validate_safetensors_checkpoint_keys(
        model,
        dispatch_path,
        allow_missing_lora=adapter_only,
    )
    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=dispatch_path,
        device_map=device_map,
        offload_buffers=True,
        offload_folder=offload_folder,
        dtype=torch.bfloat16,
        force_hooks=True,
        strict=False,
    ).eval()
    tokenizer = build_model_tokenizer(model_config, model).tok
    transform = dataset_config.image_transform
    understanding_normalization = transform.und_image_normalization
    und_mean = (
        (0.485, 0.456, 0.406)
        if understanding_normalization == "imagenet"
        else (0.5, 0.5, 0.5)
    )
    und_std = (
        (0.229, 0.224, 0.225)
        if understanding_normalization == "imagenet"
        else (0.5, 0.5, 0.5)
    )
    gen_transform = ImageTransform(
        transform.gen_max_image_size,
        transform.gen_min_image_size,
        transform.gen_patch_size,
        min_pixels=transform.gen_min_pixels,
        max_pixels=transform.gen_max_pixels,
        downsample_pixels=transform.gen_downsample_pixels,
        allow_upscale=transform.allow_upscale,
    )
    und_transform = ImageTransform(
        transform.und_max_image_size,
        transform.und_min_image_size,
        transform.und_patch_size,
        min_pixels=transform.und_min_pixels,
        max_pixels=transform.und_max_pixels,
        downsample_pixels=transform.und_downsample_pixels,
        allow_upscale=transform.allow_upscale,
        image_mean=und_mean,
        image_std=und_std,
    )
    protocol = dataset_config.protocol
    if protocol.use_clean_gen is None:
        raise ValueError("checkpoint dataset config has unresolved use_clean_gen")
    include_clean_gen = protocol.enable_gen_loss and protocol.use_clean_gen
    if include_clean_gen and not model_config.capabilities.generation:
        raise ValueError("use_clean_gen requires model generation capability")
    include_clean_und = model_config.capabilities.understanding
    input_image_protocol = (
        ImageProtocolPlan(
            has_noise_gen=False,
            has_clean_gen=include_clean_gen,
            has_clean_und=include_clean_und,
        )
        if include_clean_gen or include_clean_und
        else None
    )
    generated_image_protocol = (
        ImageProtocolPlan(
            has_noise_gen=True,
            has_clean_gen=include_clean_gen,
            has_clean_und=include_clean_und,
        )
        if model_config.capabilities.generation
        else None
    )
    adapter = DualStreamModelAdapter(
        model=model,
        representation_codec=(
            runtime_resources.representation_codec
            if runtime_resources is not None
            else None
        ),
        flow_parameterization=(
            runtime_resources.flow_parameterization
            if runtime_resources is not None
            else None
        ),
        noise_scale_policy=(
            runtime_resources.noise_scale_policy
            if runtime_resources is not None
            else None
        ),
        tokenizer=tokenizer,
        generation_transform=gen_transform,
        understanding_transform=und_transform,
        input_image_protocol=input_image_protocol,
        generated_image_protocol=generated_image_protocol,
        multi_turn_condition_noise=protocol.multi_turn_condition_noise,
        model_device=torch.device("cuda:0"),
        codec_device=resolved_codec_device,
    )
    return adapter, resolved_codec_device, codec_reserved_bytes


def load_resolved_inference_runtime(
    weight_path: str,
    *,
    configured_model: ModelConfig,
    configured_dataset: DatasetConfig,
    checkpoint_runtime_metadata: Literal["validate", "ignore"] = "ignore",
    expected_backbone: str | None = None,
    max_memory_per_gpu: str | None = None,
    offload_folder: str = "offload",
    codec_device: str = "cuda:0",
    base_weight_path: str | None = None,
) -> LoadedInferenceRuntime:

    weight_path = resolve_inference_weights_path(weight_path)
    checkpoint_dir = (
        weight_path if os.path.isdir(weight_path) else os.path.dirname(weight_path)
    )
    model_config, dataset_config = _resolve_runtime_configs(
        checkpoint_dir,
        configured_model=configured_model,
        configured_dataset=configured_dataset,
        checkpoint_runtime_metadata=checkpoint_runtime_metadata,
    )
    from config.geometry import (
        validate_dataset_capabilities,
        validate_model_position_capacity,
    )

    validate_model_position_capacity(model_config, dataset_config)
    validate_dataset_capabilities(
        dataset_config,
        (("model", model_config),),
    )
    if (
        expected_backbone is not None
        and model_config.backbone.type != expected_backbone
    ):
        raise ValueError(
            f"checkpoint backbone is {model_config.backbone.type!r}, expected "
            f"{expected_backbone!r}"
        )

    adapter, resolved_codec_device, codec_reserved_bytes = _build_model_adapter(
        weight_path,
        model_config=model_config,
        dataset_config=dataset_config,
        max_memory_per_gpu=max_memory_per_gpu,
        offload_folder=offload_folder,
        codec_device=codec_device,
        base_weight_path=base_weight_path,
    )
    return LoadedInferenceRuntime(
        adapter=adapter,
        model_config=model_config,
        dataset_config=dataset_config,
        codec_device=resolved_codec_device,
        codec_reserved_bytes=codec_reserved_bytes,
    )
