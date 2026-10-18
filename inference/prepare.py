from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from config.inference_config import InferenceConfig
from modeling.checkpoint_dependencies import validate_external_dependency_manifest
from modeling.checkpoint_weights import (
    resolve_inference_weights_path,
    validate_safetensors_checkpoint_keys,
)
from modeling.runtime_metadata import validate_runtime_metadata_manifest


def config_from_checkpoint(
    checkpoint: str,
    *,
    output_dir: str,
    model_path: str | None = None,
    tokenizer_path: str | None = None,
) -> InferenceConfig:

    weights = Path(resolve_inference_weights_path(checkpoint)).resolve()
    directory = weights if weights.is_dir() else weights.parent
    validate_runtime_metadata_manifest(str(directory))
    with (directory / "model_config.yaml").open(encoding="utf-8") as handle:
        model = yaml.safe_load(handle)
    with (directory / "dataset_config.yaml").open(encoding="utf-8") as handle:
        dataset = yaml.safe_load(handle)
    if not isinstance(model, dict) or not isinstance(dataset, dict):
        raise ValueError("checkpoint model/dataset metadata must be mappings")
    model["weight_path"] = str(weights)
    if model_path is not None:
        model["model_path"] = model_path
    if tokenizer_path is not None:
        model["tokenizer_path"] = tokenizer_path
    dataset.pop("source", None)
    config = InferenceConfig.model_validate(
        {
            "model": model,
            "dataset": dataset,
            "inference": {
                "output_dir": output_dir,
                "inference_steps": None,
                "timestep_shift": None,
                "txt_cfg": None,
                "image_cfg": None,
                "txtimg_cfg": None,
            },
        }
    )
    runtime_model, _ = config.runtime_configs()
    validate_external_dependency_manifest(directory, runtime_model)
    return config


def check_checkpoint(config: InferenceConfig) -> dict[str, object]:

    from accelerate import init_empty_weights

    from modeling.generation_runtime_resources import GenerationRuntimeResources
    from modeling.model_builder import build_model, build_model_tokenizer

    model_config, dataset_config = config.runtime_configs()
    resources = (
        GenerationRuntimeResources.setup(model_config, dataset_config)
        if model_config.capabilities.generation
        else None
    )
    with init_empty_weights():
        model = build_model(
            model_config,
            dataset_config,
            generation_token_layout=(
                resources.representation_codec.token_layout if resources else None
            ),
        )
    validate_safetensors_checkpoint_keys(model, config.model.weight_path)
    tokenizer = build_model_tokenizer(model_config, model)
    return {
        "backbone": model_config.backbone.type,
        "tensor_count": len(model.state_dict()),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "tokenizer_size": len(tokenizer.tok),
        "sampling": model_config.inference_sampling.model_dump(mode="json"),
        "validation": "all tensor names/shapes and tokenizer checked; no GPU forward",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Export a portable inference YAML from a saved U1.5 role checkpoint.')
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config-output", required=True)
    parser.add_argument("--output-dir", default="outputs/inference")
    parser.add_argument(
        "--model-path", help="Explicit relocated architecture directory"
    )
    parser.add_argument(
        "--tokenizer-path", help="Explicit relocated extended tokenizer"
    )
    parser.add_argument("--check-weights", action="store_true")
    args = parser.parse_args()
    path = Path(args.config_output)
    if path.exists():
        raise FileExistsError(f"configuration already exists: {path}")
    config = config_from_checkpoint(
        args.checkpoint,
        output_dir=args.output_dir,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
    )
    if args.check_weights:
        print(json.dumps(check_checkpoint(config), indent=2))
    config.save(path)
    print(f"Saved inference configuration: {path}")


if __name__ == "__main__":
    main()
