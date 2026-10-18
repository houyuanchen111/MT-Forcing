from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, Sequence

from pydantic import (
    Field,
    FiniteFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from config.base import InferenceBaseConfig
from config.geometry import resolve_and_validate_data_model_geometry
from data.pydantic_config import (
    DATASET_TRAINING_FIELDS,
    PACKING_TRAINING_FIELDS,
    DatasetConfig,
)
from modeling.pydantic_config import MODEL_TRAINING_FIELDS, ModelConfig


class InferenceModelConfig(ModelConfig):
    weight_path: str = Field(min_length=1)
    base_weight_path: str | None = None

    def to_runtime_config(self) -> ModelConfig:
        return ModelConfig.model_validate(self.model_dump(exclude={"base_weight_path"}))


class InferenceDatasetConfig(DatasetConfig):
    def to_runtime_config(self) -> DatasetConfig:
        return DatasetConfig.model_validate(self.model_dump())


class HistoryWindowConfig(InferenceBaseConfig):

    max_images: int | None = Field(default=None, strict=True, ge=1)
    keep_initial_image: bool = Field(default=True, strict=True)


class InferenceOptionsConfig(InferenceBaseConfig):

    output_dir: str = Field(min_length=1)
    checkpoint_runtime_metadata: Literal["validate", "ignore"] = "ignore"
    codec_device: str = "cuda:0"
    max_memory_per_gpu: str | None = None
    offload_folder: str = "offload"
    seed: int = Field(default=42, ge=0)
    max_text_tokens: PositiveInt = 2048
    inference_steps: PositiveInt | None = 50
    timestep_shift: PositiveFloat | None = 3.0
    txt_cfg: FiniteFloat | None = Field(default=4.0, ge=0.0)
    image_cfg: FiniteFloat | None = Field(default=None, ge=0.0)
    txtimg_cfg: FiniteFloat | None = Field(default=None, ge=0.0)
    history_window: HistoryWindowConfig = Field(default_factory=HistoryWindowConfig)


class InferenceConfig(InferenceBaseConfig):

    schema_version: Literal[2] = 2
    model: InferenceModelConfig
    dataset: InferenceDatasetConfig
    inference: InferenceOptionsConfig

    @model_validator(mode="after")
    def validate_editing(self):
        if not (
            self.model.capabilities.generation
            and self.model.capabilities.understanding
        ):
            raise ValueError(
                "image editing requires generation and understanding capabilities"
            )
        if getattr(self.model.generation, "meanflow", None) is not None:
            sampling = self.model.inference_sampling
            if (
                self.inference.inference_steps is not None
                and self.inference.inference_steps != sampling.inference_steps
            ) or (
                self.inference.timestep_shift is not None
                and self.inference.timestep_shift != sampling.timestep_shift
            ):
                raise ValueError("MeanFlow inference must use the trained solver grid")
        return self

    def runtime_configs(self) -> tuple[ModelConfig, DatasetConfig]:
        model_config = self.model.to_runtime_config()
        dataset_config = resolve_and_validate_data_model_geometry(
            model_config,
            self.dataset.to_runtime_config(),
        )
        return model_config, dataset_config


_IGNORED_MODEL_FIELDS = MODEL_TRAINING_FIELDS
_IGNORED_DATASET_FIELDS = DATASET_TRAINING_FIELDS
_IGNORED_PACKING_FIELDS = PACKING_TRAINING_FIELDS


def _drop_training_only_fields(values: dict) -> dict:

    selected = dict(values)
    selected.pop("trainer", None)

    model_values = dict(selected.get("model", {}))
    for field in _IGNORED_MODEL_FIELDS:
        model_values.pop(field, None)
    selected["model"] = model_values

    dataset_values = dict(selected.get("dataset", {}))
    for field in _IGNORED_DATASET_FIELDS:
        dataset_values.pop(field, None)
    packing_values = dict(dataset_values.get("packing", {}))
    for field in _IGNORED_PACKING_FIELDS:
        packing_values.pop(field, None)
    dataset_values["packing"] = packing_values
    selected["dataset"] = dataset_values
    return selected


def load_inference_config(argv: Sequence[str] | None = None) -> InferenceConfig:
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description="Multi-turn image editing")
    parser.add_argument("--config", required=True, help="Inference YAML path")
    parser.add_argument(
        "overrides",
        nargs="*",
        help=(
            "Optional OmegaConf dot-list overrides, e.g. "
            "model.weight_path=/path/to/ema.safetensors"
        ),
    )
    args = parser.parse_args(argv)

    path = Path(args.config)
    raw = OmegaConf.load(path)
    if args.overrides:
        raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(args.overrides))
    values = OmegaConf.to_container(raw, resolve=True, throw_on_missing=True)
    if not isinstance(values, dict):
        raise TypeError("inference config must be a mapping")
    return InferenceConfig.model_validate(_drop_training_only_fields(values))
