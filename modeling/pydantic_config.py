from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, PositiveFloat, PositiveInt, model_validator

from config.base import InferenceBaseConfig
from utils.generation_types import (
    GenerationOutputHead,
    LatentGenerationInputEmbedder,
    PixelGenerationInputEmbedder,
)

LoRATargetModule = Literal[
    "generation_stream.attention_projections", "generation_stream.feed_forward"
]


class NeoQwen3BackboneConfig(InferenceBaseConfig):

    type: Literal["neo_qwen3"] = "neo_qwen3"


class ConvPatchUnderstandingConfig(InferenceBaseConfig):

    type: Literal["conv_patch"] = "conv_patch"
    hidden_size: PositiveInt = 1024


class CommonGenerationConfig(InferenceBaseConfig):
    prediction_type: Literal["clean", "velocity"]
    timestep_zero_is_clean: bool = True
    t_eps: PositiveFloat = 0.05
    noise_scale: PositiveFloat = 1.0
    noise_scale_mode: Literal["constant", "resolution"] = "constant"
    noise_scale_base_image_seq_len: PositiveInt = 64


class LatentGenerationConfig(CommonGenerationConfig):
    representation: Literal["latent"] = "latent"
    prediction_type: Literal["clean", "velocity"] = "velocity"
    input_embedder: LatentGenerationInputEmbedder = "linear"
    output_head: Literal["linear"] = "linear"
    vae_path: str


class PixelMeanFlowConfig(InferenceBaseConfig):

    enabled: bool = False
    fm_ratio: FiniteFloat = Field(default=0.25, ge=0.0, lt=1.0)
    attention_query_chunk_size: PositiveInt = 64
    attention_key_chunk_size: PositiveInt = 1024


class PixelGenerationConfig(CommonGenerationConfig):
    representation: Literal["pixel"] = "pixel"
    prediction_type: Literal["clean", "velocity"] = "clean"
    input_embedder: PixelGenerationInputEmbedder = "bottleneck"
    output_head: GenerationOutputHead = "linear"
    bottleneck_dim: PositiveInt = 128
    noise_scale_max_value: PositiveFloat = 16.0
    add_noise_scale_embedding: bool = False
    meanflow: PixelMeanFlowConfig | None = None

    @model_validator(mode="after")
    def validate_meanflow(self):
        if self.meanflow is not None and not self.meanflow.enabled:
            object.__setattr__(self, "meanflow", None)
        if self.meanflow is not None and self.prediction_type != "clean":
            raise ValueError("pixel MeanFlow requires prediction_type=clean")
        return self


class LoRAConfig(InferenceBaseConfig):

    rank: PositiveInt = 32
    alpha: PositiveFloat = 8.0
    target_modules: tuple[LoRATargetModule, ...] = (
        "generation_stream.attention_projections",
        "generation_stream.feed_forward",
    )

    @model_validator(mode="after")
    def validate_target_modules(self):
        if not self.target_modules:
            raise ValueError("LoRA target_modules must not be empty")
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("LoRA target_modules must be unique")
        return self


class ModelCapabilitiesConfig(InferenceBaseConfig):
    generation: bool = True
    understanding: bool = True


class ModelPositionGeometryConfig(InferenceBaseConfig):

    und_max_num_patch_per_side: PositiveInt = 70
    gen_max_num_patch_per_side: PositiveInt = 4096 // 16


class InferenceSamplingConfig(InferenceBaseConfig):

    solver: Literal["euler"] = "euler"
    inference_steps: PositiveInt = 24
    timestep_shift: PositiveFloat = 3.0
    txt_cfg: FiniteFloat = Field(default=1.0, ge=0.0)
    image_cfg: FiniteFloat = Field(default=1.0, ge=0.0)
    txtimg_cfg: FiniteFloat = Field(default=1.0, ge=0.0)
    solver_state_dtype: Literal["float32"] = "float32"


GenerationConfig = Annotated[
    LatentGenerationConfig | PixelGenerationConfig,
    Field(discriminator="representation"),
]

MODEL_TRAINING_FIELDS = frozenset(
    {"optimizer", "trainability", "ema", "fsdp", "activation_offload"}
)


def runtime_model_values(values: dict[str, object]) -> dict[str, object]:
    return {
        name: value
        for name, value in values.items()
        if name not in MODEL_TRAINING_FIELDS
    }


class ModelConfig(InferenceBaseConfig):
    model_path: str = Field(min_length=1)
    tokenizer_path: str = Field(min_length=1)
    weight_path: str | None = None
    backbone: NeoQwen3BackboneConfig = Field(default_factory=NeoQwen3BackboneConfig)
    understanding: ConvPatchUnderstandingConfig = Field(
        default_factory=ConvPatchUnderstandingConfig
    )
    generation: GenerationConfig = Field(discriminator="representation")
    capabilities: ModelCapabilitiesConfig = Field(
        default_factory=ModelCapabilitiesConfig
    )
    position_geometry: ModelPositionGeometryConfig = Field(
        default_factory=ModelPositionGeometryConfig
    )
    inference_sampling: InferenceSamplingConfig = Field(
        default_factory=InferenceSamplingConfig
    )
    lora: LoRAConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def ignore_saved_training_settings(cls, values: object) -> object:
        return runtime_model_values(values) if isinstance(values, dict) else values

    @model_validator(mode="after")
    def validate_runtime(self) -> ModelConfig:
        if self.inference_sampling.timestep_shift is None:
            raise ValueError("model.inference_sampling.timestep_shift must be explicit")
        if getattr(self.generation, "meanflow", None) is not None:
            if not self.capabilities.generation or self.lora is not None:
                raise ValueError(
                    "MeanFlow requires full generation-enabled U1.5 weights"
                )
        if self.lora is not None and not self.capabilities.generation:
            raise ValueError("generation-stream LoRA requires generation capability")
        return self
