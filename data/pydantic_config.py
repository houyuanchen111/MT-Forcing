from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, PositiveInt, model_validator

from config.base import InferenceBaseConfig


class PixelBudgetConfig(InferenceBaseConfig):

    pixel_counts: tuple[PositiveInt, ...] = ()
    probabilities: tuple[float, ...] = ()

    @model_validator(mode="after")
    def validate_distribution(self):
        if len(self.pixel_counts) != len(self.probabilities):
            raise ValueError(
                "pixel_budget.pixel_counts and pixel_budget.probabilities "
                "must have equal length"
            )
        if any(
            not math.isfinite(probability) or probability < 0
            for probability in self.probabilities
        ):
            raise ValueError(
                "pixel_budget.probabilities must be finite and non-negative"
            )
        if self.probabilities and not any(
            probability > 0 for probability in self.probabilities
        ):
            raise ValueError("pixel_budget.probabilities must have a positive total")
        return self


class MultiTurnConditionNoiseConfig(InferenceBaseConfig):

    enabled: bool = False
    std: float = Field(default=0.01, ge=0.0, le=0.1)
    probability: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_enabled_noise(self):
        if self.enabled and self.std <= 0:
            raise ValueError(
                "multi_turn_condition_noise.std must be positive when enabled"
            )
        return self


class JointDenoisingConfig(InferenceBaseConfig):

    enabled: bool = False
    shared_timestep: bool = True
    bidirectional_attention: bool = True
    loss_reduction: Literal["token", "round"] = "round"

    @model_validator(mode="after")
    def validate_enabled_policy(self):
        if self.enabled and not self.shared_timestep:
            raise ValueError(
                "joint_denoising.enabled=true requires shared_timestep=true"
            )
        if self.enabled and not self.bidirectional_attention:
            raise ValueError(
                "joint_denoising.enabled=true requires bidirectional_attention=true"
            )
        if self.enabled and self.loss_reduction != "round":
            raise ValueError(
                "joint_denoising.enabled=true requires loss_reduction='round'"
            )
        return self


class DatasetProtocolConfig(InferenceBaseConfig):

    thinking_method: Literal["tag", "none"] = "tag"
    supervise_think_start: bool = False
    force_supervise_think_end: bool = False
    enable_und_loss: bool = True
    enable_gen_loss: bool = True
    use_clean_gen: bool | None = None
    always_supervise_im_end: bool = False
    interleave_imend_drop_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    cfg_txt_uncond_drop_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    cfg_img_uncond_drop_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    cfg_txt_img_uncond_drop_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    keep_system_prompt_in_text_dropout: bool = True
    multi_turn_condition_noise: MultiTurnConditionNoiseConfig = Field(
        default_factory=MultiTurnConditionNoiseConfig
    )
    joint_denoising: JointDenoisingConfig = Field(default_factory=JointDenoisingConfig)

    @model_validator(mode="after")
    def validate_condition_dropout_distribution(self):
        probabilities = (
            self.cfg_txt_uncond_drop_prob,
            self.cfg_img_uncond_drop_prob,
            self.cfg_txt_img_uncond_drop_prob,
        )
        if any(not math.isfinite(probability) for probability in probabilities):
            raise ValueError("CFG condition-dropout probabilities must be finite")
        if sum(probabilities) > 1.0 + 1e-12:
            raise ValueError(
                "cfg_txt_uncond_drop_prob + cfg_img_uncond_drop_prob + "
                "cfg_txt_img_uncond_drop_prob must not exceed 1"
            )
        return self


class DatasetImageTransformConfig(InferenceBaseConfig):

    allow_upscale: bool = False
    und_patch_size: PositiveInt = 14
    gen_patch_size: PositiveInt = 16
    und_max_image_size: PositiveInt = 448
    und_min_image_size: PositiveInt = 224
    gen_max_image_size: PositiveInt = 512
    gen_min_image_size: PositiveInt = 256
    und_image_normalization: Literal["auto", "bagel", "imagenet"] = "auto"
    und_min_pixels: PositiveInt | None = None
    und_max_pixels: PositiveInt | None = None
    und_downsample_pixels: PositiveInt | None = None
    gen_min_pixels: PositiveInt | None = None
    gen_max_pixels: PositiveInt | None = None
    gen_downsample_pixels: PositiveInt | None = None
    pixel_budget: PixelBudgetConfig = Field(default_factory=PixelBudgetConfig)

    @model_validator(mode="after")
    def validate_resize_limits(self):
        for branch in ("und", "gen"):
            min_pixels_name = f"{branch}_min_pixels"
            max_pixels_name = f"{branch}_max_pixels"
            if getattr(self, min_pixels_name) is None:
                object.__setattr__(
                    self,
                    min_pixels_name,
                    getattr(self, f"{branch}_min_image_size") ** 2,
                )
            if getattr(self, max_pixels_name) is None:
                object.__setattr__(
                    self,
                    max_pixels_name,
                    getattr(self, f"{branch}_max_image_size") ** 2,
                )
            if getattr(self, f"{branch}_min_image_size") > getattr(
                self, f"{branch}_max_image_size"
            ):
                raise ValueError(
                    f"{branch}_min_image_size must not exceed {branch}_max_image_size"
                )
            if getattr(self, min_pixels_name) > getattr(self, max_pixels_name):
                raise ValueError(f"{min_pixels_name} must not exceed {max_pixels_name}")
            downsample_pixels_name = f"{branch}_downsample_pixels"
            downsample_pixels = getattr(self, downsample_pixels_name)
            if downsample_pixels is not None and not (
                getattr(self, min_pixels_name)
                <= downsample_pixels
                <= getattr(self, max_pixels_name)
            ):
                raise ValueError(
                    f"{downsample_pixels_name} must be within "
                    f"[{min_pixels_name}, {max_pixels_name}]"
                )
            patch_size = getattr(self, f"{branch}_patch_size")
            for edge in ("min", "max"):
                image_size = getattr(self, f"{branch}_{edge}_image_size")
                if image_size % patch_size:
                    raise ValueError(
                        f"{branch}_{edge}_image_size={image_size} must be divisible "
                        f"by {branch}_patch_size={patch_size}"
                    )
        return self


class DatasetPackingConfig(InferenceBaseConfig):

    rope_type: Literal["NeoUnify3D", "MM3DRope"] = "NeoUnify3D"


DATASET_TRAINING_FIELDS = frozenset(
    {"source", "loader", "timestep_sampling", "visualization_source"}
)
PACKING_TRAINING_FIELDS = frozenset(
    {
        "expected_num_tokens",
        "max_num_tokens_per_sample",
        "max_num_tokens",
        "prefer_buffer_before",
        "max_buffer_size",
    }
)


def runtime_dataset_values(values: dict[str, object]) -> dict[str, object]:
    selected = {
        name: value
        for name, value in values.items()
        if name not in DATASET_TRAINING_FIELDS
    }
    if isinstance(selected.get("packing"), dict):
        selected["packing"] = {
            name: value
            for name, value in selected["packing"].items()
            if name not in PACKING_TRAINING_FIELDS
        }
    return selected


class DatasetConfig(InferenceBaseConfig):
    packing: DatasetPackingConfig = Field(default_factory=DatasetPackingConfig)
    protocol: DatasetProtocolConfig = Field(default_factory=DatasetProtocolConfig)
    image_transform: DatasetImageTransformConfig = Field(
        default_factory=DatasetImageTransformConfig
    )

    @model_validator(mode="before")
    @classmethod
    def ignore_saved_training_settings(cls, values: object) -> object:
        return runtime_dataset_values(values) if isinstance(values, dict) else values

    @model_validator(mode="after")
    def require_sequential_protocol(self) -> DatasetConfig:
        if self.protocol.joint_denoising.enabled:
            raise ValueError(
                "this U1.5 release supports sequential inference; joint-denoising checkpoints are unsupported"
            )
        return self
