from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast

import torch
from torch import nn


@dataclass(frozen=True)
class ModelInferenceCapabilities:

    understanding: bool
    generation: bool


@dataclass(frozen=True)
class SingleImageGenerationMetadata:

    patch_grid: tuple[int, int]
    block_image_indices: torch.LongTensor
    block_token_lens: torch.LongTensor

    @property
    def token_count(self) -> int:
        return self.patch_grid[0] * self.patch_grid[1]


class KVCacheProtocol(Protocol):

    @property
    def seq_lens(self) -> int: ...

    def truncate(self, length: int) -> None: ...


class DualStreamInferenceModelProtocol(Protocol):

    config: Any
    gen_patch_size: int
    und_patch_size: int
    gen_max_num_patch_per_side: int
    vit_max_num_patch_per_side: int

    def inference_capabilities(self) -> ModelInferenceCapabilities: ...

    def new_und_cache(self) -> KVCacheProtocol: ...

    def new_gen_cache(self) -> KVCacheProtocol: ...

    def update_text_cache(
        self,
        token_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        und_past_key_values: KVCacheProtocol,
        gen_past_key_values: KVCacheProtocol,
    ) -> tuple[KVCacheProtocol, torch.Tensor]: ...

    def update_gen_cache(
        self,
        packed_clean_gen: torch.Tensor,
        timesteps: torch.Tensor,
        image_position_hw: torch.LongTensor,
        position_ids: torch.LongTensor,
        und_past_key_values: KVCacheProtocol,
        gen_past_key_values: KVCacheProtocol,
        noise_scales: torch.Tensor | None = None,
    ) -> KVCacheProtocol: ...

    def update_und_image_cache(
        self,
        packed_pixel_values: torch.Tensor,
        image_position_hw: torch.LongTensor,
        position_ids: torch.LongTensor,
        und_past_key_values: KVCacheProtocol,
        gen_past_key_values: KVCacheProtocol,
        image_token_lens: torch.IntTensor | None = None,
    ) -> tuple[KVCacheProtocol, torch.Tensor]: ...

    def predict_generation(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        image_position_hw: torch.LongTensor,
        position_ids: torch.LongTensor,
        und_past_key_values: KVCacheProtocol,
        gen_past_key_values: KVCacheProtocol,
        generation_metadata: SingleImageGenerationMetadata,
        noise_scales: torch.Tensor | None = None,
        next_timesteps: torch.Tensor | None = None,
    ) -> torch.Tensor:

        ...


def require_dual_stream_inference_interface(
    model: nn.Module,
) -> DualStreamInferenceModelProtocol:

    required_callables = (
        "inference_capabilities",
        "new_und_cache",
        "new_gen_cache",
        "update_text_cache",
        "update_gen_cache",
        "update_und_image_cache",
        "predict_generation",
    )
    missing = [
        name for name in required_callables if not callable(getattr(model, name, None))
    ]
    if missing:
        raise TypeError(
            f"{type(model).__name__} does not implement inference methods: "
            + ", ".join(missing)
        )

    typed_model = cast(DualStreamInferenceModelProtocol, model)
    capabilities = typed_model.inference_capabilities()
    if not isinstance(capabilities, ModelInferenceCapabilities):
        raise TypeError(
            "inference_capabilities() must return ModelInferenceCapabilities"
        )
    required_geometry: list[str] = []
    if capabilities.generation:
        required_geometry.extend(("gen_patch_size", "gen_max_num_patch_per_side"))
    if capabilities.understanding:
        required_geometry.extend(("und_patch_size", "vit_max_num_patch_per_side"))
    missing_geometry = [
        name
        for name in required_geometry
        if not isinstance(getattr(model, name, None), int) or getattr(model, name) <= 0
    ]
    if missing_geometry:
        raise TypeError(
            f"{type(model).__name__} has invalid inference geometry: "
            + ", ".join(missing_geometry)
        )
    return typed_model
