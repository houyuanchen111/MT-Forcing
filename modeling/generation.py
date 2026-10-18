from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from modeling.generation_components import ConvPixelHead, PackedConvPatchEmbedder
from utils.generation_token_layout import GenerationTokenLayout
from utils.generation_types import (
    GENERATION_INPUT_EMBEDDERS,
    GENERATION_OUTPUT_HEADS,
    GenerationInputEmbedder,
    GenerationOutputHead,
)


@dataclass(frozen=True)
class GenerationModuleSpec:

    token_layout: GenerationTokenLayout
    input_embedder: GenerationInputEmbedder
    output_head: GenerationOutputHead
    bottleneck_dim: int = 128
    vision_hidden_size: int = 1024
    merge_size: int = 2


class PackedBottleneckPatchEmbed(nn.Module):

    def __init__(self, patch_size: int, bottleneck_dim: int, hidden_size: int):
        super().__init__()
        patch_dim = int(patch_size) ** 2 * 3
        self.proj1 = nn.Linear(patch_dim, bottleneck_dim, bias=False)
        self.proj2 = nn.Linear(bottleneck_dim, hidden_size, bias=True)

    def forward(self, packed_pixel_patches: torch.Tensor) -> torch.Tensor:
        return self.proj2(self.proj1(packed_pixel_patches))


@dataclass(frozen=True)
class GenerationModules:

    input_embedder: nn.Module
    output_head: nn.Module


def build_generation_modules(
    spec: GenerationModuleSpec,
    *,
    hidden_size: int,
) -> GenerationModules:

    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive")

    token_layout = spec.token_layout
    if token_layout.representation == "latent":
        if spec.input_embedder != "linear" or spec.output_head != "linear":
            raise ValueError("latent representation requires linear adapters")
        return GenerationModules(
            input_embedder=nn.Linear(token_layout.feature_dim, hidden_size),
            output_head=nn.Linear(hidden_size, token_layout.feature_dim),
        )

    if token_layout.representation != "pixel":
        raise ValueError(
            f"unknown generation representation {token_layout.representation!r}"
        )

    if spec.input_embedder == "bottleneck":
        input_module = PackedBottleneckPatchEmbed(
            token_layout.pixel_patch_size, spec.bottleneck_dim, hidden_size
        )
    elif spec.input_embedder == "conv_patch":
        if token_layout.pixel_patch_size % spec.merge_size:
            raise ValueError("gen_patch_size must be divisible by merge_size")
        input_module = PackedConvPatchEmbedder(
            patch_size=token_layout.pixel_patch_size // spec.merge_size,
            merge_size=spec.merge_size,
            hidden_size=spec.vision_hidden_size,
            output_size=hidden_size,
        )
    else:
        raise ValueError(
            f"unknown generation input embedder {spec.input_embedder!r}; "
            f"choose from {GENERATION_INPUT_EMBEDDERS}"
        )

    if spec.output_head == "linear":
        output_module = nn.Linear(hidden_size, token_layout.feature_dim)
    elif spec.output_head == "mlp":
        output_module = nn.Sequential(
            nn.Linear(hidden_size, 4096),
            nn.GELU(),
            nn.Linear(4096, token_layout.feature_dim),
        )
    elif spec.output_head == "conv":
        if token_layout.pixel_patch_size != 32:
            raise ValueError("the convolutional pixel head requires gen_patch_size=32")
        output_module = ConvPixelHead(hidden_size)
    else:
        raise ValueError(
            f"unknown generation output head {spec.output_head!r}; "
            f"choose from {GENERATION_OUTPUT_HEADS}"
        )

    return GenerationModules(
        input_embedder=input_module,
        output_head=output_module,
    )
