from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import torch

from utils.generation_types import (
    GENERATION_REPRESENTATIONS,
    GenerationRepresentation,
)
from utils.tensor_layout import patch_position_hw, patchify_chw, unpatchify_chw

PatchGrid: TypeAlias = tuple[int, int]


@dataclass(frozen=True)
class GenerationTokenLayout:

    representation: GenerationRepresentation
    pixel_patch_size: int
    representation_patch_size: int
    representation_channels: int

    def __post_init__(self) -> None:
        if self.representation not in GENERATION_REPRESENTATIONS:
            raise ValueError(
                f"unknown generation representation {self.representation!r}"
            )
        for name in (
            "pixel_patch_size",
            "representation_patch_size",
            "representation_channels",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.representation == "pixel" and (
            self.representation_patch_size != self.pixel_patch_size
            or self.representation_channels != 3
        ):
            raise ValueError(
                "pixel representation requires RGB channels and identical "
                "pixel/representation patch sizes"
            )

    @property
    def feature_dim(self) -> int:
        return self.representation_patch_size**2 * self.representation_channels

    @property
    def requires_vae(self) -> bool:
        return self.representation == "latent"

    def patch_grid(self, image_hw: tuple[int, int]) -> PatchGrid:
        height, width = map(int, image_hw)
        if height % self.pixel_patch_size or width % self.pixel_patch_size:
            raise ValueError(
                f"image size {(height, width)} must be divisible by "
                f"pixel_patch_size={self.pixel_patch_size}"
            )
        return height // self.pixel_patch_size, width // self.pixel_patch_size

    def image_hw(self, patch_grid: PatchGrid) -> tuple[int, int]:
        return (
            int(patch_grid[0]) * self.pixel_patch_size,
            int(patch_grid[1]) * self.pixel_patch_size,
        )

    def token_count(self, image_hw: tuple[int, int]) -> int:
        grid_height, grid_width = self.patch_grid(image_hw)
        return grid_height * grid_width

    def pack(self, tensor: torch.Tensor) -> torch.Tensor:
        return patchify_chw(tensor, self.representation_patch_size)

    def unpack_grid(
        self,
        packed: torch.Tensor,
        patch_grid: PatchGrid,
    ) -> torch.Tensor:
        return unpatchify_chw(
            packed,
            patch_grid=patch_grid,
            patch_size=self.representation_patch_size,
            channels=self.representation_channels,
        )

    def position_hw(self, image_hw: tuple[int, int]) -> torch.LongTensor:
        return patch_position_hw(
            int(image_hw[0]),
            int(image_hw[1]),
            self.pixel_patch_size,
        )
