from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

RopeType = Literal["NeoUnify3D", "MM3DRope"]
ROPE_TYPES = ("NeoUnify3D", "MM3DRope")


@dataclass(frozen=True)
class MultimodalRopeLayout:

    rope_type: RopeType

    def __post_init__(self) -> None:
        if self.rope_type not in ROPE_TYPES:
            raise ValueError(
                f"unknown rope_type {self.rope_type!r}; choose from {ROPE_TYPES}"
            )

    @property
    def image_span(self) -> int:

        return 1

    def text_position_ids(
        self,
        temporal_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        temporal_ids = temporal_ids.reshape(-1)
        if self.rope_type == "MM3DRope":
            return temporal_ids[:, None].expand(-1, 3).clone()
        positions = torch.zeros(
            (temporal_ids.numel(), 3),
            dtype=temporal_ids.dtype,
            device=temporal_ids.device,
        )
        positions[:, 0] = temporal_ids
        return positions

    def image_position_ids(
        self,
        temporal_ids: torch.LongTensor,
        spatial_position_hw: torch.LongTensor,
    ) -> torch.LongTensor:
        temporal_ids = temporal_ids.reshape(-1)
        if spatial_position_hw.ndim != 2 or spatial_position_hw.shape[1] != 2:
            raise ValueError("spatial_position_hw must have shape [num_tokens, 2]")
        spatial_position_hw = spatial_position_hw.to(temporal_ids.device)
        if temporal_ids.numel() != spatial_position_hw.shape[0]:
            raise ValueError("temporal and spatial positions must have equal length")
        return torch.cat((temporal_ids[:, None], spatial_position_hw), dim=-1)


def validate_position_hw(
    position_hw: torch.LongTensor,
    max_num_patch_per_side: int,
) -> None:
    if max_num_patch_per_side <= 0:
        raise ValueError("max_num_patch_per_side must be positive")
    if position_hw.ndim != 2 or position_hw.shape[1] != 2:
        raise ValueError("position_hw must have shape [num_tokens, 2]")
    h, w = position_hw.unbind(dim=-1)
    if bool(
        torch.any(
            (h < 0)
            | (w < 0)
            | (h >= max_num_patch_per_side)
            | (w >= max_num_patch_per_side)
        ).item()
    ):
        raise ValueError(
            f"position_hw exceeds position-grid capacity {max_num_patch_per_side}"
        )
