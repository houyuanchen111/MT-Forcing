from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch

NoiseScaleMode: TypeAlias = Literal["constant", "resolution"]


@dataclass(frozen=True)
class GenerationNoiseScalePolicy:

    scale: float = 1.0
    mode: NoiseScaleMode = "constant"
    base_image_seq_len: int = 64

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError("noise scale must be positive")
        if self.mode not in ("constant", "resolution"):
            raise ValueError(f"unknown noise scale mode {self.mode!r}")
        if self.base_image_seq_len <= 0:
            raise ValueError("base_image_seq_len must be positive")

    def for_token_count(self, token_count: int) -> float:
        if token_count <= 0:
            raise ValueError("token_count must be positive")
        if self.mode == "constant":
            return float(self.scale)
        return (
            float(self.scale)
            * (float(token_count) / float(self.base_image_seq_len)) ** 0.5
        )

    def expand_for_blocks(
        self,
        block_token_lens: torch.Tensor,
        *,
        expected_length: int,
    ) -> torch.Tensor:
        block_scales = block_token_lens.to(dtype=torch.float32)
        if self.mode == "constant":
            block_scales = block_scales.new_full(block_scales.shape, self.scale)
        else:
            block_scales = self.scale * (block_scales / self.base_image_seq_len).sqrt()
        packed = torch.repeat_interleave(block_scales, block_token_lens)
        padding = int(expected_length) - packed.numel()
        if padding < 0:
            raise ValueError("generation block lengths exceed packed generation length")
        if padding:
            packed = torch.cat((packed, packed.new_ones(padding)))
        return packed
