from __future__ import annotations

import torch
from torch import nn


class Neo3DRotaryEmbedding(nn.Module):

    def __init__(
        self, head_dim: int, *, temporal_theta: float, spatial_theta: float
    ) -> None:
        super().__init__()
        if head_dim % 8:
            raise ValueError("Neo 3D RoPE requires head_dim divisible by eight")

        temporal_dim = head_dim // 2
        spatial_dim = head_dim // 4
        temporal_inv_freq = 1.0 / (
            temporal_theta
            ** (torch.arange(0, temporal_dim, 2, dtype=torch.float32) / temporal_dim)
        )
        spatial_inv_freq = 1.0 / (
            spatial_theta
            ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
        )
        self.register_buffer("temporal_inv_freq", temporal_inv_freq, persistent=False)
        self.register_buffer("spatial_inv_freq", spatial_inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.LongTensor, *, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim != 2 or position_ids.shape[1] != 3:
            raise ValueError("position_ids must have shape [num_tokens, 3]")

        temporal_angles = (
            position_ids[:, 0, None].float() * self.temporal_inv_freq[None, :]
        )
        spatial_angles = (
            position_ids[:, 1:, None].float() * self.spatial_inv_freq[None, None, :]
        )
        temporal_cos, temporal_sin = temporal_angles.cos(), temporal_angles.sin()
        spatial_cos, spatial_sin = spatial_angles.cos(), spatial_angles.sin()

        cos = torch.cat(
            (
                temporal_cos,
                temporal_cos,
                spatial_cos[:, 0],
                spatial_cos[:, 0],
                spatial_cos[:, 1],
                spatial_cos[:, 1],
            ),
            dim=-1,
        )
        sin = torch.cat(
            (
                temporal_sin,
                temporal_sin,
                spatial_sin[:, 0],
                spatial_sin[:, 0],
                spatial_sin[:, 1],
                spatial_sin[:, 1],
            ),
            dim=-1,
        )
        return cos.to(dtype).unsqueeze(1), sin.to(dtype).unsqueeze(1)


def apply_3d_rope(
    states: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:

    cos, sin = rope
    expected_shape = (states.shape[0], 1, states.shape[-1])
    if cos.shape != expected_shape or sin.shape != expected_shape:
        raise ValueError(f"3D RoPE coefficients must have shape {expected_shape}")
    temporal, spatial = states.chunk(2, dim=-1)
    height, width = spatial.chunk(2, dim=-1)
    temporal_first, temporal_second = temporal.chunk(2, dim=-1)
    height_first, height_second = height.chunk(2, dim=-1)
    width_first, width_second = width.chunk(2, dim=-1)
    rotated = torch.cat(
        (
            -temporal_second,
            temporal_first,
            -height_second,
            height_first,
            -width_second,
            width_first,
        ),
        dim=-1,
    )
    return states * cos + rotated * sin
