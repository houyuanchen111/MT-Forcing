from __future__ import annotations

import torch
from torch import nn


def build_2d_subpatch_position_ids(
    position_hw: torch.LongTensor,
    *,
    merge_size: int,
) -> torch.LongTensor:

    if merge_size <= 0:
        raise ValueError("merge_size must be positive")
    if position_hw.ndim != 2 or position_hw.shape[1] != 2:
        raise ValueError("position_hw must have shape [num_tokens, 2]")
    h, w = position_hw.unbind(dim=-1)
    offsets = torch.arange(merge_size, device=position_hw.device)
    sub_h = h[:, None, None] * merge_size + offsets[None, :, None]
    sub_w = w[:, None, None] * merge_size + offsets[None, None, :]
    sub_h = sub_h.expand(-1, -1, merge_size).reshape(-1)
    sub_w = sub_w.expand(-1, merge_size, -1).reshape(-1)
    return torch.stack((sub_h, sub_w), dim=-1)


class Vision2DRotaryEmbedding(nn.Module):

    def __init__(self, dim: int, *, theta: float = 10_000.0) -> None:
        super().__init__()
        if dim % 4:
            raise ValueError("2D RoPE requires feature dimension divisible by four")
        axis_dim = dim // 2
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_axis(
        self, states: torch.Tensor, positions: torch.LongTensor
    ) -> torch.Tensor:
        angles = positions.float().unsqueeze(1) * self.inv_freq.unsqueeze(0)
        cos, sin = angles.cos().to(states.dtype), angles.sin().to(states.dtype)
        even, odd = states[..., 0::2], states[..., 1::2]
        output = torch.empty_like(states)
        output[..., 0::2] = even * cos - odd * sin
        output[..., 1::2] = even * sin + odd * cos
        return output

    def forward(
        self, states: torch.Tensor, position_ids: torch.LongTensor
    ) -> torch.Tensor:
        if states.ndim != 2:
            raise ValueError("states must have shape [num_tokens, feature_dim]")
        if position_ids.shape != (states.shape[0], 2):
            raise ValueError("position_ids must have shape [num_tokens, 2]")
        if states.shape[-1] != self.inv_freq.numel() * 4:
            raise ValueError("states feature dimension does not match 2D RoPE")
        x_part, y_part = states.chunk(2, dim=-1)
        return torch.cat(
            (
                self._apply_axis(x_part, position_ids[:, 1]),
                self._apply_axis(y_part, position_ids[:, 0]),
            ),
            dim=-1,
        )


class PackedConvPatchEmbedder(nn.Module):

    def __init__(
        self,
        *,
        patch_size: int,
        merge_size: int,
        hidden_size: int,
        output_size: int,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)
        self.effective_patch_size = self.patch_size * self.merge_size
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.patch_embedding = nn.Conv2d(
            3, self.hidden_size, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.dense_embedding = nn.Conv2d(
            self.hidden_size,
            self.output_size,
            kernel_size=self.merge_size,
            stride=self.merge_size,
        )
        self.gelu = nn.GELU()
        self.rotary_pos_emb = Vision2DRotaryEmbedding(self.hidden_size)

    def forward(
        self,
        packed_pixel_patches: torch.Tensor,
        position_hw: torch.LongTensor,
    ) -> torch.Tensor:
        token_count = packed_pixel_patches.shape[0]
        expected_dim = 3 * self.effective_patch_size**2
        if (
            packed_pixel_patches.ndim != 2
            or packed_pixel_patches.shape[1] != expected_dim
        ):
            raise ValueError(
                f"packed pixels must have shape [N, {expected_dim}], got "
                f"{tuple(packed_pixel_patches.shape)}"
            )
        if position_hw.shape != (token_count, 2):
            raise ValueError(
                "position_hw must have shape "
                f"{(token_count, 2)}, got {tuple(position_hw.shape)}"
            )
        pixels = (
            packed_pixel_patches.view(
                token_count,
                self.effective_patch_size,
                self.effective_patch_size,
                3,
            )
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        subpatches = (
            pixels.view(
                token_count,
                3,
                self.merge_size,
                self.patch_size,
                self.merge_size,
                self.patch_size,
            )
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1, 3, self.patch_size, self.patch_size)
        )
        hidden = self.gelu(self.patch_embedding(subpatches)).flatten(1)
        subpatch_position_ids = build_2d_subpatch_position_ids(
            position_hw,
            merge_size=self.merge_size,
        )
        hidden = self.rotary_pos_emb(hidden.float(), subpatch_position_ids).to(
            self.patch_embedding.weight.dtype
        )
        hidden = hidden.view(
            token_count, self.merge_size, self.merge_size, self.hidden_size
        ).permute(0, 3, 1, 2)
        return self.dense_embedding(hidden).flatten(1)


class ConvPixelHead(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int = 1024) -> None:
        super().__init__()
        if input_dim % 4 or hidden_dim % 4:
            raise ValueError("channel widths must be divisible by four")
        self.ps1 = nn.PixelShuffle(2)
        self.conv1 = nn.Conv2d(input_dim // 4, hidden_dim, 3, padding=1)
        self.act1 = nn.GELU()
        self.ps2 = nn.PixelShuffle(2)
        self.conv2 = nn.Conv2d(hidden_dim // 4, 192, 3, padding=1)
        self.ps3 = nn.PixelShuffle(8)

    def forward(self, hidden_2d: torch.Tensor) -> torch.Tensor:
        hidden_2d = self.act1(self.conv1(self.ps1(hidden_2d)))
        return self.ps3(self.conv2(self.ps2(hidden_2d)))
