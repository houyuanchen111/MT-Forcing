from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from utils.generation_token_layout import GenerationTokenLayout, PatchGrid


def _cast_floating_input_for_module(
    tensor: torch.Tensor,
    module: nn.Module,
) -> torch.Tensor:

    if not tensor.is_floating_point():
        raise TypeError("module floating input must be a floating-point tensor")
    parameter = next(module.parameters(), None)
    if parameter is None:
        raise ValueError("cannot infer input dtype from a module without parameters")
    return tensor.to(
        device=parameter.device,
        dtype=parameter.dtype,
        non_blocking=True,
    )


@dataclass
class GenerationRepresentationCodec:

    token_layout: GenerationTokenLayout
    vae_model: nn.Module | None = None

    def __post_init__(self) -> None:
        if self.token_layout.requires_vae and self.vae_model is None:
            raise ValueError("latent representation requires a VAE")
        if not self.token_layout.requires_vae and self.vae_model is not None:
            raise ValueError("pixel representation must not own a VAE")

    def move_to(self, device: torch.device | int) -> None:
        if self.vae_model is not None:
            self.vae_model.to(device=device, dtype=torch.bfloat16)

    def encode_pixels(
        self, pixels: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> torch.Tensor:

        if pixels.ndim == 3:
            pixels = pixels.unsqueeze(0)
        if pixels.ndim != 4 or pixels.shape[0] != 1:
            raise ValueError("pixels must have shape [C,H,W] or [1,C,H,W]")
        if self.token_layout.requires_vae:
            assert self.vae_model is not None
            if generator is None:
                raise ValueError("generator is required for latent VAE encoding")
            pixels = _cast_floating_input_for_module(pixels, self.vae_model)
            representation = self.vae_model.encode(pixels, generator=generator)
        else:
            representation = pixels
        return self.token_layout.pack(representation[0])

    def unpack_representation_grid(
        self,
        packed: torch.Tensor,
        patch_grid: PatchGrid,
    ) -> torch.Tensor:
        return self.token_layout.unpack_grid(packed, patch_grid).unsqueeze(0)

    def decode_packed_grid(
        self,
        packed: torch.Tensor,
        patch_grid: PatchGrid,
    ) -> torch.Tensor:
        representation = self.unpack_representation_grid(packed, patch_grid)
        if not self.token_layout.requires_vae:
            return representation
        assert self.vae_model is not None
        vae_input = _cast_floating_input_for_module(representation, self.vae_model)
        return self.vae_model.decode(vae_input)

    def decode_packed(
        self,
        packed: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> torch.Tensor:
        return self.decode_packed_grid(
            packed,
            self.token_layout.patch_grid(image_hw),
        )
