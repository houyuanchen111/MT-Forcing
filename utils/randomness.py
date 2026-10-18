from __future__ import annotations

import hashlib
from enum import IntEnum

import torch


class RandomStream(IntEnum):
    VAE_POSTERIOR = 8
    INFERENCE_TEXT = 12
    INFERENCE_IMAGE = 13
    MULTI_TURN_CONDITION_NOISE = 16


SeedComponent = int | str | IntEnum


def derive_seed(base_seed: int, *components: SeedComponent) -> int:

    if base_seed < 0:
        raise ValueError("base_seed must be non-negative")
    digest = hashlib.blake2b(digest_size=8, person=b"bagel-rng-v1")
    for component in (base_seed, *components):
        if isinstance(component, IntEnum):
            component = int(component)
        if isinstance(component, int):
            encoded = str(component).encode("ascii")
            tag = b"i"
        elif isinstance(component, str):
            encoded = component.encode("utf-8")
            tag = b"s"
        else:
            raise TypeError(f"unsupported seed component: {type(component).__name__}")
        digest.update(tag)
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return int.from_bytes(digest.digest(), "little") & ((1 << 63) - 1)


def make_torch_generator(
    device: torch.device | str | int,
    base_seed: int,
    *components: SeedComponent,
) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(
        derive_seed(base_seed, *components)
    )


def randn_like(tensor: torch.Tensor, *, generator: torch.Generator) -> torch.Tensor:

    return torch.randn(
        tensor.shape,
        dtype=tensor.dtype,
        layout=tensor.layout,
        device=tensor.device,
        generator=generator,
    )
