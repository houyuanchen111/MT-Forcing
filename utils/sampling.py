from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def timestep_from_noise_level(
    noise_level: torch.Tensor | float,
    *,
    zero_is_clean: bool = True,
) -> torch.Tensor | float:
    return noise_level if zero_is_clean else 1.0 - noise_level


def clean_timestep(*, zero_is_clean: bool = True) -> float:
    return 0.0 if zero_is_clean else 1.0


def apply_timestep_shift(
    timestep: torch.Tensor | float,
    scale: float,
) -> torch.Tensor | float:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("timestep shift scale must be finite and positive")
    return scale * timestep / (1.0 + (scale - 1.0) * timestep)


def build_shifted_timesteps(
    inference_steps: int,
    timestep_shift: float,
    *,
    device: torch.device | int | str,
    zero_is_clean: bool = True,
) -> torch.Tensor:
    if int(inference_steps) != inference_steps or int(inference_steps) <= 0:
        raise ValueError("inference_steps must be a positive integer")
    noise_levels = torch.linspace(
        1.0,
        0.0,
        int(inference_steps) + 1,
        device=device,
        dtype=torch.float32,
    )
    shifted_noise_levels = apply_timestep_shift(noise_levels, timestep_shift)
    return timestep_from_noise_level(
        shifted_noise_levels,
        zero_is_clean=zero_is_clean,
    )


def apply_cfg(
    conditional: torch.Tensor,
    unconditional: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    if conditional.shape != unconditional.shape:
        raise ValueError(
            "conditional and unconditional predictions must have matching shapes"
        )
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("CFG scale must be finite and non-negative")
    return unconditional + scale * (conditional - unconditional)


def apply_cfg_branches(
    conditional: torch.Tensor,
    unconditional_branches: Sequence[tuple[torch.Tensor, float]],
) -> torch.Tensor:

    if not unconditional_branches:
        return conditional
    if len(unconditional_branches) == 1:
        unconditional, scale = unconditional_branches[0]
        return apply_cfg(conditional, unconditional, scale)

    guided = conditional
    for unconditional, scale in unconditional_branches:
        if conditional.shape != unconditional.shape:
            raise ValueError(
                "conditional and unconditional predictions must have matching shapes"
            )
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("CFG scale must be finite and non-negative")
        guided = guided + (scale - 1.0) * (conditional - unconditional)
    return guided


def euler_step(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    timestep: torch.Tensor | float,
    next_timestep: torch.Tensor | float,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if sample.shape != velocity.shape:
        raise ValueError("sample and velocity must have matching shapes")
    if not dtype.is_floating_point:
        raise TypeError("Euler compute dtype must be floating point")
    sample = sample.to(dtype=dtype)
    velocity = velocity.to(device=sample.device, dtype=dtype)
    timestep = torch.as_tensor(timestep, device=sample.device, dtype=dtype)
    next_timestep = torch.as_tensor(next_timestep, device=sample.device, dtype=dtype)
    delta = next_timestep - timestep
    while delta.ndim < sample.ndim:
        delta = delta.unsqueeze(-1)
    return sample + delta * velocity
