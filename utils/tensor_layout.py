from __future__ import annotations

import torch


def patchify_chw(image: torch.Tensor, patch_size: int) -> torch.Tensor:
    if image.ndim != 3:
        raise ValueError(f"image must have shape [C,H,W], got {tuple(image.shape)}")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    channels, height, width = image.shape
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"image shape {(height, width)} must be divisible by patch_size "
            f"{patch_size}"
        )
    grid_height = height // patch_size
    grid_width = width // patch_size
    return (
        image.reshape(
            channels,
            grid_height,
            patch_size,
            grid_width,
            patch_size,
        )
        .permute(1, 3, 2, 4, 0)
        .reshape(grid_height * grid_width, patch_size**2 * channels)
    )


def unpatchify_chw(
    patches: torch.Tensor,
    *,
    patch_grid: tuple[int, int],
    patch_size: int,
    channels: int,
) -> torch.Tensor:
    if patches.ndim != 2:
        raise ValueError(f"patches must have shape [N,D], got {tuple(patches.shape)}")
    grid_height, grid_width = patch_grid
    if grid_height <= 0 or grid_width <= 0:
        raise ValueError("patch_grid dimensions must be positive")
    if patch_size <= 0 or channels <= 0:
        raise ValueError("patch_size and channels must be positive")
    expected_shape = (
        grid_height * grid_width,
        patch_size**2 * channels,
    )
    if tuple(patches.shape) != expected_shape:
        raise ValueError(
            f"patches must have shape {expected_shape}, got {tuple(patches.shape)}"
        )
    return (
        patches.reshape(
            grid_height,
            grid_width,
            patch_size,
            patch_size,
            channels,
        )
        .permute(4, 0, 2, 1, 3)
        .reshape(
            channels,
            grid_height * patch_size,
            grid_width * patch_size,
        )
    )


def patch_grid(image: torch.Tensor, patch_size: int) -> tuple[int, int]:
    if image.ndim < 2:
        raise ValueError("image must have at least two dimensions")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    height, width = image.shape[-2:]
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"image shape {(height, width)} must be divisible by patch_size "
            f"{patch_size}"
        )
    return height // patch_size, width // patch_size


def patch_position_hw(
    image_height: int,
    image_width: int,
    patch_size: int,
) -> torch.Tensor:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if image_height % patch_size or image_width % patch_size:
        raise ValueError("image dimensions must be divisible by patch_size")
    grid_height = image_height // patch_size
    grid_width = image_width // patch_size
    coords_h = torch.arange(grid_height)
    coords_w = torch.arange(grid_width)
    h, w = torch.meshgrid(coords_h, coords_w, indexing="ij")
    return torch.stack((h, w), dim=-1).reshape(-1, 2)
