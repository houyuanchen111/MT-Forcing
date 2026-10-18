from __future__ import annotations

from typing import Any

from PIL import Image

from utils.image_geometry import ImageResizeConstraints, resolve_resize_down_hw


def ensure_rgb_pil(image: Any) -> Image.Image:

    if not isinstance(image, Image.Image):
        raise TypeError(f"expected PIL.Image.Image, got {type(image)!r}")
    return image.convert("RGB")


def estimate_image_size(
    width: int,
    height: int,
    *,
    constraints: ImageResizeConstraints,
    image_stride: int,
    downsample_pixels: int | None = None,
    allow_upscale: bool = False,
) -> tuple[int, int]:

    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return resolve_resize_down_hw(
        height,
        width,
        assigned_pixels=(
            height * width if downsample_pixels is None else downsample_pixels
        ),
        constraints=constraints,
        stride=image_stride,
        allow_upscale=allow_upscale,
    )


def default_image_size(
    constraints: ImageResizeConstraints,
    *,
    image_stride: int,
    downsample_pixels: int | None = None,
) -> tuple[int, int]:

    return resolve_resize_down_hw(
        constraints.max_size,
        constraints.max_size,
        assigned_pixels=(
            constraints.max_pixels if downsample_pixels is None else downsample_pixels
        ),
        constraints=constraints,
        stride=image_stride,
        allow_upscale=True,
    )
