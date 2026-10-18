from __future__ import annotations

import math
from dataclasses import dataclass


class ImageTooSmallError(ValueError):
    pass


@dataclass(frozen=True)
class ImageResizeConstraints:
    min_size: int
    max_size: int
    min_pixels: int
    max_pixels: int

    def __post_init__(self) -> None:
        values = (self.min_size, self.max_size, self.min_pixels, self.max_pixels)
        if any(
            isinstance(value, bool) or not isinstance(value, int) for value in values
        ):
            raise TypeError("image resize constraints must be integers")
        if not 0 < self.min_size <= self.max_size:
            raise ValueError("sizes must satisfy 0 < min_size <= max_size")
        if not 0 < self.min_pixels <= self.max_pixels:
            raise ValueError("pixels must satisfy 0 < min_pixels <= max_pixels")


def make_hw_divisible(
    height: float,
    width: float,
    stride: int,
    *,
    max_hw: tuple[int, int] | None = None,
) -> tuple[int, int]:
    if stride <= 0:
        raise ValueError("stride must be positive")

    def align(value: float, max_value: int | None) -> int:
        aligned = max(stride, int(round(value / stride) * stride))
        if max_value is None:
            return aligned
        if max_value < stride:
            raise ValueError("max_hw dimensions must be at least stride")
        return min(aligned, (max_value // stride) * stride)

    max_height, max_width = max_hw if max_hw is not None else (None, None)
    return align(height, max_height), align(width, max_width)


def resolve_feasible_scale_range(
    height: int,
    width: int,
    constraints: ImageResizeConstraints,
    *,
    allow_upscale: bool = False,
) -> tuple[float, float]:
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if not 0 < constraints.min_size <= constraints.max_size:
        raise ValueError("sizes must satisfy 0 < min_size <= max_size")
    if not 0 < constraints.min_pixels <= constraints.max_pixels:
        raise ValueError("pixels must satisfy 0 < min_pixels <= max_pixels")
    area = height * width
    min_scale = max(
        constraints.min_size / min(height, width),
        math.sqrt(constraints.min_pixels / area),
    )
    max_scale = min(
        constraints.max_size / max(height, width),
        math.sqrt(constraints.max_pixels / area),
        math.inf if allow_upscale else 1.0,
    )
    if min_scale > max_scale:
        raise ImageTooSmallError(
            f"source image {(height, width)} has no feasible scale for "
            f"side range [{constraints.min_size}, {constraints.max_size}] and "
            f"pixel range [{constraints.min_pixels}, {constraints.max_pixels}]"
        )
    return min_scale, max_scale


def validate_image_hw(
    height: int,
    width: int,
    constraints: ImageResizeConstraints,
    *,
    stride: int | None = None,
) -> None:
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if stride is not None:
        if stride <= 0:
            raise ValueError("stride must be positive")
        if height % stride or width % stride:
            raise ValueError(
                f"image size {(height, width)} must be divisible by stride={stride}"
            )
    if min(height, width) < constraints.min_size:
        raise ImageTooSmallError(
            f"resized image {(height, width)} has a shortest edge below "
            f"min_size={constraints.min_size}"
        )
    if max(height, width) > constraints.max_size:
        raise ValueError(
            f"resized image {(height, width)} has a longest edge above "
            f"max_size={constraints.max_size}"
        )
    pixels = height * width
    if pixels < constraints.min_pixels:
        raise ImageTooSmallError(
            f"resized image {(height, width)} has {pixels} pixels below "
            f"min_pixels={constraints.min_pixels}"
        )
    if pixels > constraints.max_pixels:
        raise ValueError(
            f"resized image {(height, width)} has {pixels} pixels above "
            f"max_pixels={constraints.max_pixels}"
        )


def _align_hw_within_constraints(
    height: float,
    width: float,
    *,
    source_hw: tuple[int, int],
    stride: int,
    constraints: ImageResizeConstraints,
    allow_upscale: bool,
) -> tuple[int, int]:
    target_height, target_width = make_hw_divisible(
        height,
        width,
        stride,
        max_hw=None if allow_upscale else source_hw,
    )
    _, max_scale = resolve_feasible_scale_range(
        target_height,
        target_width,
        constraints,
        allow_upscale=allow_upscale,
    )
    if max_scale < 1.0:
        scaled_height = target_height * max_scale
        scaled_width = target_width * max_scale
        target_height, target_width = make_hw_divisible(
            scaled_height,
            scaled_width,
            stride,
            max_hw=(math.floor(scaled_height), math.floor(scaled_width)),
        )
    validate_image_hw(
        target_height,
        target_width,
        constraints,
        stride=stride,
    )
    return target_height, target_width


def resolve_resize_down_hw(
    height: int,
    width: int,
    assigned_pixels: int,
    constraints: ImageResizeConstraints,
    stride: int,
    *,
    allow_upscale: bool = False,
) -> tuple[int, int]:
    if assigned_pixels <= 0:
        raise ValueError("assigned_pixels must be positive")
    min_scale, max_scale = resolve_feasible_scale_range(
        height,
        width,
        constraints,
        allow_upscale=allow_upscale,
    )
    desired_scale = math.sqrt(assigned_pixels / (height * width))
    if not allow_upscale:
        desired_scale = min(1.0, desired_scale)
    target_scale = min(max(desired_scale, min_scale), max_scale)
    return _align_hw_within_constraints(
        height * target_scale,
        width * target_scale,
        source_hw=(height, width),
        stride=stride,
        constraints=constraints,
        allow_upscale=allow_upscale,
    )
