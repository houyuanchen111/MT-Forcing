from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from utils.image_geometry import (
    ImageResizeConstraints,
    resolve_resize_down_hw,
)

if TYPE_CHECKING:
    pass


class ImageTransform:

    def __init__(
        self,
        max_image_size,
        min_image_size,
        image_stride,
        min_pixels=None,
        max_pixels=None,
        downsample_pixels=None,
        allow_upscale=False,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ):
        self.stride = image_stride
        self.max_size = max_image_size
        self.min_size = min_image_size
        self.constraints = ImageResizeConstraints(
            min_size=min_image_size,
            max_size=max_image_size,
            min_pixels=min_image_size**2 if min_pixels is None else min_pixels,
            max_pixels=max_image_size**2 if max_pixels is None else max_pixels,
        )
        self.downsample_pixels = downsample_pixels
        self.allow_upscale = bool(allow_upscale)
        self.interpolation = interpolation
        self.antialias = antialias
        self.to_tensor_transform = transforms.ToTensor()
        self.normalize_transform = transforms.Normalize(
            mean=image_mean, std=image_std, inplace=True
        )

    def __call__(
        self,
        img,
        *,
        source_hw=None,
        assigned_pixels: int | None = None,
    ):
        if source_hw is None:
            if isinstance(img, torch.Tensor):
                source_hw = tuple(img.shape[-2:])
            else:
                source_hw = (img.height, img.width)
        source_height, source_width = map(int, source_hw)
        if self.downsample_pixels is not None:
            assigned_pixels = self.downsample_pixels
        elif assigned_pixels is None:
            assigned_pixels = source_height * source_width

        target_hw = resolve_resize_down_hw(
            source_height,
            source_width,
            assigned_pixels,
            self.constraints,
            stride=self.stride,
            allow_upscale=self.allow_upscale,
        )
        img = F.resize(
            img,
            target_hw,
            self.interpolation,
            antialias=self.antialias,
        )
        if isinstance(img, torch.Tensor):
            if img.ndim != 3 or img.shape[0] != 3:
                raise ValueError("image tensor must have shape [3, H, W]")
            if not img.is_floating_point():
                raise TypeError("image tensor must be floating point")
            img = img.clone()
        else:
            img = self.to_tensor_transform(img)
        img = self.normalize_transform(img)
        return img
