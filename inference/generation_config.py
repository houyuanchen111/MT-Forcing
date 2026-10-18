from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

from utils.multimodal_protocol import (
    IMAGE_CONDITION_DROPOUT,
    TEXT_CONDITION_DROPOUT,
    TEXT_IMAGE_CONDITION_DROPOUT,
    ConditionDropoutDecision,
)


@dataclass(frozen=True)
class ActiveCfgBranch:
    dropout_decision: ConditionDropoutDecision
    scale: float


@dataclass(frozen=True)
class ImageGenerationParams:
    inference_steps: int = 24
    timestep_shift: float = 3.0
    txt_cfg: float = 1.0
    image_cfg: float = 1.0
    txtimg_cfg: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.inference_steps, bool) or not isinstance(
            self.inference_steps, int
        ):
            raise TypeError("inference_steps must be an integer")
        if self.inference_steps <= 0:
            raise ValueError("inference_steps must be positive")
        if isinstance(self.timestep_shift, bool) or not isinstance(
            self.timestep_shift, Real
        ):
            raise TypeError("timestep_shift must be a real number")
        if not math.isfinite(self.timestep_shift) or self.timestep_shift <= 0:
            raise ValueError("timestep_shift must be finite and positive")
        for name, scale in self._configured_cfg_scales():
            if isinstance(scale, bool) or not isinstance(scale, Real):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(scale) or scale < 0:
                raise ValueError(f"{name} must be finite and non-negative")

    def _configured_cfg_scales(self) -> tuple[tuple[str, float], ...]:
        return (
            ("txt_cfg", self.txt_cfg),
            ("image_cfg", self.image_cfg),
            ("txtimg_cfg", self.txtimg_cfg),
        )

    def active_cfg_branches(self) -> tuple[ActiveCfgBranch, ...]:
        candidates = (
            (TEXT_CONDITION_DROPOUT, self.txt_cfg),
            (IMAGE_CONDITION_DROPOUT, self.image_cfg),
            (TEXT_IMAGE_CONDITION_DROPOUT, self.txtimg_cfg),
        )
        return tuple(
            ActiveCfgBranch(dropout_decision=decision, scale=float(scale))
            for decision, scale in candidates
            if scale != 1.0
        )
