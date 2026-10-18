from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch

from utils.sampling import clean_timestep

PredictionType: TypeAlias = Literal["clean", "velocity"]
PREDICTION_TYPES: tuple[PredictionType, ...] = ("clean", "velocity")


@dataclass(frozen=True)
class FlowParameterization:
    prediction_type: PredictionType
    timestep_zero_is_clean: bool = True
    t_eps: float = 0.05
    meanflow_enabled: bool = False

    def __post_init__(self) -> None:
        if self.prediction_type not in PREDICTION_TYPES:
            raise ValueError(f"unknown prediction_type {self.prediction_type!r}")
        if self.t_eps <= 0:
            raise ValueError("t_eps must be positive")

    def sampling_velocity(
        self,
        noisy: torch.Tensor,
        prediction: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:

        if self.prediction_type == "velocity":
            return prediction
        timestep = torch.as_tensor(
            timesteps,
            device=noisy.device,
            dtype=noisy.dtype,
        )
        endpoint = torch.as_tensor(
            clean_timestep(zero_is_clean=self.timestep_zero_is_clean),
            device=noisy.device,
            dtype=noisy.dtype,
        )
        delta = endpoint - timestep
        while delta.ndim < noisy.ndim:
            delta = delta.unsqueeze(-1)
        return (prediction.to(noisy.dtype) - noisy) / delta
