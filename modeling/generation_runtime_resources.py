from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from data.pydantic_config import DatasetConfig
from modeling.autoencoder import LoadedAutoEncoder, load_ae
from modeling.pydantic_config import ModelConfig
from utils.generation_noise_scale import GenerationNoiseScalePolicy
from utils.generation_objectives import FlowParameterization
from utils.generation_representation_codec import GenerationRepresentationCodec
from utils.generation_token_layout import GenerationTokenLayout


def _freeze_codec_model(model: nn.Module | None) -> None:
    if model is not None:
        model.requires_grad_(False)
        model.eval()


def _latent_patch_size(pixel_patch_size: int, vae_downsample: int) -> int:
    if vae_downsample <= 0 or pixel_patch_size % vae_downsample:
        raise ValueError(
            f"gen_patch_size={pixel_patch_size} must be divisible by "
            f"VAE downsample={vae_downsample}"
        )
    return pixel_patch_size // vae_downsample


def _load_generation_vae(
    model_config: ModelConfig,
) -> LoadedAutoEncoder | None:
    generation = model_config.generation
    if generation.representation != "latent":
        return None
    return load_ae(local_path=generation.vae_path)


def _setup_representation_codec(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
) -> GenerationRepresentationCodec:
    loaded_vae = _load_generation_vae(model_config)
    vae_model = loaded_vae.model if loaded_vae is not None else None
    _freeze_codec_model(vae_model)
    generation = model_config.generation
    if generation.representation == "latent":
        if loaded_vae is None:
            raise RuntimeError("latent generation VAE setup did not load a VAE")
        representation_patch_size = _latent_patch_size(
            dataset_config.image_transform.gen_patch_size,
            loaded_vae.downsample,
        )
        representation_channels = loaded_vae.latent_channels
    else:
        representation_patch_size = dataset_config.image_transform.gen_patch_size
        representation_channels = 3
    return GenerationRepresentationCodec(
        token_layout=GenerationTokenLayout(
            representation=generation.representation,
            pixel_patch_size=dataset_config.image_transform.gen_patch_size,
            representation_patch_size=representation_patch_size,
            representation_channels=representation_channels,
        ),
        vae_model=vae_model,
    )


@dataclass(frozen=True)
class GenerationRuntimeResources:
    representation_codec: GenerationRepresentationCodec
    flow_parameterization: FlowParameterization
    noise_scale_policy: GenerationNoiseScalePolicy

    @classmethod
    def setup(
        cls,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
    ) -> "GenerationRuntimeResources":

        if not model_config.capabilities.generation:
            raise ValueError("generation resources require generation capability")
        representation_codec = _setup_representation_codec(
            model_config,
            dataset_config,
        )
        generation = model_config.generation
        return cls(
            representation_codec=representation_codec,
            flow_parameterization=FlowParameterization(
                prediction_type=generation.prediction_type,
                timestep_zero_is_clean=generation.timestep_zero_is_clean,
                t_eps=generation.t_eps,
                meanflow_enabled=getattr(generation, "meanflow", None) is not None,
            ),
            noise_scale_policy=GenerationNoiseScalePolicy(
                scale=generation.noise_scale,
                mode=generation.noise_scale_mode,
                base_image_seq_len=generation.noise_scale_base_image_seq_len,
            ),
        )

    def move_to(self, device: torch.device | int) -> None:
        self.representation_codec.move_to(device)
