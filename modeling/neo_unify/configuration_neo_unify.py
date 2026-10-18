from __future__ import annotations

import json
import os
from typing import Any, Literal

from transformers.configuration_utils import PretrainedConfig

from utils.generation_types import (
    GENERATION_INPUT_EMBEDDERS,
    GENERATION_OUTPUT_HEADS,
    GenerationInputEmbedder,
    GenerationOutputHead,
    GenerationRepresentation,
)

from .language_config import Qwen2Config


class NeoUnifyLanguageConfig(Qwen2Config):
    model_type = "neo_unify_qwen3_mot"

    def __init__(self, spatial_rope_theta: float = 10_000.0, **kwargs: Any):
        kwargs.setdefault("hidden_size", 4096)
        kwargs.setdefault("intermediate_size", 12288)
        kwargs.setdefault("num_hidden_layers", 42)
        kwargs.setdefault("num_attention_heads", 32)
        kwargs.setdefault("num_key_value_heads", 8)
        kwargs.setdefault("vocab_size", 151936)
        kwargs.setdefault("rope_theta", 5_000_000.0)
        kwargs.setdefault("qk_norm", True)
        kwargs.setdefault("attention_bias", False)
        kwargs.setdefault("tie_word_embeddings", False)
        kwargs.setdefault("detach_understanding_stream", False)
        super().__init__(**kwargs)
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim % 8:
            raise ValueError("Neo 3D RoPE requires head_dim divisible by eight")
        self.spatial_rope_theta = float(spatial_rope_theta)


class NeoUnifyConfig(PretrainedConfig):
    model_type = "neo_unify"
    is_composition = True
    has_no_defaults_at_init = True

    def __init__(
        self,
        pixel_output_head: GenerationOutputHead,
        llm_config: dict[str, Any] | NeoUnifyLanguageConfig | None = None,
        patch_size: int = 16,
        merge_size: int = 2,
        vision_hidden_size: int = 1024,
        gen_max_num_patch_per_side: int = 128,
        vit_max_num_patch_per_side: int = 128,
        timestep_zero_is_clean: bool = True,
        t_eps: float = 0.05,
        meanflow_enabled: bool = False,
        add_noise_scale_embedding: bool = True,
        noise_scale_max_value: float = 16.0,
        visual_gen: bool = True,
        visual_und: bool = True,
        understanding_type: str = "conv_patch",
        generation_representation: GenerationRepresentation = "pixel",
        prediction_type: Literal["clean", "velocity"] = "clean",
        pixel_input_embedder: GenerationInputEmbedder = "conv_patch",
        pixel_bottleneck_dim: int = 128,
        gen_patch_size: int | None = None,
        und_patch_size: int | None = None,
        vit_config: Any | None = None,
        connector_act: str = "gelu_pytorch_tanh",
        rope_type: str = "NeoUnify3D",
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if llm_config is None:
            llm_config = NeoUnifyLanguageConfig()
        elif isinstance(llm_config, dict):
            llm_config = NeoUnifyLanguageConfig(**llm_config)
        self.llm_config = llm_config
        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)
        if self.patch_size <= 0 or self.merge_size <= 0:
            raise ValueError("legacy Neo patch_size and merge_size must be positive")
        self.vision_hidden_size = int(vision_hidden_size)
        self.gen_max_num_patch_per_side = int(gen_max_num_patch_per_side)
        self.vit_max_num_patch_per_side = int(vit_max_num_patch_per_side)
        self.timestep_zero_is_clean = bool(timestep_zero_is_clean)
        self.t_eps = float(t_eps)
        self.meanflow_enabled = bool(meanflow_enabled)
        if self.meanflow_enabled and (
            generation_representation != "pixel" or prediction_type != "clean"
        ):
            raise ValueError(
                "pixel MeanFlow requires pixel representation and clean prediction"
            )
        self.add_noise_scale_embedding = bool(add_noise_scale_embedding)
        self.noise_scale_max_value = float(noise_scale_max_value)
        self.visual_gen = bool(visual_gen)
        self.visual_und = bool(visual_und)
        if pixel_output_head not in GENERATION_OUTPUT_HEADS:
            raise ValueError("pixel_output_head must be 'linear', 'mlp', or 'conv'")
        self.pixel_output_head = str(pixel_output_head)
        self.understanding_type = str(understanding_type)
        if generation_representation not in ("pixel", "latent"):
            raise ValueError("generation_representation must be 'pixel' or 'latent'")
        if prediction_type not in ("clean", "velocity"):
            raise ValueError("prediction_type must be 'clean' or 'velocity'")
        self.generation_representation = str(generation_representation)
        self.prediction_type = str(prediction_type)
        if pixel_input_embedder not in GENERATION_INPUT_EMBEDDERS:
            raise ValueError(
                "pixel_input_embedder must be 'linear', 'bottleneck', or 'conv_patch'"
            )
        self.pixel_input_embedder = str(pixel_input_embedder)
        self.pixel_bottleneck_dim = int(pixel_bottleneck_dim)
        legacy_effective_patch_size = self.patch_size * self.merge_size
        self.gen_patch_size = int(
            legacy_effective_patch_size if gen_patch_size is None else gen_patch_size
        )
        self.und_patch_size = int(
            legacy_effective_patch_size if und_patch_size is None else und_patch_size
        )
        if self.gen_patch_size <= 0 or self.und_patch_size <= 0:
            raise ValueError("gen_patch_size and und_patch_size must be positive")
        self.vit_config = vit_config
        self.connector_act = str(connector_act)
        self.rope_type = str(rope_type)
        if self.noise_scale_max_value <= 0:
            raise ValueError("noise_scale_max_value must be positive")
        if self.rope_type not in ("NeoUnify3D", "MM3DRope"):
            raise ValueError("NeoUnify rope_type must be 'NeoUnify3D' or 'MM3DRope'")
        if (
            self.pixel_output_head == "conv"
            and self.generation_representation == "pixel"
            and self.gen_patch_size != 32
        ):
            raise ValueError("Neo convolutional pixel head requires gen_patch_size=32")

    @classmethod
    def from_neo_pretrained(cls, path: str, **overrides: Any):

        config_path = os.path.join(path, "config.json")
        with open(config_path, encoding="utf-8") as handle:
            raw = json.load(handle)
        raw_llm = dict(raw.get("llm_config", {}))
        aliases = {
            "num_layers": "num_hidden_layers",
            "num_kv_attention_heads": "num_key_value_heads",
            "layer_norm_epsilon": "rms_norm_eps",
            "rope_base": "rope_theta",
            "rope_theta_hw": "spatial_rope_theta",
        }
        for source, target in aliases.items():
            if source in raw_llm and target not in raw_llm:
                raw_llm[target] = raw_llm[source]
        vision = raw.get("vision_config", {})
        pixel_output_head = overrides.get(
            "pixel_output_head", raw.get("pixel_output_head")
        )
        if pixel_output_head is None:
            raise ValueError(
                "Neo config must explicitly set pixel_output_head to "
                "'linear', 'mlp', or 'conv'"
            )
        values = {
            "llm_config": NeoUnifyLanguageConfig(**raw_llm),
            "patch_size": vision.get("patch_size", raw.get("patch_size", 16)),
            "merge_size": raw.get(
                "merge_size",
                round(1 / float(raw.get("downsample_ratio", 0.5))),
            ),
            "vision_hidden_size": vision.get(
                "hidden_size", raw.get("vision_hidden_size", 1024)
            ),
            "timestep_zero_is_clean": raw.get("timestep_zero_is_clean", False),
            "t_eps": raw.get("t_eps", 0.05),
            "add_noise_scale_embedding": raw.get("add_noise_scale_embedding", True),
            "noise_scale_max_value": raw.get("noise_scale_max_value", 16.0),
            "pixel_output_head": pixel_output_head,
            "understanding_type": raw.get("understanding_type", "conv_patch"),
            "generation_representation": raw.get("generation_representation", "pixel"),
            "prediction_type": raw.get("prediction_type", "clean"),
            "pixel_input_embedder": raw.get("pixel_input_embedder", "conv_patch"),
            "pixel_bottleneck_dim": raw.get("pixel_bottleneck_dim", 128),
            "gen_patch_size": raw.get("gen_patch_size"),
            "und_patch_size": raw.get("und_patch_size"),
            "rope_type": raw.get("rope_type", "NeoUnify3D"),
        }
        values.update(overrides)
        return cls(**values)
