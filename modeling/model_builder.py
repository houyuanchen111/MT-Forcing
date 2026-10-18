from __future__ import annotations

import os
from dataclasses import dataclass, replace

from torch import nn

from data.multimodal_tokenizer import MultimodalTokenizer
from data.pydantic_config import DatasetConfig
from modeling.generation import GenerationModuleSpec, build_generation_modules
from modeling.neo_unify.configuration_neo_unify import NeoUnifyConfig
from modeling.neo_unify.modeling_neo_unify import NeoUnify
from modeling.pydantic_config import (
    ConvPatchUnderstandingConfig,
    LatentGenerationConfig,
    ModelConfig,
    PixelGenerationConfig,
)
from utils.generation_token_layout import GenerationTokenLayout
from utils.rope_position import RopeType


@dataclass(frozen=True)
class ModelGeometrySpec:

    gen_patch_size: int
    und_patch_size: int
    gen_max_num_patch_per_side: int
    und_max_num_patch_per_side: int
    rope_type: RopeType


def generation_module_spec_from_config(
    model_config: ModelConfig,
    generation_token_layout: GenerationTokenLayout,
) -> GenerationModuleSpec:

    generation_config = model_config.generation
    if generation_config.representation != generation_token_layout.representation:
        raise ValueError(
            "model representation and generation token layout differ: "
            f"{generation_config.representation!r} != "
            f"{generation_token_layout.representation!r}"
        )
    if isinstance(generation_config, LatentGenerationConfig):
        return GenerationModuleSpec(
            token_layout=generation_token_layout,
            input_embedder=generation_config.input_embedder,
            output_head=generation_config.output_head,
        )
    if not isinstance(generation_config, PixelGenerationConfig):
        raise TypeError(
            f"unsupported generation config {type(generation_config).__name__}"
        )
    vision_hidden_size = (
        model_config.understanding.hidden_size
        if isinstance(model_config.understanding, ConvPatchUnderstandingConfig)
        else 1024
    )
    return GenerationModuleSpec(
        token_layout=generation_token_layout,
        input_embedder=generation_config.input_embedder,
        output_head=generation_config.output_head,
        bottleneck_dim=generation_config.bottleneck_dim,
        vision_hidden_size=vision_hidden_size,
    )


def build_neo_unify_model(
    *,
    config: NeoUnifyConfig,
    vit_model: nn.Module | None,
    generation_spec: GenerationModuleSpec | None = None,
) -> NeoUnify:

    generation_modules = None
    if config.visual_gen:
        if generation_spec is None:
            raise ValueError("generation-enabled NeoUnify requires generation geometry")
        generation_spec = replace(generation_spec, merge_size=config.merge_size)
    if generation_spec is not None and config.visual_gen:
        generation_modules = build_generation_modules(
            generation_spec,
            hidden_size=config.llm_config.hidden_size,
        )
    return NeoUnify(
        config=config,
        vit_model=vit_model,
        gen_embedder=(
            generation_modules.input_embedder
            if generation_modules is not None
            else None
        ),
        gen_head=(
            generation_modules.output_head if generation_modules is not None else None
        ),
        generation_token_layout=(
            generation_spec.token_layout if generation_spec is not None else None
        ),
    )


def _load_neo_architecture_config(
    model_config: ModelConfig,
    overrides: dict[str, object],
) -> NeoUnifyConfig:

    checkpoint_config_path = os.path.join(model_config.model_path, "config.json")
    if not os.path.isfile(checkpoint_config_path):
        raise FileNotFoundError(
            f"NeoUnify architecture requires {checkpoint_config_path}"
        )
    return NeoUnifyConfig.from_neo_pretrained(
        model_config.model_path,
        **overrides,
    )


def _build_neo_from_config(
    model_config: ModelConfig,
    geometry: ModelGeometrySpec,
    *,
    vit_model: nn.Module | None,
    vit_config: None,
    generation_token_layout: GenerationTokenLayout | None,
) -> NeoUnify:
    understanding_spec = model_config.understanding
    generation_spec = (
        generation_module_spec_from_config(model_config, generation_token_layout)
        if model_config.capabilities.generation and generation_token_layout is not None
        else None
    )
    if model_config.capabilities.generation and generation_spec is None:
        raise ValueError("generation capability requires GenerationTokenLayout")
    generation_config = model_config.generation
    if isinstance(generation_config, PixelGenerationConfig):
        add_noise_embedding = generation_config.add_noise_scale_embedding
        max_noise = generation_config.noise_scale_max_value
    else:
        add_noise_embedding = False
        max_noise = 16.0
    overrides = {
        "vision_hidden_size": understanding_spec.hidden_size,
        "gen_max_num_patch_per_side": geometry.gen_max_num_patch_per_side,
        "vit_max_num_patch_per_side": geometry.und_max_num_patch_per_side,
        "timestep_zero_is_clean": generation_config.timestep_zero_is_clean,
        "t_eps": generation_config.t_eps,
        "meanflow_enabled": getattr(generation_config, "meanflow", None) is not None,
        "add_noise_scale_embedding": add_noise_embedding,
        "noise_scale_max_value": max_noise,
        "visual_gen": model_config.capabilities.generation,
        "visual_und": model_config.capabilities.understanding,
        "pixel_output_head": (
            generation_spec.output_head
            if generation_spec is not None
            else generation_config.output_head
        ),
        "understanding_type": understanding_spec.type,
        "generation_representation": generation_config.representation,
        "prediction_type": generation_config.prediction_type,
        "pixel_input_embedder": (
            generation_spec.input_embedder
            if generation_spec is not None
            else generation_config.input_embedder
        ),
        "pixel_bottleneck_dim": (
            generation_spec.bottleneck_dim
            if generation_spec is not None
            else getattr(generation_config, "bottleneck_dim", 128)
        ),
        "gen_patch_size": geometry.gen_patch_size,
        "und_patch_size": geometry.und_patch_size,
        "vit_config": vit_config,
        "connector_act": "gelu_pytorch_tanh",
        "rope_type": geometry.rope_type,
    }
    config = _load_neo_architecture_config(model_config, overrides)
    return build_neo_unify_model(
        config=config,
        vit_model=vit_model,
        generation_spec=generation_spec,
    )


def build_model_tokenizer(
    model_config: ModelConfig,
    model: nn.Module,
) -> MultimodalTokenizer:

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.tokenizer_path,
        use_fast=False,
    )
    multimodal_tokenizer = MultimodalTokenizer(tokenizer)
    max_token_id = max(multimodal_tokenizer.tok.get_vocab().values())
    model_vocab_size = model.language_model.config.vocab_size
    if max_token_id >= model_vocab_size:
        raise ValueError(
            f"tokenizer max token id {max_token_id} exceeds model vocab size "
            f"{model_vocab_size}; expand the checkpoint vocabulary after loading it"
        )
    return multimodal_tokenizer


def build_model(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    *,
    generation_token_layout: GenerationTokenLayout | None = None,
) -> NeoUnify:
    geometry = ModelGeometrySpec(
        gen_patch_size=dataset_config.image_transform.gen_patch_size,
        und_patch_size=dataset_config.image_transform.und_patch_size,
        gen_max_num_patch_per_side=model_config.position_geometry.gen_max_num_patch_per_side,
        und_max_num_patch_per_side=model_config.position_geometry.und_max_num_patch_per_side,
        rope_type=dataset_config.packing.rope_type,
    )
    model = _build_neo_from_config(
        model_config,
        geometry,
        vit_model=None,
        vit_config=None,
        generation_token_layout=generation_token_layout,
    )
    if model_config.lora is not None:
        from modeling.lora import inject_lora_adapters

        model = inject_lora_adapters(model, model_config.lora)
    return model
