from __future__ import annotations

import torch
from torch import nn
from transformers.modeling_utils import PreTrainedModel

from modeling.embeddings import TimestepEmbedder
from modeling.generation_components import PackedConvPatchEmbedder
from modeling.kv_cache import BaseNavitOutputWithPast, StreamKVCache
from modeling.model_interface import (
    ModelInferenceCapabilities,
    SingleImageGenerationMetadata,
)
from utils.flash_attention import flash_attention_3
from utils.generation_objectives import FlowParameterization
from utils.generation_token_layout import GenerationTokenLayout
from utils.rope_position import MultimodalRopeLayout
from utils.tensor_layout import patchify_chw

from .configuration_neo_unify import NeoUnifyConfig, NeoUnifyLanguageConfig
from .layers import Qwen2MLP, Qwen2RMSNorm
from .position_encoding import (
    Neo3DRotaryEmbedding,
    apply_3d_rope,
)


class NeoPackedAttentionMoT(nn.Module):
    def __init__(self, config: NeoUnifyLanguageConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(self.hidden_size, q_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, kv_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, kv_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_dim, self.hidden_size, bias=False)
        self.q_proj_mot_gen = nn.Linear(
            self.hidden_size, q_dim, bias=config.attention_bias
        )
        self.k_proj_mot_gen = nn.Linear(
            self.hidden_size, kv_dim, bias=config.attention_bias
        )
        self.v_proj_mot_gen = nn.Linear(
            self.hidden_size, kv_dim, bias=config.attention_bias
        )
        self.o_proj_mot_gen = nn.Linear(q_dim, self.hidden_size, bias=False)

        axis_norm_dim = self.head_dim // 2
        norm = lambda: Qwen2RMSNorm(axis_norm_dim, eps=config.rms_norm_eps)
        self.q_norm, self.k_norm = norm(), norm()
        self.q_norm_hw, self.k_norm_hw = norm(), norm()
        self.q_norm_mot_gen, self.k_norm_mot_gen = norm(), norm()
        self.q_norm_hw_mot_gen, self.k_norm_hw_mot_gen = norm(), norm()

    def generation_projection_modules(self) -> tuple[nn.Module, ...]:
        return (
            self.q_proj_mot_gen,
            self.k_proj_mot_gen,
            self.v_proj_mot_gen,
            self.o_proj_mot_gen,
        )

    def _project_stream_qkv(self, tokens, *, mode):
        suffix = "_mot_gen" if mode == "gen" else ""
        q = getattr(self, f"q_proj{suffix}")(tokens).view(
            -1, self.num_heads, self.head_dim
        )
        k = getattr(self, f"k_proj{suffix}")(tokens).view(
            -1, self.num_key_value_heads, self.head_dim
        )
        v = getattr(self, f"v_proj{suffix}")(tokens).view(
            -1, self.num_key_value_heads, self.head_dim
        )
        q_t, q_hw = q.chunk(2, dim=-1)
        k_t, k_hw = k.chunk(2, dim=-1)
        if mode == "gen":
            q_t, k_t = self.q_norm_mot_gen(q_t), self.k_norm_mot_gen(k_t)
            q_hw, k_hw = self.q_norm_hw_mot_gen(q_hw), self.k_norm_hw_mot_gen(k_hw)
        else:
            q_t, k_t = self.q_norm(q_t), self.k_norm(k_t)
            q_hw, k_hw = self.q_norm_hw(q_hw), self.k_norm_hw(k_hw)
        return torch.cat((q_t, q_hw), dim=-1), torch.cat((k_t, k_hw), dim=-1), v

    def forward_inference_dual_cache(
        self,
        query_sequence,
        rope,
        *,
        mode,
        und_past_key_values,
        gen_past_key_values,
        update_cache=True,
        is_causal=True,
    ):
        q, k, v = self._project_stream_qkv(query_sequence, mode=mode)
        q = apply_3d_rope(q, rope)
        k = apply_3d_rope(k, rope)
        target_cache = und_past_key_values if mode == "und" else gen_past_key_values
        if update_cache:
            target_cache.append(self.layer_idx, k, v)
            if mode == "gen":
                all_k, all_v = target_cache.attention_view(
                    self.layer_idx,
                    prefix_cache=und_past_key_values,
                )
            else:
                all_k, all_v = target_cache.view(self.layer_idx)
        else:
            all_k, all_v = target_cache.attention_view(
                self.layer_idx,
                prefix_cache=(und_past_key_values if mode == "gen" else None),
                suffix_keys=k,
                suffix_values=v,
            )
        if all_k is None or all_v is None:
            raise RuntimeError("attention cache view is empty")
        return self._inference_attention_output(
            q,
            all_k,
            all_v,
            mode=mode,
            is_causal=is_causal,
        )

    def _inference_attention_output(
        self,
        q,
        keys,
        values,
        *,
        mode,
        is_causal,
    ):
        output = flash_attention_3(
            q,
            keys,
            values,
            causal=is_causal,
        )
        output = output.reshape(-1, self.hidden_size)
        return self.o_proj(output) if mode == "und" else self.o_proj_mot_gen(output)


class NeoMoTDecoderLayer(nn.Module):
    def __init__(self, config: NeoUnifyLanguageConfig, layer_idx: int):
        super().__init__()
        self.self_attn = NeoPackedAttentionMoT(config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.mlp_mot_gen = Qwen2MLP(config)
        norm = lambda: Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm, self.post_attention_layernorm = norm(), norm()
        self.input_layernorm_mot_gen = norm()
        self.post_attention_layernorm_mot_gen = norm()

    def forward(self, query_sequence, *, rope, **attention_args):
        return self.forward_inference_dual_cache(query_sequence, rope, **attention_args)

    def forward_inference_dual_cache(self, query_sequence, rope, **kwargs):
        mode = kwargs["mode"]
        if mode == "und":
            normed = self.input_layernorm(query_sequence)
        elif mode == "gen":
            normed = self.input_layernorm_mot_gen(query_sequence)
        else:
            raise ValueError(f"unknown dual-cache mode: {mode}")
        attn = self.self_attn.forward_inference_dual_cache(normed, rope, **kwargs)
        hidden = query_sequence + attn
        if mode == "und":
            return hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden + self.mlp_mot_gen(self.post_attention_layernorm_mot_gen(hidden))


class NeoUnifyLanguageModel(nn.Module):
    def __init__(self, config: NeoUnifyLanguageConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = Neo3DRotaryEmbedding(
            config.hidden_size // config.num_attention_heads,
            temporal_theta=config.rope_theta,
            spatial_theta=config.spatial_rope_theta,
        )
        self.layers = nn.ModuleList(
            [NeoMoTDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_mot_gen = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def generation_attention_projection_modules(self) -> tuple[nn.Module, ...]:
        return tuple(
            module
            for layer in self.layers
            for module in layer.self_attn.generation_projection_modules()
        )

    def generation_feed_forward_modules(self) -> tuple[nn.Module, ...]:
        return tuple(layer.mlp_mot_gen for layer in self.layers)

    def forward_inference_dual_cache(
        self,
        query_sequence,
        position_ids,
        *,
        mode,
        und_past_key_values,
        gen_past_key_values,
        update_cache=True,
        is_causal=True,
    ):
        rope = self.rotary_emb(position_ids, dtype=self._rope_dtype(query_sequence))
        for layer in self.layers:
            query_sequence = layer(
                query_sequence,
                rope=rope,
                mode=mode,
                und_past_key_values=und_past_key_values,
                gen_past_key_values=gen_past_key_values,
                update_cache=update_cache,
                is_causal=is_causal,
            )
        query_sequence = (
            self.norm(query_sequence)
            if mode == "und"
            else self.norm_mot_gen(query_sequence)
        )
        return BaseNavitOutputWithPast(
            packed_query_sequence=query_sequence,
            past_key_values=und_past_key_values
            if mode == "und"
            else gen_past_key_values,
        )

    @staticmethod
    def _rope_dtype(tokens: torch.Tensor) -> torch.dtype:
        return tokens.dtype


class NeoUnify(PreTrainedModel):
    config_class = NeoUnifyConfig
    base_model_prefix = "neo_unify"

    def __init__(
        self,
        config: NeoUnifyConfig,
        vit_model: nn.Module | None = None,
        *,
        gen_embedder: nn.Module | None = None,
        gen_head: nn.Module | None = None,
        generation_token_layout: GenerationTokenLayout | None = None,
    ):
        super().__init__(config)
        self.flow_parameterization = FlowParameterization(
            prediction_type=config.prediction_type,
            timestep_zero_is_clean=config.timestep_zero_is_clean,
            t_eps=config.t_eps,
            meanflow_enabled=config.meanflow_enabled,
        )
        self.rope_layout = MultimodalRopeLayout(config.rope_type)
        self.language_model = NeoUnifyLanguageModel(config.llm_config)
        self.generation_representation = config.generation_representation
        self.gen_max_num_patch_per_side = config.gen_max_num_patch_per_side
        self.vit_max_num_patch_per_side = config.vit_max_num_patch_per_side
        self.gen_patch_size = config.gen_patch_size
        self.und_patch_size = config.und_patch_size
        self.lm_head = nn.Linear(
            config.llm_config.hidden_size, config.llm_config.vocab_size, bias=False
        )
        if config.visual_und and config.understanding_type == "conv_patch":
            if config.und_patch_size % config.merge_size:
                raise ValueError("und_patch_size must be divisible by merge_size")
            self.vision_model = PackedConvPatchEmbedder(
                patch_size=config.und_patch_size // config.merge_size,
                merge_size=config.merge_size,
                hidden_size=config.vision_hidden_size,
                output_size=config.llm_config.hidden_size,
            )
        elif config.visual_und:
            raise ValueError(
                f"unknown understanding_type {config.understanding_type!r}"
            )
        if config.visual_gen:
            if generation_token_layout is None:
                raise ValueError("generation-enabled NeoUnify requires a token layout")
            if (
                generation_token_layout.representation
                != config.generation_representation
            ):
                raise ValueError(
                    "generation geometry representation does not match config"
                )
            if generation_token_layout.pixel_patch_size != config.gen_patch_size:
                raise ValueError("generation token layout does not match patch config")
            self.time_embedder = TimestepEmbedder(config.llm_config.hidden_size)
            self.interval_embedder = (
                TimestepEmbedder(config.llm_config.hidden_size)
                if config.meanflow_enabled
                else None
            )
            self.noise_scale_embedder = (
                TimestepEmbedder(config.llm_config.hidden_size)
                if config.generation_representation == "pixel"
                and config.add_noise_scale_embedding
                else None
            )
            if gen_embedder is None or gen_head is None:
                raise ValueError(
                    "generation adapters must be assembled by modeling.model_builder"
                )
            input_embedder = gen_embedder
            output_head = gen_head
            if config.generation_representation == "latent":
                self.latent_patch_size = (
                    generation_token_layout.representation_patch_size
                )
                self.vae2llm = input_embedder
                self.fm_head = output_head
            else:
                self.vision_model_mot_gen = input_embedder
                self.fm_head = output_head
        else:
            self.noise_scale_embedder = None
        self.post_init()
        if self.config.visual_gen and self.interval_embedder is not None:
            nn.init.zeros_(self.interval_embedder.mlp[-1].weight)
            nn.init.zeros_(self.interval_embedder.mlp[-1].bias)

    def inference_capabilities(self) -> ModelInferenceCapabilities:
        return ModelInferenceCapabilities(
            understanding=bool(self.config.visual_und),
            generation=bool(self.config.visual_gen),
        )

    def new_und_cache(self) -> StreamKVCache:
        return StreamKVCache(self.config.llm_config.num_hidden_layers)

    def new_gen_cache(self) -> StreamKVCache:
        return StreamKVCache(self.config.llm_config.num_hidden_layers)

    def _predict_pixels(
        self,
        hidden: torch.Tensor,
        *,
        img_gen_shape_list,
        gen_block_image_indices,
        gen_block_token_lens,
    ) -> torch.Tensor:
        if self.config.generation_representation == "latent":
            return self.fm_head(hidden)
        if self.config.pixel_output_head in ("linear", "mlp"):
            return self.fm_head(hidden)
        if (
            img_gen_shape_list is None
            or gen_block_image_indices is None
            or gen_block_token_lens is None
        ):
            raise ValueError("Neo pixel head requires packed generation block metadata")
        lengths = gen_block_token_lens.tolist()
        real_len = sum(lengths)
        blocks = list(torch.split(hidden[:real_len], lengths)) if lengths else []
        outputs = []
        for block, image_index in zip(blocks, gen_block_image_indices.tolist()):
            h, w = img_gen_shape_list[image_index]
            if block.shape[0] != int(h) * int(w):
                raise ValueError("generation block length does not match image grid")
            hidden_2d = block.view(int(h), int(w), -1).permute(2, 0, 1).unsqueeze(0)
            pixels = self.fm_head(hidden_2d)[0]
            outputs.append(patchify_chw(pixels, self.gen_patch_size))
        if real_len != hidden.shape[0]:
            raise ValueError("generation metadata must cover all inference tokens")
        return (
            torch.cat(outputs)
            if outputs
            else hidden.new_zeros((0, 3 * self.gen_patch_size**2))
        )

    def _embed_gen_tokens(
        self,
        packed_pixels,
        timesteps,
        image_position_hw,
        noise_scales=None,
        next_timesteps=None,
    ):
        if self.config.generation_representation == "latent":
            hidden = self.vae2llm(packed_pixels)
        else:
            if self.config.pixel_input_embedder == "conv_patch":
                hidden = self.vision_model_mot_gen(
                    packed_pixels,
                    image_position_hw,
                )
            else:
                hidden = self.vision_model_mot_gen(packed_pixels)
        hidden = hidden + self.time_embedder(timesteps.reshape(-1))
        if self.interval_embedder is not None:
            interval = (
                torch.zeros_like(timesteps)
                if next_timesteps is None
                else next_timesteps - timesteps
            )
            hidden = hidden + self.interval_embedder(interval.reshape(-1))
        if self.noise_scale_embedder is not None:
            if noise_scales is None:
                raise ValueError(
                    "noise_scales are required when noise-scale embedding is enabled"
                )
            hidden = hidden + self.noise_scale_embedder(
                noise_scales.reshape(-1) / self.config.noise_scale_max_value
            )
        return hidden

    def _embed_und_tokens(
        self,
        packed_pixels,
        image_position_hw,
        image_token_lens=None,
    ):
        return self.vision_model(packed_pixels, image_position_hw)

    def _inference_positions(self, temporal_ids, image_position_hw=None):
        if image_position_hw is None:
            return self.rope_layout.text_position_ids(temporal_ids)
        return self.rope_layout.image_position_ids(
            temporal_ids,
            image_position_hw,
        )

    def _update_text_cache(
        self, token_ids, position_ids, und_past_key_values, gen_past_key_values
    ):
        hidden = self.language_model.embed_tokens(token_ids.reshape(-1))
        output = self.language_model.forward_inference_dual_cache(
            hidden,
            self._inference_positions(position_ids.reshape(-1)),
            mode="und",
            und_past_key_values=und_past_key_values,
            gen_past_key_values=gen_past_key_values,
            update_cache=True,
            is_causal=True,
        )
        return (
            output.past_key_values,
            self.lm_head(output.packed_query_sequence[-1:])[0],
            None,
        )

    @torch.no_grad()
    def update_text_cache(
        self, token_ids, position_ids, und_past_key_values, gen_past_key_values
    ):
        cache, next_logits, _ = self._update_text_cache(
            token_ids,
            position_ids,
            und_past_key_values,
            gen_past_key_values,
        )
        return cache, next_logits

    def _update_und_image_cache(
        self,
        packed_pixel_values,
        image_position_hw,
        position_ids,
        und_past_key_values,
        gen_past_key_values,
        image_token_lens=None,
    ):
        hidden = self._embed_und_tokens(
            packed_pixel_values,
            image_position_hw,
            image_token_lens,
        )
        output = self.language_model.forward_inference_dual_cache(
            hidden,
            self._inference_positions(position_ids.reshape(-1), image_position_hw),
            mode="und",
            und_past_key_values=und_past_key_values,
            gen_past_key_values=gen_past_key_values,
            update_cache=True,
            is_causal=False,
        )
        return (
            output.past_key_values,
            self.lm_head(output.packed_query_sequence[-1:])[0],
            None,
        )

    @torch.no_grad()
    def update_und_image_cache(
        self,
        packed_pixel_values,
        image_position_hw,
        position_ids,
        und_past_key_values,
        gen_past_key_values,
        image_token_lens=None,
    ):
        cache, next_logits, _ = self._update_und_image_cache(
            packed_pixel_values,
            image_position_hw,
            position_ids,
            und_past_key_values,
            gen_past_key_values,
            image_token_lens,
        )
        return cache, next_logits

    def _update_gen_cache(
        self,
        packed_clean_gen,
        timesteps,
        image_position_hw,
        position_ids,
        und_past_key_values,
        gen_past_key_values,
        noise_scales=None,
    ):
        hidden = self._embed_gen_tokens(
            packed_clean_gen,
            timesteps,
            image_position_hw,
            noise_scales,
        )
        output = self.language_model.forward_inference_dual_cache(
            hidden,
            self._inference_positions(position_ids.reshape(-1), image_position_hw),
            mode="gen",
            und_past_key_values=und_past_key_values,
            gen_past_key_values=gen_past_key_values,
            update_cache=True,
            is_causal=False,
        )
        return output.past_key_values, None

    @torch.no_grad()
    def update_gen_cache(
        self,
        packed_clean_gen,
        timesteps,
        image_position_hw,
        position_ids,
        und_past_key_values,
        gen_past_key_values,
        noise_scales=None,
    ):
        cache, _ = self._update_gen_cache(
            packed_clean_gen,
            timesteps,
            image_position_hw,
            position_ids,
            und_past_key_values,
            gen_past_key_values,
            noise_scales,
        )
        return cache

    def predict_generation(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        image_position_hw: torch.LongTensor,
        position_ids: torch.LongTensor,
        und_past_key_values: StreamKVCache,
        gen_past_key_values: StreamKVCache,
        generation_metadata: SingleImageGenerationMetadata,
        noise_scales: torch.Tensor | None = None,
        next_timesteps: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if self.config.meanflow_enabled and next_timesteps is None:
            raise ValueError("MeanFlow sampling requires next_timesteps")
        hidden = self._embed_gen_tokens(
            x_t,
            timesteps,
            image_position_hw,
            noise_scales,
            next_timesteps,
        )
        output = self.language_model.forward_inference_dual_cache(
            hidden,
            self._inference_positions(position_ids.reshape(-1), image_position_hw),
            mode="gen",
            und_past_key_values=und_past_key_values,
            gen_past_key_values=gen_past_key_values,
            update_cache=False,
            is_causal=False,
        )
        if generation_metadata.token_count != x_t.shape[0]:
            raise ValueError(
                "generation metadata token count does not match x_t: "
                f"{generation_metadata.token_count} != {x_t.shape[0]}"
            )
        return self._predict_pixels(
            output.packed_query_sequence,
            img_gen_shape_list=[generation_metadata.patch_grid],
            gen_block_image_indices=generation_metadata.block_image_indices,
            gen_block_token_lens=generation_metadata.block_token_lens,
        )
