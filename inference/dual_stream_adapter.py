from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import torch
from PIL import Image

from data.multimodal_tokenizer import MultimodalTokenizer
from modeling.model_interface import (
    DualStreamInferenceModelProtocol,
    KVCacheProtocol,
    SingleImageGenerationMetadata,
    require_dual_stream_inference_interface,
)
from utils.generation_noise_scale import GenerationNoiseScalePolicy
from utils.generation_objectives import FlowParameterization
from utils.generation_representation_codec import GenerationRepresentationCodec
from utils.multimodal_protocol import (
    ConditionDropoutDecision,
    ImagePositionPlan,
    ImageProtocolPlan,
    allocate_image_slot_positions,
    drop_image_condition,
)
from utils.randomness import RandomStream, make_torch_generator, randn_like
from utils.rope_position import MultimodalRopeLayout, validate_position_hw
from utils.sampling import (
    apply_cfg_branches,
    build_shifted_timesteps,
    clean_timestep,
    euler_step,
)
from utils.tensor_layout import patch_position_hw, patchify_chw

from .generation_config import ImageGenerationParams
from .image_utils import ensure_rgb_pil
from .inference_backend import InferenceRng, ModelAdapter, SpecialTokenIds

if TYPE_CHECKING:
    from data.pydantic_config import MultiTurnConditionNoiseConfig


@dataclass
class DualStreamContext:
    und_kvcache: KVCacheProtocol
    gen_kvcache: KVCacheProtocol
    temporal_cursor: int = 0
    next_logits: torch.Tensor | None = None
    unconditional_branches: dict[ConditionDropoutDecision, "DualStreamContext"] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class CachePrefixLengths:
    und: int
    gen: int


@dataclass(frozen=True)
class GeneratedImageState:

    packed_generation: torch.Tensor
    float_rgb: torch.Tensor
    image_shape: tuple[int, int]


@dataclass(frozen=True)
class PendingGeneratedImage:

    image: Image.Image
    float_rgb: torch.Tensor
    packed_generation: torch.Tensor | None
    positions: ImagePositionPlan
    cache_prefix: CachePrefixLengths
    unconditional_positions: dict[ConditionDropoutDecision, ImagePositionPlan] = field(
        default_factory=dict
    )
    unconditional_cache_prefixes: dict[ConditionDropoutDecision, CachePrefixLengths] = (
        field(default_factory=dict)
    )


@dataclass(frozen=True)
class HistoryImageState:

    image: Image.Image
    clean_und: Image.Image | torch.Tensor
    packed_generation: torch.Tensor | None
    image_shape: tuple[int, int]
    protocol: ImageProtocolPlan
    clean_rgb: torch.Tensor | None = None


class DualStreamModelAdapter(ModelAdapter):

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        representation_codec: GenerationRepresentationCodec | None,
        flow_parameterization: FlowParameterization | None,
        noise_scale_policy: GenerationNoiseScalePolicy | None,
        tokenizer,
        generation_transform,
        understanding_transform,
        input_image_protocol: ImageProtocolPlan | None,
        generated_image_protocol: ImageProtocolPlan | None,
        multi_turn_condition_noise: MultiTurnConditionNoiseConfig,
        model_device: torch.device,
        codec_device: torch.device | None,
    ) -> None:
        self.model: DualStreamInferenceModelProtocol = (
            require_dual_stream_inference_interface(model)
        )
        self.tokenizer = (
            tokenizer.tok if isinstance(tokenizer, MultimodalTokenizer) else tokenizer
        )
        self.generation_transform = generation_transform
        self.understanding_transform = understanding_transform
        self.input_image_protocol = input_image_protocol
        self.generated_image_protocol = generated_image_protocol
        self.multi_turn_condition_noise = multi_turn_condition_noise
        self.device = model_device
        self.codec_device = codec_device
        self.representation_codec = representation_codec
        if self.representation_codec is not None:
            if self.codec_device is None:
                raise ValueError("representation codec requires an explicit device")
            self.representation_codec.move_to(self.codec_device)
        self.flow_parameterization = flow_parameterization
        self.noise_scale_policy = noise_scale_policy
        self.rope_layout = MultimodalRopeLayout(self.model.config.rope_type)
        self._validate_image_protocols()

    def _validate_image_protocols(self) -> None:
        for name, plan in (
            ("input_image_protocol", self.input_image_protocol),
            ("generated_image_protocol", self.generated_image_protocol),
        ):
            if plan is None:
                continue
            if plan.has_clean_gen and (not self.supports_generation):
                raise ValueError(f"{name} requires generation capability")
            if plan.has_clean_und and (not self.supports_understanding):
                raise ValueError(f"{name} requires understanding capability")
        if self.supports_generation:
            if (
                self.generated_image_protocol is None
                or not self.generated_image_protocol.has_noise_gen
            ):
                raise ValueError(
                    "generation capability requires a generated-image noise plan"
                )
        elif self.generated_image_protocol is not None:
            raise ValueError("generated_image_protocol requires generation capability")

    @property
    def supports_understanding(self) -> bool:
        return self.model.inference_capabilities().understanding

    @property
    def supports_generation(self) -> bool:
        return self.model.inference_capabilities().generation

    @property
    def special_token_ids(self) -> SpecialTokenIds:
        return SpecialTokenIds(
            im_start=self.tokenizer.convert_tokens_to_ids("<|im_start|>"),
            im_end=self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
            img_start=self.tokenizer.convert_tokens_to_ids("<img>"),
            img_end=self.tokenizer.convert_tokens_to_ids("</img>"),
            img_context=self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>"),
            think_start=self.tokenizer.convert_tokens_to_ids("<think>"),
            think_end=self.tokenizer.convert_tokens_to_ids("</think>"),
        )

    @staticmethod
    def _protocol_for_dropout(
        protocol: ImageProtocolPlan | None, decision: ConditionDropoutDecision
    ) -> ImageProtocolPlan | None:
        if not decision.drop_image or protocol is None:
            return protocol
        return drop_image_condition(protocol)

    def new_context(
        self,
        *,
        unconditional_dropout_decisions: Sequence[ConditionDropoutDecision] = (),
    ) -> DualStreamContext:
        context = self._new_context_branch()
        for decision in unconditional_dropout_decisions:
            if not decision.drop_text and (not decision.drop_image):
                raise ValueError("an unconditional CFG branch must drop a condition")
            if decision in context.unconditional_branches:
                raise ValueError(f"duplicate CFG branch {decision!r}")
            context.unconditional_branches[decision] = self._new_context_branch()
        return context

    def new_rng(self, seed: int) -> InferenceRng:
        return InferenceRng(
            text=make_torch_generator(self.device, seed, RandomStream.INFERENCE_TEXT),
            image=make_torch_generator(self.device, seed, RandomStream.INFERENCE_IMAGE),
            vae=make_torch_generator(
                self.codec_device or self.device, seed, RandomStream.VAE_POSTERIOR
            ),
            condition_noise=make_torch_generator(
                self.codec_device or self.device,
                seed,
                RandomStream.MULTI_TURN_CONDITION_NOISE,
            ),
        )

    def _new_context_branch(self) -> DualStreamContext:
        context = DualStreamContext(
            und_kvcache=self.model.new_und_cache(),
            gen_kvcache=self.model.new_gen_cache(),
        )
        return context

    def encode_text(self, text: str) -> Sequence[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def commit_token_ids(
        self,
        context: DualStreamContext,
        token_ids: Sequence[int],
        *,
        unconditional_token_ids: Mapping[ConditionDropoutDecision, Sequence[int]]
        | None = None,
    ) -> DualStreamContext:
        with torch.no_grad():
            return self._commit_token_ids_impl(
                context, token_ids, unconditional_token_ids=unconditional_token_ids
            )

    def _commit_token_ids_impl(
        self,
        context: DualStreamContext,
        token_ids: Sequence[int],
        *,
        unconditional_token_ids: Mapping[ConditionDropoutDecision, Sequence[int]]
        | None = None,
    ) -> DualStreamContext:
        if token_ids:
            self._commit_token_ids_branch(context, token_ids)
        for decision, branch_token_ids in (unconditional_token_ids or {}).items():
            branch = context.unconditional_branches.get(decision)
            if branch is None:
                raise ValueError(
                    f"tokens supplied for inactive CFG branch {decision!r}"
                )
            if branch_token_ids:
                self._commit_token_ids_branch(branch, branch_token_ids)
        return context

    def _commit_token_ids_branch(
        self, context: DualStreamContext, token_ids: Sequence[int]
    ) -> DualStreamContext:
        token_ids = [int(token_id) for token_id in token_ids]
        if not token_ids:
            return context
        ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        n = len(token_ids)
        position_ids = torch.arange(
            context.temporal_cursor,
            context.temporal_cursor + n,
            dtype=torch.long,
            device=self.device,
        )
        context.und_kvcache, context.next_logits = self.model.update_text_cache(
            token_ids=ids,
            position_ids=position_ids,
            und_past_key_values=context.und_kvcache,
            gen_past_key_values=context.gen_kvcache,
        )
        context.temporal_cursor += n
        return context

    def commit_input_image(
        self, context: DualStreamContext, image: Any, *, vae_generator: torch.Generator
    ) -> DualStreamContext:
        with torch.no_grad():
            return self._commit_input_image_impl(
                context, image, vae_generator=vae_generator
            )

    def _commit_input_image_impl(
        self, context: DualStreamContext, image: Any, *, vae_generator: torch.Generator
    ) -> DualStreamContext:
        if isinstance(image, HistoryImageState):
            return self.commit_history_image(context, image)
        image = ensure_rgb_pil(image)
        if self.input_image_protocol is None:
            raise RuntimeError("this model protocol does not accept input images")
        packed: torch.Tensor | None = None
        image_shape: tuple[int, int] | None = None
        if self.input_image_protocol.has_clean_gen:
            packed, image_shape = self._encode_clean_gen(image, generator=vae_generator)
        context = self._commit_input_image_branch(
            context,
            image,
            protocol=self.input_image_protocol,
            packed_generation=packed,
            generation_image_shape=image_shape,
        )
        for decision, branch in context.unconditional_branches.items():
            context.unconditional_branches[decision] = self._commit_input_image_branch(
                branch,
                image,
                protocol=self._protocol_for_dropout(
                    self.input_image_protocol, decision
                ),
                packed_generation=packed,
                generation_image_shape=image_shape,
            )
        return context

    @torch.no_grad()
    def prepare_history_input(
        self, image: Image.Image, *, vae_generator: torch.Generator
    ) -> HistoryImageState:
        if self.input_image_protocol is None:
            raise RuntimeError("this model protocol does not accept input images")
        image = ensure_rgb_pil(image).copy()
        packed = None
        image_shape = (image.height, image.width)
        if self.input_image_protocol.has_clean_gen:
            packed, image_shape = self._encode_clean_gen(image, generator=vae_generator)
            packed = packed.detach().cpu()
        return HistoryImageState(
            image=image,
            clean_und=image,
            packed_generation=packed,
            image_shape=image_shape,
            protocol=self.input_image_protocol,
        )

    def snapshot_history_image(
        self, state: GeneratedImageState, pending: PendingGeneratedImage
    ) -> HistoryImageState:
        if self.generated_image_protocol is None:
            raise RuntimeError("generated image protocol is unavailable")
        clean_rgb = state.float_rgb.detach().cpu()
        condition_rgb = (
            clean_rgb
            if pending.float_rgb is state.float_rgb
            else pending.float_rgb.detach().cpu()
        )
        needs_packed = self.generated_image_protocol.has_clean_gen or (
            self.input_image_protocol is not None
            and self.input_image_protocol.has_clean_gen
        )
        return HistoryImageState(
            image=pending.image.copy(),
            clean_und=condition_rgb,
            clean_rgb=clean_rgb,
            packed_generation=state.packed_generation.detach().cpu()
            if needs_packed
            else None,
            image_shape=state.image_shape,
            protocol=self.generated_image_protocol,
        )

    def history_image_as_seed(self, image: HistoryImageState) -> HistoryImageState:
        if self.input_image_protocol is None or image.clean_rgb is None:
            raise ValueError("window seed requires a generated image's clean RGB state")
        return replace(
            image,
            clean_und=image.clean_rgb,
            protocol=self.input_image_protocol,
        )

    @torch.no_grad()
    def commit_history_image(
        self, context: DualStreamContext, image: HistoryImageState
    ) -> DualStreamContext:
        clean_und = image.clean_und
        if isinstance(clean_und, torch.Tensor):
            clean_und = clean_und.to(self.codec_device or self.device)
        context = self._commit_input_image_branch(
            context,
            clean_und,
            protocol=image.protocol,
            packed_generation=image.packed_generation,
            generation_image_shape=image.image_shape,
        )
        for decision, branch in context.unconditional_branches.items():
            context.unconditional_branches[decision] = self._commit_input_image_branch(
                branch,
                clean_und,
                protocol=self._protocol_for_dropout(image.protocol, decision),
                packed_generation=image.packed_generation,
                generation_image_shape=image.image_shape,
            )
        return context

    def defer_history_image(
        self, context: DualStreamContext, image: HistoryImageState
    ) -> PendingGeneratedImage:
        if not isinstance(image.clean_und, torch.Tensor):
            raise TypeError("generated history requires float RGB")
        return PendingGeneratedImage(
            image=image.image,
            float_rgb=image.clean_und.to(self.codec_device or self.device),
            packed_generation=image.packed_generation,
            positions=image.protocol.allocate_positions(
                context.temporal_cursor, self.rope_layout
            ),
            cache_prefix=self._cache_prefix_lengths(context),
            unconditional_positions={
                decision: allocate_image_slot_positions(
                    branch.temporal_cursor,
                    self.rope_layout,
                    protocol=self._protocol_for_dropout(image.protocol, decision),
                )
                for decision, branch in context.unconditional_branches.items()
            },
            unconditional_cache_prefixes={
                decision: self._cache_prefix_lengths(branch)
                for decision, branch in context.unconditional_branches.items()
            },
        )

    def _commit_input_image_branch(
        self,
        context: DualStreamContext,
        image: Image.Image | torch.Tensor,
        *,
        protocol: ImageProtocolPlan | None,
        packed_generation: torch.Tensor | None,
        generation_image_shape: tuple[int, int] | None,
    ) -> DualStreamContext:
        positions = allocate_image_slot_positions(
            context.temporal_cursor, self.rope_layout, protocol=protocol
        )
        if protocol is not None and protocol.has_clean_gen:
            if packed_generation is None or generation_image_shape is None:
                raise RuntimeError("generation image encoding is unavailable")
            if positions.clean_gen is None:
                raise RuntimeError("clean-gen position was not allocated")
            context = self._commit_packed_clean_gen(
                context,
                packed_generation,
                image_shape=generation_image_shape,
                position=positions.clean_gen,
                advance_temporal_cursor=False,
            )
        if protocol is not None and protocol.has_clean_und:
            if positions.clean_und is None:
                raise RuntimeError("clean-und position was not allocated")
            context = self._commit_clean_und(
                context,
                image,
                position=positions.clean_und,
                advance_temporal_cursor=False,
            )
        context.temporal_cursor = positions.next_temporal_cursor
        return context

    @torch.no_grad()
    def decode_text_step(
        self,
        context: DualStreamContext,
        *,
        banned_token_ids: Iterable[int],
        do_sample: bool,
        temperature: float,
        generator: torch.Generator,
    ) -> tuple[int, DualStreamContext]:
        if context.next_logits is None:
            raise RuntimeError(
                "No next-token logits are available. Commit assistant/user text after an image block before starting text decoding."
            )
        logits = context.next_logits
        context.next_logits = None
        banned = [int(token_id) for token_id in banned_token_ids]
        if banned:
            logits[banned] = -torch.inf
        if do_sample:
            probs = torch.softmax(logits / temperature, dim=-1)
            token_id = int(
                torch.multinomial(probs, num_samples=1, generator=generator).item()
            )
        else:
            token_id = int(torch.argmax(logits).item())
        context = self.commit_token_ids(context, [token_id])
        return (token_id, context)

    @torch.no_grad()
    def generate_image(
        self,
        context: DualStreamContext,
        *,
        image_shape: tuple[int, int],
        generation_params: ImageGenerationParams,
        generator: torch.Generator,
    ) -> tuple[Image.Image, GeneratedImageState]:
        if (
            not self.supports_generation
            or self.representation_codec is None
            or self.flow_parameterization is None
            or (self.noise_scale_policy is None)
            or (self.codec_device is None)
        ):
            raise RuntimeError("this model does not support image generation")
        if self.generated_image_protocol is None:
            raise RuntimeError("generated image protocol is unavailable")
        positions = self.generated_image_protocol.allocate_positions(
            context.temporal_cursor, self.rope_layout
        )
        if positions.noise_gen is None:
            raise RuntimeError("noise-gen position was not allocated")
        token_layout = self.representation_codec.token_layout
        patch_grid = token_layout.patch_grid(image_shape)
        num_tokens = patch_grid[0] * patch_grid[1]
        generation_metadata = SingleImageGenerationMetadata(
            patch_grid=patch_grid,
            block_image_indices=torch.tensor([0], device=self.device),
            block_token_lens=torch.tensor([num_tokens], device=self.device),
        )
        image_position_hw = token_layout.position_hw(image_shape)
        validate_position_hw(image_position_hw, self.model.gen_max_num_patch_per_side)
        image_position_hw = image_position_hw.to(self.device)
        stream_position_ids = torch.full(
            (num_tokens,), positions.noise_gen, dtype=torch.long, device=self.device
        )
        x_t = torch.randn(
            num_tokens,
            token_layout.feature_dim,
            device=self.device,
            dtype=torch.float32,
            generator=generator,
        )
        noise_scale = self.noise_scale_policy.for_token_count(num_tokens)
        x_t.mul_(noise_scale)
        noise_scales = torch.full(
            (num_tokens,), noise_scale, device=self.device, dtype=torch.float32
        )
        active_cfg_branches = generation_params.active_cfg_branches()
        expected_decisions = {branch.dropout_decision for branch in active_cfg_branches}
        actual_decisions = set(context.unconditional_branches)
        if actual_decisions != expected_decisions:
            raise RuntimeError(
                f"CFG context branches differ from generation parameters: context={actual_decisions!r}, expected={expected_decisions!r}"
            )
        uncond_stream_position_ids: dict[
            ConditionDropoutDecision, torch.LongTensor
        ] = {}
        for active_branch in active_cfg_branches:
            decision = active_branch.dropout_decision
            branch_context = context.unconditional_branches[decision]
            protocol = self._protocol_for_dropout(
                self.generated_image_protocol, decision
            )
            if protocol is None:
                raise RuntimeError("unconditional generation protocol is unavailable")
            unconditional_positions = protocol.allocate_positions(
                branch_context.temporal_cursor, self.rope_layout
            )
            if unconditional_positions.noise_gen is None:
                raise RuntimeError("unconditional noise-gen position is unavailable")
            uncond_stream_position_ids[decision] = torch.full(
                (num_tokens,),
                unconditional_positions.noise_gen,
                dtype=torch.long,
                device=self.device,
            )
        timesteps = build_shifted_timesteps(
            generation_params.inference_steps,
            generation_params.timestep_shift,
            device=self.device,
            zero_is_clean=self.model.config.timestep_zero_is_clean,
        )
        packed_timesteps = torch.empty(
            (num_tokens,), device=self.device, dtype=torch.float32
        )
        for timestep, next_timestep in zip(timesteps[:-1], timesteps[1:]):
            model_x_t = x_t.to(dtype=torch.bfloat16)
            packed_timesteps.fill_(timestep)
            prediction = self.model.predict_generation(
                x_t=model_x_t,
                timesteps=packed_timesteps,
                image_position_hw=image_position_hw,
                position_ids=stream_position_ids,
                und_past_key_values=context.und_kvcache,
                gen_past_key_values=context.gen_kvcache,
                generation_metadata=generation_metadata,
                noise_scales=noise_scales,
                **{
                    "next_timesteps": torch.full_like(
                        packed_timesteps, next_timestep
                    )
                }
                if self.flow_parameterization.meanflow_enabled
                else {},
            )
            conditional_velocity = self.flow_parameterization.sampling_velocity(
                x_t, prediction, packed_timesteps
            )
            unconditional_velocities: list[tuple[torch.Tensor, float]] = []
            for active_branch in active_cfg_branches:
                decision = active_branch.dropout_decision
                unconditional = context.unconditional_branches[decision]
                prediction_unconditional = self.model.predict_generation(
                    x_t=model_x_t,
                    timesteps=packed_timesteps,
                    image_position_hw=image_position_hw,
                    position_ids=uncond_stream_position_ids[decision],
                    und_past_key_values=unconditional.und_kvcache,
                    gen_past_key_values=unconditional.gen_kvcache,
                    generation_metadata=generation_metadata,
                    noise_scales=noise_scales,
                    **{
                        "next_timesteps": torch.full_like(
                            packed_timesteps, next_timestep
                        )
                    }
                    if self.flow_parameterization.meanflow_enabled
                    else {},
                )
                velocity_unconditional = self.flow_parameterization.sampling_velocity(
                    x_t, prediction_unconditional, packed_timesteps
                )
                unconditional_velocities.append(
                    (velocity_unconditional, active_branch.scale)
                )
            velocity = apply_cfg_branches(
                conditional_velocity, unconditional_velocities
            )
            x_t = euler_step(
                x_t, velocity, timestep, next_timestep, dtype=torch.float32
            )
        finalized_generation = (
            x_t.clamp(-1.0, 1.0) if token_layout.representation == "pixel" else x_t
        ).float()
        decoded = self.representation_codec.decode_packed(
            finalized_generation.to(self.codec_device), image_shape
        ).float()
        float_rgb = (decoded * 0.5 + 0.5).clamp(0, 1)[0]
        display_pixels = float_rgb.permute(1, 2, 0) * 255
        image = Image.fromarray(display_pixels.to(torch.uint8).cpu().numpy())
        return (
            image,
            GeneratedImageState(
                packed_generation=finalized_generation,
                float_rgb=float_rgb,
                image_shape=image_shape,
            ),
        )

    @staticmethod
    def _cache_prefix_lengths(context: DualStreamContext) -> CachePrefixLengths:
        return CachePrefixLengths(
            und=int(context.und_kvcache.seq_lens), gen=int(context.gen_kvcache.seq_lens)
        )

    @classmethod
    def _validate_cache_prefix(
        cls, context: DualStreamContext, expected: CachePrefixLengths
    ) -> None:
        actual = cls._cache_prefix_lengths(context)
        if actual != expected:
            raise RuntimeError(
                f"a cache consumer overtook a deferred generated image: expected prefix {expected}, got {actual}"
            )

    def defer_generated_image(
        self,
        context: DualStreamContext,
        image: Any,
        generation_state: Any,
        *,
        condition_noise_generator: torch.Generator,
    ) -> tuple[DualStreamContext, PendingGeneratedImage]:
        with torch.no_grad():
            return self._defer_generated_image_impl(
                context,
                image,
                generation_state,
                condition_noise_generator=condition_noise_generator,
            )

    def _defer_generated_image_impl(
        self,
        context: DualStreamContext,
        image: Any,
        generation_state: Any,
        *,
        condition_noise_generator: torch.Generator,
    ) -> tuple[DualStreamContext, PendingGeneratedImage]:
        if not self.supports_generation:
            raise RuntimeError("this model does not support image generation")
        if self.generated_image_protocol is None:
            raise RuntimeError("generated image protocol is unavailable")
        image = ensure_rgb_pil(image)
        if not isinstance(generation_state, GeneratedImageState):
            raise TypeError(
                f"expected GeneratedImageState, got {type(generation_state)!r}"
            )
        if generation_state.image_shape != (image.height, image.width):
            raise ValueError("generated state and display image shapes differ")
        positions = self.generated_image_protocol.allocate_positions(
            context.temporal_cursor, self.rope_layout
        )
        unconditional_positions = {}
        unconditional_cache_prefixes = {}
        for decision, branch in context.unconditional_branches.items():
            protocol = self._protocol_for_dropout(
                self.generated_image_protocol, decision
            )
            unconditional_positions[decision] = allocate_image_slot_positions(
                branch.temporal_cursor, self.rope_layout, protocol=protocol
            )
            unconditional_cache_prefixes[decision] = self._cache_prefix_lengths(branch)
        condition_float_rgb = self._condition_generated_float_rgb(
            generation_state.float_rgb, generator=condition_noise_generator
        )
        pending = PendingGeneratedImage(
            image=image,
            float_rgb=condition_float_rgb,
            packed_generation=generation_state.packed_generation
            if self.generated_image_protocol.has_clean_gen
            else None,
            positions=positions,
            cache_prefix=self._cache_prefix_lengths(context),
            unconditional_positions=unconditional_positions,
            unconditional_cache_prefixes=unconditional_cache_prefixes,
        )
        return (context, pending)

    def _condition_generated_float_rgb(
        self, float_rgb: torch.Tensor, *, generator: torch.Generator
    ) -> torch.Tensor:
        noise = self.multi_turn_condition_noise
        protocol = self.generated_image_protocol
        if (
            protocol is None
            or not protocol.has_clean_und
            or (not noise.enabled)
            or (noise.probability <= 0)
        ):
            return float_rgb
        if noise.probability < 1:
            apply_noise = torch.rand(
                (), device=float_rgb.device, generator=generator
            ).item()
            if apply_noise >= noise.probability:
                return float_rgb
        return (
            float_rgb + randn_like(float_rgb, generator=generator) * noise.std
        ).clamp(0.0, 1.0)

    def commit_deferred_generated_image(
        self, context: DualStreamContext, pending_image: PendingGeneratedImage
    ) -> DualStreamContext:
        with torch.no_grad():
            return self._commit_deferred_generated_image_impl(context, pending_image)

    def _commit_deferred_generated_image_impl(
        self, context: DualStreamContext, pending_image: PendingGeneratedImage
    ) -> DualStreamContext:
        if self.generated_image_protocol is None:
            raise RuntimeError("generated image protocol is unavailable")
        self._validate_cache_prefix(context, pending_image.cache_prefix)
        if self.generated_image_protocol.has_clean_gen:
            if (
                pending_image.packed_generation is None
                or pending_image.positions.clean_gen is None
            ):
                raise RuntimeError("deferred clean-gen state is incomplete")
            context = self._commit_packed_clean_gen(
                context,
                pending_image.packed_generation,
                image_shape=(pending_image.image.height, pending_image.image.width),
                position=pending_image.positions.clean_gen,
                advance_temporal_cursor=False,
            )
        if self.generated_image_protocol.has_clean_und:
            if pending_image.positions.clean_und is None:
                raise RuntimeError("deferred clean-und position is missing")
            context = self._commit_clean_und(
                context,
                pending_image.float_rgb,
                position=pending_image.positions.clean_und,
                advance_temporal_cursor=False,
            )
        context.temporal_cursor = pending_image.positions.next_temporal_cursor
        if set(context.unconditional_branches) != set(
            pending_image.unconditional_positions
        ) or set(context.unconditional_branches) != set(
            pending_image.unconditional_cache_prefixes
        ):
            raise RuntimeError("deferred unconditional image plans differ from context")
        for decision, branch in context.unconditional_branches.items():
            positions = pending_image.unconditional_positions[decision]
            self._validate_cache_prefix(
                branch, pending_image.unconditional_cache_prefixes[decision]
            )
            protocol = self._protocol_for_dropout(
                self.generated_image_protocol, decision
            )
            if protocol is None:
                raise RuntimeError("unconditional generation protocol is unavailable")
            if protocol.has_clean_gen:
                if (
                    pending_image.packed_generation is None
                    or positions.clean_gen is None
                ):
                    raise RuntimeError("unconditional clean-gen state is incomplete")
                branch = self._commit_packed_clean_gen(
                    branch,
                    pending_image.packed_generation,
                    image_shape=(pending_image.image.height, pending_image.image.width),
                    position=positions.clean_gen,
                    advance_temporal_cursor=False,
                )
            if protocol.has_clean_und:
                if positions.clean_und is None:
                    raise RuntimeError("unconditional clean-und position is missing")
                branch = self._commit_clean_und(
                    branch,
                    pending_image.float_rgb,
                    position=positions.clean_und,
                    advance_temporal_cursor=False,
                )
            branch.temporal_cursor = positions.next_temporal_cursor
            context.unconditional_branches[decision] = branch
        return context

    def decode_token_ids(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(
            list(token_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    @torch.no_grad()
    def _encode_clean_gen(
        self, image: Image.Image, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        if self.representation_codec is None or self.codec_device is None:
            raise RuntimeError("generation representation codec is unavailable")
        tensor = self.generation_transform(image).unsqueeze(0)
        tensor = tensor.to(device=self.codec_device, non_blocking=True)
        packed = self.representation_codec.encode_pixels(tensor, generator=generator)
        return (packed, (int(tensor.shape[-2]), int(tensor.shape[-1])))

    def _commit_packed_clean_gen(
        self,
        context: DualStreamContext,
        packed: torch.Tensor,
        *,
        image_shape: tuple[int, int],
        position: int | None = None,
        advance_temporal_cursor: bool = True,
    ) -> DualStreamContext:
        if self.representation_codec is None:
            raise RuntimeError("generation representation codec is unavailable")
        if self.noise_scale_policy is None:
            raise RuntimeError("generation noise-scale policy is unavailable")
        if packed.ndim != 2:
            raise ValueError(
                f"packed generation must have shape [tokens, features], got {tuple(packed.shape)}"
            )
        packed = packed.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
        position_hw = self.representation_codec.token_layout.position_hw(image_shape)
        validate_position_hw(position_hw, self.model.gen_max_num_patch_per_side)
        position_hw = position_hw.to(self.device)
        if packed.shape[0] != position_hw.shape[0]:
            raise ValueError("packed generation and spatial positions differ in length")
        stream_positions = torch.full(
            (packed.shape[0],),
            context.temporal_cursor if position is None else position,
            dtype=torch.long,
            device=self.device,
        )
        update_kwargs = {
            "packed_clean_gen": packed,
            "timesteps": torch.full(
                (packed.shape[0],),
                clean_timestep(zero_is_clean=self.model.config.timestep_zero_is_clean),
                device=self.device,
                dtype=torch.float32,
            ),
            "image_position_hw": position_hw,
            "position_ids": stream_positions,
            "und_past_key_values": context.und_kvcache,
            "gen_past_key_values": context.gen_kvcache,
            "noise_scales": torch.full(
                (packed.shape[0],),
                self.noise_scale_policy.for_token_count(packed.shape[0]),
                device=self.device,
                dtype=torch.float32,
            ),
        }
        context.gen_kvcache = self.model.update_gen_cache(**update_kwargs)
        if advance_temporal_cursor:
            context.temporal_cursor += self.rope_layout.image_span
        return context

    def _commit_clean_und(
        self,
        context: DualStreamContext,
        image: Image.Image | torch.Tensor,
        *,
        position: int | None = None,
        advance_temporal_cursor: bool = True,
    ) -> DualStreamContext:
        if not self.supports_understanding:
            raise RuntimeError("this model does not support image understanding")
        tensor = self.understanding_transform(image).to(
            device=self.device, dtype=torch.bfloat16, non_blocking=True
        )
        patch = self.model.und_patch_size
        _, height, width = tensor.shape
        patches = patchify_chw(tensor, patch)
        position_hw = patch_position_hw(height, width, patch)
        validate_position_hw(position_hw, self.model.vit_max_num_patch_per_side)
        position_hw = position_hw.to(self.device)
        stream_positions = torch.full(
            (patches.shape[0],),
            context.temporal_cursor if position is None else position,
            dtype=torch.long,
            device=self.device,
        )
        update_kwargs = {
            "packed_pixel_values": patches,
            "image_position_hw": position_hw,
            "position_ids": stream_positions,
            "und_past_key_values": context.und_kvcache,
            "gen_past_key_values": context.gen_kvcache,
        }
        context.und_kvcache, context.next_logits = self.model.update_und_image_cache(
            **update_kwargs
        )
        if advance_temporal_cursor:
            context.temporal_cursor += self.rope_layout.image_span
        return context
