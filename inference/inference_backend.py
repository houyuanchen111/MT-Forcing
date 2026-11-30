from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any, Iterable, Mapping, Sequence

from utils.image_geometry import ImageResizeConstraints, validate_image_hw
from utils.multimodal_protocol import (
    IMG_END_TEXT,
    IMG_START_TEXT,
    ConditionDropoutDecision,
    cot_scaffold_plan,
    role_end_text,
    role_start_text,
)

from .generation_config import ImageGenerationParams


class DecodeState(Enum):

    READY = auto()
    TEXT_DECODING = auto()
    IMAGE_GENERATING = auto()
    TURN_CLOSING = auto()


class EventKind(str, Enum):
    TEXT = "text"
    IMAGE = "image"


@dataclass(frozen=True)
class BackendEvent:

    role: str
    kind: EventKind
    value: Any

    @classmethod
    def text(cls, role: str, value: str) -> "BackendEvent":
        return cls(role=role, kind=EventKind.TEXT, value=value)

    @classmethod
    def image(cls, role: str, value: Any) -> "BackendEvent":
        return cls(role=role, kind=EventKind.IMAGE, value=value)


@dataclass(frozen=True)
class OutputEvent:

    kind: EventKind
    value: Any


@dataclass(frozen=True)
class SpecialTokenIds:
    im_start: int
    im_end: int
    img_start: int
    img_end: int
    img_context: int
    think_start: int
    think_end: int


@dataclass(frozen=True)
class TurnConfig:

    enable_cot: bool = False
    require_exact_image_shapes: bool = False


@dataclass(frozen=True)
class BackendConfig:
    max_text_tokens: int = 2048
    max_think_tokens: int = 1024
    image_shape: tuple[int, int] = (1024, 1024)
    image_constraints: ImageResizeConstraints | None = None
    image_stride: int = 1
    do_sample: bool = False
    temperature: float = 0.3

    thinking_method: str = "tag"
    supervise_think_start: bool = False
    force_supervise_think_end: bool = False
    always_supervise_im_end: bool = False
    keep_system_prompt_in_text_dropout: bool = True
    image_generation: ImageGenerationParams = field(
        default_factory=ImageGenerationParams
    )

    def __post_init__(self) -> None:
        if self.max_text_tokens <= 0 or self.max_think_tokens <= 0:
            raise ValueError("token limits must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.image_stride <= 0:
            raise ValueError("image_stride must be positive")
        if self.thinking_method not in {"tag", "none"}:
            raise ValueError(f"unsupported thinking_method={self.thinking_method!r}")
        self.validate_image_shape(self.image_shape)

    def validate_image_shape(self, image_shape: tuple[int, int]) -> None:
        if len(image_shape) != 2:
            raise ValueError("image shape must contain exactly (height, width)")
        height, width = image_shape
        if isinstance(height, bool) or isinstance(width, bool):
            raise TypeError("image height and width must be integers")
        if int(height) != height or int(width) != width:
            raise TypeError("image height and width must be integers")
        if self.image_constraints is None:
            if height <= 0 or width <= 0:
                raise ValueError("image height and width must be positive")
            if height % self.image_stride or width % self.image_stride:
                raise ValueError(
                    f"image size {image_shape} must be divisible by "
                    f"image_stride={self.image_stride}"
                )
            return
        validate_image_hw(
            int(height),
            int(width),
            self.image_constraints,
            stride=self.image_stride,
        )


class ProtocolError(RuntimeError):
    pass


@dataclass
class TurnState:

    decode_state: DecodeState = DecodeState.READY
    outputs: list[OutputEvent] = field(default_factory=list)
    pending_text_ids: list[int] = field(default_factory=list)
    image_count: int = 0
    image_shapes: list[tuple[int, int]] = field(default_factory=list)
    inside_think: bool = False
    think_started: bool = False
    enable_cot: bool = False
    require_exact_image_shapes: bool = False
    decoded_text_tokens: int = 0
    decoded_think_tokens: int = 0


@dataclass(frozen=True)
class InferenceRng:
    text: Any
    image: Any
    vae: Any
    condition_noise: Any


class ModelAdapter(ABC):

    @property
    def supports_understanding(self) -> bool:

        return True

    @property
    def supports_generation(self) -> bool:

        return True

    @abstractmethod
    def new_context(
        self,
        *,
        unconditional_dropout_decisions: Sequence[ConditionDropoutDecision] = (),
    ) -> Any:
        pass

    @abstractmethod
    def new_rng(self, seed: int) -> InferenceRng:
        pass

    @abstractmethod
    def encode_text(self, text: str) -> Sequence[int]:
        pass

    @abstractmethod
    def commit_token_ids(
        self,
        context: Any,
        token_ids: Sequence[int],
        *,
        unconditional_token_ids: Mapping[ConditionDropoutDecision, Sequence[int]]
        | None = None,
    ) -> Any:
        pass

    @abstractmethod
    def commit_input_image(
        self, context: Any, image: Any, *, vae_generator: Any
    ) -> Any:
        pass

    @abstractmethod
    def decode_text_step(
        self,
        context: Any,
        *,
        banned_token_ids: Iterable[int],
        do_sample: bool,
        temperature: float,
        generator: Any,
    ) -> tuple[int, Any]:
        pass

    @abstractmethod
    def generate_image(
        self,
        context: Any,
        *,
        image_shape: tuple[int, int],
        generation_params: ImageGenerationParams,
        generator: Any,
    ) -> tuple[Any, Any]:
        pass

    @abstractmethod
    def defer_generated_image(
        self,
        context: Any,
        image: Any,
        generation_state: Any,
        *,
        condition_noise_generator: Any,
    ) -> tuple[Any, Any]:
        pass

    @abstractmethod
    def commit_deferred_generated_image(self, context: Any, pending_image: Any) -> Any:
        pass

    @abstractmethod
    def decode_token_ids(self, token_ids: Sequence[int]) -> str:
        pass


class InferenceBackend:

    def __init__(
        self,
        adapter: ModelAdapter,
        special_tokens: SpecialTokenIds,
        config: BackendConfig | None = None,
    ) -> None:
        self.adapter = adapter
        self.tokens = special_tokens
        self.config = config or BackendConfig()
        self.turn = TurnState()
        self.context: Any = None
        self._deferred_suffix_text = ""
        self._pending_unconditional_token_ids: dict[
            ConditionDropoutDecision, list[int]
        ] = {}
        self._session_prefix_events: list[BackendEvent] = []
        self._pending_generated_image: Any = None
        self._session_image_generation = self.config.image_generation
        self._session_turn_count = 0
        self.rng: InferenceRng | None = None

    def start_session(
        self,
        *,
        system_prompt: str | None = None,
        txt_cfg: float | None = None,
        image_cfg: float | None = None,
        txtimg_cfg: float | None = None,
        seed: int,
    ) -> None:

        if not self.adapter.supports_generation:
            raise ProtocolError("image editing requires model generation capability")
        cfg_overrides = {
            name: value
            for name, value in (
                ("txt_cfg", txt_cfg),
                ("image_cfg", image_cfg),
                ("txtimg_cfg", txtimg_cfg),
            )
            if value is not None
        }
        self._session_image_generation = replace(
            self.config.image_generation,
            **cfg_overrides,
        )
        active_dropout_decisions = tuple(
            branch.dropout_decision
            for branch in self._session_image_generation.active_cfg_branches()
        )
        self.rng = self.adapter.new_rng(seed)
        self._reset(
            unconditional_dropout_decisions=active_dropout_decisions,
        )
        self._session_turn_count = 0
        self._session_prefix_events = (
            [BackendEvent.text("system", system_prompt)]
            if system_prompt is not None
            else []
        )

    def release_session_model_state(self) -> None:

        self.context = None
        self._pending_generated_image = None

    def generate_turn(
        self,
        user_events: Sequence[BackendEvent],
        *,
        turn_config: TurnConfig | None = None,
        image_shapes: Sequence[tuple[int, int]] | None = None,
    ) -> list[OutputEvent]:

        if self.context is None:
            raise ProtocolError("start_session must be called before generate_turn")
        if self.rng is None:
            raise ProtocolError("session RNG is unavailable")
        if any(event.role != "user" for event in user_events):
            raise ValueError("generate_turn accepts only user-role events")
        image_count = sum(event.kind is EventKind.IMAGE for event in user_events)
        expected_images = 1 if self._session_turn_count == 0 else 0
        if image_count != expected_images:
            raise ValueError("editing requires one initial image and no later user images")
        if image_shapes is not None and len(image_shapes) != 1:
            raise ValueError("editing requires exactly one target image per turn")

        return self._generate_input_events(
            user_events,
            turn_config=turn_config,
            image_shapes=image_shapes,
        )

    def _generate_input_events(
        self,
        input_events: Sequence[BackendEvent],
        *,
        turn_config: TurnConfig | None,
        image_shapes: Sequence[tuple[int, int]] | None,
    ) -> list[OutputEvent]:

        if self.context is None:
            raise ProtocolError("start_session must be called before generating a turn")
        if self.rng is None:
            raise ProtocolError("session RNG is unavailable")
        if self.turn.decode_state is not DecodeState.READY:
            raise ProtocolError(
                f"cannot generate a turn from state {self.turn.decode_state}"
            )

        resolved_image_shapes = [
            (int(image_shape[0]), int(image_shape[1]))
            for image_shape in (image_shapes or ())
        ]
        for image_shape in resolved_image_shapes:
            self.config.validate_image_shape(image_shape)

        self._reset_turn()
        history = [*self._session_prefix_events, *input_events]
        self._session_prefix_events = []
        self.turn.image_shapes = resolved_image_shapes
        outputs = self._generate_turn(history, turn_config or TurnConfig())
        self._session_turn_count += 1
        return outputs

    def _generate_turn(
        self, input_events: Sequence[BackendEvent], turn_config: TurnConfig
    ) -> list[OutputEvent]:
        self.turn.enable_cot = turn_config.enable_cot
        self.turn.require_exact_image_shapes = turn_config.require_exact_image_shapes
        prefill_ids, unconditional_prefill_ids = (
            self._commit_input_events_and_build_assistant_prefill(
                input_events, turn_config
            )
        )
        self._force_tokens(prefill_ids, unconditional_prefill_ids)
        self._begin_assistant_recording()

        if not self.turn.inside_think and not self.turn.enable_cot:
            self.turn.decode_state = DecodeState.IMAGE_GENERATING
        else:
            self.turn.decode_state = DecodeState.TEXT_DECODING

        while self.turn.decode_state is not DecodeState.READY:
            if self.turn.decode_state is DecodeState.TEXT_DECODING:
                self._decode_one_text_token()
            elif self.turn.decode_state is DecodeState.IMAGE_GENERATING:
                self._generate_one_image()
            elif self.turn.decode_state is DecodeState.TURN_CLOSING:
                self._decode_turn_closer()
            else:
                raise ProtocolError(
                    f"unexpected decode state: {self.turn.decode_state}"
                )

        self._flush_text()
        if self.turn.require_exact_image_shapes and self.turn.image_count != len(
            self.turn.image_shapes
        ):
            raise ProtocolError(
                f"turn generated {self.turn.image_count} images but received "
                f"{len(self.turn.image_shapes)} exact shape requests"
            )
        return list(self.turn.outputs)

    def _begin_assistant_recording(self) -> None:
        pass

    def _record_generated_image(self, generation_state: Any) -> None:
        pass

    def _reset(
        self,
        *,
        unconditional_dropout_decisions: Sequence[ConditionDropoutDecision],
    ) -> None:
        self.context = self.adapter.new_context(
            unconditional_dropout_decisions=unconditional_dropout_decisions
        )
        self._reset_replay_state(unconditional_dropout_decisions)

    def _reset_replay_state(
        self, unconditional_dropout_decisions: Sequence[ConditionDropoutDecision]
    ) -> None:
        self._deferred_suffix_text = ""
        self._pending_unconditional_token_ids = {
            decision: [] for decision in unconditional_dropout_decisions
        }
        self._pending_generated_image = None
        self._reset_turn()

    def _reset_turn(self) -> None:

        self.turn.outputs = []
        self.turn.pending_text_ids = []
        self.turn.image_count = 0
        self.turn.image_shapes = []
        self.turn.inside_think = False
        self.turn.think_started = False
        self.turn.enable_cot = False
        self.turn.require_exact_image_shapes = False
        self.turn.decoded_text_tokens = 0
        self.turn.decoded_think_tokens = 0
        self.turn.decode_state = DecodeState.READY

    def _commit_input_events_and_build_assistant_prefill(
        self,
        input_events: Sequence[BackendEvent],
        turn_config: TurnConfig,
    ) -> tuple[
        list[int],
        dict[ConditionDropoutDecision, list[int]],
    ]:

        current_role: str | None = None
        active_decisions = tuple(self._pending_unconditional_token_ids)
        pending_text = self._deferred_suffix_text
        pending_unconditional_text = {
            decision: self._deferred_suffix_text for decision in active_decisions
        }
        self._deferred_suffix_text = ""

        def keep_unconditional_role(
            decision: ConditionDropoutDecision,
            role: str,
        ) -> bool:
            return (
                not decision.drop_text
                or role != "system"
                or self.config.keep_system_prompt_in_text_dropout
            )

        for event in input_events:
            if event.role != current_role:
                if current_role is not None:
                    pending_text += self._role_end_text()
                    for decision in active_decisions:
                        if keep_unconditional_role(decision, current_role):
                            pending_unconditional_text[decision] += (
                                self._role_end_text()
                            )
                role_start = self._role_start_text(event.role)
                pending_text += role_start
                for decision in active_decisions:
                    if keep_unconditional_role(decision, event.role):
                        pending_unconditional_text[decision] += role_start
                current_role = event.role

            if event.kind is EventKind.TEXT:
                pending_text += str(event.value)
                for decision in active_decisions:
                    if not decision.drop_text or (
                        event.role == "system"
                        and keep_unconditional_role(decision, event.role)
                    ):
                        pending_unconditional_text[decision] += str(event.value)
            elif event.kind is EventKind.IMAGE:
                if any(
                    not keep_unconditional_role(decision, event.role)
                    for decision in active_decisions
                ):
                    raise ProtocolError(
                        "cannot drop a system turn that contains an input image"
                    )
                pending_text += IMG_START_TEXT
                for decision in active_decisions:
                    pending_unconditional_text[decision] += IMG_START_TEXT
                self._prefill_through_image(event, pending_text, pending_unconditional_text)
                # Tokenize the closer together with the text that follows it.
                pending_text = IMG_END_TEXT
                for decision in active_decisions:
                    pending_unconditional_text[decision] = IMG_END_TEXT
            else:
                raise ValueError(f"unsupported event kind: {event.kind}")

        if current_role is not None:
            pending_text += self._role_end_text()
            for decision in active_decisions:
                if keep_unconditional_role(decision, current_role):
                    pending_unconditional_text[decision] += self._role_end_text()

        enable_cot = turn_config.enable_cot
        assistant_opener = self._role_start_text("assistant")
        if enable_cot and self.config.thinking_method != "tag":
            raise ProtocolError("enable_cot requires thinking_method='tag'")

        cot_scaffold = cot_scaffold_plan(
            thinking_method=self.config.thinking_method,
            has_real_cot=enable_cot,
            supervise_think_start=self.config.supervise_think_start,
            force_supervise_think_end=self.config.force_supervise_think_end,
        )
        assistant_opener += cot_scaffold.forced_prefix
        self.turn.inside_think = cot_scaffold.inside_think
        self.turn.think_started = bool(cot_scaffold.forced_prefix)

        if not self.turn.inside_think and not enable_cot:
            assistant_opener += IMG_START_TEXT
        pending_text += assistant_opener
        for decision in active_decisions:
            if decision.drop_text:
                pending_unconditional_text[decision] += self._role_start_text(
                    "assistant"
                )
                if not self.turn.inside_think and not enable_cot:
                    pending_unconditional_text[decision] += IMG_START_TEXT
            else:
                pending_unconditional_text[decision] += assistant_opener
        return (
            list(self.adapter.encode_text(pending_text)),
            {
                decision: list(self.adapter.encode_text(text))
                for decision, text in pending_unconditional_text.items()
            },
        )

    def _prefill_through_image(
        self,
        event: BackendEvent,
        text: str,
        unconditional_text: Mapping[ConditionDropoutDecision, str],
    ) -> None:
        self._force_tokens(
            self.adapter.encode_text(text),
            {key: self.adapter.encode_text(value) for key, value in unconditional_text.items()},
            flush_unconditional=True,
        )
        self._materialize_generated_image()
        self.context = self.adapter.commit_input_image(
            self.context, event.value, vae_generator=self.rng.vae
        )

    @staticmethod
    def _role_start_text(role: str) -> str:
        return role_start_text(role)

    @staticmethod
    def _role_end_text() -> str:
        return role_end_text()

    def _force_token(self, token_id: int) -> None:

        self._force_tokens(
            [token_id],
            {
                decision: [token_id]
                for decision in self._pending_unconditional_token_ids
            },
        )

    def _force_tokens(
        self,
        token_ids: Sequence[int],
        unconditional_token_ids: Mapping[ConditionDropoutDecision, Sequence[int]]
        | None = None,
        *,
        flush_unconditional: bool = False,
    ) -> None:
        if (
            not token_ids
            and not any((unconditional_token_ids or {}).values())
            and not (
                flush_unconditional
                and any(self._pending_unconditional_token_ids.values())
            )
        ):
            return
        self._materialize_generated_image()
        for decision, branch_token_ids in (unconditional_token_ids or {}).items():
            pending = self._pending_unconditional_token_ids.get(decision)
            if pending is None:
                raise ValueError(
                    f"tokens supplied for inactive CFG branch {decision!r}"
                )
            pending.extend(branch_token_ids)
        committed_unconditional_ids = (
            {
                decision: list(branch_token_ids)
                for decision, branch_token_ids in (
                    self._pending_unconditional_token_ids.items()
                )
                if branch_token_ids
            }
            if flush_unconditional
            else None
        )
        if not token_ids and not committed_unconditional_ids:
            return
        self.context = self.adapter.commit_token_ids(
            self.context,
            token_ids,
            unconditional_token_ids=committed_unconditional_ids,
        )
        if flush_unconditional:
            for branch_token_ids in self._pending_unconditional_token_ids.values():
                branch_token_ids.clear()

    def _flush_unconditional_tokens(self) -> None:
        self._force_tokens([], {}, flush_unconditional=True)

    def _queue_model_emitted_token_for_unconditional(self, token_id: int) -> None:

        for decision, branch_token_ids in self._pending_unconditional_token_ids.items():
            if not decision.drop_text or token_id in {
                self.tokens.img_start,
                self.tokens.im_end,
            }:
                branch_token_ids.append(token_id)

    def _decode_one_text_token(self) -> None:
        self._materialize_generated_image()
        if not self.turn.inside_think and not self.turn.enable_cot:
            raise ProtocolError("text decoding entered for an image-only policy")

        decoded_tokens = (
            self.turn.decoded_think_tokens
            if self.turn.inside_think
            else self.turn.decoded_text_tokens
        )
        limit = (
            self.config.max_think_tokens
            if self.turn.inside_think
            else self.config.max_text_tokens
        )
        if decoded_tokens >= limit:
            tail = self.adapter.decode_token_ids(self.turn.pending_text_ids[-128:])
            raise ProtocolError(
                f"text token limit ({limit}) reached before a legal closer; "
                f"decoded tail={tail!r}"
            )

        banned = {
            self.tokens.im_start,
            self.tokens.img_end,
            self.tokens.img_context,
        }
        banned.add(self.tokens.img_start)
        if not self.config.always_supervise_im_end:
            banned.add(self.tokens.im_end)
        if self.turn.inside_think:
            banned.add(self.tokens.im_end)
            banned.add(self.tokens.think_start)
        else:
            banned.add(self.tokens.think_end)
        if (
            self.config.thinking_method != "tag"
            or not self.turn.enable_cot
            or self.turn.think_started
        ):
            banned.add(self.tokens.think_start)

        token_id, self.context = self.adapter.decode_text_step(
            self.context,
            banned_token_ids=banned,
            do_sample=self.config.do_sample,
            temperature=self.config.temperature,
            generator=self.rng.text,
        )
        self._queue_model_emitted_token_for_unconditional(token_id)

        if (
            self.turn.enable_cot
            and self.config.supervise_think_start
            and not self.turn.think_started
            and token_id != self.tokens.think_start
        ):
            token = self.adapter.decode_token_ids([token_id])
            raise ProtocolError(
                f"real CoT must begin with the supervised <think> token, got {token!r}"
            )

        if token_id == self.tokens.think_start:
            if self.turn.inside_think:
                raise ProtocolError("nested <think> is not allowed")
            self.turn.inside_think = True
            self.turn.think_started = True
            return

        if token_id == self.tokens.think_end:
            if not self.turn.inside_think:
                raise ProtocolError("model emitted </think> outside a think block")
            self.turn.inside_think = False
            self._flush_text()
            self._force_token(self.tokens.img_start)
            self.turn.decode_state = DecodeState.IMAGE_GENERATING
            return

        if token_id == self.tokens.img_start:
            raise ProtocolError("<img> is backend-owned for image editing")

        if token_id == self.tokens.im_end:
            if not self.config.always_supervise_im_end:
                raise ProtocolError("<|im_end|> is backend-owned for this policy")
            self._deferred_suffix_text = "\n"
            self._flush_text()
            self.turn.decode_state = DecodeState.READY
            return

        self.turn.pending_text_ids.append(token_id)
        if self.turn.inside_think:
            self.turn.decoded_think_tokens += 1
        else:
            self.turn.decoded_text_tokens += 1

    def _generate_one_image(self) -> None:
        if self.turn.image_count >= 1:
            raise ProtocolError("maximum generated image count exceeded")
        if self.turn.require_exact_image_shapes and self.turn.image_count >= len(
            self.turn.image_shapes
        ):
            raise ProtocolError("model generated more images than requested shapes")

        self._materialize_generated_image()
        self._flush_unconditional_tokens()

        image, generation_state = self.adapter.generate_image(
            self.context,
            image_shape=(
                self.turn.image_shapes[self.turn.image_count]
                if self.turn.image_count < len(self.turn.image_shapes)
                else self.config.image_shape
            ),
            generation_params=self._session_image_generation,
            generator=self.rng.image,
        )
        self.context, self._pending_generated_image = (
            self.adapter.defer_generated_image(
                self.context,
                image,
                generation_state,
                condition_noise_generator=self.rng.condition_noise,
            )
        )
        self._record_generated_image(generation_state)
        self.turn.outputs.append(OutputEvent(EventKind.IMAGE, image))
        self.turn.image_count += 1

        if self.config.always_supervise_im_end:
            self._force_token(self.tokens.img_end)
            self.turn.decode_state = DecodeState.TURN_CLOSING
            return

        self._deferred_suffix_text = IMG_END_TEXT + self._role_end_text()
        self.turn.decode_state = DecodeState.READY

    def _decode_turn_closer(self) -> None:

        self._materialize_generated_image()
        banned = {
            self.tokens.im_start,
            self.tokens.img_start,
            self.tokens.img_end,
            self.tokens.img_context,
            self.tokens.think_start,
            self.tokens.think_end,
        }
        token_id, self.context = self.adapter.decode_text_step(
            self.context,
            banned_token_ids=banned,
            do_sample=self.config.do_sample,
            temperature=self.config.temperature,
            generator=self.rng.text,
        )
        if token_id != self.tokens.im_end:
            tail = self.adapter.decode_token_ids([token_id])
            raise ProtocolError(
                f"image-only turn expected a supervised <|im_end|>, got {tail!r}"
            )
        self._queue_model_emitted_token_for_unconditional(token_id)
        self._deferred_suffix_text = "\n"
        self.turn.decode_state = DecodeState.READY

    def _materialize_generated_image(self) -> None:
        if self._pending_generated_image is None:
            return
        self.context = self.adapter.commit_deferred_generated_image(
            self.context, self._pending_generated_image
        )
        self._pending_generated_image = None

    def _flush_text(self) -> None:
        if not self.turn.pending_text_ids:
            return
        text = self.adapter.decode_token_ids(self.turn.pending_text_ids)
        if text:
            self.turn.outputs.append(OutputEvent(EventKind.TEXT, text))
        self.turn.pending_text_ids = []
