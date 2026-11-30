from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from config.inference_config import HistoryWindowConfig
from utils.multimodal_protocol import ConditionDropoutDecision

from .dual_stream_adapter import (
    DualStreamContext,
    DualStreamModelAdapter,
    GeneratedImageState,
    HistoryImageState,
)
from .inference_backend import (
    BackendConfig,
    BackendEvent,
    DecodeState,
    EventKind,
    InferenceBackend,
    OutputEvent,
    ProtocolError,
    SpecialTokenIds,
    TurnConfig,
)


@dataclass(frozen=True)
class ReplayTokens:
    token_ids: tuple[int, ...]
    unconditional_token_ids: dict[ConditionDropoutDecision, tuple[int, ...]]
    flush_unconditional: bool = False


@dataclass(frozen=True)
class HistoryTurn:
    round_index: int
    user_events: tuple[BackendEvent, ...]
    config: TurnConfig
    actions: tuple[ReplayTokens | HistoryImageState, ...]
    suffix_text: str
    image: HistoryImageState


@dataclass(frozen=True)
class SeedPrefix:
    """Physical cache lengths and logical position just after the seed image."""

    und_length: int
    gen_length: int
    temporal_cursor: int

    @classmethod
    def capture(cls, branch: DualStreamContext) -> SeedPrefix:
        return cls(
            branch.und_kvcache.seq_lens,
            branch.gen_kvcache.seq_lens,
            branch.temporal_cursor,
        )

    def restore(self, branch: DualStreamContext) -> None:
        branch.und_kvcache.truncate(self.und_length)
        branch.gen_kvcache.truncate(self.gen_length)
        branch.temporal_cursor = self.temporal_cursor
        branch.next_logits = None


class WindowedInferenceBackend(InferenceBackend):

    adapter: DualStreamModelAdapter

    def __init__(
        self,
        adapter: DualStreamModelAdapter,
        special_tokens: SpecialTokenIds,
        config: BackendConfig,
        *,
        history_window: HistoryWindowConfig,
    ) -> None:
        if history_window.max_images is None:
            raise ValueError("use the regular backend for unlimited history")
        super().__init__(adapter, special_tokens, config)
        self.history_window = history_window
        self._history_turns: list[HistoryTurn] = []
        self._history_seed: HistoryImageState | None = None
        self._seed_prefix: dict[ConditionDropoutDecision | None, SeedPrefix] = {}
        self._seed_round: int | None = None
        self._system_prompt: str | None = None
        self._recording_actions: list[ReplayTokens | HistoryImageState] | None = None
        self.history_window_metadata: dict[str, object] = {}

    def start_session(
        self,
        *,
        system_prompt: str | None = None,
        txt_cfg: float | None = None,
        image_cfg: float | None = None,
        txtimg_cfg: float | None = None,
        seed: int,
    ) -> None:
        self._history_turns = []
        self._history_seed = None
        self._seed_prefix.clear()
        self._seed_round = None
        self._system_prompt = system_prompt
        self._recording_actions = None
        self.history_window_metadata = {}
        super().start_session(
            system_prompt=system_prompt,
            txt_cfg=txt_cfg,
            image_cfg=image_cfg,
            txtimg_cfg=txtimg_cfg,
            seed=seed,
        )

    def generate_turn(
        self,
        user_events: Sequence[BackendEvent],
        *,
        turn_config: TurnConfig | None = None,
        image_shapes: Sequence[tuple[int, int]] | None = None,
    ) -> list[OutputEvent]:
        if self.context is None or self.rng is None:
            raise ProtocolError("start_session must be called before generate_turn")
        if self.turn.decode_state is not DecodeState.READY:
            raise ProtocolError("cannot slide history during an unfinished turn")
        if any(event.role != "user" for event in user_events):
            raise ValueError("generate_turn accepts only user-role events")
        images = [event for event in user_events if event.kind is EventKind.IMAGE]
        expected = 1 if self._history_seed is None else 0
        if len(images) != expected:
            raise ValueError(
                "history_window requires one initial seed and no later user images"
            )
        if image_shapes is not None and len(image_shapes) != 1:
            raise ValueError(
                "history_window requires exactly one target image per turn"
            )
        for image_shape in image_shapes or ():
            self.config.validate_image_shape(image_shape)
        max_images = self.history_window.max_images
        if max_images is None:
            raise ValueError("cannot disable a window on an existing windowed session")
        resolved_config = turn_config or TurnConfig()
        events = list(user_events)
        if self._history_seed is None:
            self._history_seed = self.adapter.prepare_history_input(
                images[0].value, vae_generator=self.rng.vae
            )
            seed_index = next(
                i for i, event in enumerate(events) if event.kind is EventKind.IMAGE
            )
            events.pop(seed_index)
            # The reusable seed prefix must precede every edit instruction.
            events.insert(
                0 if self.history_window.keep_initial_image else seed_index,
                BackendEvent.image("user", self._history_seed),
            )

        retained_count = max_images - 1
        rebuild = len(self._history_turns) > retained_count
        if rebuild:
            dropped_count = len(self._history_turns) - retained_count
            if not self.history_window.keep_initial_image:
                seed_turn = self._history_turns[dropped_count - 1]
                self._history_seed = self.adapter.history_image_as_seed(seed_turn.image)
                self._seed_round = seed_turn.round_index
            self._history_turns = self._history_turns[dropped_count:]
            self._rebuild_history()

        self.history_window_metadata = {
            "max_images": self.history_window.max_images,
            "keep_initial_image": self.history_window.keep_initial_image,
            "seed_source_round": self._seed_round,
            "retained_rounds": [turn.round_index for turn in self._history_turns],
            "rebuilt": rebuild,
        }
        self._recording_actions = None
        outputs = super().generate_turn(
            events, turn_config=resolved_config, image_shapes=image_shapes
        )
        actions = tuple(self._recording_actions or ())
        self._recording_actions = None
        generated = [
            action for action in actions if isinstance(action, HistoryImageState)
        ]
        if len(generated) != 1:
            raise ProtocolError(
                "history_window requires exactly one generated image per turn"
            )
        self._history_turns.append(
            HistoryTurn(
                round_index=self._session_turn_count - 1,
                user_events=tuple(
                    event for event in events if event.kind is not EventKind.IMAGE
                ),
                config=resolved_config,
                actions=actions,
                suffix_text=self._deferred_suffix_text,
                image=generated[0],
            )
        )
        return outputs

    def _branches(self) -> dict[ConditionDropoutDecision | None, DualStreamContext]:
        return {None: self.context, **self.context.unconditional_branches}

    def _prefill_through_image(
        self,
        event: BackendEvent,
        text: str,
        unconditional_text: Mapping[ConditionDropoutDecision, str],
    ) -> None:
        # Only the seed is serialized as a user image in this backend. Replay
        # resumes inside that same user message, immediately before </img>.
        if self._seed_prefix:
            return
        super()._prefill_through_image(event, text, unconditional_text)
        if self.history_window.keep_initial_image:
            self._seed_prefix = {
                key: SeedPrefix.capture(branch) for key, branch in self._branches().items()
            }

    def _begin_assistant_recording(self) -> None:
        self._recording_actions = []

    def _force_tokens(
        self,
        token_ids: Sequence[int],
        unconditional_token_ids: Mapping[ConditionDropoutDecision, Sequence[int]]
        | None = None,
        *,
        flush_unconditional: bool = False,
    ) -> None:
        super()._force_tokens(
            token_ids, unconditional_token_ids, flush_unconditional=flush_unconditional
        )
        if self._recording_actions is not None:
            self._recording_actions.append(
                ReplayTokens(
                    tuple(token_ids),
                    {
                        key: tuple(value)
                        for key, value in (unconditional_token_ids or {}).items()
                    },
                    flush_unconditional,
                )
            )

    def _queue_model_emitted_token_for_unconditional(self, token_id: int) -> None:
        super()._queue_model_emitted_token_for_unconditional(token_id)
        if self._recording_actions is not None:
            self._recording_actions.append(
                ReplayTokens(
                    (token_id,),
                    {
                        decision: (token_id,)
                        for decision in self._pending_unconditional_token_ids
                        if not decision.drop_text
                        or token_id in {self.tokens.img_start, self.tokens.im_end}
                    },
                )
            )

    def _record_generated_image(self, generation_state: GeneratedImageState) -> None:
        if self._recording_actions is not None:
            self._recording_actions.append(
                self.adapter.snapshot_history_image(
                    generation_state, self._pending_generated_image
                )
            )

    def _rebuild_history(self) -> None:
        self._recording_actions = None
        decisions = tuple(self.context.unconditional_branches)
        if self._seed_prefix:
            for key, branch in self._branches().items():
                self._seed_prefix[key].restore(branch)
            self._reset_replay_state(decisions)
        else:
            self.release_session_model_state()
            self._reset(unconditional_dropout_decisions=decisions)
        prefix = (
            [BackendEvent.text("system", self._system_prompt)]
            if self._system_prompt is not None
            else []
        )
        prefix.append(BackendEvent.image("user", self._history_seed))
        for turn in self._history_turns:
            self._reset_turn()
            token_ids, unconditional = (
                self._commit_input_events_and_build_assistant_prefill(
                    [*prefix, *turn.user_events], turn.config
                )
            )
            prefix = []
            self._force_tokens(token_ids, unconditional)
            for action in turn.actions:
                if isinstance(action, ReplayTokens):
                    self._force_tokens(
                        action.token_ids,
                        action.unconditional_token_ids,
                        flush_unconditional=action.flush_unconditional,
                    )
                else:
                    self._materialize_generated_image()
                    self._pending_generated_image = self.adapter.defer_history_image(
                        self.context, action
                    )
            self._deferred_suffix_text = turn.suffix_text
        self._session_prefix_events = prefix
