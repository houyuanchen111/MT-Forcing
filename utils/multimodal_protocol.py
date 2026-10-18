from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from utils.rope_position import MultimodalRopeLayout

IM_START_TEXT = "<|im_start|>"
IM_END_TEXT = "<|im_end|>"
IMG_START_TEXT = "<img>"
IMG_END_TEXT = "</img>"
IMG_CONTEXT_TEXT = "<IMG_CONTEXT>"
THINK_START_TEXT = "<think>"
THINK_END_TEXT = "</think>"
IMAGE_PLACEHOLDER = "<image>"

T2I_EDITING_SYSTEM_PROMPT = """You are an image generation and editing assistant that accurately understands and executes user intent.

You support two modes:

1. Think Mode:
If the task requires reasoning, you MUST start with a <think></think> block. Put all reasoning inside the block using plain text. DO NOT include any image tags. Keep it reasonable and directly useful for producing the final image.

2. Non-Think Mode:
If no reasoning is needed, directly produce the final image.

Task Types:

A. Text-to-Image Generation:
- Generate a high-quality image based on the user's description.
- Ensure visual clarity, semantic consistency, and completeness.
- DO NOT introduce elements that contradict or override the user's intent.

B. Image Editing:
- Use the provided image(s) as input or reference for modification or transformation.
- The result can be an edited image or a new image based on the reference(s).
- Preserve all unspecified attributes unless explicitly changed.

General Rules:
- For any visible text in the image, follow the language specified for the rendered text in the user's description, not the language of the prompt. If no language is specified, use the user's input language."""


SPECIAL_TOKENS = (
    IM_START_TEXT,
    IM_END_TEXT,
    IMG_START_TEXT,
    IMG_END_TEXT,
    IMG_CONTEXT_TEXT,
    THINK_START_TEXT,
    THINK_END_TEXT,
)


@dataclass(frozen=True)
class ConditionDropoutDecision:

    drop_text: bool = False
    drop_image: bool = False


NO_CONDITION_DROPOUT = ConditionDropoutDecision()
TEXT_CONDITION_DROPOUT = ConditionDropoutDecision(drop_text=True)
IMAGE_CONDITION_DROPOUT = ConditionDropoutDecision(drop_image=True)
TEXT_IMAGE_CONDITION_DROPOUT = ConditionDropoutDecision(
    drop_text=True,
    drop_image=True,
)


def drop_image_condition(
    protocol: "ImageProtocolPlan",
) -> "ImageProtocolPlan | None":

    if not protocol.has_noise_gen:
        return None
    return ImageProtocolPlan(
        has_noise_gen=True,
        has_clean_gen=False,
        has_clean_und=False,
    )


ImageRepresentationKind = Literal["noise_gen", "clean_gen", "clean_und"]


def default_system_prompt(task: Literal["multi_turn_edit"]) -> str:

    if task != "multi_turn_edit":
        raise ValueError("only multi_turn_edit is supported")
    return T2I_EDITING_SYSTEM_PROMPT


@dataclass(frozen=True)
class ImagePositionPlan:

    noise_gen: int | None
    clean_gen: int | None
    clean_und: int | None
    next_temporal_cursor: int


@dataclass(frozen=True)
class ImageProtocolPlan:

    has_noise_gen: bool
    has_clean_gen: bool
    has_clean_und: bool

    def __post_init__(self) -> None:
        if not self.representations:
            raise ValueError("an image protocol plan must contain a representation")

    @property
    def representations(self) -> tuple[ImageRepresentationKind, ...]:
        segments: list[ImageRepresentationKind] = []
        if self.has_noise_gen:
            segments.append("noise_gen")
        if self.has_clean_gen:
            segments.append("clean_gen")
        if self.has_clean_und:
            segments.append("clean_und")
        return tuple(segments)

    def allocate_positions(
        self,
        temporal_cursor: int,
        rope_layout: MultimodalRopeLayout,
    ) -> ImagePositionPlan:

        return allocate_image_slot_positions(
            temporal_cursor,
            rope_layout,
            protocol=self,
        )


def allocate_image_slot_positions(
    temporal_cursor: int,
    rope_layout: MultimodalRopeLayout,
    *,
    protocol: ImageProtocolPlan | None,
) -> ImagePositionPlan:

    if temporal_cursor < 0:
        raise ValueError("temporal_cursor must be non-negative")
    representations = protocol.representations if protocol is not None else ()
    positions: dict[ImageRepresentationKind, int | None] = {
        "noise_gen": None,
        "clean_gen": None,
        "clean_und": None,
    }
    for kind in representations:
        positions[kind] = temporal_cursor
    next_cursor = temporal_cursor + rope_layout.image_span
    return ImagePositionPlan(
        noise_gen=positions["noise_gen"],
        clean_gen=positions["clean_gen"],
        clean_und=positions["clean_und"],
        next_temporal_cursor=next_cursor,
    )


@dataclass(frozen=True)
class CotScaffoldPlan:

    forced_prefix: str
    inside_think: bool


def cot_scaffold_plan(
    *,
    thinking_method: Literal["tag", "none"],
    has_real_cot: bool,
    supervise_think_start: bool,
    force_supervise_think_end: bool,
) -> CotScaffoldPlan:

    if thinking_method == "none":
        return CotScaffoldPlan(forced_prefix="", inside_think=False)
    if thinking_method != "tag":
        raise ValueError(f"unsupported thinking_method={thinking_method!r}")
    if has_real_cot:
        return CotScaffoldPlan(
            forced_prefix="" if supervise_think_start else THINK_START_TEXT,
            inside_think=not supervise_think_start,
        )
    if force_supervise_think_end:
        return CotScaffoldPlan(forced_prefix=THINK_START_TEXT, inside_think=True)
    return CotScaffoldPlan(
        forced_prefix=f"{THINK_START_TEXT}\n\n{THINK_END_TEXT}\n\n",
        inside_think=False,
    )


def role_start_text(role: str) -> str:
    if not role or "\n" in role:
        raise ValueError("role must be a non-empty single line")
    return f"{IM_START_TEXT}{role}\n"


def role_end_text() -> str:
    return f"{IM_END_TEXT}\n"
