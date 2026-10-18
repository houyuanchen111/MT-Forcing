from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from utils.multimodal_protocol import (
    IM_END_TEXT,
    IM_START_TEXT,
    IMAGE_PLACEHOLDER,
    IMG_CONTEXT_TEXT,
    IMG_END_TEXT,
    IMG_START_TEXT,
    SPECIAL_TOKENS,
    THINK_END_TEXT,
    THINK_START_TEXT,
)


class MultimodalTokenizer:
    IM_START, IM_END = IM_START_TEXT, IM_END_TEXT
    IMG_START, IMG_END, IMG_CONTEXT = IMG_START_TEXT, IMG_END_TEXT, IMG_CONTEXT_TEXT
    THINK_START, THINK_END = THINK_START_TEXT, THINK_END_TEXT
    IMAGE_PH = IMAGE_PLACEHOLDER
    SPECIALS = list(SPECIAL_TOKENS)

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:

        tok = tokenizer
        missing = [t for t in self.SPECIALS if t not in tok.get_vocab()]
        if missing:
            raise ValueError(
                f"U1.5 requires its saved extended tokenizer; missing protocol tokens: {missing}"
            )
        self.tok = tok
        self.img_start_id = tok.convert_tokens_to_ids(self.IMG_START)
        self.img_end_id = tok.convert_tokens_to_ids(self.IMG_END)
        self.img_context_id = tok.convert_tokens_to_ids(self.IMG_CONTEXT)
        self.think_start_id = tok.convert_tokens_to_ids(self.THINK_START)
        self.think_end_id = tok.convert_tokens_to_ids(self.THINK_END)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)
