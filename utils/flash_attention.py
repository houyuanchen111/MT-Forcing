from __future__ import annotations

import os
from typing import Literal

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from utils.logging import get_logger

try:
    from flash_attn_interface import flash_attn_func as _flash_attn_func
except ImportError:
    _flash_attn_func = None


_logger = get_logger(__name__)
_logged_backends: set[str] = set()


def require_attention_backend() -> Literal["fa3", "torch"]:

    backend = os.getenv("SENSEUMM_ATTENTION_BACKEND", "fa3")
    if backend not in {"fa3", "torch"}:
        raise ValueError("SENSEUMM_ATTENTION_BACKEND must be 'fa3' or 'torch'")
    if backend == "fa3" and _flash_attn_func is None:
        raise RuntimeError(
            "FlashAttention 3 is required for the default inference backend; "
            "install the Hopper flash_attn_interface package or explicitly set "
            "SENSEUMM_ATTENTION_BACKEND=torch for PyTorch SDPA"
        )
    return "torch" if backend == "torch" else "fa3"


def _log_attention_backend_once(backend: str) -> None:
    if backend in _logged_backends:
        return
    _logger.info(
        "Attention backend: %s (SENSEUMM_ATTENTION_BACKEND=%s)",
        backend,
        os.getenv("SENSEUMM_ATTENTION_BACKEND", "<unset>"),
    )
    _logged_backends.add(backend)


def _torch_sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool,
) -> torch.Tensor:

    query_bhsd = query.transpose(0, 1).unsqueeze(0)
    key_bhsd = key.transpose(0, 1).unsqueeze(0)
    value_bhsd = value.transpose(0, 1).unsqueeze(0)
    attention_mask = (
        causal_lower_right(query.shape[0], key.shape[0]) if causal else None
    )
    output = F.scaled_dot_product_attention(
        query_bhsd,
        key_bhsd,
        value_bhsd,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        enable_gqa=query.shape[1] != key.shape[1],
    )
    return output.squeeze(0).transpose(0, 1)


def flash_attention_3(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool,
) -> torch.Tensor:

    for name, tensor in (("query", query), ("key", key), ("value", value)):
        if tensor.ndim != 3:
            raise ValueError(
                f"{name} must have shape [sequence, heads, head_dim], "
                f"got {tuple(tensor.shape)}"
            )
        if tensor.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError(
                f"FlashAttention 3 requires fp16 or bf16 {name}, got {tensor.dtype}"
            )
    if key.shape[0] != value.shape[0] or key.shape[1:] != value.shape[1:]:
        raise ValueError("key and value must have identical sequence/head geometry")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key head dimensions must match")
    if query.shape[1] % key.shape[1]:
        raise ValueError("query heads must be divisible by key/value heads")

    backend = require_attention_backend()
    if backend == "torch":
        _log_attention_backend_once(
            "torch_sdpa; PyTorch selects the kernel automatically"
        )
        return _torch_sdpa_attention(query, key, value, causal=causal)
    _log_attention_backend_once("flash_attention_3")
    output = _flash_attn_func(
        query.contiguous().unsqueeze(0),
        key.contiguous().unsqueeze(0),
        value.contiguous().unsqueeze(0),
        causal=causal,
    )
    return output.squeeze(0)
