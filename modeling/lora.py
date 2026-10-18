from __future__ import annotations

from collections.abc import MutableMapping

import torch
from torch import nn

from modeling.pydantic_config import LoRAConfig

_LORA_PARAMETER_MARKERS = (".lora_A.", ".lora_B.")


def is_lora_parameter_name(name: str) -> bool:
    return any(marker in name for marker in _LORA_PARAMETER_MARKERS)


def merge_lora_state_dict(
    base_state: MutableMapping[str, torch.Tensor],
    adapter_state: MutableMapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:

    merged = dict(base_state)
    unexpected = [name for name in adapter_state if not is_lora_parameter_name(name)]
    if unexpected:
        raise RuntimeError(
            "LoRA checkpoint contains non-adapter parameters: "
            + ", ".join(sorted(unexpected))
        )
    missing = [name for name in adapter_state if base_state and name not in merged]
    if missing:
        raise RuntimeError(
            "LoRA checkpoint parameters are incompatible with the base model: "
            + ", ".join(sorted(missing))
        )
    merged.update(adapter_state)
    return merged


def inject_lora_adapters(model: nn.Module, config: LoRAConfig | None) -> nn.Module:

    if config is None:
        return model

    from peft import LoraConfig as PeftLoRAConfig
    from peft import inject_adapter_in_model

    peft_config = PeftLoRAConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        init_lora_weights=True,
        target_modules=list(_resolve_target_module_names(model, config)),
        use_rslora=False,
        bias="none",
    )
    add_adapter = getattr(model, "add_adapter", None)
    if callable(add_adapter):
        add_adapter(peft_config)
        return model
    return inject_adapter_in_model(peft_config, model)


def _resolve_target_module_names(
    model: nn.Module, config: LoRAConfig
) -> tuple[str, ...]:
    language = model.language_model
    groups = {
        "generation_stream.attention_projections": language.generation_attention_projection_modules(),
        "generation_stream.feed_forward": language.generation_feed_forward_modules(),
    }
    selected = {
        id(module)
        for name in config.target_modules
        for parent in groups[name]
        for module in parent.modules()
        if isinstance(module, nn.Linear)
    }
    names = tuple(
        name for name, module in model.named_modules() if id(module) in selected
    )
    if not names:
        raise ValueError("LoRA targets resolved to no U1.5 generation Linear modules")
    return names
