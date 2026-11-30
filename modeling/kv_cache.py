from dataclasses import dataclass

import torch
from transformers.utils import ModelOutput


class StreamKVCache:

    def __init__(self, num_layers: int, growth_size: int = 256) -> None:
        if num_layers <= 0 or growth_size <= 0:
            raise ValueError("cache layer count and growth size must be positive")
        self._num_layers = num_layers
        self._growth_size = growth_size
        self._keys: list[torch.Tensor | None] = [None] * num_layers
        self._values: list[torch.Tensor | None] = [None] * num_layers
        self._lengths = [0] * num_layers
        self._versions = [0] * num_layers
        self._scratch_keys: list[torch.Tensor | None] = [None] * num_layers
        self._scratch_values: list[torch.Tensor | None] = [None] * num_layers
        self._scratch_prefix_signatures: list[tuple | None] = [None] * num_layers

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def seq_lens(self) -> int:
        return self._lengths[0]

    def truncate(self, length: int) -> None:
        """Keep a committed prefix in place and invalidate joined attention views."""
        if not 0 <= length <= min(self._lengths):
            raise ValueError("cannot truncate beyond a committed cache prefix")
        for layer in range(self._num_layers):
            self._lengths[layer] = length
            self._versions[layer] += 1
            self._scratch_prefix_signatures[layer] = None

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self._num_layers:
            raise IndexError(f"cache layer index out of range: {layer_idx}")

    def length(self, layer_idx: int) -> int:
        self._validate_layer(layer_idx)
        return self._lengths[layer_idx]

    def version(self, layer_idx: int) -> int:
        self._validate_layer(layer_idx)
        return self._versions[layer_idx]

    def view(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        self._validate_layer(layer_idx)
        length = self._lengths[layer_idx]
        if length == 0:
            return None, None
        keys = self._keys[layer_idx]
        values = self._values[layer_idx]
        if keys is None or values is None:
            raise RuntimeError("non-empty cache layer has no storage")
        return keys[:length], values[:length]

    def _capacity_for(self, required: int) -> int:
        return max(
            self._growth_size,
            ((required + self._growth_size - 1) // self._growth_size)
            * self._growth_size,
        )

    def _ensure_persistent_storage(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        required: int,
    ) -> None:
        storage = self._keys[layer_idx]
        value_storage = self._values[layer_idx]
        if (
            storage is not None
            and value_storage is not None
            and storage.shape[0] >= required
            and storage.shape[1:] == keys.shape[1:]
            and value_storage.shape[1:] == values.shape[1:]
            and storage.device == keys.device
            and value_storage.device == values.device
            and storage.dtype == keys.dtype
            and value_storage.dtype == values.dtype
        ):
            return
        capacity = self._capacity_for(required)
        new_keys = keys.new_empty((capacity, *keys.shape[1:]))
        new_values = values.new_empty((capacity, *values.shape[1:]))
        old_length = self._lengths[layer_idx]
        if old_length:
            old_keys, old_values = self.view(layer_idx)
            if old_keys is None or old_values is None:
                raise RuntimeError("cache storage disappeared during growth")
            new_keys[:old_length].copy_(old_keys)
            new_values[:old_length].copy_(old_values)
        self._keys[layer_idx] = new_keys
        self._values[layer_idx] = new_values

    def append(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_layer(layer_idx)
        if keys.shape[0] != values.shape[0]:
            raise ValueError("key/value append lengths must match")
        old_length = self._lengths[layer_idx]
        new_length = old_length + keys.shape[0]
        self._ensure_persistent_storage(
            layer_idx,
            keys,
            values,
            new_length,
        )
        key_storage = self._keys[layer_idx]
        value_storage = self._values[layer_idx]
        if key_storage is None or value_storage is None:
            raise RuntimeError("cache append storage is unavailable")
        key_storage[old_length:new_length].copy_(keys)
        value_storage[old_length:new_length].copy_(values)
        self._lengths[layer_idx] = new_length
        self._versions[layer_idx] += 1
        return key_storage[:new_length], value_storage[:new_length]

    def _ensure_scratch_storage(
        self,
        layer_idx: int,
        reference_keys: torch.Tensor,
        reference_values: torch.Tensor,
        required: int,
    ) -> None:
        storage = self._scratch_keys[layer_idx]
        value_storage = self._scratch_values[layer_idx]
        if (
            storage is not None
            and value_storage is not None
            and storage.shape[0] >= required
            and storage.shape[1:] == reference_keys.shape[1:]
            and value_storage.shape[1:] == reference_values.shape[1:]
            and storage.device == reference_keys.device
            and value_storage.device == reference_values.device
            and storage.dtype == reference_keys.dtype
            and value_storage.dtype == reference_values.dtype
        ):
            return
        capacity = self._capacity_for(required)
        self._scratch_keys[layer_idx] = reference_keys.new_empty(
            (capacity, *reference_keys.shape[1:])
        )
        self._scratch_values[layer_idx] = reference_values.new_empty(
            (capacity, *reference_values.shape[1:])
        )
        self._scratch_prefix_signatures[layer_idx] = None

    def attention_view(
        self,
        layer_idx: int,
        *,
        prefix_cache: "StreamKVCache | None" = None,
        suffix_keys: torch.Tensor | None = None,
        suffix_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        own_keys, own_values = self.view(layer_idx)
        prefix_keys: torch.Tensor | None = None
        prefix_values: torch.Tensor | None = None
        if prefix_cache is not None:
            prefix_keys, prefix_values = prefix_cache.view(layer_idx)
        if (suffix_keys is None) != (suffix_values is None):
            raise ValueError("attention suffix keys and values must be paired")
        parts = [
            (keys, values)
            for keys, values in (
                (prefix_keys, prefix_values),
                (own_keys, own_values),
                (suffix_keys, suffix_values),
            )
            if keys is not None and values is not None and keys.shape[0] > 0
        ]
        if not parts:
            raise ValueError("attention view requires at least one KV block")
        if len(parts) == 1:
            return parts[0]

        prefix_length = sum(keys.shape[0] for keys, _ in parts[:-1])
        suffix_length = parts[-1][0].shape[0]
        total_length = prefix_length + suffix_length
        reference_keys, reference_values = parts[0]
        self._ensure_scratch_storage(
            layer_idx,
            reference_keys,
            reference_values,
            total_length,
        )
        scratch_keys = self._scratch_keys[layer_idx]
        scratch_values = self._scratch_values[layer_idx]
        if scratch_keys is None or scratch_values is None:
            raise RuntimeError("attention scratch storage is unavailable")
        prefix_signature = (
            prefix_cache.version(layer_idx) if prefix_cache is not None else -1,
            self.version(layer_idx),
            tuple(keys.shape[0] for keys, _ in parts[:-1]),
        )
        if self._scratch_prefix_signatures[layer_idx] != prefix_signature:
            offset = 0
            for keys, values in parts[:-1]:
                end = offset + keys.shape[0]
                scratch_keys[offset:end].copy_(keys)
                scratch_values[offset:end].copy_(values)
                offset = end
            self._scratch_prefix_signatures[layer_idx] = prefix_signature
        suffix_start = prefix_length
        suffix_end = suffix_start + suffix_length
        scratch_keys[suffix_start:suffix_end].copy_(parts[-1][0])
        scratch_values[suffix_start:suffix_end].copy_(parts[-1][1])
        return scratch_keys[:total_length], scratch_values[:total_length]


@dataclass
class BaseNavitOutputWithPast(ModelOutput):
    packed_query_sequence: torch.FloatTensor = None
    past_key_values: StreamKVCache | None = None
