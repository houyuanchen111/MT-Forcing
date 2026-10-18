from __future__ import annotations

from data.pydantic_config import DatasetConfig
from modeling.pydantic_config import (
    ConvPatchUnderstandingConfig,
    ModelConfig,
    PixelGenerationConfig,
)


def valid_rope_types(model: ModelConfig) -> tuple[str, ...]:
    return ("NeoUnify3D", "MM3DRope")


def resolve_and_validate_data_model_geometry(
    model: ModelConfig,
    dataset: DatasetConfig,
) -> DatasetConfig:

    understanding = model.understanding
    generation = model.generation
    packing_updates = {}
    protocol_updates = {}
    image_transform_updates = {}
    packing = dataset.packing
    protocol = dataset.protocol
    image_transform = dataset.image_transform
    rope_types = valid_rope_types(model)
    if "rope_type" not in packing.model_fields_set:
        packing_updates["rope_type"] = rope_types[0]
    elif packing.rope_type not in rope_types:
        raise ValueError(
            f"backbone {model.backbone.type!r} requires "
            f"dataset.packing.rope_type in {rope_types}, "
            f"got {packing.rope_type!r}"
        )
    und_patch_size = image_transform.und_patch_size
    gen_patch_size = image_transform.gen_patch_size
    if isinstance(understanding, ConvPatchUnderstandingConfig) and (
        "und_patch_size" not in image_transform.model_fields_set
    ):
        und_patch_size = 32
        image_transform_updates["und_patch_size"] = und_patch_size
    if (
        isinstance(generation, PixelGenerationConfig)
        and generation.input_embedder == "conv_patch"
        and "gen_patch_size" not in image_transform.model_fields_set
    ):
        gen_patch_size = 32
        image_transform_updates["gen_patch_size"] = gen_patch_size
    if protocol.use_clean_gen is None:
        protocol_updates["use_clean_gen"] = False
    if image_transform.und_image_normalization == "auto":
        image_transform_updates["und_image_normalization"] = "imagenet"
    if (
        isinstance(generation, PixelGenerationConfig)
        and generation.output_head == "conv"
        and gen_patch_size != 32
    ):
        raise ValueError("the convolutional pixel head requires gen_patch_size=32")
    values = dataset.model_dump()
    values["packing"] = {**values["packing"], **packing_updates}
    values["protocol"] = {**values["protocol"], **protocol_updates}
    values["image_transform"] = {
        **values["image_transform"],
        **image_transform_updates,
    }
    resolved = DatasetConfig.model_validate(values)
    validate_model_position_capacity(model, resolved)
    return resolved


def validate_model_position_capacity(
    model: ModelConfig,
    dataset: DatasetConfig,
    *,
    role: str = "model",
) -> None:

    for branch in ("und", "gen"):
        patch_size = getattr(dataset.image_transform, f"{branch}_patch_size")
        max_num_patch_per_side = getattr(
            model.position_geometry,
            f"{branch}_max_num_patch_per_side",
        )
        position_capacity = max_num_patch_per_side * patch_size
        max_image_size = getattr(dataset.image_transform, f"{branch}_max_image_size")
        if max_image_size > position_capacity:
            raise ValueError(
                f"{role}: {branch}_max_image_size={max_image_size} exceeds the "
                f"{branch} position-grid capacity "
                f"{position_capacity}="
                f"{max_num_patch_per_side}*{patch_size}"
            )


def validate_dataset_capabilities(
    dataset: DatasetConfig,
    models: tuple[tuple[str, ModelConfig], ...],
) -> None:

    protocol = dataset.protocol
    for role, model in models:
        if protocol.enable_und_loss and not model.capabilities.understanding:
            raise ValueError(
                "dataset.protocol.enable_und_loss=true requires "
                f"{role}.capabilities.understanding=true"
            )
        if protocol.enable_gen_loss and not model.capabilities.generation:
            raise ValueError(
                "dataset.protocol.enable_gen_loss=true requires "
                f"{role}.capabilities.generation=true"
            )
