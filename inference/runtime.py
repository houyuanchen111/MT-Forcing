from __future__ import annotations

from config.inference_config import InferenceConfig
from utils.image_geometry import ImageResizeConstraints

from .generation_config import ImageGenerationParams
from .history_window import WindowedInferenceBackend
from .image_utils import default_image_size
from .inference_backend import BackendConfig, InferenceBackend
from .loader import LoadedInferenceRuntime, load_resolved_inference_runtime


def backend_config_from_runtime(
    runtime: LoadedInferenceRuntime,
    *,
    max_text_tokens: int,
    inference_steps: int | None,
    timestep_shift: float | None,
    txt_cfg: float | None,
    image_cfg: float | None,
    txtimg_cfg: float | None,
) -> BackendConfig:

    sampling = runtime.model_config.inference_sampling
    if sampling.timestep_shift is None:
        raise ValueError("runtime inference sampling has unresolved timestep_shift")
    generation = ImageGenerationParams(
        inference_steps=(
            sampling.inference_steps if inference_steps is None else inference_steps
        ),
        timestep_shift=(
            sampling.timestep_shift if timestep_shift is None else timestep_shift
        ),
        txt_cfg=sampling.txt_cfg if txt_cfg is None else txt_cfg,
        image_cfg=sampling.image_cfg if image_cfg is None else image_cfg,
        txtimg_cfg=(sampling.txtimg_cfg if txtimg_cfg is None else txtimg_cfg),
    )
    transform = runtime.dataset_config.image_transform
    protocol = runtime.dataset_config.protocol
    generation_constraints = ImageResizeConstraints(
        min_size=transform.gen_min_image_size,
        max_size=transform.gen_max_image_size,
        min_pixels=transform.gen_min_pixels,
        max_pixels=transform.gen_max_pixels,
    )
    return BackendConfig(
        max_text_tokens=max_text_tokens,
        max_think_tokens=max_text_tokens,
        image_shape=default_image_size(
            generation_constraints,
            image_stride=transform.gen_patch_size,
            downsample_pixels=transform.gen_downsample_pixels,
        ),
        image_constraints=generation_constraints,
        image_stride=transform.gen_patch_size,
        thinking_method=protocol.thinking_method,
        supervise_think_start=protocol.supervise_think_start,
        force_supervise_think_end=protocol.force_supervise_think_end,
        always_supervise_im_end=protocol.always_supervise_im_end,
        keep_system_prompt_in_text_dropout=(
            protocol.keep_system_prompt_in_text_dropout
        ),
        image_generation=generation,
    )


def load_backend(
    config: InferenceConfig,
) -> tuple[LoadedInferenceRuntime, InferenceBackend]:
    model, dataset = config.runtime_configs()
    options = config.inference
    runtime = load_resolved_inference_runtime(
        config.model.weight_path,
        configured_model=model,
        configured_dataset=dataset,
        checkpoint_runtime_metadata=options.checkpoint_runtime_metadata,
        codec_device=options.codec_device,
        max_memory_per_gpu=options.max_memory_per_gpu,
        offload_folder=options.offload_folder,
        base_weight_path=config.model.base_weight_path,
    )
    backend_config = backend_config_from_runtime(
        runtime,
        max_text_tokens=options.max_text_tokens,
        inference_steps=options.inference_steps,
        timestep_shift=options.timestep_shift,
        txt_cfg=options.txt_cfg,
        image_cfg=options.image_cfg,
        txtimg_cfg=options.txtimg_cfg,
    )
    adapter = runtime.adapter
    backend = (
        InferenceBackend(adapter, adapter.special_token_ids, backend_config)
        if options.history_window.max_images is None
        else WindowedInferenceBackend(
            adapter,
            adapter.special_token_ids,
            backend_config,
            history_window=options.history_window,
        )
    )
    return runtime, backend
