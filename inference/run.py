from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image
from pydantic import Field, model_validator

from config.base import InferenceBaseConfig
from config.inference_config import HistoryWindowConfig, load_inference_config
from utils.image_geometry import ImageResizeConstraints
from utils.logging import configure_logging
from utils.multimodal_protocol import default_system_prompt

from .image_utils import estimate_image_size
from .inference_backend import BackendEvent, EventKind, TurnConfig
from .runtime import load_backend

# Only the explicit PE editing-base label is normalized. Later references stay literal.
_PE_SOURCE_LABEL = re.compile(
    r"^(\s*Edit the (?:latest|current) image(?: for this edit)?\s*\(Image[- ])"
    r"[0-9]+(?=\))",
    re.IGNORECASE,
)


def _number_pe_source(prompt: str, edit_number: int, window: HistoryWindowConfig) -> str:
    image_number = edit_number
    if window.max_images == 1 and window.keep_initial_image:
        image_number = 1
    elif window.max_images is not None:
        image_number = min(edit_number, window.max_images + 1)
    return _PE_SOURCE_LABEL.sub(lambda match: f"{match[1]}{image_number}", prompt)


class ImageRequest(InferenceBaseConfig):

    image: str = Field(min_length=1)
    prompts: list[str] = Field(min_length=1)
    system_prompt: str | None = None
    enable_cot: bool = False

    @model_validator(mode="after")
    def validate_prompts(self) -> ImageRequest:
        if any(not prompt.strip() or "<image>" in prompt for prompt in self.prompts):
            raise ValueError(
                "prompts must be nonempty text without <image> placeholders"
            )
        if not self.image.strip():
            raise ValueError("image must be a nonempty source image path")
        return self


def main() -> None:
    parser = argparse.ArgumentParser(description='Run multi-turn image editing from a configuration and a request JSON.')
    parser.add_argument(
        "--request", required=True, help="Source image and editing prompts JSON"
    )
    args, config_args = parser.parse_known_args()
    config = load_inference_config(config_args)
    request_path = Path(args.request).resolve()
    request = ImageRequest.model_validate_json(request_path.read_text(encoding="utf-8"))
    output_dir = Path(config.inference.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"use a new output directory: {output_dir}")
    image_path = Path(request.image).expanduser()
    if not image_path.is_absolute():
        image_path = request_path.parent / image_path
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    configure_logging(log_level="INFO", rank=0)
    runtime, backend = load_backend(config)
    transform = runtime.dataset_config.image_transform
    if not backend.adapter.supports_understanding:
        raise ValueError("image editing requires understanding capability")
    estimate_image_size(
        image.width,
        image.height,
        constraints=ImageResizeConstraints(
            min_size=transform.und_min_image_size,
            max_size=transform.und_max_image_size,
            min_pixels=transform.und_min_pixels,
            max_pixels=transform.und_max_pixels,
        ),
        image_stride=transform.und_patch_size,
        downsample_pixels=transform.und_downsample_pixels,
        allow_upscale=transform.allow_upscale,
    )
    shape = estimate_image_size(
        image.width,
        image.height,
        constraints=backend.config.image_constraints,
        image_stride=transform.gen_patch_size,
        downsample_pixels=transform.gen_downsample_pixels,
        allow_upscale=transform.allow_upscale,
    )
    backend.config.validate_image_shape(shape)
    backend.start_session(
        system_prompt=request.system_prompt
        if request.system_prompt is not None
        else default_system_prompt("multi_turn_edit"),
        seed=config.inference.seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    image.save(output_dir / "seed_image.jpg", format="JPEG", quality=95, subsampling=0)
    manifest: dict[str, object] = {
        "request": request.model_dump(mode="json"),
        "seed": config.inference.seed,
        "weights": config.model.weight_path,
        "sampling": asdict(backend.config.image_generation),
        "rounds": [],
    }
    rounds: list[dict[str, object]] = []
    manifest["rounds"] = rounds
    window = config.inference.history_window
    try:
        with torch.no_grad():
            for index, prompt in enumerate(request.prompts):
                prompt = _number_pe_source(prompt, index + 1, window)
                events = []
                if index == 0:
                    events.append(BackendEvent.image("user", image))
                events.append(BackendEvent.text("user", prompt))
                outputs = backend.generate_turn(
                    events,
                    image_shapes=[shape],
                    turn_config=TurnConfig(
                        enable_cot=request.enable_cot, require_exact_image_shapes=True
                    ),
                )
                round_dir = output_dir / f"round_{index:03d}"
                round_dir.mkdir()
                paths = []
                texts = []
                for output in outputs:
                    if output.kind is EventKind.IMAGE:
                        path = round_dir / f"img_gen_{len(paths):02d}.jpg"
                        output.value.convert("RGB").save(
                            path, format="JPEG", quality=95, subsampling=0
                        )
                        paths.append(str(path.relative_to(output_dir)))
                    elif output.kind is EventKind.TEXT:
                        texts.append(str(output.value))
                if len(paths) != 1:
                    raise RuntimeError(
                        f"expected one generated image, got {len(paths)}"
                    )
                (round_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
                (round_dir / "text_gen.txt").write_text(
                    "".join(texts), encoding="utf-8"
                )
                rounds.append(
                    {"round_index": index, "images": paths, "shape": list(shape)}
                )
                print(f"Generated round {index}: {paths[0]}", flush=True)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (output_dir / "results.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        backend.release_session_model_state()


if __name__ == "__main__":
    main()
