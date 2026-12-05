# Checkpoint setup

Run commands from the repository root. Multi-turn editing needs a saved checkpoint, its architecture resources, and its **extended U1.5 tokenizer**. Download checkpoints from [Hugging Face](https://huggingface.co/houyuanchen/MT-Forcing).

## Required files

```text
checkpoint/
└── generator/
    ├── model.safetensors
    ├── model_config.yaml
    ├── dataset_config.yaml
    ├── runtime_metadata.yaml
    └── external_dependencies.json
```

A `model/` role or indexed sharded safetensors is also accepted. If the role contains both normal and EMA weights, pass the exact weight file to `--checkpoint`.

`dataset_config.yaml` stores the checkpoint's multimodal protocol and image geometry. It is required to reconstruct the editing runtime, even though the runner does not use evaluation datasets.

Export the configuration as shown in the [README](../README.md#quick-start). The architecture and tokenizer files must match the saved dependency manifest; `--model-path` and `--tokenizer-path` allow relocating those resources. Use the saved extended tokenizer, not an unmodified Qwen tokenizer.

`inference.prepare` preserves the checkpoint's sampling defaults and refuses to overwrite an existing YAML. Add `--check-weights` to validate tensor names, shapes, and the tokenizer without running generation.

## Editing requests

A request contains an `image` path and one or more `prompts`. Relative image paths resolve from the request JSON's directory. Prompts must not contain `<image>` placeholders. `system_prompt` and `enable_cot` are optional; use CoT only with a checkpoint trained for it.

Each turn continues from the generated history and persistent KV caches. Exported JPEGs are not used as subsequent conditioning inputs. The output directory must be new or empty.

Override session options directly on the command line:

```bash
python -m inference.run \
  --config configs/local_demo.yaml \
  --request examples/edit.json \
  inference.output_dir=outputs/another_run \
  inference.seed=123
```

A convenience launcher accepts the same inputs:

```bash
bash scripts/inference.sh configs/local_demo.yaml examples/edit.json
```

Sampling overrides default to `null` in exported configurations, retaining the checkpoint's settings. The example configuration uses an eight-step Euler solver and 1080p pixel budgets; image dimensions follow the source aspect ratio and patch alignment.

The default history window holds eight images before generation. The original
image occupies the first slot. Edits 1–8 use all previous turns. Starting with
edit 9, the window slides before every edit. Edit 9 retains instruction/result
pairs 2–8, edit 10 retains pairs 3–9, and so on. On each slide,
both streams and each active CFG branch reuse their original image prefix and
replay the retained turns at their new positions.

PE-expanded prompts may start with `Edit the latest image for this edit (Image-N)`.
With FIFO8, the runner numbers that source by edit. Rounds 2 through 9 use Image-2 through
Image-9, and round 10 uses Image-10. For example, on round 9 an old
`(Image-8)` in that opening becomes `(Image-9)`. A reference to the original
seed `(Image-1)` later in the prompt still points to the seed. Each round's
`prompt.txt` records the text passed to the editor.

Set `inference.history_window.max_images` to a positive integer to change the
window size, or to `null` for full history. With `keep_initial_image: false`,
a generated image becomes the new seed when the window slides.

## Attention backend

The README selects PyTorch SDPA with `SENSEUMM_ATTENTION_BACKEND=torch`. The alternative default backend requires a separately installed, Hopper-compatible FlashAttention 3 `flash_attn_interface` build. FlashAttention 2 is not a substitute.
