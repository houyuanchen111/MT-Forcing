<div align="center">

# MT Forcing

### Towards Stable and Consistent Multi-Turn Image Editing with Autoregressive Diffusion

<p>
  <a href="https://github.com/houyuanchen111">Houyuan Chen</a><sup>1,2,*</sup>,
  <a href="https://scholar.google.com/citations?user=dtXIEXoAAAAJ">Fanzhou Wang</a><sup>1,*</sup>,
  <a href="https://x-niper.github.io/">Xiangyu Fan</a><sup>1,†</sup>,
  <a href="https://openreview.net/profile?id=~Zesong_Qiu1">Zesong Qiu</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=z4-wfncAAAAJ">Yukun Wei</a><sup>1</sup>,
  <a href="https://songlin1998.github.io/">Songlin Yang</a><sup>2</sup><br>
  <a href="https://scholar.google.com/citations?user=WMVmXgoAAAAJ">Zhitao Yang</a><sup>1</sup>,
  <a href="https://lllyasviel.github.io/lvmin_zhang/">Lvmin Zhang</a><sup>3</sup>,
  <a href="https://scholar.google.com/citations?user=muMqKAcAAAAJ">Pei Yang</a><sup>1,2</sup>,
  <a href="https://sites.google.com/view/fromandto">Hao Zhao</a><sup>4,‡</sup>,
  <a href="https://dahua.site/">Dahua Lin</a><sup>1</sup>,
  <a href="https://yanglei.me/">Lei Yang</a><sup>1,‡</sup>,
  <a href="https://anyirao.com/">Anyi Rao</a><sup>2,‡</sup>
</p>

<p>
  <sup>1</sup> SenseTime Research &nbsp; <sup>2</sup> HKUST MMLab &nbsp;
  <sup>3</sup> Stanford University &nbsp; <sup>4</sup> AIR, Tsinghua University<br>
  <sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Project lead &nbsp;
  <sup>‡</sup> Co-corresponding authors
</p>

**[Project Page](https://houyuanchen111.github.io/mt-forcing.github.io/)** &nbsp; · &nbsp; **[arXiv](https://arxiv.org/pdf/2610.25404)** &nbsp; · &nbsp; **[Checkpoints](https://huggingface.co/houyuanchen/MT-Forcing)**

</div>

Official code for **MT Forcing: Towards Stable and Consistent Multi-Turn Image Editing with Autoregressive Diffusion**.

[![MT Forcing teaser](docs/assets/teaser.png)](docs/assets/teaser.png)

## Method

MT Forcing combines **Single-Turn DMD** on self-generated editing histories with **Teacher-Forcing Guidance** on reference trajectories to improve visual quality and cross-turn content consistency.

[![MT Forcing method](docs/assets/method.png)](docs/assets/method.png)

## Quick start

Use Python **3.11.13** and an NVIDIA CUDA GPU.

```bash
uv sync --locked
source .venv/bin/activate
export SENSEUMM_ATTENTION_BACKEND=torch
```

Prepare a configuration with your checkpoint, architecture resources, and saved extended U1.5 tokenizer:

```bash
python -m inference.prepare \
  --checkpoint /path/to/checkpoint \
  --model-path /path/to/architecture \
  --tokenizer-path /path/to/extended_tokenizer \
  --config-output configs/local_demo.yaml \
  --output-dir outputs/demo
```

Put your source image at `examples/input.jpg` and edit [examples/edit.json](examples/edit.json). For short instructions, we recommend expanding each turn with the [prompt enhancer](#prompt-enhancer).

```json
{
  "image": "input.jpg",
  "prompts": [
    "Change the mug to blue. Keep everything else unchanged.",
    "Add white stripes to the blue mug. Keep the composition unchanged."
  ]
}
```

Run all edits in one session:

```bash
python -m inference.run \
  --config configs/local_demo.yaml \
  --request examples/edit.json
```

By default, the first eight edits use all available history. Starting with edit 9,
each edit uses the original image, the seven most recent instruction/result
pairs, and the current instruction. The original image KV cache is reused.

Results are saved under `outputs/demo/round_000/`, `round_001/`, etc. Use a new output directory for each run. See [checkpoint setup](docs/INFERENCE.md) for the required files and configuration options.

## Prompt Enhancer

We recommend using **MT-Forcing-Prompt-Enhancer (PE)** for short editing requests. PE sees the image and expands the request into an English instruction that specifies both the change and what to preserve. For example, for “replace the pink flower on the kitten’s collar with a red rose,” PE picked out the central flower and specified that the other flowers, ribbon, kitten and hands should keep their positions.

We prepare one expanded prompt per edit and pass them to the editor in order. For the first edit, give PE the original image. For a follow-up such as “add white stripes,” give PE the image showing the result of the preceding edit so it can see the blue mug the user is referring to. When preparing prompts from an existing trajectory, use the source image for each corresponding turn.

Download the enhancer into the working directory. [Prompt enhancer weights](https://huggingface.co/houyuanchen/MT-Forcing/tree/main/MT-Forcing-Prompt-Enhancer)

```bash
hf download houyuanchen/MT-Forcing --include 'MT-Forcing-Prompt-Enhancer/*' --local-dir .
```

The following example expands one instruction in the quick-start environment:

```python
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

weights = "./MT-Forcing-Prompt-Enhancer"
processor = AutoProcessor.from_pretrained(weights)
pe = Qwen3_5ForConditionalGeneration.from_pretrained(
    weights, dtype=torch.bfloat16, device_map="cuda:0"
).eval()

# System message used for PE training.
SYSTEM_PROMPT = (
    "Enhance the user's image-editing request into a detailed English prompt for an image "
    "editor. Each turn supplies the current source image. At turn t, use Image-t as the "
    "editing base and describe how to produce Image-(t+1). Use earlier images and "
    "instructions as history. Preserve prior edits and all details outside the requested "
    "change.\n"
    "For a camera orbit, follow the requested direction and angle around the stationary "
    "scene. Explain the resulting viewpoint, framing, visible surfaces and occlusions. "
    "Maintain elevation and focal length unless requested otherwise. For other edits, "
    "specify the requested change and the appearance, identity, layout and viewpoint that "
    "should be preserved. Return only the enhanced English editing prompt.\n"
)


@torch.inference_mode()
def expand(source_image, instruction):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": source_image},
            {"type": "text", "text": instruction},
        ]},
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    ).to(pe.device)
    tokens = pe.generate(**inputs, do_sample=False, max_new_tokens=768)
    return processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

with Image.open("examples/input.jpg") as source:
    print(expand(source.convert("RGB"), "Turn the mug blue."))
```

Put each returned string in the corresponding `prompts` entry of `examples/edit.json`, then run the quick-start command. `inference.run` reads these prepared prompts and saves the instruction it used in each round’s `prompt.txt`. With the default FIFO8, the original seed stays `Image-1`. If the expanded prompt opens with `Edit the latest image for this edit (Image-N)`, the editor caps that label at `Image-9` from edit 9 onward.

## Citation

If you find this work useful, please cite [MT Forcing](https://arxiv.org/abs/2610.25404) and [MTEdit](https://arxiv.org/abs/2610.23751), which introduces the multi-turn editing dataset and MTEdit-Bench.

```bibtex
@misc{chen2026mtforcing,
  title         = {{MT Forcing}: Towards Stable and Consistent Multi-Turn Image Editing with Autoregressive Diffusion},
  author        = {Houyuan Chen and Fanzhou Wang and Xiangyu Fan and Zesong Qiu and Yukun Wei and Songlin Yang and Zhitao Yang and Lvmin Zhang and Pei Yang and Hao Zhao and Dahua Lin and Lei Yang and Anyi Rao},
  year          = {2026},
  eprint        = {2610.25404},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.25404}
}

@misc{chen2026mtedit,
  title         = {{MTEdit}: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing},
  author        = {Houyuan Chen and Fanzhou Wang and Xiangyu Fan and Songlin Yang and Zhitao Yang and Lvmin Zhang and Pei Yang and Hao Zhao and Lei Yang and Anyi Rao},
  year          = {2026},
  eprint        = {2610.23751},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.23751}
}
```
