"""Multi-seed comparison: base SD 1.5 vs LoRA on the same prompts.

For each prompt, generates one image per seed under the base model and
one under the LoRA-attached model. Outputs a grid per prompt:

    [ base seed1 ][ base seed2 ][ base seed3 ][ base seed4 ]
    [ lora seed1 ][ lora seed2 ][ lora seed3 ][ lora seed4 ]

Plus a master 4-row grid stacking all prompts.

Usage
-----
    python scripts/multiseed_test.py --checkpoint checkpoints_v2/final
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    PNDMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from peft import PeftModel
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPTextModel, CLIPTokenizer


# v3 evaluation: long explicit prompt that matches the training caption style
# ("a photo of the text \"X\" in bold black on white") plus quality hints to
# encourage SD to lean on its (now LoRA-fortified) text-rendering pathway.
_TRAINED_WORDS = ["rabbit", "hello", "coffee", "open"]
_HELDOUT_WORDS = ["sun", "book", "fish", "moon"]
_PROMPT_TEMPLATE = (
    'a clear photo of the text "{word}" written in bold black on a white background, '
    'centered, sharp legible letters, high quality'
)
PROMPTS: list[str] = [_PROMPT_TEMPLATE.format(word=w) for w in _TRAINED_WORDS]
SEEDS: list[int] = [7, 11, 23, 42]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_pipeline(pretrained: str, checkpoint: str | None, device: torch.device) -> StableDiffusionPipeline:
    tokenizer = CLIPTokenizer.from_pretrained(pretrained, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained, subfolder="unet")
    if checkpoint is not None:
        unet = PeftModel.from_pretrained(unet, checkpoint)
        unet = unet.merge_and_unload()
    for m in (text_encoder, vae, unet):
        m.to(device).eval()
    scheduler = PNDMScheduler.from_pretrained(pretrained, subfolder="scheduler")
    return StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )


def gen_one(pipe: StableDiffusionPipeline, prompt: str, seed: int, steps: int, guidance: float, res: int) -> Image.Image:
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    out = pipe(
        [prompt],
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=g,
        height=res,
        width=res,
    )
    return out.images[0]


def label_image(img: Image.Image, text: str, cell: int) -> Image.Image:
    """Resize and add a small footer label."""
    img = img.resize((cell, cell))
    canvas = Image.new("RGB", (cell, cell + 24), (0, 0, 0))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((6, cell + 4), text, fill=(255, 255, 255), font=font)
    return canvas


def make_grid(images: list[Image.Image], cols: int, cell: int) -> Image.Image:
    rows = len(images) // cols
    h = images[0].height
    w = images[0].width
    canvas = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        canvas.paste(img, (c * w, r * h))
    return canvas


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pretrained", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/multiseed.png"))
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--cell", type=int, default=384, help="display cell size in the grid")
    args = p.parse_args()

    device = get_device()
    print(f"device: {device}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    cell = args.cell

    # --- Base run ---
    print("Loading BASE SD 1.5")
    base_pipe = build_pipeline(args.pretrained, None, device)
    base_pipe.set_progress_bar_config(disable=False)
    base_imgs: dict[tuple[str, int], Image.Image] = {}
    for prompt in PROMPTS:
        for seed in SEEDS:
            print(f"  base | seed={seed} | {prompt}")
            img = gen_one(base_pipe, prompt, seed, args.steps, args.guidance, args.resolution)
            base_imgs[(prompt, seed)] = img

    del base_pipe
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # --- LoRA run ---
    print(f"Loading LoRA pipeline from {args.checkpoint}")
    lora_pipe = build_pipeline(args.pretrained, str(args.checkpoint), device)
    lora_pipe.set_progress_bar_config(disable=False)
    lora_imgs: dict[tuple[str, int], Image.Image] = {}
    for prompt in PROMPTS:
        for seed in SEEDS:
            print(f"  lora | seed={seed} | {prompt}")
            img = gen_one(lora_pipe, prompt, seed, args.steps, args.guidance, args.resolution)
            lora_imgs[(prompt, seed)] = img

    # --- Build grid ---
    # Layout: per prompt → 2 rows (base, lora) × len(SEEDS) columns. Stack prompts vertically with spacers.
    cells: list[Image.Image] = []
    for prompt in PROMPTS:
        for seed in SEEDS:
            cells.append(label_image(base_imgs[(prompt, seed)], f"BASE  seed={seed}", cell))
        for seed in SEEDS:
            cells.append(label_image(lora_imgs[(prompt, seed)], f"LoRA  seed={seed}", cell))

    grid = make_grid(cells, cols=len(SEEDS), cell=cell)
    grid.save(args.out)
    print(f"saved -> {args.out}")
    print("rows are: prompt1-base, prompt1-lora, prompt2-base, prompt2-lora, ...")
    for i, p_ in enumerate(PROMPTS):
        print(f"  prompt {i+1}: {p_}")


if __name__ == "__main__":
    main()
