"""3-way comparison: BASE SD 1.5 vs LoRA v3 vs ControlNet+PIL.

For each (word, seed) combination we generate one image per model. The
final artifact is a single big grid that visually answers "which approach
actually puts the prompted word on the canvas?".

Layout (one row per (word, model), seeds across columns):

    word=rabbit  [ BASE  s7 ][ BASE  s11 ][ BASE  s23 ]
                 [ LoRA  s7 ][ LoRA  s11 ][ LoRA  s23 ]
                 [ CNet  s7 ][ CNet  s11 ][ CNet  s23 ]
    word=hello   ...
    ...

Usage
-----
    python scripts/multiseed_3way.py --lora checkpoints/v3/final
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DPMSolverMultistepScheduler,
    PNDMScheduler,
    StableDiffusionControlNetPipeline,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from peft import PeftModel
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPTextModel, CLIPTokenizer

# Reuse the PIL→Canny path so BASE/LoRA/CNet all see consistent inputs.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.render_with_controlnet import render_text, to_canny  # noqa: E402

WORDS: list[str] = ["rabbit", "hello", "coffee", "open"]
SEEDS: list[int] = [7, 11, 23]
PROMPT_TEMPLATE = (
    'a clear photo of the text "{word}" written in bold black on a white background, '
    'centered, sharp legible letters, high quality'
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# BASE / LoRA pipeline (no ControlNet)
# ---------------------------------------------------------------------------
def build_sd(pretrained: str, lora_ckpt: str | None, device: torch.device) -> StableDiffusionPipeline:
    tokenizer = CLIPTokenizer.from_pretrained(pretrained, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained, subfolder="unet")
    if lora_ckpt is not None:
        unet = PeftModel.from_pretrained(unet, lora_ckpt)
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


def build_controlnet(pretrained: str, controlnet_id: str, device: torch.device) -> StableDiffusionControlNetPipeline:
    controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=torch.float32)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        pretrained,
        controlnet=controlnet,
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    return pipe


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def gen_sd(pipe: StableDiffusionPipeline, prompt: str, seed: int, steps: int, guidance: float, res: int) -> Image.Image:
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    return pipe(
        [prompt],
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=g,
        height=res,
        width=res,
    ).images[0]


def gen_cnet(pipe: StableDiffusionControlNetPipeline, prompt: str, control: Image.Image, seed: int, steps: int, guidance: float, scale: float, neg: str) -> Image.Image:
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    return pipe(
        prompt=prompt,
        image=control,
        num_inference_steps=steps,
        guidance_scale=guidance,
        controlnet_conditioning_scale=scale,
        negative_prompt=neg,
        generator=g,
    ).images[0]


# ---------------------------------------------------------------------------
# Grid building
# ---------------------------------------------------------------------------
def label_cell(img: Image.Image, footer: str, cell: int) -> Image.Image:
    img = img.resize((cell, cell))
    canvas = Image.new("RGB", (cell, cell + 28), (0, 0, 0))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((6, cell + 6), footer, fill=(255, 255, 255), font=font)
    return canvas


def section_header(text: str, width: int) -> Image.Image:
    h = 36
    canvas = Image.new("RGB", (width, h), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 4), text, fill=(255, 255, 255), font=font)
    return canvas


def stack_vertical(images: list[Image.Image]) -> Image.Image:
    w = max(i.width for i in images)
    h = sum(i.height for i in images)
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    y = 0
    for i in images:
        canvas.paste(i, (0, y))
        y += i.height
    return canvas


def hstack(images: list[Image.Image]) -> Image.Image:
    h = max(i.height for i in images)
    w = sum(i.width for i in images)
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    x = 0
    for i in images:
        canvas.paste(i, (x, 0))
        x += i.width
    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pretrained", default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--lora", type=Path, required=True, help="Path to LoRA checkpoint dir (e.g. checkpoints/v3/final)")
    ap.add_argument("--controlnet", default="lllyasviel/sd-controlnet-canny")
    ap.add_argument("--out", type=Path, default=Path("outputs/final/3way_grid.png"))
    ap.add_argument("--per-image-dir", type=Path, default=Path("outputs/final/3way_individual"))
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--cnet-scale", type=float, default=1.0)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--cell", type=int, default=320)
    ap.add_argument(
        "--negative",
        default="blurry, deformed letters, gibberish, illegible, low quality, jpeg artifacts",
    )
    args = ap.parse_args()

    device = get_device()
    print(f"device: {device}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.per_image_dir.mkdir(parents=True, exist_ok=True)

    # Pre-render canny edges once per word — they're identical across seeds.
    canny_per_word: dict[str, Image.Image] = {}
    for w in WORDS:
        text = render_text(w, size=args.resolution)
        canny = to_canny(text)
        canny.save(args.per_image_dir / f"_canny_{w}.png")
        canny_per_word[w] = canny

    results: dict[tuple[str, str, int], Image.Image] = {}  # (model, word, seed) -> img

    # ---- BASE ----
    print("\n=== BASE SD 1.5 ===")
    base = build_sd(args.pretrained, None, device)
    base.set_progress_bar_config(disable=True)
    for word in WORDS:
        prompt = PROMPT_TEMPLATE.format(word=word)
        for seed in SEEDS:
            print(f"  base | {word} | seed={seed}")
            img = gen_sd(base, prompt, seed, args.steps, args.guidance, args.resolution)
            img.save(args.per_image_dir / f"base_{word}_s{seed}.png")
            results[("BASE", word, seed)] = img
    del base
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # ---- LoRA v3 ----
    print(f"\n=== LoRA v3 ({args.lora}) ===")
    lora = build_sd(args.pretrained, str(args.lora), device)
    lora.set_progress_bar_config(disable=True)
    for word in WORDS:
        prompt = PROMPT_TEMPLATE.format(word=word)
        for seed in SEEDS:
            print(f"  lora | {word} | seed={seed}")
            img = gen_sd(lora, prompt, seed, args.steps, args.guidance, args.resolution)
            img.save(args.per_image_dir / f"lora_{word}_s{seed}.png")
            results[("LoRA", word, seed)] = img
    del lora
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # ---- ControlNet + PIL ----
    print("\n=== ControlNet + PIL ===")
    cnet = build_controlnet(args.pretrained, args.controlnet, device)
    cnet.set_progress_bar_config(disable=True)
    for word in WORDS:
        prompt = PROMPT_TEMPLATE.format(word=word)
        for seed in SEEDS:
            print(f"  cnet | {word} | seed={seed}")
            img = gen_cnet(
                cnet,
                prompt=prompt,
                control=canny_per_word[word],
                seed=seed,
                steps=args.steps,
                guidance=args.guidance,
                scale=args.cnet_scale,
                neg=args.negative,
            )
            img.save(args.per_image_dir / f"cnet_{word}_s{seed}.png")
            results[("CNet", word, seed)] = img
    del cnet
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # ---- Build the grid ----
    print("\nbuilding grid…")
    cell = args.cell
    blocks: list[Image.Image] = []
    grid_width = cell * len(SEEDS)
    for word in WORDS:
        blocks.append(section_header(f'word: "{word}"', grid_width))
        for model in ("BASE", "LoRA", "CNet"):
            row_imgs = [
                label_cell(results[(model, word, s)], f"{model}  seed={s}", cell)
                for s in SEEDS
            ]
            blocks.append(hstack(row_imgs))

    grid = stack_vertical(blocks)
    grid.save(args.out)
    print(f"saved grid -> {args.out}")
    print(f"individual images -> {args.per_image_dir}/")


if __name__ == "__main__":
    main()
