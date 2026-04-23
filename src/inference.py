"""Generate images from text prompts using a fine-tuned LoRA adapter.

Usage
-----
    # Single prompt, single image
    python src/inference.py \
        --checkpoint checkpoints/step_005000 \
        --prompt 'a sign that says "Rabbit"'

    # Multiple prompts to a grid
    python src/inference.py \
        --checkpoint checkpoints/step_005000 \
        --prompt 'a sign that says "Rabbit"' \
                 'a poster with the word "Hello"' \
                 'text that reads "Coffee"' \
                 'a label that says "Open"' \
        --out outputs/grid.png

    # Compare base vs LoRA for the same prompt/seed
    python src/inference.py \
        --checkpoint checkpoints/step_005000 \
        --prompt 'a sign that says "Rabbit"' \
        --compare-base

The script is device-agnostic (CUDA > MPS > CPU).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    PNDMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from peft import PeftModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Pipeline assembly
# ---------------------------------------------------------------------------

def build_pipeline(
    pretrained: str,
    checkpoint: str | None,
    device: torch.device,
) -> StableDiffusionPipeline:
    """Load base SD 1.5 and (optionally) attach a LoRA adapter from a checkpoint.

    When ``checkpoint`` is ``None`` the pipeline returns the untouched base
    model — useful for the ``--compare-base`` mode.
    """
    tokenizer = CLIPTokenizer.from_pretrained(pretrained, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained, subfolder="unet")

    if checkpoint is not None:
        unet = PeftModel.from_pretrained(unet, checkpoint)
        unet = unet.merge_and_unload()  # fold LoRA into weights for faster inference

    for m in (text_encoder, vae, unet):
        m.to(device).eval()

    scheduler = PNDMScheduler.from_pretrained(pretrained, subfolder="scheduler")

    pipeline = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipeline.set_progress_bar_config(disable=False)
    return pipeline


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def make_grid(images: list[Image.Image], cell: int = 384) -> Image.Image:
    """Paste images into a roughly-square grid."""
    n = len(images)
    cols = min(n, 4) if n > 1 else 1
    rows = math.ceil(n / cols)
    grid = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        grid.paste(img.resize((cell, cell)), (c * cell, r * cell))
    return grid


def stitch_compare(base: list[Image.Image], lora: list[Image.Image], cell: int = 384) -> Image.Image:
    """Stack base row above lora row for visual comparison."""
    assert len(base) == len(lora)
    cols = len(base)
    grid = Image.new("RGB", (cols * cell, 2 * cell), (255, 255, 255))
    for i, img in enumerate(base):
        grid.paste(img.resize((cell, cell)), (i * cell, 0))
    for i, img in enumerate(lora):
        grid.paste(img.resize((cell, cell)), (i * cell, cell))
    return grid


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--pretrained",
        default="runwayml/stable-diffusion-v1-5",
        help="Base SD checkpoint ID or path.",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a LoRA checkpoint directory (contains adapter_config.json).",
    )
    p.add_argument(
        "--prompt",
        nargs="+",
        required=True,
        help="One or more prompts. Each produces one image.",
    )
    p.add_argument("--negative-prompt", default="", help="Optional negative prompt applied to all.")
    p.add_argument("--steps", type=int, default=30, help="Diffusion steps.")
    p.add_argument("--guidance", type=float, default=7.5, help="Classifier-free guidance scale.")
    p.add_argument("--resolution", type=int, default=384, help="Output resolution (square).")
    p.add_argument("--seed", type=int, default=7, help="RNG seed for reproducibility.")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path. Defaults to outputs/<checkpoint_name>_<seed>.png.",
    )
    p.add_argument(
        "--compare-base",
        action="store_true",
        help="Also run the base model with the same seed and stack the grids for comparison.",
    )
    return p.parse_args()


def run(
    pipeline: StableDiffusionPipeline,
    prompts: list[str],
    negative: str,
    steps: int,
    guidance: float,
    resolution: int,
    seed: int,
) -> list[Image.Image]:
    """Generate one image per prompt, sequentially.

    A batched ``pipeline(prompts)`` call is more efficient on CUDA, but on
    MPS the batched cross-attention activations at 512x512 blow past the
    16 GB unified-memory budget. Looping per-prompt keeps memory flat.
    """
    images: list[Image.Image] = []
    for prompt in prompts:
        generator = torch.Generator(device=pipeline.device).manual_seed(seed)
        neg = [negative] if negative else None
        out = pipeline(
            [prompt],
            negative_prompt=neg,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
            height=resolution,
            width=resolution,
        )
        images.extend(out.images)
    return images


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"device: {device}")

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")

    out = args.out
    if out is None:
        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{args.checkpoint.name}_seed{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading LoRA pipeline from {args.checkpoint}")
    lora_pipe = build_pipeline(args.pretrained, str(args.checkpoint), device)
    lora_images = run(
        lora_pipe,
        args.prompt,
        args.negative_prompt,
        args.steps,
        args.guidance,
        args.resolution,
        args.seed,
    )

    if args.compare_base:
        # Free LoRA pipe before loading the base one to avoid doubling memory on MPS.
        del lora_pipe
        import gc
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        print("Loading base SD 1.5 pipeline (no LoRA) for comparison")
        base_pipe = build_pipeline(args.pretrained, None, device)
        base_images = run(
            base_pipe,
            args.prompt,
            args.negative_prompt,
            args.steps,
            args.guidance,
            args.resolution,
            args.seed,
        )
        image = stitch_compare(base_images, lora_images, cell=args.resolution)
        print("(top row: base SD 1.5 · bottom row: LoRA)")
    else:
        image = make_grid(lora_images, cell=args.resolution) if len(lora_images) > 1 else lora_images[0]

    image.save(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
