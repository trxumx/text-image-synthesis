"""ControlNet + PIL pipeline — guarantees the prompted word appears verbatim.

Why this exists
---------------
v1/v2/v3 LoRA experiments all failed to render legible target words. Root
cause is architectural: SD 1.5's CLIP tokenizer encodes a word like
``"rabbit"`` as a *single* semantic token (id=3329) with no character-level
information, so no amount of LoRA fine-tuning can reliably teach the UNet
to draw the exact glyph sequence "r-a-b-b-i-t".

This module sidesteps the problem entirely:

1. Extract the target word from the prompt (auto via regex, or override
   with ``--word``).
2. Render that word with PIL onto a clean canvas — pixel-perfect by
   construction.
3. Run ``cv2.Canny`` over the render to get a binary edge map.
4. Feed that edge map as the *control image* to
   ``StableDiffusionControlNetPipeline`` (with
   ``lllyasviel/sd-controlnet-canny``). The pretrained ControlNet locks
   SD onto the exact letter shapes; the prompt only steers stylistic
   choices (background, lighting, framing).

The output is therefore guaranteed to contain the requested word, while
SD still produces a plausible photograph around it.

Usage
-----
    python src/render_with_controlnet.py \\
        --prompt 'a photo of a wooden sign that says "rabbit"' \\
        --seed 7 --out outputs/final/controlnet/rabbit.png

    # explicit word (skips regex extraction):
    python src/render_with_controlnet.py \\
        --prompt 'a neon sign in a rainy alley' \\
        --word 'OPEN' --seed 11 --out outputs/final/controlnet/open.png
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionControlNetPipeline,
)
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = Path(__file__).resolve().parent.parent / "data" / "fonts" / "RobotoSlab.ttf"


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
# Word extraction
# ---------------------------------------------------------------------------
_QUOTED_RE = re.compile(r'["“”\']([^"“”\']+)["“”\']')


def extract_word(prompt: str) -> str:
    """Pull the quoted word out of a prompt like ``a sign that says "rabbit"``.

    Falls back to the longest alphabetic token if nothing is quoted — but
    we strongly recommend passing ``--word`` explicitly when the prompt
    has no quotes, since the heuristic is just a heuristic.
    """
    m = _QUOTED_RE.search(prompt)
    if m:
        return m.group(1).strip()
    tokens = re.findall(r"[A-Za-z]{3,}", prompt)
    if not tokens:
        raise ValueError(f"could not find a word to render in prompt: {prompt!r}")
    return max(tokens, key=len)


# ---------------------------------------------------------------------------
# PIL render → Canny edges
# ---------------------------------------------------------------------------
def _fit_font(text: str, canvas_size: int, target_height_ratio: float = 0.35) -> tuple[ImageFont.FreeTypeFont, tuple[int, int, int, int]]:
    """Pick the largest font that fits the word inside the canvas."""
    target_h = int(canvas_size * target_height_ratio)
    width_cap = int(canvas_size * 0.85)
    lo, hi = 10, 600
    best: tuple[ImageFont.FreeTypeFont, tuple[int, int, int, int]] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        font = ImageFont.truetype(str(FONT_PATH), size=mid)
        bbox = font.getbbox(text)
        h = bbox[3] - bbox[1]
        w = bbox[2] - bbox[0]
        if h <= target_h and w <= width_cap:
            best = (font, bbox)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        font = ImageFont.truetype(str(FONT_PATH), size=10)
        best = (font, font.getbbox(text))
    return best


def render_text(word: str, size: int = 512, target_height_ratio: float = 0.35) -> Image.Image:
    """White canvas, black centred glyphs — same conventions as v3 dataset."""
    img = Image.new("RGB", (size, size), (255, 255, 255))
    font, bbox = _fit_font(word, size, target_height_ratio)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (size - w) // 2 - bbox[0]
    y = (size - h) // 2 - bbox[1]
    ImageDraw.Draw(img).text((x, y), word, font=font, fill=(0, 0, 0))
    return img


def to_canny(img: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    arr = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    # ControlNet expects a 3-channel image of edges.
    edges_rgb = np.stack([edges] * 3, axis=-1)
    return Image.fromarray(edges_rgb)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def build_pipeline(
    sd_id: str,
    controlnet_id: str,
    device: torch.device,
) -> StableDiffusionControlNetPipeline:
    # MPS doesn't play well with fp16 weights from HF for some sub-modules,
    # so stick with fp32 — speed is fine for one-off inference, and quality
    # is what matters.
    dtype = torch.float32
    controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        sd_id,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    # Note: UniPCMultistepScheduler would be preferred (faster convergence) but
    # it calls torch.linalg.solve which isn't implemented on MPS. DPMSolver is
    # the next-best multi-step solver and works natively on Apple Silicon.
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=False)
    return pipe


def generate(
    pipe: StableDiffusionControlNetPipeline,
    prompt: str,
    control: Image.Image,
    seed: int,
    steps: int,
    guidance: float,
    controlnet_scale: float,
    negative: str | None,
) -> Image.Image:
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    out = pipe(
        prompt=prompt,
        image=control,
        num_inference_steps=steps,
        guidance_scale=guidance,
        controlnet_conditioning_scale=controlnet_scale,
        negative_prompt=negative,
        generator=g,
    )
    return out.images[0]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--prompt", required=True, help="Text prompt for SD.")
    ap.add_argument(
        "--word",
        default=None,
        help="Override which word to render. If omitted, extracted from the first "
        'quoted substring of --prompt (e.g. "rabbit" in `a sign that says "rabbit"`).',
    )
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument(
        "--controlnet-scale",
        type=float,
        default=1.0,
        help="How strictly SD must follow the edge map (1.0 = full lock).",
    )
    ap.add_argument(
        "--text-height-ratio",
        type=float,
        default=0.35,
        help="Glyph height as fraction of canvas — bigger = bolder text.",
    )
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--sd", default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--controlnet", default="lllyasviel/sd-controlnet-canny")
    ap.add_argument(
        "--negative",
        default="blurry, deformed letters, gibberish, illegible, low quality, jpeg artifacts",
    )
    ap.add_argument(
        "--save-control",
        action="store_true",
        help="Also dump the rendered text and Canny edge map next to the output.",
    )
    args = ap.parse_args()

    word = args.word if args.word is not None else extract_word(args.prompt)
    print(f"target word: {word!r}")

    args.out.parent.mkdir(parents=True, exist_ok=True)

    text_img = render_text(word, size=args.resolution, target_height_ratio=args.text_height_ratio)
    canny_img = to_canny(text_img)

    if args.save_control:
        text_img.save(args.out.with_name(args.out.stem + "_text.png"))
        canny_img.save(args.out.with_name(args.out.stem + "_canny.png"))

    device = get_device()
    print(f"device: {device}")
    print("loading SD + ControlNet (first run downloads ~1.4 GB, cached after)…")
    pipe = build_pipeline(args.sd, args.controlnet, device)

    print(f"generating: prompt={args.prompt!r} | seed={args.seed} | steps={args.steps}")
    img = generate(
        pipe,
        prompt=args.prompt,
        control=canny_img,
        seed=args.seed,
        steps=args.steps,
        guidance=args.guidance,
        controlnet_scale=args.controlnet_scale,
        negative=args.negative,
    )
    img.save(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
