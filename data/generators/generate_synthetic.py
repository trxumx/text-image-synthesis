"""Synthetic dataset generator for SD 1.5 LoRA fine-tuning on in-image text.

Each sample is a 512x512 PNG showing one short English word rendered on a
randomly generated background, paired with a natural-language caption such
as ``a sign that says "rabbit"``. Metadata is appended to a single
``metadata.jsonl`` file for cheap streaming during training.

The generator is fully deterministic given ``--seed``: a master RNG is
used to derive a per-sample seed, so partial regeneration of the same
seed reproduces identical samples.

CLI
---
    python data/generators/generate_synthetic.py --n 15000 --output data/datasets/v1 --seed 42
    python data/generators/generate_synthetic.py --n 30 --output data/datasets/preview \\
        --seed 7 --workers 1
"""
from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import string
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from tqdm import tqdm

# File is at data/generators/generate_synthetic.py; project root is two
# levels up. Fonts live in data/fonts/ (sibling of this generators/ dir).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FONTS_DIR = PROJECT_ROOT / "data" / "fonts"
WORD_CACHE = PROJECT_ROOT / "data" / "word_cache.pkl"

CAPTION_TEMPLATES: tuple[str, ...] = (
    'a sign that says "{word}"',
    'an image with the text "{word}"',
    'a photo of "{word}" written on it',
    'text that reads "{word}"',
    'a poster with the word "{word}"',
    'the word "{word}" displayed clearly',
    'a label that says "{word}"',
    'handwritten-style text saying "{word}"',
)

BG_KINDS: tuple[str, ...] = ("solid", "gradient")  # noise removed in v2: caused RGB-noise artifacts in LoRA outputs


# ---------------------------------------------------------------------------
# Word corpus
# ---------------------------------------------------------------------------

SYSTEM_DICT = Path("/usr/share/dict/words")
DWYL_WORDS_URL = (
    "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt"
)


def _load_word_corpus(min_len: int = 3, max_len: int = 10) -> list[str]:
    """Load a filtered list of lowercase English words.

    Source priority:
      1. Project-local pickle cache.
      2. ``/usr/share/dict/words`` (present on macOS and most Linux distros).
      3. Download ``dwyl/english-words`` word list (alpha-only, ~370k).
      4. Built-in fallback (~40 words; degenerate, only for offline tests).
    """
    if WORD_CACHE.exists():
        with WORD_CACHE.open("rb") as fh:
            cached = pickle.load(fh)
        if cached:
            return cached

    raw: Iterable[str]
    if SYSTEM_DICT.exists():
        with SYSTEM_DICT.open("r", encoding="utf-8", errors="ignore") as fh:
            raw = [line.strip() for line in fh]
        print(f"[corpus] loaded {SYSTEM_DICT}")
    else:
        try:
            import requests
            print(f"[corpus] downloading {DWYL_WORDS_URL}")
            resp = requests.get(DWYL_WORDS_URL, timeout=60)
            resp.raise_for_status()
            raw = resp.text.splitlines()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] corpus download failed ({exc}); using fallback")
            raw = _FALLBACK_WORDS

    allowed = set(string.ascii_lowercase)
    seen: set[str] = set()
    words: list[str] = []
    for w in raw:
        wl = w.lower().strip()
        if min_len <= len(wl) <= max_len and set(wl) <= allowed and wl not in seen:
            seen.add(wl)
            words.append(wl)

    WORD_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with WORD_CACHE.open("wb") as fh:
        pickle.dump(words, fh)
    return words


_FALLBACK_WORDS: tuple[str, ...] = (
    "rabbit", "mountain", "river", "cloud", "stone", "garden", "music",
    "winter", "summer", "forest", "valley", "harbor", "castle", "bridge",
    "candle", "silver", "golden", "purple", "orange", "yellow", "pencil",
    "letter", "moment", "memory", "window", "shadow", "thunder", "blanket",
    "kitten", "puppy", "tiger", "eagle", "dolphin", "panda", "honey",
    "coffee", "garden", "library", "village", "harbor",
)


# ---------------------------------------------------------------------------
# Background renderers
# ---------------------------------------------------------------------------

def _random_color(rng: random.Random, *, dark: bool | None = None) -> tuple[int, int, int]:
    """Random RGB triple. If ``dark`` is set, biases toward dark/light."""
    if dark is True:
        return tuple(rng.randint(0, 90) for _ in range(3))  # type: ignore[return-value]
    if dark is False:
        return tuple(rng.randint(165, 255) for _ in range(3))  # type: ignore[return-value]
    return tuple(rng.randint(0, 255) for _ in range(3))  # type: ignore[return-value]


def _render_solid(size: int, rng: random.Random) -> Image.Image:
    return Image.new("RGB", (size, size), _random_color(rng))


def _render_gradient(size: int, rng: random.Random) -> Image.Image:
    c1 = np.array(_random_color(rng), dtype=np.float32)
    c2 = np.array(_random_color(rng), dtype=np.float32)
    angle = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    proj = (xx * math.cos(angle) + yy * math.sin(angle))
    proj = (proj - proj.min()) / (proj.max() - proj.min() + 1e-9)
    arr = (c1[None, None, :] * (1 - proj[..., None])
           + c2[None, None, :] * proj[..., None])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _render_noise(size: int, rng: random.Random) -> Image.Image:
    """Low-frequency colored noise — visually like a fabric/paper texture."""
    # Smaller resolution then upsample → low frequency.
    seed = rng.randint(0, 2**31 - 1)
    np_rng = np.random.default_rng(seed)
    base_color = np.array(_random_color(rng), dtype=np.float32)
    low_res = max(8, size // rng.choice([16, 24, 32]))
    noise = np_rng.normal(loc=0, scale=40, size=(low_res, low_res, 3)).astype(np.float32)
    arr = base_color[None, None, :] + noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    img = img.resize((size, size), Image.BICUBIC)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 2.0)))
    return img


def render_background(size: int, rng: random.Random) -> tuple[Image.Image, str]:
    kind = rng.choice(BG_KINDS)
    if kind == "solid":
        return _render_solid(size, rng), kind
    if kind == "gradient":
        return _render_gradient(size, rng), kind
    return _render_noise(size, rng), kind


# ---------------------------------------------------------------------------
# Text rendering with contrast-aware color selection
# ---------------------------------------------------------------------------

def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    """WCAG relative luminance for sRGB."""
    def chan(c: int) -> float:
        cs = c / 255.0
        return cs / 12.92 if cs <= 0.03928 else ((cs + 0.055) / 1.055) ** 2.4
    r, g, b = rgb
    return 0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)


def _contrast_ratio(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    la, lb = _relative_luminance(a), _relative_luminance(b)
    lo, hi = min(la, lb), max(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _mean_color(img: Image.Image, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    crop = img.crop(box)
    arr = np.asarray(crop).reshape(-1, 3).mean(axis=0)
    return tuple(int(v) for v in arr)  # type: ignore[return-value]


def _pick_text_color(
    bg_mean: tuple[int, int, int],
    rng: random.Random,
    *,
    min_contrast: float = 4.5,
    max_attempts: int = 30,
) -> tuple[int, int, int]:
    """Pick a random color with sufficient WCAG contrast against ``bg_mean``."""
    for _ in range(max_attempts):
        candidate = _random_color(rng)
        if _contrast_ratio(candidate, bg_mean) >= min_contrast:
            return candidate
    # Fallback: black or white, whichever contrasts more.
    black = (0, 0, 0)
    white = (255, 255, 255)
    return white if _contrast_ratio(white, bg_mean) > _contrast_ratio(black, bg_mean) else black


def _fit_font_size(
    word: str,
    font_path: Path,
    image_size: int,
    target_height_frac_range: tuple[float, float],
    max_width_frac: float,
    rng: random.Random,
) -> tuple[ImageFont.FreeTypeFont, tuple[int, int]]:
    """Pick a font size by target glyph *height*, then shrink to fit width.

    Sizing by height gives predictable text legibility regardless of word
    length: a 9-character and a 4-character word will share the same
    glyph height. If the resulting text overflows ``max_width_frac`` of
    the image width, the size is reduced proportionally.

    Returns the loaded font and the (width, height) of the rendered text.
    """
    target_h = int(image_size * rng.uniform(*target_height_frac_range))
    max_w = int(image_size * max_width_frac)

    # First pass: pick font size ~= target glyph height. ``getbbox`` height
    # is a reliable proxy: setting size = target_h yields a glyph height
    # very close to target_h for most fonts.
    font = ImageFont.truetype(str(font_path), target_h)
    bbox = font.getbbox(word)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # Shrink proportionally if too wide.
    if w > max_w and w > 0:
        scaled = max(10, int(target_h * max_w / w))
        font = ImageFont.truetype(str(font_path), scaled)
        bbox = font.getbbox(word)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    return font, (w, h)


def _rounded_rectangle(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int, int],
) -> None:
    """Draw a filled rounded rectangle in-place."""
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(box, radius=radius, fill=fill)


@dataclass
class SampleMeta:
    image: str
    caption: str
    word: str
    font: str
    background: str
    rotation_deg: float
    text_color: tuple[int, int, int]
    has_plate: bool


# ---------------------------------------------------------------------------
# Per-sample generation
# ---------------------------------------------------------------------------

def _generate_sample(
    index: int,
    seed: int,
    output_dir: Path,
    image_size: int,
    fonts: list[Path],
    words: list[str],
) -> SampleMeta:
    rng = random.Random(seed)

    word = rng.choice(words)

    bg, bg_kind = render_background(image_size, rng)

    font_path = Path(rng.choice(fonts))
    font, (text_w, text_h) = _fit_font_size(
        word, font_path, image_size,
        target_height_frac_range=(0.10, 0.22),
        max_width_frac=0.85,
        rng=rng,
    )

    # Rotation in [-10, +10] degrees, sometimes 0.
    rotation = 0.0 if rng.random() < 0.5 else rng.uniform(-10.0, 10.0)

    # Render text into its own RGBA canvas (with padding for rotation),
    # rotate, then paste with contrast-aware color.
    pad = max(8, int(0.1 * max(text_w, text_h)))
    text_canvas = Image.new("RGBA", (text_w + 2 * pad, text_h + 2 * pad), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_canvas)
    # Draw at origin offset by font's bbox top-left so glyphs sit flush.
    bbox = font.getbbox(word)
    draw.text(
        (pad - bbox[0], pad - bbox[1]),
        word,
        font=font,
        fill=(255, 255, 255, 255),  # placeholder; recolored below
    )
    if rotation != 0.0:
        text_canvas = text_canvas.rotate(
            rotation, resample=Image.BICUBIC, expand=True,
        )

    canvas_w, canvas_h = text_canvas.size
    if canvas_w >= image_size or canvas_h >= image_size:
        # Edge case: font too big after rotation pad. Center-crop the text canvas.
        scale = min(image_size / canvas_w, image_size / canvas_h) * 0.9
        new_w, new_h = max(1, int(canvas_w * scale)), max(1, int(canvas_h * scale))
        text_canvas = text_canvas.resize((new_w, new_h), Image.BICUBIC)
        canvas_w, canvas_h = new_w, new_h

    max_x = image_size - canvas_w
    max_y = image_size - canvas_h
    pos_x = rng.randint(0, max_x) if max_x > 0 else 0
    pos_y = rng.randint(0, max_y) if max_y > 0 else 0

    bg_mean = _mean_color(bg, (pos_x, pos_y, pos_x + canvas_w, pos_y + canvas_h))

    # Optional translucent plate behind text — both improves OCR-friendly
    # contrast and adds a frequently-seen visual style ("sign on a sign").
    has_plate = rng.random() < 0.20  # v2: reduced from 0.35 to discourage LoRA always rendering text on plates
    if has_plate:
        plate_pad = max(8, int(0.06 * max(canvas_w, canvas_h)))
        # Plate color: white-ish if bg is darker, dark-ish if bg is lighter.
        bg_lum = _relative_luminance(bg_mean)
        if bg_lum < 0.5:
            plate_rgb = (
                rng.randint(220, 255), rng.randint(220, 255), rng.randint(220, 255),
            )
        else:
            plate_rgb = (
                rng.randint(0, 40), rng.randint(0, 40), rng.randint(0, 40),
            )
        plate_alpha = rng.randint(170, 230)
        plate_layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        _rounded_rectangle(
            plate_layer,
            box=(
                max(0, pos_x - plate_pad),
                max(0, pos_y - plate_pad),
                min(image_size, pos_x + canvas_w + plate_pad),
                min(image_size, pos_y + canvas_h + plate_pad),
            ),
            radius=max(6, plate_pad // 2),
            fill=plate_rgb + (plate_alpha,),
        )
        bg = Image.alpha_composite(bg.convert("RGBA"), plate_layer).convert("RGB")
        # Recompute mean against the plated region for accurate contrast.
        bg_mean = _mean_color(bg, (pos_x, pos_y, pos_x + canvas_w, pos_y + canvas_h))

    text_color = _pick_text_color(bg_mean, rng)

    # Recolor the text mask (alpha channel = glyphs).
    alpha = text_canvas.split()[-1]
    color_layer = Image.new("RGBA", text_canvas.size, text_color + (255,))
    color_layer.putalpha(alpha)

    bg.paste(color_layer, (pos_x, pos_y), color_layer)

    image_name = f"{index:06d}.png"
    bg.save(output_dir / image_name, format="PNG", optimize=False)

    caption = rng.choice(CAPTION_TEMPLATES).format(word=word)

    return SampleMeta(
        image=image_name,
        caption=caption,
        word=word,
        font=font_path.name,
        background=bg_kind,
        rotation_deg=round(rotation, 2),
        text_color=text_color,
        has_plate=has_plate,
    )


# Worker for multiprocessing — must be top-level for pickling.
_WORKER_STATE: dict[str, object] = {}


def _worker_init(output_dir: str, image_size: int, fonts: list[str], words: list[str]) -> None:
    _WORKER_STATE["output_dir"] = Path(output_dir)
    _WORKER_STATE["image_size"] = image_size
    _WORKER_STATE["fonts"] = [Path(p) for p in fonts]
    _WORKER_STATE["words"] = words


def _worker_run(args: tuple[int, int]) -> SampleMeta:
    index, seed = args
    return _generate_sample(
        index=index,
        seed=seed,
        output_dir=_WORKER_STATE["output_dir"],  # type: ignore[arg-type]
        image_size=_WORKER_STATE["image_size"],  # type: ignore[arg-type]
        fonts=_WORKER_STATE["fonts"],  # type: ignore[arg-type]
        words=_WORKER_STATE["words"],  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _list_fonts() -> list[Path]:
    fonts = sorted(FONTS_DIR.glob("*.ttf")) + sorted(FONTS_DIR.glob("*.otf"))
    if not fonts:
        raise SystemExit(
            f"No fonts in {FONTS_DIR}. Run `python data/fetch_fonts.py` first."
        )
    return fonts


def _derive_seeds(master_seed: int, n: int) -> list[int]:
    """Reproducibly derive ``n`` per-sample seeds from a master seed."""
    rng = np.random.default_rng(master_seed)
    return rng.integers(low=0, high=2**31 - 1, size=n).tolist()


def generate(
    n: int,
    output: Path,
    seed: int,
    image_size: int,
    workers: int,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fonts = _list_fonts()
    words = _load_word_corpus()
    print(f"corpus: {len(words)} words, fonts: {len(fonts)}")

    seeds = _derive_seeds(seed, n)
    metadata_path = output / "metadata.jsonl"

    args_iter: Iterable[tuple[int, int]] = list(zip(range(n), seeds))

    if workers <= 1:
        _worker_init(str(output), image_size, [str(f) for f in fonts], words)
        with metadata_path.open("w", encoding="utf-8") as meta_fh:
            for pair in tqdm(args_iter, total=n, desc="generate"):
                meta = _worker_run(pair)
                meta_fh.write(json.dumps(asdict(meta), ensure_ascii=False) + "\n")
    else:
        ctx = mp.get_context("spawn")
        with metadata_path.open("w", encoding="utf-8") as meta_fh, ctx.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(str(output), image_size, [str(f) for f in fonts], words),
        ) as pool:
            for meta in tqdm(
                pool.imap_unordered(_worker_run, args_iter, chunksize=16),
                total=n,
                desc="generate",
            ):
                meta_fh.write(json.dumps(asdict(meta), ensure_ascii=False) + "\n")

    print(f"wrote {n} samples to {output}")
    print(f"metadata: {metadata_path}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    p.add_argument("--n", type=int, required=True, help="number of samples")
    p.add_argument("--output", type=Path, required=True, help="output directory")
    p.add_argument("--seed", type=int, default=42, help="master seed")
    p.add_argument("--size", type=int, default=512, help="image side, px")
    p.add_argument(
        "--workers", type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="parallel processes (1 = serial; useful for debugging)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    generate(
        n=args.n,
        output=args.output,
        seed=args.seed,
        image_size=args.size,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
