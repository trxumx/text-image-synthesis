"""Canonical text-rendering dataset for v3 LoRA — pure text-rendering specialist.

Design choices vs ``generate_synthetic.py`` (which produced v1/v2):

* **Single font** (``RobotoSlab.ttf``) — model only learns one set of letter shapes.
* **Pure white background, pure black text** — no color/contrast variation.
* **Centered text, no rotation, fixed size** (~25% of image height).
* **One caption template**: ``a photo of the text "X" in bold black on white``.
* **Word distribution**: 50% random English words (3–7 chars), 50% from a
  fixed list of "target" words (test prompts + extra short common words).
  Each target word appears ~``n//2//len(targets)`` times so the model sees
  it dozens to hundreds of times — high-confidence memorisation of the
  exact glyph sequence is the goal.

The dataset is reproducible from ``--seed`` (via per-sample RNG derived
from the master seed).

Usage
-----
    python data/generators/generate_canonical.py --n 5000 --output data/datasets/v3 --seed 42
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# Reuse the word loader from the v1/v2 generator — same corpus filtering.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_synthetic import _load_word_corpus  # noqa: E402

# File is at data/generators/generate_canonical.py; fonts/ is one level up.
FONT_PATH = Path(__file__).resolve().parent.parent / "fonts" / "RobotoSlab.ttf"
IMAGE_SIZE = 512  # render & store at native SD 1.5 resolution
TEXT_HEIGHT_RATIO = 0.25  # target letter height as fraction of image
CAPTION_TEMPLATE = 'a photo of the text "{word}" in bold black on white'

# 4 prompts under test + 16 "filler" target words (common, short, varied).
# Held-out evaluation words MUST NOT appear here.
TARGET_WORDS: tuple[str, ...] = (
    # primary test words (model will be tested on these exact strings)
    "rabbit", "hello", "coffee", "open",
    # additional common words for variety inside the "memorised" set
    "apple", "music", "snow", "dragon",
    "pizza", "robot", "ocean", "magic",
    "cloud", "river", "beach", "tiger",
    "plant", "smile", "light", "peace",
)


@dataclass
class Sample:
    image: str
    caption: str
    word: str


def _fit_font_size(text: str, target_height_px: int) -> ImageFont.FreeTypeFont:
    """Pick the largest font size whose rendered text height ≤ target.

    Also enforces a soft width cap (≤ 80% of canvas width) so long words
    shrink to fit horizontally.
    """
    lo, hi = 10, 400
    best = None
    width_cap = int(IMAGE_SIZE * 0.80)
    while lo <= hi:
        mid = (lo + hi) // 2
        font = ImageFont.truetype(str(FONT_PATH), size=mid)
        # textbbox is more accurate than getsize for ascender/descender.
        bbox = font.getbbox(text)
        h = bbox[3] - bbox[1]
        w = bbox[2] - bbox[0]
        if h <= target_height_px and w <= width_cap:
            best = (font, w, h, bbox)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        font = ImageFont.truetype(str(FONT_PATH), size=10)
        bbox = font.getbbox(text)
        best = (font, bbox[2] - bbox[0], bbox[3] - bbox[1], bbox)
    return best  # (font, w, h, bbox)


def _render_one(word: str) -> Image.Image:
    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (255, 255, 255))
    target_h = int(IMAGE_SIZE * TEXT_HEIGHT_RATIO)
    font, w, h, bbox = _fit_font_size(word, target_h)
    # Centre the visible glyph box within the canvas (account for bbox offset).
    x = (IMAGE_SIZE - w) // 2 - bbox[0]
    y = (IMAGE_SIZE - h) // 2 - bbox[1]
    draw = ImageDraw.Draw(img)
    draw.text((x, y), word, font=font, fill=(0, 0, 0))
    return img


def _build_word_pool(n: int, master_seed: int) -> list[str]:
    """Half random words, half target words shuffled together."""
    rng = random.Random(master_seed)
    n_targets = n // 2
    n_random = n - n_targets

    # Target half — round-robin so each target appears ~same number of times.
    per_target = n_targets // len(TARGET_WORDS)
    extras = n_targets - per_target * len(TARGET_WORDS)
    target_pool: list[str] = []
    for w in TARGET_WORDS:
        target_pool.extend([w] * per_target)
    target_pool.extend(rng.sample(list(TARGET_WORDS), extras))

    # Random half — short common words from /usr/share/dict/words.
    corpus = _load_word_corpus(min_len=3, max_len=7)
    # Exclude target words to keep the random half independent.
    corpus = [w for w in corpus if w.lower() not in TARGET_WORDS]
    if len(corpus) < n_random:
        # If the dictionary is too small, allow repetition.
        random_pool = [rng.choice(corpus) for _ in range(n_random)]
    else:
        random_pool = rng.sample(corpus, n_random)

    pool = target_pool + random_pool
    rng.shuffle(pool)
    return pool


def _worker(args: tuple[int, str, str]) -> dict:
    idx, word, out_dir = args
    img = _render_one(word)
    fname = f"{idx:06d}.png"
    img.save(Path(out_dir) / fname, optimize=True)
    return asdict(
        Sample(image=fname, caption=CAPTION_TEMPLATE.format(word=word), word=word)
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    pool = _build_word_pool(args.n, args.seed)

    work = [(i, pool[i], str(args.output)) for i in range(args.n)]
    records: list[dict] = []
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool_proc:
            for rec in tqdm(pool_proc.imap_unordered(_worker, work, chunksize=64),
                             total=len(work), desc="generate"):
                records.append(rec)
    else:
        for w in tqdm(work, desc="generate"):
            records.append(_worker(w))

    # Write metadata.jsonl in stable index order.
    records.sort(key=lambda r: r["image"])
    meta_path = args.output / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} samples to {args.output}")
    print(f"metadata: {meta_path}")
    # Quick distribution report.
    from collections import Counter
    cnt = Counter(r["word"] for r in records)
    target_hits = {w: cnt.get(w, 0) for w in TARGET_WORDS}
    print(f"target word counts (each ≈{args.n//2//len(TARGET_WORDS)}):")
    for w, c in target_hits.items():
        print(f"  {c:5d}  {w}")
    print(f"unique words total: {len(cnt)}")


if __name__ == "__main__":
    main()
