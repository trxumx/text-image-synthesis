"""Download a curated set of Open Font License (OFL) fonts from Google Fonts.

The fonts are stored in ``data/fonts/`` and are excluded from the git
repository (see ``.gitignore``). Re-run the script to restore them after a
fresh clone.

Usage
-----
    python data/fetch_fonts.py

The script is idempotent: already-present fonts are skipped.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

GOOGLE_FONTS_RAW = "https://github.com/google/fonts/raw/main"


@dataclass(frozen=True)
class FontSpec:
    """A single TTF font to download."""

    name: str
    url: str
    sha256: str | None = None  # optional integrity check


# Curated for visual diversity: sans, serif, slab, condensed, display.
# All entries are variable fonts unless noted; the bracketed axis names
# are part of the filename in google/fonts.
FONTS: tuple[FontSpec, ...] = (
    FontSpec(
        "RobotoSlab.ttf",
        f"{GOOGLE_FONTS_RAW}/apache/robotoslab/RobotoSlab%5Bwght%5D.ttf",
    ),
    FontSpec(
        "OpenSans.ttf",
        f"{GOOGLE_FONTS_RAW}/ofl/opensans/OpenSans%5Bwdth,wght%5D.ttf",
    ),
    FontSpec(
        "Lora.ttf",
        f"{GOOGLE_FONTS_RAW}/ofl/lora/Lora%5Bwght%5D.ttf",
    ),
    FontSpec(
        "Montserrat.ttf",
        f"{GOOGLE_FONTS_RAW}/ofl/montserrat/Montserrat%5Bwght%5D.ttf",
    ),
    FontSpec(
        "PlayfairDisplay.ttf",
        f"{GOOGLE_FONTS_RAW}/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
    ),
    FontSpec(
        "BebasNeue-Regular.ttf",
        f"{GOOGLE_FONTS_RAW}/ofl/bebasneue/BebasNeue-Regular.ttf",
    ),
    FontSpec(
        "Oswald.ttf",
        f"{GOOGLE_FONTS_RAW}/ofl/oswald/Oswald%5Bwght%5D.ttf",
    ),
)

# File is at data/generators/fetch_fonts.py; fonts/ is one level up.
FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"


def _download(spec: FontSpec, dest: Path) -> None:
    """Download a single font with a progress bar."""
    response = requests.get(spec.url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0)) or None
    tmp = dest.with_suffix(dest.suffix + ".part")
    hasher = hashlib.sha256()
    with (
        tmp.open("wb") as fh,
        tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=spec.name,
            leave=False,
        ) as bar,
    ):
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            fh.write(chunk)
            hasher.update(chunk)
            bar.update(len(chunk))

    if spec.sha256 and hasher.hexdigest() != spec.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"checksum mismatch for {spec.name}: "
            f"expected {spec.sha256}, got {hasher.hexdigest()}"
        )

    tmp.replace(dest)


def main() -> int:
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for spec in FONTS:
        dest = FONTS_DIR / spec.name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {spec.name}")
            continue
        try:
            _download(spec, dest)
            print(f"[ok]   {spec.name} ({dest.stat().st_size // 1024} KB)")
        except Exception as exc:  # noqa: BLE001 — report-and-continue
            print(f"[fail] {spec.name}: {exc}")
            failed.append(spec.name)

    present = sorted(p.name for p in FONTS_DIR.glob("*.ttf"))
    print(f"\n{len(present)} fonts in {FONTS_DIR}")
    if failed:
        print(f"failed: {failed}", file=sys.stderr)
        return 1 if not present else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
