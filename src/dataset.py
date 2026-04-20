"""PyTorch Dataset for the synthetic in-image-text corpus.

Reads ``metadata.jsonl`` produced by ``data/generate_synthetic.py`` and
yields image tensors normalized to ``[-1, 1]`` along with tokenized
captions ready for the SD 1.5 text encoder.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass
class _Sample:
    image_path: Path
    caption: str
    word: str


class TextInImageDataset(Dataset):
    """Synthetic dataset of images with rendered captions.

    Parameters
    ----------
    root:
        Directory containing ``metadata.jsonl`` and the PNG files.
    tokenizer:
        A ``transformers`` tokenizer (the SD 1.5 CLIP tokenizer).
    resolution:
        Target square resolution. Images are resized (bicubic) — they are
        already square, so no cropping is needed.
    """

    def __init__(
        self,
        root: str | Path,
        tokenizer: Any,
        resolution: int = 384,
    ) -> None:
        self.root = Path(root)
        self.tokenizer = tokenizer
        self.resolution = resolution
        self._samples: list[_Sample] = []
        meta_path = self.root / "metadata.jsonl"
        if not meta_path.exists():
            raise FileNotFoundError(f"metadata.jsonl not found in {self.root}")
        with meta_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                self._samples.append(
                    _Sample(
                        image_path=self.root / rec["image"],
                        caption=rec["caption"],
                        word=rec["word"],
                    )
                )

        self._transform = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),  # -> [0, 1]
                transforms.Normalize([0.5] * 3, [0.5] * 3),  # -> [-1, 1]
            ]
        )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample = self._samples[index]
        with Image.open(sample.image_path) as img:
            pixel_values = self._transform(img.convert("RGB"))
        tokenized = self.tokenizer(
            sample.caption,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        return {
            "pixel_values": pixel_values,
            "input_ids": tokenized.input_ids.squeeze(0),
            "caption": sample.caption,
            "word": sample.word,
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensors; keep string fields as lists."""
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "captions": [b["caption"] for b in batch],
        "words": [b["word"] for b in batch],
    }
