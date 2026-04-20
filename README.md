# LoRA fine-tuning of Stable Diffusion 1.5 for in-image text synthesis

Coursework for the course **«Проектирование и обучение нейронных сетей»**.

**Goal.** Fine-tune Stable Diffusion 1.5 so that prompts of the form
`a sign that says "<word>"` produce images in which `<word>` is rendered
legibly. Vanilla SD 1.5 hallucinates pseudo-text; we fix this with a
lightweight LoRA on the U-Net cross-attention layers.

## Approach

| Component | Choice |
|---|---|
| Base model | `runwayml/stable-diffusion-v1-5` via `diffusers` |
| Adapter | LoRA (rank 4) on cross-attention `to_q`, `to_v` |
| Data | 15 000 synthetic samples generated with PIL |
| Resolution | 384 × 384 |
| Optimizer | 8-bit AdamW (CUDA) / AdamW (MPS, debug) |
| Precision | fp16 + gradient checkpointing |
| Steps | 20 000 (batch 1, grad-accum 4) |
| Metrics | OCR accuracy (TrOCR), edit distance, FID, CLIPScore |

## Hardware split

- **MacBook Pro M4 (16 GB)** — code, dataset generation, debugging on MPS.
- **Desktop RTX 3070 (8 GB)** — full training run + final validation.

All scripts are device-agnostic; CUDA-only features (xformers, bitsandbytes)
are enabled conditionally.

## Project layout

```
.
├── data/
│   ├── fetch_fonts.py        # downloads OFL Google Fonts into data/fonts/
│   ├── generate_synthetic.py # synthetic dataset generator
│   ├── fonts/                # TTF files (gitignored)
│   └── synthetic/            # generated images + metadata.jsonl (gitignored)
├── src/
│   ├── train.py              # LoRA training loop
│   ├── inference.py          # generate from a prompt
│   ├── validate.py           # OCR / FID / CLIPScore
│   └── utils.py
├── configs/
│   └── train_config.yaml
├── checkpoints/              # LoRA weights (gitignored)
├── requirements.txt
└── README.md
```

## Setup (dataset stage)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python data/fetch_fonts.py
python data/generate_synthetic.py --n 15000 --output data/synthetic --seed 42
```

Training and validation requirements are added in a later stage.
