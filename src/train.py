"""LoRA fine-tuning of SD 1.5 U-Net cross-attention for in-image text synthesis.

Targets MacBook Pro M4 (MPS) with optional CUDA support for the same script.
Mixed precision: bf16 for trainable LoRA params; frozen base model stays fp32.

Usage
-----
    python src/train.py --config configs/train_config.yaml
    python src/train.py --config configs/train_config.yaml --benchmark  # 50 steps
"""
from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

# Make src importable when run as python src/train.py from project root.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import TextInImageDataset, collate  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_autocast_ctx(device: torch.device, mixed_precision: str):
    """Return a context manager for mixed-precision forward passes.

    MPS in PyTorch 2.5 silently disables bf16 autocast for most SD ops,
    so we skip it there and run fp32 (the speed target is still met).
    CUDA gets standard bf16/fp16 autocast.
    """
    import contextlib
    if mixed_precision == "no" or device.type in ("mps", "cpu"):
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_models(
    pretrained: str,
    device: torch.device,
) -> tuple[CLIPTokenizer, CLIPTextModel, AutoencoderKL, UNet2DConditionModel, DDPMScheduler]:
    """Load SD 1.5 components. Frozen models stay on CPU until first use; the
    UNet (which gets LoRA) is moved to device immediately."""
    print(f"Loading model: {pretrained}")
    tokenizer = CLIPTokenizer.from_pretrained(pretrained, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(pretrained, subfolder="scheduler")

    # Freeze everything; LoRA adapters will be the only trainable params.
    for model in (text_encoder, vae, unet):
        model.requires_grad_(False)

    text_encoder.to(device)
    vae.to(device)
    unet.to(device)

    return tokenizer, text_encoder, vae, unet, noise_scheduler


def apply_lora(
    unet: UNet2DConditionModel,
    rank: int,
    alpha: int,
    target_modules: list[str],
) -> UNet2DConditionModel:
    """Wrap UNet with LoRA adapters on the specified cross-attention projections."""
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
        init_lora_weights="gaussian",
    )
    unet = get_peft_model(unet, lora_cfg)
    unet.print_trainable_parameters()
    return unet


# ---------------------------------------------------------------------------
# Sampling helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_samples(
    pipeline: StableDiffusionPipeline,
    prompts: list[str],
    output_dir: Path,
    step: int,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
) -> None:
    """Generate one image per prompt and save as a grid."""
    generator = torch.Generator(device=pipeline.device).manual_seed(seed)
    images = pipeline(
        prompts,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        height=384,
        width=384,
    ).images

    n = len(images)
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    cell = 384
    grid = Image.new("RGB", (cols * cell, rows * cell))
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        grid.paste(img.resize((cell, cell)), (c * cell, r * cell))

    out_path = output_dir / "samples" / f"step_{step:06d}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    print(f"  [sample] saved {out_path}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(cfg: dict[str, Any], benchmark: bool = False) -> None:
    torch.manual_seed(cfg["train"]["seed"])
    device = get_device()
    print(f"device: {device}")

    mixed_precision = cfg["train"]["mixed_precision"]
    autocast = get_autocast_ctx(device, mixed_precision)

    # --- Models ---
    mcfg = cfg["model"]
    pretrained = mcfg["pretrained"]
    tokenizer, text_encoder, vae, unet, noise_scheduler = load_models(pretrained, device)

    unet = apply_lora(
        unet,
        rank=mcfg["lora_rank"],
        alpha=mcfg["lora_alpha"],
        target_modules=mcfg["lora_target_modules"],
    )

    if cfg["train"]["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()

    # bf16 param casting only on CUDA — MPS runs fp32 throughout.
    if mixed_precision == "bf16" and device.type == "cuda":
        for name, param in unet.named_parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.bfloat16)

    # --- Dataset ---
    dcfg = cfg["data"]
    dataset = TextInImageDataset(
        root=dcfg["root"],
        tokenizer=tokenizer,
        resolution=dcfg["resolution"],
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        collate_fn=collate,
        pin_memory=False,
    )

    # --- Optimizer ---
    tcfg = cfg["train"]
    trainable = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    max_steps = 50 if benchmark else tcfg["max_steps"]
    grad_accum = tcfg["grad_accum_steps"]
    total_optimizer_steps = math.ceil(max_steps / grad_accum)

    # LR scheduler.
    from torch.optim.lr_scheduler import LambdaLR
    warmup = tcfg["lr_warmup_steps"] // grad_accum

    def lr_lambda(current: int) -> float:
        if current < warmup:
            return float(current + 1) / float(max(1, warmup))
        return 1.0

    lr_sched = LambdaLR(optimizer, lr_lambda)

    # --- Logging ---
    lcfg = cfg["logging"]
    output_dir = Path(lcfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    writer: SummaryWriter | None = None
    if lcfg.get("tensorboard") and not benchmark:
        writer = SummaryWriter(log_dir=str(output_dir / "tb_logs"))

    # --- Training ---
    global_step = 0
    grad_accum_counter = 0
    accumulated_loss = 0.0
    step_times: list[float] = []

    unet.train()
    text_encoder.eval()
    vae.eval()

    pbar = tqdm(total=max_steps, desc="train", dynamic_ncols=True)
    loader_iter = iter(loader)

    try:
        while global_step < max_steps:
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                batch = next(loader_iter)

            # Start timing at the first accumulation step of each optimizer cycle.
            if grad_accum_counter == 0:
                t0 = time.perf_counter()

            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)

            with autocast:
                # VAE encode → latents.
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                    # Text encode.
                    encoder_hidden_states = text_encoder(input_ids)[0]

                # Sample noise and timestep.
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (bsz,), device=device,
                ).long()

                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # UNet forward.
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                # MSE vs target noise (epsilon-prediction).
                loss = torch.nn.functional.mse_loss(
                    model_pred.float(), noise.float(), reduction="mean"
                )
                loss = loss / grad_accum

            loss.backward()
            accumulated_loss += loss.item()
            grad_accum_counter += 1

            if grad_accum_counter >= grad_accum:
                torch.nn.utils.clip_grad_norm_(
                    trainable, tcfg["max_grad_norm"]
                )
                optimizer.step()
                lr_sched.step()
                optimizer.zero_grad()
                grad_accum_counter = 0

                step_time = time.perf_counter() - t0
                step_times.append(step_time)

                if global_step % lcfg["log_every"] == 0:
                    loss_val = accumulated_loss * grad_accum  # un-scale for logging
                    lr_val = lr_sched.get_last_lr()[0]
                    pbar.set_postfix(loss=f"{loss_val:.4f}", lr=f"{lr_val:.2e}")
                    if writer:
                        writer.add_scalar("train/loss", loss_val, global_step)
                        writer.add_scalar("train/lr", lr_val, global_step)

                accumulated_loss = 0.0

            global_step += 1
            pbar.update(1)

            # Periodic checkpoint.
            if not benchmark and global_step % lcfg["save_every"] == 0:
                ckpt_path = output_dir / f"step_{global_step:06d}"
                ckpt_path.mkdir(parents=True, exist_ok=True)
                unet.save_pretrained(str(ckpt_path))
                print(f"\n[ckpt] saved {ckpt_path}")

            # Periodic samples (set sample_every=0 in config to disable).
            if not benchmark and lcfg["sample_every"] > 0 and global_step % lcfg["sample_every"] == 0:
                _sample_with_pipeline(
                    unet=unet,
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    vae=vae,
                    device=device,
                    cfg=cfg,
                    step=global_step,
                )

    finally:
        pbar.close()
        if writer:
            writer.close()

    # --- Benchmark report ---
    if benchmark and step_times:
        avg = sum(step_times) / len(step_times)
        p50 = sorted(step_times)[len(step_times) // 2]
        print(f"\n{'─'*48}")
        print(f"Benchmark  ({len(step_times)} optimizer steps measured)")
        print(f"  avg s/optimizer-step : {avg:.2f}s")
        print(f"  median               : {p50:.2f}s")
        full_grad_steps = tcfg["max_steps"] // grad_accum
        print(f"\nProjection for full {tcfg['max_steps']:,} train-steps "
              f"({full_grad_steps:,} optimizer steps):")
        for n_steps in (10_000, 15_000, 20_000):
            opt_steps = n_steps // grad_accum
            secs = opt_steps * avg
            print(f"  {n_steps:,} steps → ~{secs/3600:.1f}h")
        print(f"{'─'*48}")
        return

    # Final checkpoint.
    final_path = output_dir / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(str(final_path))
    print(f"\n[ckpt] final saved to {final_path}")


def _sample_with_pipeline(
    unet: UNet2DConditionModel,
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    vae: AutoencoderKL,
    device: torch.device,
    cfg: dict[str, Any],
    step: int,
) -> None:
    """Generate samples by reusing already-loaded model components.

    Building the pipeline from shared refs (not ``from_pretrained``) avoids
    duplicating VAE+text_encoder in memory — critical on MPS where those
    duplicates were the root cause of an overnight slowdown via swap.
    """
    import gc
    from diffusers import PNDMScheduler

    unet.eval()
    scheduler = PNDMScheduler.from_config({
        "beta_start": 0.00085,
        "beta_end": 0.012,
        "beta_schedule": "scaled_linear",
        "num_train_timesteps": 1000,
        "skip_prk_steps": True,
        "steps_offset": 1,
        "trained_betas": None,
        "set_alpha_to_one": False,
    })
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
    pipeline.set_progress_bar_config(disable=True)

    lcfg = cfg["logging"]
    generate_samples(
        pipeline=pipeline,
        prompts=lcfg["sample_prompts"],
        output_dir=Path(lcfg["output_dir"]),
        step=step,
        seed=lcfg["sample_seed"],
        num_inference_steps=lcfg["num_inference_steps"],
        guidance_scale=lcfg["guidance_scale"],
    )
    # Drop the pipeline wrapper; the underlying modules stay alive for training.
    del pipeline, scheduler
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    unet.train()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    p = argparse.ArgumentParser(description="LoRA fine-tuning of SD 1.5")
    p.add_argument("--config", default="configs/train_config.yaml")
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Run 50 steps, report time/step, then exit.",
    )
    args = p.parse_args()
    cfg = load_config(args.config)
    train(cfg, benchmark=args.benchmark)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
