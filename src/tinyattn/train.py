from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from .model import ModelConfig, TinyStoriesLM


def get_batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(data) <= seq_len:
        raise ValueError(f"Dataset needs more than {seq_len} tokens")
    starts = torch.randint(len(data) - seq_len, (batch_size,))
    x = torch.stack(
        [torch.from_numpy(data[start : start + seq_len].astype(np.int64)) for start in starts]
    )
    y = torch.stack(
        [
            torch.from_numpy(data[start + 1 : start + seq_len + 1].astype(np.int64))
            for start in starts
        ]
    )
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: TinyStoriesLM,
    train_data: np.memmap,
    val_data: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_batches: int,
) -> dict[str, float]:
    model.eval()
    losses = {}
    for name, data in (("train", train_data), ("val", val_data)):
        batch_losses = []
        for _ in range(eval_batches):
            x, y = get_batch(data, batch_size, seq_len, device)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("Loss was not calculated")
            batch_losses.append(loss.item())
        losses[name] = sum(batch_losses) / len(batch_losses)
    model.train()
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a TinyStories language model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/tinystories"))
    parser.add_argument(
        "--architecture",
        choices=(
            "mha",
            "gqa",
            "mla",
            "swa",
            "hybrid-interleaved",
            "hybrid-depth",
        ),
        default="mha",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/experiment"))
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--mla-latent-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if min(args.max_steps, args.eval_interval, args.eval_batches, args.batch_size) < 1:
        parser.error("step, evaluation, and batch-size arguments must be positive")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning rate must be positive and weight decay nonnegative")

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing prepared-data metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dtype = np.dtype(metadata.get("dtype", "uint16"))
    if dtype != np.dtype("uint16"):
        raise ValueError(f"Unsupported token dtype: {dtype}")
    train_data = np.memmap(args.data_dir / "train.bin", dtype=dtype, mode="r")
    val_data = np.memmap(args.data_dir / "val.bin", dtype=dtype, mode="r")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig(
        vocab_size=int(metadata["vocab_size"]),
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        architecture=args.architecture,
        window_size=args.window_size,
        mla_latent_dim=args.mla_latent_dim,
    )
    model = TinyStoriesLM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    use_cuda_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if use_cuda_amp and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp and amp_dtype == torch.float16)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(config.__dict__, indent=2), encoding="utf-8"
    )
    print(
        f"device={device} parameters={model.parameter_count():,} "
        f"architecture={args.architecture}"
    )

    started_at = time.time()
    for step in range(1, args.max_steps + 1):
        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        learning_rate = args.learning_rate * 0.5 * (
            1 + math.cos(math.pi * (step - 1) / args.max_steps)
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_cuda_amp,
        ):
            _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("Loss was not calculated")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_interval == 0 or step == args.max_steps:
            losses = estimate_loss(
                model,
                train_data,
                val_data,
                args.batch_size,
                args.seq_len,
                device,
                args.eval_batches,
            )
            elapsed = time.time() - started_at
            print(
                f"step={step} train_loss={losses['train']:.4f} "
                f"val_loss={losses['val']:.4f} elapsed={elapsed:.1f}s"
            )
            checkpoint = {
                "model_config": model.config_dict(),
                "model_state_dict": model.state_dict(),
                "step": step,
                "train_loss": losses["train"],
                "val_loss": losses["val"],
            }
            temporary_path = args.output_dir / "checkpoint.tmp"
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(args.output_dir / "checkpoint.pt")


if __name__ == "__main__":
    main()
