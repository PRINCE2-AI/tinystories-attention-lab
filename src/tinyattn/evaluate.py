from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .model import ModelConfig, TinyStoriesLM


def fixed_starts(
    data_length: int,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    seed: int,
) -> torch.Tensor:
    if data_length <= seq_len:
        raise ValueError(f"Dataset needs more than {seq_len} tokens")
    if min(batch_size, n_batches) < 1:
        raise ValueError("batch_size and n_batches must be positive")
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        data_length - seq_len,
        (n_batches, batch_size),
        generator=generator,
    )


def evaluate_checkpoint(
    checkpoint_path: Path,
    data: np.memmap,
    starts: torch.Tensor,
    device: torch.device,
    expected_vocab_size: int,
) -> dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    if config.vocab_size != expected_vocab_size:
        raise ValueError(f"Checkpoint vocabulary does not match prepared data: {checkpoint_path}")
    model = TinyStoriesLM(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_loss = 0.0
    with torch.inference_mode():
        for batch_starts in starts:
            x = torch.stack(
                [
                    torch.from_numpy(
                        data[start.item() : start.item() + config.seq_len].astype(np.int64)
                    )
                    for start in batch_starts
                ]
            )
            y = torch.stack(
                [
                    torch.from_numpy(
                        data[
                            start.item() + 1 : start.item() + config.seq_len + 1
                        ].astype(np.int64)
                    )
                    for start in batch_starts
                ]
            )
            _, loss = model(x.to(device), y.to(device))
            if loss is None:
                raise RuntimeError(f"Model returned no loss: {checkpoint_path}")
            total_loss += loss.item()

    mean_loss = total_loss / starts.size(0)
    return {
        "checkpoint": str(checkpoint_path),
        "architecture": config.architecture,
        "parameters": model.parameter_count(),
        "eval_batches": starts.size(0),
        "eval_batch_size": starts.size(1),
        "eval_seq_len": config.seq_len,
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoints on identical deterministic validation windows."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/tinystories"))
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--eval-batches", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.eval_batches < 1 or args.batch_size < 1:
        parser.error("--eval-batches and --batch-size must be positive")
    for path in args.checkpoints:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

    metadata = json.loads(
        (args.data_dir / "metadata.json").read_text(encoding="utf-8")
    )
    if int(metadata["vocab_size"]) < 2:
        raise ValueError("Invalid vocabulary size in data metadata")
    val_data = np.memmap(
        args.data_dir / "val.bin",
        dtype=np.dtype(metadata.get("dtype", "uint16")),
        mode="r",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    first_checkpoint = torch.load(
        args.checkpoints[0], map_location="cpu", weights_only=True
    )
    seq_len = int(first_checkpoint["model_config"]["seq_len"])
    if int(first_checkpoint["model_config"]["vocab_size"]) != int(
        metadata["vocab_size"]
    ):
        raise ValueError("Checkpoint vocabulary does not match prepared data")
    starts = fixed_starts(
        len(val_data),
        seq_len,
        args.batch_size,
        args.eval_batches,
        args.seed,
    )

    results = []
    for checkpoint_path in args.checkpoints:
        result = evaluate_checkpoint(
            checkpoint_path,
            val_data,
            starts,
            device,
            int(metadata["vocab_size"]),
        )
        if result["eval_seq_len"] != seq_len:
            raise ValueError("All checkpoints must use the same evaluation sequence length")
        print(
            f"{result['architecture']}: loss={result['loss']:.4f} "
            f"perplexity={result['perplexity']:.2f} "
            f"parameters={result['parameters']:,}"
        )
        results.append(result)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
