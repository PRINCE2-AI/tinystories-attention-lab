from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .model import AttentionCache, ModelConfig, TinyStoriesLM


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cache_bytes(caches: list[AttentionCache]) -> int:
    total = 0
    for cache in caches:
        tensors = cache if isinstance(cache, tuple) else (cache,)
        total += sum(tensor.numel() * tensor.element_size() for tensor in tensors)
    return total


@torch.inference_mode()
def run_decode(
    model: TinyStoriesLM,
    prompt: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float | int]:
    def autocast_context():
        if amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=amp_dtype)

    synchronize(device)
    prefill_started = time.perf_counter()
    with autocast_context():
        logits, caches = model.forward_with_cache(prompt)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    synchronize(device)
    ttft_seconds = time.perf_counter() - prefill_started
    peak_cache_bytes = cache_bytes(caches)

    decode_started = time.perf_counter()
    for generated_count in range(1, max_new_tokens):
        position = prompt.size(1) + generated_count - 1
        with autocast_context():
            logits, caches = model.decode_step(next_token, position, caches)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        peak_cache_bytes = max(peak_cache_bytes, cache_bytes(caches))
    synchronize(device)
    decode_seconds = time.perf_counter() - decode_started
    return {
        "ttft_seconds": ttft_seconds,
        "decode_seconds": decode_seconds,
        "cache_bytes": peak_cache_bytes,
    }


def benchmark_batch_size(
    model: TinyStoriesLM,
    prompt: torch.Tensor,
    batch_size: int,
    max_new_tokens: int,
    warmup: int,
    repeats: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float | int | None]:
    batched_prompt = prompt.expand(batch_size, -1).contiguous()
    warmup_tokens = min(max_new_tokens, 8)
    for _ in range(warmup):
        run_decode(model, batched_prompt, warmup_tokens, device, amp_dtype)

    measurements = []
    peak_gpu_mb = []
    peak_gpu_increment_mb = []
    for _ in range(repeats):
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            baseline_bytes = torch.cuda.memory_allocated(device)
        else:
            baseline_bytes = 0

        result = run_decode(model, batched_prompt, max_new_tokens, device, amp_dtype)
        measurements.append(result)
        if device.type == "cuda":
            peak_bytes = torch.cuda.max_memory_allocated(device)
            peak_gpu_mb.append(peak_bytes / (1024 * 1024))
            peak_gpu_increment_mb.append((peak_bytes - baseline_bytes) / (1024 * 1024))

    mean_ttft = sum(item["ttft_seconds"] for item in measurements) / repeats
    mean_decode = sum(item["decode_seconds"] for item in measurements) / repeats
    measured_decode_tokens = batch_size * max(max_new_tokens - 1, 0)
    total_tokens_per_second = batch_size * max_new_tokens / (mean_ttft + mean_decode)
    return {
        "batch_size": batch_size,
        "ttft_ms": mean_ttft * 1000,
        "decode_tokens_per_second": (
            measured_decode_tokens / mean_decode if mean_decode > 0 else math.inf
        ),
        "end_to_end_tokens_per_second": total_tokens_per_second,
        "live_cache_bytes": max(int(item["cache_bytes"]) for item in measurements),
        "peak_gpu_allocated_mb": max(peak_gpu_mb) if peak_gpu_mb else None,
        "peak_gpu_increment_mb": (
            max(peak_gpu_increment_mb) if peak_gpu_increment_mb else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark cached autoregressive decoding for model checkpoints."
    )
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", default="Once upon a time, there was a little girl.")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16"), default="auto")
    args = parser.parse_args()
    if min(args.batch_sizes) < 1:
        parser.error("batch sizes must be positive")
    if args.max_new_tokens < 2 or args.repeats < 1 or args.warmup < 0:
        parser.error("max-new-tokens must be >= 2, repeats positive, warmup nonnegative")
    for checkpoint_path in args.checkpoints:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not args.tokenizer.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {args.tokenizer}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.precision == "fp16" and device.type != "cuda":
        parser.error("fp16 precision requires CUDA")
    amp_dtype = (
        torch.float16
        if device.type == "cuda" and args.precision in ("auto", "fp16")
        else None
    )
    precision = "fp16 autocast" if amp_dtype else "fp32"
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompt_ids = tokenizer.encode(args.prompt).ids
    if not prompt_ids:
        parser.error("prompt must encode to at least one token")

    all_results = []
    for checkpoint_path in args.checkpoints:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = ModelConfig(**checkpoint["model_config"])
        if len(prompt_ids) + args.max_new_tokens > config.seq_len:
            raise ValueError(
                f"Prompt plus generated tokens exceed seq_len={config.seq_len} "
                f"for {checkpoint_path}"
            )
        if config.vocab_size != tokenizer.get_vocab_size():
            raise ValueError(f"Tokenizer vocabulary mismatch: {checkpoint_path}")

        model = TinyStoriesLM(config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        results = []
        for batch_size in args.batch_sizes:
            prompt = torch.tensor(
                [prompt_ids], dtype=torch.long, device=device
            )
            result = benchmark_batch_size(
                model,
                prompt,
                batch_size,
                args.max_new_tokens,
                args.warmup,
                args.repeats,
                device,
                amp_dtype,
            )
            results.append(result)
        checkpoint_result = {
            "checkpoint": str(checkpoint_path),
            "architecture": config.architecture,
            "parameters": model.parameter_count(),
            "device": str(device),
            "precision": precision,
            "prompt_tokens": len(prompt_ids),
            "max_new_tokens": args.max_new_tokens,
            "results": results,
        }
        all_results.append(checkpoint_result)
        for result in results:
            cache_mib = result["live_cache_bytes"] / (1024 * 1024)
            print(
                f"{config.architecture} batch={result['batch_size']} "
                f"TTFT={result['ttft_ms']:.2f}ms "
                f"decode={result['decode_tokens_per_second']:.1f} tok/s "
                f"cache={cache_mib:.2f}MiB "
                f"peak_gpu={result['peak_gpu_allocated_mb']}"
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
