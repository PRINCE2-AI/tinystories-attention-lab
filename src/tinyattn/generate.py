from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .model import ModelConfig, TinyStoriesLM


@torch.no_grad()
def generate(
    model: TinyStoriesLM,
    tokens: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> torch.Tensor:
    model.eval()
    for _ in range(max_new_tokens):
        context = tokens[:, -model.config.seq_len :]
        logits, _ = model(context)
        next_logits = logits[:, -1, :] / temperature
        if top_k is not None:
            threshold = torch.topk(next_logits, min(top_k, next_logits.size(-1))).values[:, -1]
            next_logits = next_logits.masked_fill(
                next_logits < threshold[:, None], float("-inf")
            )
        probabilities = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TinyStories text.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature <= 0 or args.top_k < 1:
        parser.error("max-new-tokens, temperature, and top-k must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    model = TinyStoriesLM(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    encoded = tokenizer.encode(args.prompt).ids
    if not encoded:
        raise ValueError("The prompt produced no tokens")
    tokens = torch.tensor([encoded], dtype=torch.long, device=device)
    result = generate(
        model,
        tokens,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
    )
    print(tokenizer.decode(result[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
