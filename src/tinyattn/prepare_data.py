from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Iterator, Mapping

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def iter_text(dataset: Iterable[Mapping[str, object]]) -> Iterator[str]:
    for row in dataset:
        text = row.get("text")
        if isinstance(text, str) and text.strip():
            yield text


def write_tokens(
    dataset: Iterable[Mapping[str, object]],
    tokenizer: Tokenizer,
    output_path: Path,
) -> int:
    total_tokens = 0
    end_of_text_id = tokenizer.token_to_id("<|endoftext|>")
    if end_of_text_id is None:
        raise ValueError("Tokenizer is missing the <|endoftext|> token")
    with output_path.open("wb") as file:
        for text in iter_text(dataset):
            ids = tokenizer.encode(text).ids
            ids.append(end_of_text_id)
            array = np.asarray(ids, dtype=np.uint16)
            file.write(array.tobytes())
            total_tokens += len(array)
    return total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TinyStories BPE data.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/tinystories"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()
    if args.vocab_size < 256 or args.vocab_size > np.iinfo(np.uint16).max:
        parser.error("--vocab-size must be between 256 and 65535")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("roneneldan/TinyStories")
    if "train" not in dataset or "validation" not in dataset:
        raise ValueError("Expected TinyStories to provide train and validation splits")

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["<|unk|>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(iter_text(dataset["train"]), trainer=trainer)
    tokenizer.save(str(args.output_dir / "tokenizer.json"))

    train_tokens = write_tokens(
        dataset["train"], tokenizer, args.output_dir / "train.bin"
    )
    val_tokens = write_tokens(
        dataset["validation"], tokenizer, args.output_dir / "val.bin"
    )
    metadata = {
        "dataset": "roneneldan/TinyStories",
        "vocab_size": tokenizer.get_vocab_size(),
        "dtype": "uint16",
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
