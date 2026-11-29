# TinyStories Attention Lab

A small, reproducible PyTorch research starter for comparing causal MHA, GQA,
latent-compressed attention (MLA-style), sliding-window attention (SWA), and two
hybrid layer schedules on TinyStories.

This is an educational implementation, not a byte-for-byte reproduction of
DeepSeek MLA. In particular, it does not implement MLA's decoupled rotary
position embeddings or an inference KV cache. The current generator recomputes
the full context at each step, so its speed is not a KV-cache benchmark.

## What is included

- BPE tokenizer training and TinyStories `.bin` data preparation
- Configurable decoder-only Transformer with six attention layouts
- Single-GPU/CPU training with validation loss and checkpoint saving
- Checkpoint-based text generation
- Small CPU-friendly tests for output shapes and causal behavior

## Setup

Python 3.10+ is recommended. Install PyTorch using the command appropriate for
your operating system and CUDA version, then install the remaining packages:

```bash
pip install -r requirements.txt
```

## Prepare TinyStories

This downloads the public `roneneldan/TinyStories` dataset, trains a 4096-token
BPE tokenizer on the training split, and writes `train.bin`, `val.bin`,
`tokenizer.json`, and metadata to `data/tinystories/`.

```bash
python -m src.tinyattn.prepare_data --output-dir data/tinystories --vocab-size 4096
```

The download and tokenizer preparation can be done without a GPU. It requires
internet access and enough local disk space for the dataset and tokenized files.

## Train

Start with a short smoke run before spending GPU quota:

```bash
python -m src.tinyattn.train --data-dir data/tinystories --architecture mha --max-steps 20 --eval-interval 10 --batch-size 2 --seq-len 128 --output-dir runs/mha-smoke
```

Then increase training time and model size as resources permit:

```bash
python -m src.tinyattn.train --data-dir data/tinystories --architecture mha --max-steps 5000 --eval-interval 250 --batch-size 16 --seq-len 512 --output-dir runs/mha
```

Available `--architecture` values:

- `mha`: full multi-head attention
- `gqa`: grouped-query attention; set `--n-kv-heads` below `--n-heads`
- `mla`: low-rank compressed key/value representation
- `swa`: causal sliding window; set `--window-size`
- `hybrid-interleaved`: repeating SWA, SWA, SWA, MHA schedule
- `hybrid-depth`: SWA in the first two thirds of layers, MHA in the final third

The default model is intentionally small for smoke testing. For comparisons,
keep tokenizer, data split, parameter budget, token budget, optimizer, and
evaluation procedure consistent. Different attention variants have different
parameter counts; the CLI prints the actual count rather than claiming they
are automatically parameter-matched.

### Kaggle notes

Select a GPU accelerator and check the actual device in the notebook before
training. Two T4 GPUs do **not** act like one GPU with 32 GB of VRAM: each T4
has its own memory. This starter trains on one device and does not yet enable
DDP. Mixed precision is selected automatically when running on a supported
CUDA device. Save checkpoints to Kaggle's persistent output or another
user-controlled location before a session ends.

## Generate

```bash
python -m src.tinyattn.generate --checkpoint runs/mha/checkpoint.pt --tokenizer data/tinystories/tokenizer.json --prompt "Once upon a time" --max-new-tokens 120
```

The simple generator above recomputes the full context at every step. For cached
autoregressive decoding, use the benchmark entry point below; it reports TTFT,
decode throughput, live cache tensor size, and peak GPU allocation. MLA-style
attention stores the low-rank latent cache and reconstructs its K/V projections
for attention; this is an educational approximation, not DeepSeek MLA.

```bash
python -m src.tinyattn.benchmark --tokenizer data/tinystories/tokenizer.json --checkpoints runs/mha-baseline/checkpoint.pt runs/gqa/checkpoint.pt runs/swa-pure/checkpoint.pt runs/mla/checkpoint.pt runs/hybrid-interleaved/checkpoint.pt runs/hybrid-depth/checkpoint.pt --prompt "Once upon a time, there was a little girl." --batch-sizes 1 8 32 --max-new-tokens 64 --warmup 2 --repeats 3
```

The benchmark uses FP16 autocast on CUDA by default and FP32 on CPU. Compare
models on the same device, precision, prompt, batch sizes, and generation
length. `live_cache_bytes` is the payload size of cache tensors; it is not the
same as peak GPU allocation, which also includes model weights and temporary
activations.

## Compare checkpoints on identical validation windows

Training-time validation loss uses freshly sampled batches. For a more
reproducible comparison, evaluate all checkpoints on the same deterministic
validation windows:

```bash
python -m src.tinyattn.evaluate --data-dir /kaggle/working/data/tinystories --checkpoints /kaggle/working/runs/mha-baseline/checkpoint.pt /kaggle/working/runs/gqa/checkpoint.pt /kaggle/working/runs/swa-pure/checkpoint.pt /kaggle/working/runs/mla/checkpoint.pt /kaggle/working/runs/hybrid-interleaved/checkpoint.pt /kaggle/working/runs/hybrid-depth/checkpoint.pt --eval-batches 100 --batch-size 8
```

The script reports loss and perplexity using the same validation examples for
each checkpoint. This is still a single-seed comparison, not a statistical
claim. It does not measure KV-cache memory or cached decoding latency.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Research limitations / next steps

This is a working starting point, not a completed research paper or a claim
that a particular run fits a fixed Kaggle quota. Dataset token counts, runtime,
and achievable batch size depend on tokenizer, hardware, kernels, and settings.
Record those settings and measure them on the target accelerator.

To support a fair systems study, follow up with parameter-matched configurations,
multiple seeds, cached decoding, synchronized warm-up/measurement, peak-memory
tracking, and quality evaluation on held-out prompts. Consider a UI only after
the experiment and benchmark results are stable.
