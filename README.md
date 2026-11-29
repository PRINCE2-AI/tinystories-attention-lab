# TinyStories Attention Lab

A small, reproducible PyTorch research starter for comparing causal MHA, GQA,
latent-compressed attention (MLA-style), sliding-window attention (SWA), and two
hybrid layer schedules on TinyStories.

This is an educational implementation, not a byte-for-byte reproduction of
DeepSeek MLA. In particular, it does not implement MLA's decoupled rotary
position embeddings. The simple generator recomputes the full context at every
step; the benchmark command uses a separate incremental KV-cache decode path.

## What is included

- BPE tokenizer training and TinyStories `.bin` data preparation
- Configurable decoder-only Transformer with six attention layouts
- Single-GPU/CPU training with validation loss and checkpoint saving
- Checkpoint-based text generation
- Incremental cached decoding with TTFT, throughput, cache-size, and GPU-memory measurements
- Interactive Streamlit dashboard with architecture animation and benchmark charts
- Small CPU-friendly tests for output shapes and causal behavior

![Attention architecture overview](docs/attention-architectures.svg)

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
each checkpoint. To compare seeds, pass every seed checkpoint and aggregate
the results separately; the script does not perform statistical analysis.

## Preliminary Kaggle T4 results

These are a small-scale comparison, not a general claim. Each model used
`d_model=128`, 4 layers, 4 query heads, context 256, batch size 8, and 5,000
training steps. Validation uses the same 100 windows for every checkpoint;
loss is mean ± sample standard deviation over three training seeds
(`1337`, `2027`, `2028`).

| Architecture | Validation loss | Parameters |
|---|---:|---:|
| MHA | 3.2283 ± 0.0116 | 1,348,352 |
| GQA | 3.2308 ± 0.0139 | 1,282,816 |
| SWA | 3.2222 ± 0.0097 | 1,348,352 |
| MLA-style | 3.1920 ± 0.0014 | 1,315,584 |
| Hybrid interleaved | 3.2234 ± 0.0092 | 1,348,352 |
| Hybrid depth | 3.2244 ± 0.0113 | 1,348,352 |

Cached decoding was measured on one checkpoint per architecture (seed `1337`)
with FP16 autocast, an 11-token prompt, 220 generated tokens, and three timing
repeats. The following table reports batch size 8:

| Architecture | TTFT (ms) | Decode tokens/sec | Live cache (MiB) | Peak GPU allocation (MiB) |
|---|---:|---:|---:|---:|
| MHA | 2.41 | 3,070 | 3.59 | 22.58 |
| GQA | 3.07 | 2,799 | 1.80 | 18.74 |
| SWA | 3.28 | 3,025 | 2.00 | 19.44 |
| MLA-style | 2.67 | 2,853 | 0.90 | 17.07 |
| Hybrid interleaved | 3.14 | 2,993 | 2.40 | 20.22 |
| Hybrid depth | 2.84 | 2,987 | 2.80 | 21.01 |

In this run, MLA-style had the lowest validation loss and smallest live cache,
but did not have the highest decode throughput. Results depend on this small
model, sequence length, kernels, and benchmark settings; repeat measurements on
the target hardware before making broader claims.

## Interactive dashboard

Run the app locally:

```bash
streamlit run dashboard.py
```

The dashboard visualizes the recorded results and animated attention flow.
To prepare the checkpoint ZIP in Kaggle, first pull the latest project update
and run:

```python
!git -C /kaggle/working/project pull origin master
%cd /kaggle/working/project
!python -m src.tinyattn.package_results
from IPython.display import FileLink, display
display(FileLink("/kaggle/working/tinystories-experiment-checkpoints.zip"))
```

Download that ZIP, run the app locally, and upload it in the dashboard to enable
interactive cached story generation. The ZIP contains model checkpoints and
the tokenizer, not the large training binaries.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Research limitations / next steps

This is a working starting point, not a completed research paper or a claim
that a particular run fits a fixed Kaggle quota. Dataset token counts, runtime,
and achievable batch size depend on tokenizer, hardware, kernels, and settings.
Record those settings and measure them on the target accelerator.

To strengthen the study, follow up with parameter-matched configurations,
evaluation over more of the validation split, confidence intervals, and
held-out story-quality evaluation. Consider a UI only after the experiment and
benchmark results are stable.
