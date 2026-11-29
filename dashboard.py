from __future__ import annotations

import base64
import io
import json
import zipfile
from contextlib import nullcontext
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from tokenizers import Tokenizer

from src.tinyattn.model import ModelConfig, TinyStoriesLM


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results" / "experiment_results.json"
SCHEDULES = {
    "mha": ["mha"] * 4,
    "gqa": ["gqa"] * 4,
    "swa": ["swa"] * 4,
    "mla": ["mla"] * 4,
    "hybrid-interleaved": ["swa", "swa", "swa", "mha"],
    "hybrid-depth": ["swa", "swa", "mha", "mha"],
}
LAYER_LABELS = {
    "mha": ("Full MHA", "#76a8ff"),
    "gqa": ("Grouped KV", "#a88bff"),
    "swa": ("Sliding window", "#38d9bd"),
    "mla": ("Latent KV", "#ffb454"),
}


def build_architecture_svg(architecture: str) -> str:
    schedule = SCHEDULES[architecture]
    cards = []
    for index, kind in enumerate(schedule):
        x = 35 + index * 225
        label, color = LAYER_LABELS[kind]
        title = escape(f"Layer {index + 1} · {label}")
        if kind == "mla":
            detail = """
              <circle cx="45" cy="142" r="8" class="token"/>
              <circle cx="70" cy="142" r="8" class="token"/>
              <circle cx="95" cy="142" r="8" class="token"/>
              <path d="M45 154 L88 185 M70 154 L99 185 M95 154 L110 185" class="edge"/>
              <rect x="84" y="184" width="48" height="32" rx="8" class="latent"/>
              <text x="108" y="205" text-anchor="middle" class="small">latent z</text>
              <path d="M132 193 L158 174 M132 207 L158 226" class="edge flow"/>
              <rect x="151" y="158" width="34" height="28" rx="7" class="token"/>
              <rect x="151" y="214" width="34" height="28" rx="7" class="token"/>
              <text x="168" y="177" text-anchor="middle" class="small">K</text>
              <text x="168" y="233" text-anchor="middle" class="small">V</text>
            """
        elif kind == "gqa":
            detail = """
              <text x="100" y="122" text-anchor="middle" class="small">4 query heads</text>
              <circle cx="50" cy="148" r="7" class="token"/>
              <circle cx="82" cy="148" r="7" class="token"/>
              <circle cx="118" cy="148" r="7" class="token"/>
              <circle cx="150" cy="148" r="7" class="token"/>
              <path d="M50 156 L75 205 M82 156 L75 205 M118 156 L143 205 M150 156 L143 205" class="edge flow"/>
              <rect x="57" y="201" width="36" height="27" rx="7" class="latent"/>
              <rect x="125" y="201" width="36" height="27" rx="7" class="latent"/>
              <text x="75" y="219" text-anchor="middle" class="small">KV₁</text>
              <text x="143" y="219" text-anchor="middle" class="small">KV₂</text>
            """
        else:
            nodes = [(52, "t₁"), (91, "t₂"), (130, "t₃"), (169, "q")]
            node_markup = "".join(
                f'<circle cx="{cx}" cy="167" r="9" class="{"query" if label == "q" else "token"}"/>'
                f'<text x="{cx}" y="198" text-anchor="middle" class="small">{label}</text>'
                for cx, label in nodes
            )
            target_indices = (1, 2, 3) if kind == "swa" else (0, 1, 2, 3)
            lines = "".join(
                f'<path d="M169 156 Q{(169 + nodes[target][0]) // 2} 123 {nodes[target][0]} 156" class="edge {"flow" if kind == "swa" else ""}"/>'
                for target in target_indices
            )
            if kind == "swa":
                window = '<rect x="78" y="132" width="101" height="48" rx="12" class="window"/>'
                detail = (
                    window
                    + lines
                    + node_markup
                    + '<text x="128" y="229" text-anchor="middle" class="small">recent tokens only</text>'
                )
            else:
                detail = lines + node_markup
        cards.append(
            f"""
            <g transform="translate({x} 0)">
              <rect x="0" y="0" width="205" height="280" rx="18" class="card"/>
              <rect x="0" y="0" width="205" height="5" rx="3" fill="{color}"/>
              <text x="18" y="34" class="heading">{title}</text>
              {detail}
              <circle cx="18" cy="252" r="4" fill="{color}"/>
              <text x="30" y="256" class="small">{escape(kind.upper())} path</text>
            </g>
            """
        )

    return f"""
    <html>
      <head>
        <meta charset="utf-8">
        <style>
          * {{ box-sizing: border-box; }}
          body {{ margin: 0; background: #10182a; font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #eaf0ff; }}
          .wrap {{ padding: 18px; border: 1px solid #293854; border-radius: 18px; background: radial-gradient(circle at 50% 0%, #1b2c47, #111a2b 68%); }}
          .caption {{ color: #a7b8d5; font-size: 13px; margin: 0 0 12px 2px; }}
          svg {{ display: block; width: 100%; height: auto; }}
          .card {{ fill: #141f33; stroke: #314564; stroke-width: 1.2; }}
          .heading {{ fill: #f0f5ff; font-size: 14px; font-weight: 700; }}
          .small {{ fill: #b7c7df; font-size: 10px; }}
          .token {{ fill: #223b59; stroke: #76a8ff; stroke-width: 1.5; }}
          .query {{ fill: #38d9bd; stroke: #c3fff4; stroke-width: 1.4; }}
          .latent {{ fill: #17433e; stroke: #38d9bd; stroke-width: 1.5; }}
          .window {{ fill: #38d9bd; fill-opacity: .08; stroke: #38d9bd; stroke-dasharray: 4 5; }}
          .edge {{ fill: none; stroke: #76a8ff; stroke-width: 1.5; opacity: .8; }}
          .flow {{ stroke: #38d9bd; stroke-dasharray: 5 5; animation: dash 1.4s linear infinite; }}
          .traveler {{ fill: #fff; filter: drop-shadow(0 0 5px #38d9bd); }}
          @keyframes dash {{ to {{ stroke-dashoffset: -20; }} }}
          @media (prefers-reduced-motion: reduce) {{ .flow {{ animation: none; }} }}
        </style>
      </head>
      <body>
        <div class="wrap">
          <p class="caption">Token context flows through the selected four-layer schedule.</p>
          <svg viewBox="0 0 970 300" role="img" aria-label="{escape(architecture)} attention flow">
            <path d="M16 290 H954" stroke="#38d9bd" stroke-width="1" opacity=".35"/>
            <circle class="traveler" r="5" cy="290">
              <animate attributeName="cx" values="16;954;16" dur="7s" repeatCount="indefinite"/>
            </circle>
            {''.join(cards)}
          </svg>
        </div>
      </body>
    </html>
    """


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


@torch.inference_mode()
def generate_cached(
    model: TinyStoriesLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    prompt_ids = tokenizer.encode(prompt).ids
    if not prompt_ids:
        raise ValueError("Prompt must encode to at least one token")
    if len(prompt_ids) + max_new_tokens > model.config.seq_len:
        raise ValueError(
            f"Prompt plus generated tokens exceed context limit {model.config.seq_len}"
        )
    if tokenizer.get_vocab_size() != model.config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match the selected checkpoint")

    device = next(model.parameters()).device
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(2026)
    model.eval()
    with autocast_context(device):
        logits, caches = model.forward_with_cache(tokens)
    end_token = tokenizer.token_to_id("<|endoftext|>")

    for generated_index in range(max_new_tokens):
        next_logits = logits[:, -1, :] / temperature
        k = min(top_k, next_logits.size(-1))
        threshold = torch.topk(next_logits, k).values[:, -1]
        next_logits = next_logits.masked_fill(next_logits < threshold[:, None], float("-inf"))
        probabilities = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1, generator=generator)
        tokens = torch.cat((tokens, next_token), dim=1)
        if end_token is not None and next_token.item() == end_token:
            break
        if generated_index + 1 < max_new_tokens:
            position = len(prompt_ids) + generated_index
            with autocast_context(device):
                logits, caches = model.decode_step(next_token, position, caches)
    return tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True)


def main() -> None:
    st.set_page_config(page_title="TinyStories Attention Lab", page_icon="🧠", layout="wide")
    st.markdown(
        """
        <meta charset="utf-8">
        <style>
          .stApp { background: linear-gradient(145deg, #0d1423 0%, #111d31 55%, #10182a 100%); color: #eef4ff; }
          [data-testid="stHeader"] { background: rgba(13,20,35,.75); }
          [data-testid="stSidebar"] { background: #101a2b; }
          .hero { padding: 1.25rem 1.5rem; border: 1px solid #2e4566; border-radius: 18px; background: linear-gradient(110deg, #1a2c46, #17243a 70%, #193c43); margin-bottom: 1rem; }
          .hero h1 { margin: 0; font-size: 2rem; color: #f2f7ff; }
          .hero p { margin: .45rem 0 0; color: #b6c7df; }
          div[data-testid="stMetric"] { background: #152238; border: 1px solid #2b405e; padding: 14px; border-radius: 14px; }
          .note { color: #aabbd3; font-size: .9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    architectures = results["architectures"]
    by_id = {item["id"]: item for item in architectures}

    st.markdown(
        """
        <div class="hero">
          <h1>TinyStories Attention Lab</h1>
          <p>Explore six attention designs, compare measured T4 results, and animate how context flows.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    labels = {item["id"]: item["name"] for item in architectures}
    selected_id = st.sidebar.selectbox(
        "Architecture", list(labels), format_func=lambda value: labels[value]
    )
    if selected_id is None:
        st.stop()
    generation_length = st.sidebar.selectbox("Benchmark context", [64, 220], index=1)
    batch_options = [1, 8, 32] if generation_length == 64 else [1, 8]
    batch_size = st.sidebar.selectbox("Batch size", batch_options, index=1 if 8 in batch_options else 0)
    st.sidebar.caption("Measurements are from the recorded Kaggle T4 runs.")

    selected = by_id[selected_id]
    selected_benchmark = next(
        row
        for row in results["benchmarks"]
        if row["architecture"] == selected_id
        and row["generated_tokens"] == generation_length
        and row["batch_size"] == batch_size
    )

    metric_cols = st.columns(5)
    metric_cols[0].metric(
        "Validation loss",
        f"{selected['validation_mean']:.4f}",
        f"± {selected['validation_std']:.4f} across 3 seeds",
    )
    metric_cols[1].metric("Parameters", f"{selected['parameters']:,}")
    metric_cols[2].metric(
        "Decode throughput", f"{selected_benchmark['decode_tokens_per_second']:,.0f} tok/s"
    )
    metric_cols[3].metric(
        "Live cache",
        f"{selected_benchmark['cache_bytes'] / (1024 * 1024):.2f} MiB",
    )
    metric_cols[4].metric("TTFT", f"{selected_benchmark['ttft_ms']:.2f} ms")

    st.subheader(f"{labels[selected_id]}: measured attention flow")
    diagram = base64.b64encode(
        build_architecture_svg(selected_id).encode("utf-8")
    ).decode("ascii")
    st.iframe(
        f"data:text/html;charset=utf-8;base64,{diagram}",
        height=335,
        width="stretch",
        alt=f"Animated {labels[selected_id]} attention flow",
    )
    st.caption(selected["description"])

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Validation loss · lower is better")
        loss_frame = pd.DataFrame(
            {
                item["name"]: [item["validation_mean"]]
                for item in architectures
            },
            index=["mean over 3 seeds"],
        )
        st.bar_chart(loss_frame.T, height=280)
    with chart_right:
        st.subheader(
            f"Cached decode · batch {batch_size}, {generation_length} generated tokens"
        )
        compare_rows = [
            row
            for row in results["benchmarks"]
            if row["generated_tokens"] == generation_length
            and row["batch_size"] == batch_size
        ]
        throughput_frame = pd.DataFrame(
            {
                labels[row["architecture"]]: [row["decode_tokens_per_second"]]
                for row in compare_rows
            },
            index=["tokens/sec"],
        )
        st.bar_chart(throughput_frame.T, height=280)

    with st.expander("Cache and GPU memory comparison"):
        cache_frame = pd.DataFrame(
            {
                labels[row["architecture"]]: [
                    row["cache_bytes"] / (1024 * 1024),
                    row["peak_gpu_mib"],
                ]
                for row in compare_rows
            },
            index=["Live cache (MiB)", "Peak GPU allocation (MiB)"],
        )
        st.bar_chart(cache_frame.T, height=280)
        st.caption(
            "Live cache is stored K/V or latent-cache payload. Peak GPU allocation also "
            "includes weights and temporary activations."
        )

    st.divider()
    st.subheader("Generate a story with a trained checkpoint")
    st.write(
        "Upload the experiment ZIP downloaded from Kaggle. It contains checkpoints "
        "and the tokenizer; the full training dataset is not needed."
    )
    archive_upload = st.file_uploader(
        "Experiment checkpoint ZIP", type=["zip"], key="checkpoint-archive"
    )
    if archive_upload is None:
        st.info("The comparison charts and animated diagram work without uploading checkpoints.")
        return

    archive_bytes = archive_upload.getvalue()
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            members = archive.namelist()
            checkpoint_paths = sorted(
                name for name in members if name.endswith("/checkpoint.pt")
            )
            tokenizer_paths = [name for name in members if name.endswith("/tokenizer.json")]
            if not checkpoint_paths:
                st.error("ZIP does not contain any runs/*/checkpoint.pt files.")
                return
            if not tokenizer_paths:
                st.error("ZIP does not contain data/tinystories/tokenizer.json.")
                return
            chosen_checkpoint = st.selectbox("Checkpoint to generate with", checkpoint_paths)
            chosen_tokenizer = tokenizer_paths[0]
            prompt = st.text_input("Story prompt", "Once upon a time, there was a little girl.")
            generation_cols = st.columns(2)
            max_new_tokens = generation_cols[0].slider("New tokens", 16, 180, 80, 8)
            temperature = generation_cols[1].slider("Temperature", 0.2, 1.4, 0.8, 0.1)
            top_k = st.slider("Top-k", 1, 100, 40)
            generate_clicked = st.button("Generate cached story", type="primary")
            if generate_clicked:
                checkpoint = torch.load(
                    io.BytesIO(archive.read(chosen_checkpoint)),
                    map_location="cpu",
                    weights_only=True,
                )
                config = ModelConfig(**checkpoint["model_config"])
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = TinyStoriesLM(config).to(device)
                model.load_state_dict(checkpoint["model_state_dict"])
                tokenizer = Tokenizer.from_str(
                    archive.read(chosen_tokenizer).decode("utf-8")
                )
                with st.spinner(f"Generating on {device}..."):
                    try:
                        story = generate_cached(
                            model,
                            tokenizer,
                            prompt,
                            max_new_tokens,
                            temperature,
                            top_k,
                        )
                    except ValueError as exc:
                        st.error(str(exc))
                        return
                st.markdown("#### Generated story")
                st.write(story)
    except zipfile.BadZipFile:
        st.error("That file is not a valid ZIP archive.")


if __name__ == "__main__":
    main()
