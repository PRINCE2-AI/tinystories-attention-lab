from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, cast

import torch
from torch import nn
from torch.nn import functional as F


Architecture = Literal[
    "mha",
    "gqa",
    "mla",
    "swa",
    "hybrid-interleaved",
    "hybrid-depth",
]
AttentionCache = tuple[torch.Tensor, torch.Tensor] | torch.Tensor


@dataclass
class ModelConfig:
    vocab_size: int
    seq_len: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    architecture: Architecture = "mha"
    window_size: int = 128
    mla_latent_dim: int = 128
    dropout: float = 0.0

    def validate(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if min(self.seq_len, self.d_model, self.n_layers, self.n_heads) < 1:
            raise ValueError("seq_len, d_model, n_layers, and n_heads must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.n_kv_heads < 1:
            raise ValueError("n_kv_heads must be positive")
        if self.window_size < 1 or self.mla_latent_dim < 1:
            raise ValueError("window_size and mla_latent_dim must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.architecture not in (
            "mha",
            "gqa",
            "mla",
            "swa",
            "hybrid-interleaved",
            "hybrid-depth",
        ):
            raise ValueError(f"Unknown architecture: {self.architecture}")
        if self.architecture == "gqa" and self.n_kv_heads == self.n_heads:
            raise ValueError("GQA requires n_kv_heads < n_heads")


class CausalAttention(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        kind: Literal["mha", "gqa", "swa"],
    ) -> None:
        super().__init__()
        head_dim = config.d_model // config.n_heads
        kv_heads = (
            config.n_heads if kind in ("mha", "swa") else config.n_kv_heads
        )
        if kind == "gqa" and kv_heads == config.n_heads:
            raise ValueError("GQA requires n_kv_heads < n_heads")

        self.n_heads = config.n_heads
        self.n_kv_heads = kv_heads
        self.head_dim = head_dim
        self.window_size = config.window_size
        self.kind = kind
        self.q_proj = nn.Linear(config.d_model, config.n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_cache(x)
        return output

    def forward_with_cache(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cache_k, cache_v = k, v

        if self.n_kv_heads != self.n_heads:
            repeats = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        mask = None
        is_causal = self.kind != "swa"
        if self.kind == "swa":
            positions = torch.arange(length, device=x.device)
            distance = positions[:, None] - positions[None, :]
            mask = (distance >= 0) & (distance < self.window_size)

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        if self.kind == "swa":
            cache_k = cache_k[:, :, -self.window_size :, :]
            cache_v = cache_v[:, :, -self.window_size :, :]
        return self.out_proj(output), (cache_k, cache_v)

    def forward_cached(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, length, _ = x.shape
        if length != 1:
            raise ValueError("Cached attention expects exactly one input token")
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cache_k, cache_v = cache
        k = torch.cat((cache_k, k), dim=2)
        v = torch.cat((cache_v, v), dim=2)
        if self.kind == "swa":
            k = k[:, :, -self.window_size :, :]
            v = v[:, :, -self.window_size :, :]
        next_cache = (k, v)

        if self.n_kv_heads != self.n_heads:
            repeats = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=False,
        )
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.out_proj(output), next_cache


class LatentCompressedAttention(nn.Module):
    """Educational MLA-style attention using a shared low-rank KV latent."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        head_dim = config.d_model // config.n_heads
        self.n_heads = config.n_heads
        self.head_dim = head_dim
        self.latent_dim = config.mla_latent_dim
        self.q_proj = nn.Linear(config.d_model, config.n_heads * head_dim, bias=False)
        self.kv_down = nn.Linear(config.d_model, self.latent_dim, bias=False)
        self.k_up = nn.Linear(self.latent_dim, config.n_heads * head_dim, bias=False)
        self.v_up = nn.Linear(self.latent_dim, config.n_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_cache(x)
        return output

    def forward_with_cache(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        latent = self.kv_down(x)
        k = self.k_up(latent).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(latent).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.out_proj(output), latent

    def forward_cached(
        self,
        x: torch.Tensor,
        cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        if length != 1:
            raise ValueError("Cached attention expects exactly one input token")
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        latent = torch.cat((cache, self.kv_down(x)), dim=1)
        k = self.k_up(latent).view(batch, -1, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(latent).view(batch, -1, self.n_heads, self.head_dim).transpose(1, 2)
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=False,
        )
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.out_proj(output), latent


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = 4 * config.d_model
        self.layers = nn.Sequential(
            nn.Linear(config.d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, attention_kind: str) -> None:
        super().__init__()
        self.attention: CausalAttention | LatentCompressedAttention
        if attention_kind == "mla":
            self.attention = LatentCompressedAttention(config)
        else:
            self.attention = CausalAttention(config, attention_kind)  # type: ignore[arg-type]
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))

    def forward_with_cache(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, AttentionCache]:
        attention_output, cache = self.attention.forward_with_cache(self.norm1(x))
        x = x + attention_output
        return x + self.feed_forward(self.norm2(x)), cache

    def forward_cached(
        self, x: torch.Tensor, cache: AttentionCache
    ) -> tuple[torch.Tensor, AttentionCache]:
        if isinstance(self.attention, LatentCompressedAttention):
            if not isinstance(cache, torch.Tensor):
                raise TypeError("MLA cache must be a tensor")
            attention_output, next_cache = self.attention.forward_cached(
                self.norm1(x), cache
            )
        else:
            if isinstance(cache, torch.Tensor):
                raise TypeError("MHA/GQA/SWA cache must contain key and value tensors")
            attention_output, next_cache = self.attention.forward_cached(
                self.norm1(x), cache
            )
        x = x + attention_output
        return x + self.feed_forward(self.norm2(x)), next_cache


def attention_schedule(config: ModelConfig) -> list[str]:
    if config.architecture in ("mha", "gqa", "mla", "swa"):
        return [config.architecture] * config.n_layers
    if config.architecture == "hybrid-interleaved":
        pattern = ("swa", "swa", "swa", "mha")
        return [pattern[index % len(pattern)] for index in range(config.n_layers)]
    if config.architecture == "hybrid-depth":
        local_layers = max(1, (2 * config.n_layers) // 3)
        return ["swa"] * local_layers + ["mha"] * (config.n_layers - local_layers)
    raise ValueError(f"Unknown architecture: {config.architecture}")


class TinyStoriesLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.seq_len, config.d_model)
        schedule = attention_schedule(config)
        self.blocks: nn.ModuleList = nn.ModuleList(
            TransformerBlock(config, kind) for kind in schedule
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.dropout = nn.Dropout(config.dropout)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, sequence]")
        if tokens.size(1) > self.config.seq_len:
            raise ValueError(
                f"Input length {tokens.size(1)} exceeds configured seq_len "
                f"{self.config.seq_len}"
            )
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.dropout(self.token_embedding(tokens) + self.position_embedding(positions))
        for block in self.blocks:
            x = cast(TransformerBlock, block)(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    def forward_with_cache(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, list[AttentionCache]]:
        if tokens.ndim != 2 or tokens.size(1) < 1:
            raise ValueError("tokens must have shape [batch, non-empty sequence]")
        if tokens.size(1) > self.config.seq_len:
            raise ValueError(
                f"Input length {tokens.size(1)} exceeds configured seq_len "
                f"{self.config.seq_len}"
            )
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.dropout(self.token_embedding(tokens) + self.position_embedding(positions))
        caches = []
        for block in self.blocks:
            x, cache = cast(TransformerBlock, block).forward_with_cache(x)
            caches.append(cache)
        logits = self.lm_head(self.final_norm(x))
        return logits, caches

    def decode_step(
        self,
        token: torch.Tensor,
        position: int,
        caches: list[AttentionCache],
    ) -> tuple[torch.Tensor, list[AttentionCache]]:
        if token.ndim != 2 or token.size(1) != 1:
            raise ValueError("token must have shape [batch, 1]")
        if not 0 <= position < self.config.seq_len:
            raise ValueError("position must be within the configured seq_len")
        if len(caches) != len(self.blocks):
            raise ValueError("One attention cache is required for each transformer block")
        positions = torch.tensor([position], device=token.device)
        x = self.dropout(self.token_embedding(token) + self.position_embedding(positions))
        next_caches = []
        for block, cache in zip(self.blocks, caches):
            x, next_cache = cast(TransformerBlock, block).forward_cached(x, cache)
            next_caches.append(next_cache)
        logits = self.lm_head(self.final_norm(x))
        return logits, next_caches

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict[str, object]:
        return asdict(self.config)
