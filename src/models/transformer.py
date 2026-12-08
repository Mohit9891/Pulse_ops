"""Custom Transformer Encoder for log-event sequences (Phase 2).

Hand-implemented components (no nn.Transformer*, no pretrained weights):

    MultiHeadSelfAttention   manual Q/K/V, scaled dot-product, padding mask
    EncoderBlock             attention -> residual -> LayerNorm
                             FFN       -> residual -> LayerNorm   (post-norm)
    PulseOpsTransformer      embedding + learned positional + N blocks + LM head

Mask convention: ``mask`` is [batch, seq_len], 1 = real event, 0 = padding.
Padding positions never receive attention (keys are masked) and are excluded
from pooled representations. Loss masking is the training layer's job (Phase 3).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention over event positions."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x    : [B, L, D]
        mask : [B, L] with 1 = real position, 0 = padding
        out  : [B, L, D]
        """
        batch, seq_len, _ = x.shape
        q = self._split_heads(self.q_proj(x))   # [B, H, L, d]
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, L]

        key_mask = mask[:, None, None, :].bool()          # [B,1,1,L] -> keys
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        context = torch.matmul(attn, v)                   # [B, H, L, d]
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, self.embed_dim)
        return self.out_proj(context)


class EncoderBlock(nn.Module):
    """Post-norm encoder block: Attention -> Add+LN -> FFN -> Add+LN."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.drop(self.attn(x, mask)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class PulseOpsTransformer(nn.Module):
    """Compact encoder for masked-event prediction on event-id sequences."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_dim: int = 256,
        max_seq_len: int = 16,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        self.event_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)
        self.embed_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [EncoderBlock(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def encode(self, event_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return contextual hidden states [B, L, D]."""
        batch, seq_len = event_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")

        positions = torch.arange(seq_len, device=event_ids.device).unsqueeze(0).expand(batch, -1)
        x = self.event_embed(event_ids) + self.pos_embed(positions)
        x = self.embed_drop(x)
        for block in self.blocks:
            x = block(x, mask)
        return self.final_norm(x)

    def forward(self, event_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Masked-LM logits: [B, L, vocab_size]."""
        return self.lm_head(self.encode(event_ids, mask))

    def pooled(self, event_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Masked mean pooling over real positions: [B, D]."""
        hidden = self.encode(event_ids, mask)
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * weights).sum(dim=1)
        counts = weights.sum(dim=1).clamp(min=1.0)
        return summed / counts

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
