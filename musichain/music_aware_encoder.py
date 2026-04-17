"""
Music-Aware Encoder (MAE) for MusiChain.

An L-layer Transformer encoder augmented with a learnable frequency-aware
attention bias B_freq ∈ R^{h × F × F} that is added to the raw attention
logits before softmax (Section 3.4).

Each layer consists of:
    1. Multi-Head Self-Attention with frequency bias + residual + LayerNorm
    2. Position-wise FFN (Linear → GELU → Dropout → Linear) + residual + LayerNorm
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _FreqBiasedAttention(nn.Module):
    """Multi-head self-attention with additive frequency bias.

    The frequency bias B_freq is a learnable tensor of shape (h, F, F) that
    captures pairwise frequency-bin interactions. It is broadcast across the
    batch dimension and added to the scaled dot-product logits.

    Args:
        d_model (int): Model dimension d.
        num_heads (int): Number of attention heads h.
        num_freq_bins (int): Sequence length F used to size the bias matrix.
        dropout (float): Attention dropout rate.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_freq_bins: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

        # Learnable frequency bias: (h, F, F)
        self.freq_bias = nn.Parameter(
            torch.zeros(num_heads, num_freq_bins, num_freq_bins)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)          # (3, B, h, N, d_k)
        q, k, v = qkv.unbind(0)                     # each (B, h, N, d_k)

        # Scaled dot-product + frequency bias
        attn_logits = (q @ k.transpose(-2, -1)) / self.scale  # (B, h, N, N)

        # Broadcast bias — if N differs from num_freq_bins (e.g. during
        # inference with different segment counts), slice or pad gracefully.
        bias = self.freq_bias[:, :N, :N]             # (h, N, N)
        attn_logits = attn_logits + bias.unsqueeze(0)

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = (attn_weights @ v).transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)


class _EncoderLayer(nn.Module):
    """Single MAE Transformer layer: MHSA(freq-bias) + FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        num_freq_bins: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = _FreqBiasedAttention(
            d_model, num_heads, num_freq_bins, dropout
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # MHSA + residual + LN
        x = self.norm1(x + self.self_attn(x))
        # FFN + residual + LN
        x = self.norm2(x + self.ffn(x))
        return x


class MusicAwareEncoder(nn.Module):
    """L-layer Transformer encoder with frequency-aware attention bias.

    Args:
        d_model (int): Token dimension d (default: 256).
        num_heads (int): Attention heads h (default: 8).
        num_layers (int): Number of encoder layers L (default: 4).
        dim_feedforward (int): FFN hidden dimension (default: 768).
        dropout (float): Dropout rate (default: 0.1).
        num_freq_bins (int): Size F for the frequency bias matrix (default: 32).

    Shape:
        - Input:  (B, r, d)   — r summary tokens from the read operation
        - Output: (B, r, d)

    Reference:
        Section 3.4 — "The Music-Aware Encoder is an L-layer Transformer with
        a learnable frequency bias B_freq ∈ R^{h×F×F} added to attention logits."
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 768,
        dropout: float = 0.1,
        num_freq_bins: int = 32,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            _EncoderLayer(d_model, num_heads, dim_feedforward, num_freq_bins, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
