"""
Adaptive Token Summarization module for MusiChain.

Implements content-aware attention weighting to compress a variable-length token
sequence into a fixed number of summary tokens (Section 3.3, Figure 4).

Two parallel branches:
    1. Attention branch: LayerNorm → Conv1D → GELU → Conv1D → Softmax
       Produces spatial attention weights W ∈ R^{k × n}.
    2. Feature branch: Conv1D → GELU
       Produces transformed features F_feat ∈ R^{n × d}.

Output: W^T @ F_feat ∈ R^{k × d}  (k summary tokens).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveTokenSummarizer(nn.Module):
    """Content-aware token summarization via dual-branch attention weighting.

    Given an input sequence of n tokens with dimension d, this module produces
    k summary tokens by learning soft attention maps over the input positions
    and applying them to transformed features.

    Args:
        in_channels (int): Token embedding dimension d.
        num_summary_tokens (int): Number of output summary tokens k.
        num_groups (int): Groups for grouped Conv1D (default: 1).
        dropout_rate (float): Dropout probability (default: 0.1).

    Shape:
        - Input:  (B, n, d)
        - Output: (B, k, d)

    Reference:
        Section 3.3 — "Token Summarization: We employ a content-aware attention
        mechanism with two parallel branches..."
    """

    def __init__(
        self,
        in_channels: int,
        num_summary_tokens: int,
        num_groups: int = 1,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_summary_tokens = num_summary_tokens

        # Normalization applied along the channel dimension
        self.norm = nn.LayerNorm(in_channels)

        # Attention branch: produces (B, k, n) attention weights
        self.attention_branch = nn.Sequential(
            nn.Conv1d(
                in_channels, in_channels,
                kernel_size=1, groups=num_groups, bias=False,
            ),
            nn.GELU(),
            nn.Conv1d(
                in_channels, num_summary_tokens,
                kernel_size=1, bias=False,
            ),
        )

        # Feature branch: produces (B, n, d) transformed features
        self.feature_branch = nn.Sequential(
            nn.Conv1d(
                in_channels, in_channels,
                kernel_size=1, groups=num_groups, bias=False,
            ),
            nn.GELU(),
        )

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tokens of shape (B, n, d).

        Returns:
            Summary tokens of shape (B, k, d).
        """
        # --- Attention branch ---
        # LayerNorm over channel dim, then transpose for Conv1D
        attn = self.norm(x)                          # (B, n, d)
        attn = attn.transpose(1, 2)                  # (B, d, n)
        attn = self.attention_branch(attn)            # (B, k, n)
        attn = F.softmax(attn, dim=-1)               # (B, k, n)

        # --- Feature branch ---
        feat = x.transpose(1, 2)                     # (B, d, n)
        feat = self.feature_branch(feat)              # (B, d, n)
        feat = feat.transpose(1, 2)                   # (B, n, d)

        # Weighted combination: W^T @ F_feat → (B, k, d)
        out = torch.einsum("bkn,bnd->bkd", attn, feat)
        out = self.dropout(out)
        return out
