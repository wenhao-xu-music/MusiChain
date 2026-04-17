"""
Temporal Memory Fusion (TMF) module for MusiChain.

Fuses information from three adjacent chained-memory blocks via multi-head
cross-attention (Section 3.2, Figure 3).

Given the current block M^t and its cyclic neighbors M^{t-1}, M^{t+1}:
    1. Concatenate: S^t = [M^{t-1}; M^t; M^{t+1}] ∈ R^{3m × d}
    2. Cross-attention: F^t = MHA(Q=M^t, K=S^t, V=S^t)
    3. Residual + LayerNorm: F^t = LN(M^t + F^t)
"""

import torch
import torch.nn as nn


class TemporalMemoryFusion(nn.Module):
    """Multi-head cross-attention fusion of adjacent memory blocks.

    Args:
        d_model (int): Token embedding dimension d.
        num_heads (int): Number of attention heads h.
        dropout (float): Dropout probability (default: 0.1).

    Shape:
        - current_block: (B, m, d)
        - prev_block:    (B, m, d)
        - next_block:    (B, m, d)
        - Output:        (B, m, d)

    Reference:
        Section 3.2 — "Temporal Memory Fusion concatenates three adjacent blocks
        and applies multi-head cross-attention with the current block as query."
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        current_block: torch.Tensor,
        prev_block: torch.Tensor,
        next_block: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            current_block: Current memory block M^t,   shape (B, m, d).
            prev_block:    Previous block M^{t-1},      shape (B, m, d).
            next_block:    Next block M^{t+1},           shape (B, m, d).

        Returns:
            Fused representation F^t of shape (B, m, d).
        """
        # S^t = [M^{t-1}; M^t; M^{t+1}]  →  (B, 3m, d)
        context = torch.cat([prev_block, current_block, next_block], dim=1)

        # Multi-head cross-attention: Q = M^t, K = V = S^t
        attn_out, _ = self.cross_attn(
            query=current_block,
            key=context,
            value=context,
        )

        # Residual connection + LayerNorm
        out = self.norm(current_block + self.dropout(attn_out))
        return out
