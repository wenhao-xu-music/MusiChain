"""
MusiChain: full model for music genre classification.

Implements Algorithm 1 from the paper. Given a mel-spectrogram, the model:
    1. Segments the spectrogram into N non-overlapping temporal windows.
    2. Projects each segment to d-dimensional tokens via a linear map +
       learnable positional embeddings.
    3. Iterates over N steps, at each step:
        a. TMF:   Fuse adjacent memory blocks → F^t
        b. Read:  TokenSummarize([F^t ‖ I^t]) → R^t  (r summary tokens)
        c. MAE:   Encode R^t → O^t
        d. Write: α · TokenSummarize([F^t ‖ I^t ‖ O^t]) + (1−α) · M^t
    4. AdaptiveAvgPool over all step outputs.
    5. 2-layer MLP → Linear → class logits.

Reference:
    Algorithm 1 and Section 3 of the paper.
"""

import torch
import torch.nn as nn

from .token_summarizer import AdaptiveTokenSummarizer
from .chained_memory import ChainedMemory
from .temporal_memory_fusion import TemporalMemoryFusion
from .music_aware_encoder import MusicAwareEncoder


class MusiChain(nn.Module):
    """Chained Memory Network for Music Genre Classification.

    Args:
        num_classes (int): Number of genre classes C (default: 10, GTZAN).
        d_model (int): Token embedding dimension d (default: 256).
        num_freq_bins (int): Mel frequency bins F (default: 128).
        segment_length (int): Temporal frames per segment L_s (default: 64).
        n_blocks (int): Number of chained memory blocks (default: 8).
        tokens_per_block (int): Tokens m per memory block (default: 32).
        num_summary_tokens (int): Summary tokens r for read/write (default: 32).
        encoder_layers (int): MAE Transformer layers L (default: 4).
        encoder_heads (int): MAE attention heads h (default: 8).
        encoder_ffn_dim (int): MAE FFN hidden dim (default: 768).
        dropout (float): Global dropout rate (default: 0.1).

    Shape:
        - Input:  (B, T, F) mel-spectrogram, T = total time frames, F = 128
        - Output: (B, C) class logits
    """

    def __init__(
        self,
        num_classes: int = 10,
        d_model: int = 256,
        num_freq_bins: int = 128,
        segment_length: int = 64,
        n_blocks: int = 8,
        tokens_per_block: int = 32,
        num_summary_tokens: int = 32,
        encoder_layers: int = 4,
        encoder_heads: int = 8,
        encoder_ffn_dim: int = 768,
        dropout: float = 0.1,
        disable_tmf: bool = False,
        replace_mae: bool = False,
        disable_token_summarization: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.segment_length = segment_length
        self.n_blocks = n_blocks
        self.tokens_per_block = tokens_per_block
        self.num_summary_tokens = num_summary_tokens

        # --- Tokenization ---
        # Linear projection from (L_s × F) patch to d-dimensional token
        self.input_proj = nn.Linear(segment_length * num_freq_bins, d_model)

        # --- Chained Memory ---
        self.memory = ChainedMemory(n_blocks, tokens_per_block, d_model)

        # Learnable initial memory embeddings
        self.memory_init = nn.Parameter(
            torch.randn(1, n_blocks * tokens_per_block, d_model) * 0.02
        )

        # --- TMF ---
        self.tmf = None if disable_tmf else TemporalMemoryFusion(d_model, encoder_heads, dropout)

        # --- Read / Write token summarizers ---
        # Read: summarize [F^t ‖ I^t] (tokens_per_block + 1 input tokens)
        self.read_summarizer = None if disable_token_summarization else AdaptiveTokenSummarizer(
            in_channels=d_model,
            num_summary_tokens=num_summary_tokens,
            dropout_rate=dropout,
        )
        # Write: summarize [F^t ‖ I^t ‖ O^t]
        self.write_summarizer = None if disable_token_summarization else AdaptiveTokenSummarizer(
            in_channels=d_model,
            num_summary_tokens=tokens_per_block,
            dropout_rate=dropout,
        )

        # Learnable write gate α (scalar, sigmoid-activated)
        self.write_gate_logit = nn.Parameter(torch.tensor(0.0))

        # --- Music-Aware Encoder ---
        if replace_mae:
            layer = nn.TransformerEncoderLayer(
                d_model, encoder_heads, encoder_ffn_dim, dropout,
                activation="gelu", batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, encoder_layers, norm=nn.LayerNorm(d_model))
        else:
            self.encoder = MusicAwareEncoder(
                d_model=d_model,
                num_heads=encoder_heads,
                num_layers=encoder_layers,
                dim_feedforward=encoder_ffn_dim,
                dropout=dropout,
                num_freq_bins=num_summary_tokens,
            )

        # --- Classification head ---
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _segment_and_project(self, x: torch.Tensor) -> torch.Tensor:
        """Partition mel-spectrogram into segments and project to d-dim tokens.

        Args:
            x: (B, T, F) mel-spectrogram.

        Returns:
            tokens: (B, N, d) where N = T // segment_length.
        """
        B, T, F = x.shape
        N = T // self.segment_length
        # Trim to exact multiple of segment_length
        x = x[:, :N * self.segment_length, :]
        # Reshape to (B, N, L_s * F)
        x = x.reshape(B, N, -1)
        # Linear projection
        tokens = self.input_proj(x)  # (B, N, d)
        return tokens

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Mel-spectrogram of shape (B, T, F).

        Returns:
            logits: Class logits of shape (B, C).
        """
        B = x.size(0)
        device = x.device

        # 1. Tokenize input
        input_tokens = self._segment_and_project(x)  # (B, N, d)
        N = input_tokens.size(1)

        # 2. Initialize chained memory with learned embeddings
        init_mem = self.memory_init.expand(B, -1, -1)  # (B, n_blocks*m, d)
        self.memory.init_from_tensor(init_mem.to(device))

        # Positional embeddings for input tokens
        pos_emb = nn.Parameter(
            torch.zeros(1, N, self.d_model, device=device), requires_grad=False
        )
        # Simple sinusoidal-style init is fine; here we use zero + learned proj
        input_tokens = input_tokens + pos_emb

        # 3. Iterate over N steps (Algorithm 1)
        step_outputs = []
        write_gate = torch.sigmoid(self.write_gate_logit)

        for t in range(N):
            I_t = input_tokens[:, t : t + 1, :]  # (B, 1, d)

            # (a) TMF: fuse adjacent memory blocks
            current, prev, nxt = self.memory.read()
            F_t = current if self.tmf is None else self.tmf(current, prev, nxt)    # (B, m, d)

            # (b) Read: TokenSummarize([F^t ‖ I^t])
            read_input = torch.cat([F_t, I_t], dim=1)       # (B, m+1, d)
            R_t = (read_input.mean(dim=1, keepdim=True).expand(-1, self.num_summary_tokens, -1)
                   if self.read_summarizer is None else self.read_summarizer(read_input))           # (B, r, d)

            # (c) MAE: encode
            O_t = self.encoder(R_t)                          # (B, r, d)

            # (d) Write: gated token summarization
            write_input = torch.cat([F_t, I_t, O_t], dim=1) # (B, m+1+r, d)
            new_block = (write_input.mean(dim=1, keepdim=True).expand(-1, self.tokens_per_block, -1)
                         if self.write_summarizer is None else self.write_summarizer(write_input))   # (B, m, d)
            # Blend with current memory via learnable gate α
            updated_block = write_gate * new_block + (1 - write_gate) * current
            self.memory.write(updated_block)

            step_outputs.append(O_t)

        # 4. Aggregate all step outputs
        # Stack → (B, N, r, d) → flatten to (B, N*r, d)
        all_outputs = torch.cat(step_outputs, dim=1)  # (B, N*r, d)

        # AdaptiveAvgPool over token dimension
        pooled = self.pool(all_outputs.transpose(1, 2)).squeeze(-1)  # (B, d)

        # 5. Classification
        logits = self.classifier(pooled)  # (B, C)
        return logits
