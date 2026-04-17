"""
Chained Memory structure for MusiChain.

Implements the cyclic chained memory described in Section 3.1 (Figure 2).
The full memory M ∈ R^{(n_blocks · m) × d} is partitioned into n_blocks
sequential blocks of m tokens each. Blocks are linked in a cyclic chain:
block j is connected to block (j-1) mod n_blocks and block (j+1) mod n_blocks.

At each processing step t, the model reads the current block and its two
cyclic neighbors, then writes back an updated current block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Tuple, Optional


class ChainedMemory(nn.Module):
    """Cyclic chained memory with sequential block access.

    Args:
        n_blocks (int): Number of memory blocks in the chain.
        tokens_per_block (int): Number of tokens m per block.
        d_model (int): Token embedding dimension d.

    Attributes:
        memory: List of n_blocks tensors, each of shape (B, m, d).
        step: Current read/write position in the cyclic chain.

    Reference:
        Section 3.1 — "We partition the memory into n_blocks sequential blocks
        connected in a cyclic chain..."
    """

    def __init__(self, n_blocks: int, tokens_per_block: int, d_model: int):
        super().__init__()
        self.n_blocks = n_blocks
        self.tokens_per_block = tokens_per_block
        self.d_model = d_model

        # Internal state (not nn.Parameters — managed explicitly)
        self._memory: list[torch.Tensor] = []
        self._step: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, batch_size: int, device: torch.device) -> None:
        """Re-initialize all memory blocks to zeros.

        Args:
            batch_size: Batch dimension B.
            device: Target device for the memory tensors.
        """
        self._memory = [
            torch.zeros(batch_size, self.tokens_per_block, self.d_model, device=device)
            for _ in range(self.n_blocks)
        ]
        self._step = 0

    def init_from_tensor(self, memory: torch.Tensor) -> None:
        """Initialize blocks by splitting a flat memory tensor.

        Args:
            memory: Tensor of shape (B, n_blocks * m, d).
        """
        assert memory.size(1) == self.n_blocks * self.tokens_per_block
        self._memory = list(memory.split(self.tokens_per_block, dim=1))
        self._step = 0

    def read(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the current block and its two cyclic neighbors.

        Returns:
            (current_block, prev_block, next_block), each (B, m, d).
            Indices wrap around: prev of block 0 is block n_blocks-1.
        """
        k = self._step % self.n_blocks
        current = self._memory[k]
        prev = self._memory[(k - 1) % self.n_blocks]
        nxt = self._memory[(k + 1) % self.n_blocks]
        return current, prev, nxt

    def write(self, block: torch.Tensor) -> None:
        """Overwrite the current block and advance the step pointer.

        Args:
            block: Updated block tensor of shape (B, m, d).
        """
        k = self._step % self.n_blocks
        self._memory[k] = block
        self._step += 1

    def flat(self) -> torch.Tensor:
        """Return the full memory as a single tensor (B, n_blocks * m, d)."""
        return torch.cat(self._memory, dim=1)

    @property
    def step(self) -> int:
        return self._step

    def extra_repr(self) -> str:
        return (
            f"n_blocks={self.n_blocks}, "
            f"tokens_per_block={self.tokens_per_block}, "
            f"d_model={self.d_model}"
        )
