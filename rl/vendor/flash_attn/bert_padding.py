"""Pure-PyTorch reimplementation of the `flash_attn.bert_padding` utilities used
by verl's padding/unpadding helpers. Semantics match flash-attn's public API
(verl unpacks ``input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(...)``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange, repeat  # noqa: F401  (re-exported; verl imports `rearrange` from here)

__all__ = ["index_first_axis", "pad_input", "unpad_input", "rearrange", "repeat"]


def index_first_axis(input: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather rows of `input` (shape ``(N, ...)``) at `indices` along dim 0."""
    return input[indices]


def pad_input(hidden_states: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int) -> torch.Tensor:
    """Inverse of `unpad_input`: scatter ``(nnz, ...)`` back to ``(batch, seqlen, ...)``."""
    dim = hidden_states.shape[1:]
    output = hidden_states.new_zeros((batch * seqlen, *dim))
    output[indices] = hidden_states
    return output.view(batch, seqlen, *dim)


def unpad_input(hidden_states: torch.Tensor, attention_mask: torch.Tensor, unused_mask=None):
    """Remove padding.

    Args:
        hidden_states: ``(batch, seqlen, ...)``
        attention_mask: ``(batch, seqlen)`` (1 = keep, 0 = pad)
    Returns (matching flash-attn's 5-tuple; verl uses the first three):
        hidden_states_unpad: ``(total_nnz, ...)``
        indices:             flat indices of kept tokens into ``batch*seqlen``
        cu_seqlens:          ``(batch+1,)`` int32 prefix sums of kept lengths
        max_seqlen_in_batch: int
        seqlens_in_batch:    ``(batch,)`` int32
    """
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = int(seqlens_in_batch.max().item()) if seqlens_in_batch.numel() else 0
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    flat = hidden_states.reshape(-1, *hidden_states.shape[2:])
    return flat[indices], indices, cu_seqlens, max_seqlen_in_batch, seqlens_in_batch
