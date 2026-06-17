"""Shim for `flash_attn.ops.triton.rotary.apply_rotary`.

vLLM imports this in ApplyRotaryEmb.__init__ when `find_spec("flash_attn")`
succeeds, but on CUDA it uses `forward_cuda` (vllm_flash_attn) and never calls
this — the import just has to exist. We still delegate to vLLM's own bundled
rotary so it stays correct if ever invoked (e.g. on ROCm).
"""

from __future__ import annotations


def apply_rotary(x, cos, sin, *args, interleaved: bool = False, **kwargs):
    from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb

    return apply_rotary_emb(x, cos, sin, interleaved)
