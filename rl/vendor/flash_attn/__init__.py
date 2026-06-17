"""Minimal `flash_attn` shim — NOT the real flash-attention.

verl's `left_right_2_no_padding` (old-log-prob sequence packing) hard-imports
`flash_attn.bert_padding.{unpad_input,pad_input,index_first_axis,rearrange}`,
with no CUDA fallback and no config to disable it. Those utilities are pure
PyTorch, so we provide them here to unblock GRPO on a box without the compiled
flash-attn kernels (model attention still uses SDPA).

Deliberately:
- no ``__version__`` and no ``flash_attn_func`` / ``flash_attn_varlen_func`` →
  transformers' ``is_flash_attn_2_available()`` stays False (keeps SDPA), and
  nothing tries to call kernels that don't exist.
- vLLM is unaffected: it uses its own bundled ``vllm_flash_attn``.

Only on PYTHONPATH because the box has no real flash-attn; if you install the
real package, drop ``rl/vendor`` from PYTHONPATH.
"""
