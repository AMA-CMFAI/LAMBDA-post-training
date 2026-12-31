"""Optional memory-lean Qwen3.5 GDN tail for full-context training."""

from functools import lru_cache
import inspect
from textwrap import dedent
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint


LONG_CONTEXT_TOKENS = 32768
OUTPUT_BLOCK_TOKENS = 2048

_ORIGINAL_TAIL = '''    # reshape input data into 2D tensor
    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    core_attn_out = self.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

    output = self.out_proj(core_attn_out)
    return output
'''

_FALLBACK_TAIL = '''    if core_attn_out.is_cuda and seq_len > _dsarena_gated_output_threshold:
        return _dsarena_chunk_gated_output(self, core_attn_out, z)

''' + _ORIGINAL_TAIL


def chunk_gated_output(attention, values, gate, *, block_tokens=OUTPUT_BLOCK_TOKENS):
    """Checkpoint aligned norm and projection together, keeping one chunk on device."""
    def project(block_values, block_gate):
        batches, tokens = block_values.shape[:2]
        norm = attention.norm(block_values.reshape(-1, attention.head_v_dim),
                              block_gate.reshape(-1, attention.head_v_dim))
        return attention.out_proj(norm.reshape(batches, tokens, -1))

    blocks = zip(values.split(block_tokens, dim=1), gate.split(block_tokens, dim=1), strict=True)
    outputs = [checkpoint(project, block_values, block_gate, use_reentrant=False).to("cpu")
               for block_values, block_gate in blocks]
    return torch.cat(outputs, dim=1).to(values.device)


@lru_cache(maxsize=1)
def checked_forward(original):
    # Replace only the pinned upstream tail. Leave convolution, recurrent state and cache logic verbatim.
    lines, first_line = inspect.getsourcelines(original)
    source = dedent("".join(lines))
    if not source.startswith("def forward(") or source.count(_ORIGINAL_TAIL) != 1:
        raise RuntimeError("Unexpected Qwen3.5 gated-delta forward; memory fallback was not applied")
    namespace = dict(original.__globals__)
    namespace["_dsarena_chunk_gated_output"] = chunk_gated_output
    namespace["_dsarena_gated_output_threshold"] = LONG_CONTEXT_TOKENS
    code = "\n" * (first_line - 1) + source.replace(_ORIGINAL_TAIL, _FALLBACK_TAIL, 1)
    exec(compile(code, original.__code__.co_filename, "exec"), namespace)
    return namespace["forward"]


def enable_gated_output_fallback(attention):
    """Install the alternate forward on one compatible Qwen3.5 GDN instance."""
    original = attention.forward.__func__
    if original.__module__ != "transformers.models.qwen3_5.modeling_qwen3_5":
        raise TypeError("The gated output fallback requires the original Qwen3.5 attention module")
    attention.forward = MethodType(checked_forward(original), attention)
