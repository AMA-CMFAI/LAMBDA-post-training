"""Opt-in full-context Qwen3.5 GDN training with bounded block workspaces."""

import inspect
from types import MethodType

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def project_block(attention, hidden, history, state, keep_state):
    batches, tokens, _ = hidden.shape
    window = hidden if history is None else torch.cat((history, hidden), dim=1)
    qkv = attention.in_proj_qkv(window).transpose(1, 2)
    if attention.causal_conv1d_fn is None:
        qkv = F.silu(attention.conv1d(qkv)[..., :window.shape[1]])
    else:
        qkv = attention.causal_conv1d_fn(
            x=qkv, weight=attention.conv1d.weight.squeeze(1), bias=attention.conv1d.bias,
            activation=attention.activation, seq_idx=None,
        )
    # The preceding hidden tokens only supply the convolution's left context.
    qkv = qkv[..., -tokens:].transpose(1, 2) if history is not None else qkv.transpose(1, 2)
    query, key, value = qkv.split((attention.key_dim, attention.key_dim, attention.value_dim), dim=-1)
    query = query.reshape(batches, tokens, -1, attention.head_k_dim)
    key = key.reshape(batches, tokens, -1, attention.head_k_dim)
    value = value.reshape(batches, tokens, -1, attention.head_v_dim)
    groups = attention.num_v_heads // attention.num_k_heads
    if groups > 1:
        query = query.repeat_interleave(groups, dim=2)
        key = key.repeat_interleave(groups, dim=2)

    gate = -attention.A_log.float().exp() * F.softplus(attention.in_proj_a(hidden).float() + attention.dt_bias)
    beta = attention.in_proj_b(hidden).sigmoid()
    values, state = attention.chunk_gated_delta_rule(
        query, key, value, g=gate, beta=beta, initial_state=state,
        output_final_state=keep_state, use_qk_l2norm_in_kernel=True, cu_seqlens=None,
    )
    z = attention.in_proj_z(hidden).reshape(-1, attention.head_v_dim)
    normalized = attention.norm(values.reshape(-1, attention.head_v_dim), z)
    return attention.out_proj(normalized.reshape(batches, tokens, -1)), state


def streaming_gdn(attention, hidden_states, *, block_tokens=2048, checkpoint_block=checkpoint):
    """Evaluate an ordinary unmasked prefill, retaining every causal dependency."""
    left_context = attention.conv_kernel_size - 1
    if block_tokens < max(1, left_context):
        raise ValueError("Block size must cover the causal convolution's left context")

    # Split once, so split backward joins block gradients once for the full input.
    blocks = hidden_states.split(block_tokens, dim=1)
    history = state = None
    outputs = []

    def part(hidden, previous_tokens, previous_state, keep_state):
        return project_block(attention, hidden, previous_tokens, previous_state, keep_state)

    for index, block in enumerate(blocks):
        keep_state = index + 1 < len(blocks)
        output, state = checkpoint_block(part, block, history, state, keep_state, use_reentrant=False)
        outputs.append(output.to("cpu") if hidden_states.is_cuda else output)
        if keep_state and left_context:
            # The view stays in the graph. Later convolution losses update its tokens too.
            history = block[:, -left_context:]
    return torch.cat(outputs, dim=1).to(hidden_states.device)


def enable_streaming_gdn(attention, *, block_tokens=2048, min_tokens=32768, checkpoint_block=checkpoint):
    """Install an alternate CUDA path for the pinned Transformers training forward."""
    original = attention.forward
    if getattr(original, "dsarena_streaming_gdn", False):
        return
    if (original.__module__ != "transformers.models.qwen3_5.modeling_qwen3_5"
            or type(attention).__name__ != "Qwen3_5GatedDeltaNet"):
        raise TypeError("Streaming GDN requires the Qwen3.5 GatedDeltaNet forward")

    # Confirm the installed source uses the supported convolution and recurrent contracts.
    source = inspect.getsource(original)
    expected = ('seq_idx=kwargs.get("seq_idx")', 'cu_seqlens=kwargs.get("cu_seq_lens_q")',
                "self.conv1d(mixed_qkv)", "use_qk_l2norm_in_kernel=True")
    if any(marker not in source for marker in expected):
        raise RuntimeError("Unsupported Qwen3.5 GDN source for streaming training")
    if block_tokens < max(1, attention.conv_kernel_size - 1) or min_tokens < block_tokens:
        raise ValueError("Invalid GDN block size or streaming threshold")

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        if (not self.training or not hidden_states.is_cuda or hidden_states.ndim != 3
                or hidden_states.shape[1] <= min_tokens or cache_params is not None
                or attention_mask is not None or kwargs.get("seq_idx") is not None
                or kwargs.get("cu_seq_lens_q") is not None or kwargs.get("use_cache")):
            return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
        return streaming_gdn(self, hidden_states, block_tokens=block_tokens, checkpoint_block=checkpoint_block)

    forward.dsarena_streaming_gdn = True
    attention.forward = MethodType(forward, attention)
