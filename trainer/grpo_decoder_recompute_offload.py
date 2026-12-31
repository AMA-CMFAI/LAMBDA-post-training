"""Optional per-layer decoder recomputation with pageable saved tensors."""

from contextvars import ContextVar
from functools import partial, wraps

import torch
from torch.utils.checkpoint import checkpoint
from torch.utils._pytree import tree_leaves


IN_DECODER_CHECKPOINT = ContextVar("grpo_in_decoder_checkpoint", default=False)


def checkpoint_decoder_block(function, *args, use_reentrant=False, preserve_rng_state=True, **kwargs):
    """Inside a checkpointed decoder layer, let that layer own saved tensors."""
    if IN_DECODER_CHECKPOINT.get():
        return function(*args, **kwargs)
    return checkpoint(function, *args, use_reentrant=use_reentrant,
                      preserve_rng_state=preserve_rng_state, **kwargs)


def checkpoint_decoder(function, hidden, *args):
    """Recompute one whole decoder layer and offload tensors saved by the replay."""
    if not isinstance(hidden, torch.Tensor) or not hidden.requires_grad:
        raise RuntimeError("Reentrant GRPO decoder requires a differentiable positional hidden tensor")

    def replay(*values):
        token = IN_DECODER_CHECKPOINT.set(True)
        try:
            if not torch.is_grad_enabled():
                return function(*values)
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                return function(*values)
        finally:
            IN_DECODER_CHECKPOINT.reset(token)

    return checkpoint(replay, hidden, *args, use_reentrant=True, preserve_rng_state=True)


def wrap_decoder(layer):
    original = layer.forward

    @wraps(original)
    def forward(hidden_states, *args, **kwargs):
        if any(isinstance(value, torch.Tensor) and value.requires_grad for value in tree_leaves(kwargs)):
            raise RuntimeError("Trainable inputs to a reentrant decoder must be positional tensors")
        return checkpoint_decoder(partial(original, **kwargs), hidden_states, *args)

    layer.forward = forward


def enable_decoder_recompute_offload(model):
    """Install uniformly before sharding; use checkpoint_decoder_block for inner operations."""
    layers = model.model.language_model.layers
    if not layers or any(type(layer).__name__ != "Qwen3_5DecoderLayer" for layer in layers):
        raise TypeError("GRPO decoder recomputation requires the original Qwen3.5 decoder layers")
    model.gradient_checkpointing_disable()
    for layer in layers:
        # FSDP wraps __call__, outside this boundary. Replay invokes forward
        # directly after FSDP's pre-backward hook has gathered the layer weights.
        wrap_decoder(layer)
