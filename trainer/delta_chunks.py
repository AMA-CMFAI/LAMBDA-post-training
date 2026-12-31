"""Bound gated delta-rule workspace while keeping the recurrent state differentiable."""

import torch
from torch.utils.checkpoint import checkpoint


def split_delta_rule(rule, chunk_tokens, *, offload_outputs_above=None, checkpoint_block=checkpoint):
    def forward(q, k, v, *, g, beta, initial_state=None, output_final_state=False, **kwargs):
        length = q.shape[1]
        if (length <= chunk_tokens or kwargs.get("cu_seqlens") is not None
                or kwargs.get("head_first", False)):
            return rule(q, k, v, g=g, beta=beta, initial_state=initial_state,
                        output_final_state=output_final_state, **kwargs)

        state = initial_state
        outputs = []
        offload_outputs = offload_outputs_above is not None and q.is_cuda and length > offload_outputs_above
        # Split each tensor once. Independent slices would each allocate a full sequence gradient.
        chunks = zip(*(x.split(chunk_tokens, dim=1) for x in (q, k, v, g, beta)), strict=True)
        last_chunk = (length - 1) // chunk_tokens
        for index, (q_part, k_part, v_part, g_part, beta_part) in enumerate(chunks):
            # Keep the recurrent state in the graph so later chunks backpropagate into the prefix.
            output, state = checkpoint_block(
                rule, q_part, k_part, v_part, g=g_part, beta=beta_part, initial_state=state,
                output_final_state=index < last_chunk or output_final_state,
                use_reentrant=False, **kwargs,
            )
            outputs.append(output.to("cpu") if offload_outputs else output)
        result = torch.cat(outputs, dim=1)
        return result.to(q.device) if offload_outputs else result, state

    return forward
