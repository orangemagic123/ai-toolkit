# SPDX-License-Identifier: Apache-2.0
# RS replay.py adapted for PyTorch-compiled Diffusers blocks.
"""Keep the self-attention result inside one non-reentrant block checkpoint."""
import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from ..optimizations import mark_sequence


def _policy(ctx, op, *args, **kwargs):
    # Only used for unmasked Cosmos blocks with a shorter cross-attention
    # context. Keep the attention output and LSE together for native backward.
    if (op in (torch.ops.aten._scaled_dot_product_flash_attention.default,
               torch.ops.aten._scaled_dot_product_cudnn_attention.default)
            and args[0].size(2) == args[1].size(2)):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _contexts():
    return create_selective_checkpoint_contexts(_policy)


def _checkpointed(block, *args):
    return checkpoint(block, *args, use_reentrant=False, context_fn=_contexts)


class SelectiveReplay:
    """Compile the checkpoint *inside* the graph. Never apply dispatch modes
    around an already compiled block, which would force costly graph breaks.
    """
    def __init__(self, log, *, mark=mark_sequence, checkpointed=_checkpointed):
        self.log = log
        self.mark = mark
        self.disabled = False
        self.active = False
        self.compiled = torch.compile(checkpointed, fullgraph=True, dynamic=None)

    def __call__(self, fn, args):
        block = getattr(fn, "_orig_mod", None)
        if self.disabled:
            return None
        if (block is None or fn._forward_hooks or fn._backward_hooks
                or any(hook is not self.mark for hook in fn._forward_pre_hooks.values())):
            self.disabled = True
            self.log("[Anima RS] Nonstandard block wrapper, keeping normal checkpoint replay")
            return None
        # The normal wrapper marks only the image sequence as dynamic.
        self.mark(fn, args)
        try:
            result = self.compiled(block, *args)
        except (torch._dynamo.exc.Unsupported, torch._dynamo.exc.BackendCompilerFailed) as exc:
            if "out of memory" in str(exc).lower():
                raise
            self.disabled = True
            self.log(f"[Anima RS] Selective checkpoint compile unavailable: {str(exc)[:160]}")
            return None
        if not self.active:
            self.log("[Anima RS] Compiled selective self-attention checkpoint active")
            self.active = True
        return result
