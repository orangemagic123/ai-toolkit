"""Adaptive non-reentrant checkpoints for joint attention, including repeated grids."""
import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from ..anima.rs import _lokr_dora, _split_topk, _standalone
from ..anima.rs.routing import (
    LoKrCost, _loop_boundaries, checked_calls, factorized_cost, lokr_cost,
    loop_state_bytes, memory_budget, reduced_routes, topk_cost,
)


def _attention_policy(ctx, op, *args, **kwargs):
    # These blocks have no separate cross-attention. In edit mode live
    # queries also attend reference keys, so Q and K lengths can differ.
    if op in (torch.ops.aten._scaled_dot_product_flash_attention.default,
              torch.ops.aten._scaled_dot_product_cudnn_attention.default):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _contexts():
    return create_selective_checkpoint_contexts(_attention_policy)


def joint_checkpointed(block, *args):
    return checkpoint(block, *args, use_reentrant=False, context_fn=_contexts)


class JointMemory:
    def __init__(self, blocks, network, train, options, replay, compact, log, *, quantized=False):
        self.reserve = options.rs_reserve_mib
        self.log, self.replay, self.compact = log, replay, compact
        self.warmup = max(1, getattr(train, "gradient_accumulation", 1),
                          getattr(train, "gradient_accumulation_steps", 1))
        self.disabled = False
        self.last = {}
        routed, other = _split_topk(network.unet_loras)
        self.topk = topk_cost(blocks, routed, network.topk_lora) if routed else None
        self.rank = 0
        extra = LoKrCost(0, 0)
        if _lokr_dora(other):
            extra = lokr_cost(blocks, other)
        elif _standalone(other):
            extra = factorized_cost(blocks, other)
        elif other:
            self.rank = max(l.lora_dim for l in other)
        if quantized:
            # A dequantizing linear can retain a dense compute weight for
            # input gradients. Charge every matrix in a direct visit and
            # allow a transient FP32 conversion with an additional scratch.
            sizes = [[m.in_features * m.out_features for m in b.modules()
                      if isinstance(m, torch.nn.Linear) or type(m).__name__ == "QLinear"] for b in blocks]
            if any(not group for group in sizes):
                self.disabled = True
                log("Unknown quantized linear layout, preserving configured checkpointing")
            else:
                dense = 2 * max(map(sum, sizes))
                scratch = 12 * max(map(max, sizes))
                extra = extra._replace(per_block=extra.per_block + dense,
                                       workspace=extra.workspace + dense + scratch)
                log(f"Quantized projection allowance={dense / 2**20:.1f} MiB per direct call")
        # The base planner assumes a single GELU up-projection. Budget the
        # extra gated branch and the two bounded tanh intermediates for SiTU.
        block = blocks[0]
        if hasattr(block, "mlp"):
            expanded = block.mlp.up.out_features
            buffers = 2 if compact else 3
        else:
            expanded = block.proj["ffn_down"].in_features
            buffers = 2 if compact else 6
        self.cost = extra._replace(image=extra.image + expanded * buffers * 2)
        log(f"Adaptive checkpointing, warm-up={self.warmup}, reserve={self.reserve} MiB, "
            f"TopK rank={self.topk.rank if self.topk else 0}, replay={replay is not None}")

    def on_oom(self):
        if not self.disabled:
            self.disabled = True
            self.log("OOM detected, restoring configured checkpoints and disabling attention replay")

    def plan(self, x, slots, lengths, percent, bounded):
        empty = frozenset(), frozenset()
        if self.disabled or not percent or not x.is_cuda or x.dtype != torch.bfloat16:
            return empty
        if self.warmup:
            self.warmup -= 1
            return empty
        # A masked SDPA fallback may require quadratic workspace. Leave the
        # requested checkpoints alone if there is no bounded attention path.
        if not bounded:
            return empty
        counts = tuple(map(len, lengths))
        forward_only, detached = _loop_boundaries(slots, counts)
        checked = checked_calls(counts, percent) - forward_only
        if not checked:
            return empty
        try:
            free = memory_budget(x.device)
        except (AttributeError, KeyError, RuntimeError, NotImplementedError) as exc:
            self.disabled = True
            self.log(f"No memory telemetry, preserving configured checkpoints ({str(exc)[:120]})")
            return empty
        batch, tokens, width = x.shape
        cache = self.replay is not None and not self.replay.disabled
        outside = loop_state_bytes(slots, batch, tokens, width)
        free -= outside
        key = (batch, tokens, lengths, percent, cache, forward_only, detached, outside)
        old = self.last.get(key)
        if old is None:
            free -= 512 * 2**20
        depth = sum(counts)
        if self.topk:
            free -= max(0, depth - len(forward_only) - len(counts)) * self.topk.cast_per_block
        direct, kept = reduced_routes(
            free, self.reserve, batch, lengths, 0, width, self.rank, checked,
            compact=self.compact, cache=cache, first_grad=x.requires_grad,
            lokr=self.cost, topk=self.topk, forward_only=forward_only, detached=detached,
        )
        summary = len(checked) - len(direct), len(kept)
        if old is None or old != summary:
            if len(self.last) >= 256 and old is None:
                self.last.pop(next(iter(self.last)))
            self.last[key] = summary
            if old is None:
                self.log(f"B={batch}, joint tokens={tokens}, calls={depth}, forward-only={len(forward_only)}, "
                         f"checkpoints={summary[0]}, attention reuse={summary[1]}")
        return direct, kept
