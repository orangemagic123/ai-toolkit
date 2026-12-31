# SPDX-License-Identifier: Apache-2.0
# Adapted from RS Anima boost routing.py for ai-toolkit. See NOTICE.
"""Plan ordinary autograd vs. checkpoint replay outside compiled Cosmos blocks."""
from functools import lru_cache
from typing import NamedTuple

import torch

from toolkit.util.gradient_checkpointing import checkpoint_indices


_MIB = 1 << 20


def available_bytes(free, total, fraction, allocated, reserved, inactive_split):
    """Usable CUDA memory, including reusable allocator pages, within this job's limit."""
    reserved = max(allocated, reserved)
    stranded = min(reserved - allocated, max(0, inactive_split))
    return max(0, min(int(total * fraction), free + reserved) - allocated - stranded)


def memory_budget(device):
    stats = torch.cuda.memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    return available_bytes(
        free, total, torch.cuda.get_per_process_memory_fraction(device),
        stats["allocated_bytes.all.current"], stats["reserved_bytes.all.current"],
        stats.get("inactive_split_bytes.all.current", 0),
    )


class LoKrCost(NamedTuple):
    per_block: int
    workspace: int


def lokr_cost(blocks, layers):
    """Budget actual selected DoRA weights, including partially optimized blocks.

    An ordinary projection saves an FP32 direction and a BF16 effective
    weight. A compact projection retains row statistics and references to
    existing parameters. Factorized LoKr also retains its small products.
    """
    costs = {}
    largest = gradients = 0
    for adapter in layers:
        layer = adapter.org_module[0]
        weight = layer.weight
        largest = max(largest, weight.numel())
        gradients += sum(p.numel() * p.element_size() for p in adapter.parameters() if p.requires_grad)
        saved = 12 * weight.shape[0]  # FP32 row statistics and gains
        if getattr(adapter, "_anima_rs_dora", None) is None:
            saved += (4 + weight.element_size()) * weight.numel()
        if not adapter.use_w1:
            saved += 4 * adapter.lokr_w1_a.shape[0] * adapter.lokr_w1_b.shape[1]
        if not adapter.use_w2:
            saved += 4 * adapter.lokr_w2_a.shape[0] * adapter.lokr_w2_b.shape[1]
        costs[layer] = saved
    # Do not assume every block has the same layer filters. Allow space for
    # one replay, transient dense products/gradients and cleared grad buffers.
    per_block = max(sum(costs.get(m, 0) for m in b.modules()) for b in blocks)
    return LoKrCost(per_block, per_block + 16 * largest + gradients)


def plan_counts(free, reserve_mib, batch, tokens, context, width, depth, rank, *,
                compact=False, minimum=0, cache=False, lokr=None):
    """Conservative BF16 cost model calibrated on Cosmos, including trainable AdaLN.

    Count only *additional* bytes relative to checkpointing every block. Each
    checkpoint still retains one input. Leave space for a transient backward
    workspace in addition to the user's headroom for the optimizer and allocator.
    """
    image = 2 * batch * tokens * width
    text = 2 * batch * context * width
    checkpoint_inputs = depth * image
    workspace = max(384 * _MIB, 32 * image + 4 * text)
    spare = free - reserve_mib * _MIB - workspace - checkpoint_inputs
    # 4D GELU outputs are regenerated in the compact MLP. The attention and
    # residual tensors still need a full per-layer allowance.
    per_block = (23 if compact else 27) * image + 4 * text + 2 * batch * (8 * tokens + 2 * context) * rank
    if lokr is not None:
        spare -= lokr.workspace
        per_block += lokr.per_block
    if not cache:
        return max(minimum, min(depth, spare // per_block)), 0
    # Keep one checkpoint-local self-attention result and its log-sum-exp
    # before upgrading to a full direct block. Never charge direct blocks
    # twice, or replace a manually selected direct call with a checkpoint.
    cost = image + image // 8
    left = max(0, spare - minimum * per_block)
    kept = min(depth - minimum, left // cost)
    upgrades = min(kept, (left - kept * cost) // (per_block - cost))
    return minimum + upgrades, kept - upgrades


@lru_cache(maxsize=256)
def extra_direct(depth, percent, affordable):
    """Only bypass existing checkpoints. Keep all user-selected direct blocks."""
    checked = checkpoint_indices(depth, percent)
    additional = max(0, affordable - (depth - len(checked)))
    # Backward frees the suffix before replaying the first checkpoint.
    return frozenset(sorted(checked, reverse=True)[:additional])


class AdaptiveCheckpoints:
    """An instance belongs to a single transformer, never to an optimizer or a file."""
    def __init__(self, transformer, control, reserve_mib, rank, compact, log, replay=None, *,
                 lokr=None, warmup=1):
        self.blocks = transformer.transformer_blocks  # live list, including after block compilation
        self.original = transformer._gradient_checkpointing_func
        self.control = control
        self.reserve_mib = reserve_mib
        self.rank = rank
        self.compact = compact
        self.lokr = lokr
        self.warmup = warmup
        self.log = log
        self.replay = replay
        self.cached = frozenset()
        self.bypass = frozenset()
        self.disabled = False
        self.last = {}
        self.warmed = False

    def on_oom(self):
        # Never retry an incomplete optimizer update or silently change the batch.
        if not self.disabled:
            self.disabled = True
            self.bypass = frozenset()
            self.cached = frozenset()
            self.log("[Anima RS] OOM: reverting to configured checkpointing for the rest of this job")

    def _plan(self, args):
        pct = self.control.percent if self.control is not None else 100
        if not pct or len(args) < 2:
            return
        x, text = args[:2]
        if (not isinstance(x, torch.Tensor) or not isinstance(text, torch.Tensor)
                or not x.is_cuda or x.dtype != torch.bfloat16
                or x.ndim != 3 or text.ndim != 3 or text.shape[0] != x.shape[0]
                or (len(args) > 6 and args[6] is not None)):
            return
        if not self.warmed:
            # LoKr can have large optimizer states. Leave the first accumulation
            # window on the configured path before sampling available memory.
            self.warmup -= 1
            self.warmed = self.warmup <= 0
            return
        batch, tokens, width = x.shape
        depth = len(self.blocks)
        try:
            free = memory_budget(x.device)
        except (AttributeError, KeyError, RuntimeError, NotImplementedError) as exc:
            self.disabled = True
            self.log(f"[Anima RS] No CUDA memory telemetry, keeping configured checkpoints: {exc}")
            return
        checked = checkpoint_indices(depth, pct)
        cache = (self.replay is not None and not self.replay.disabled and tokens >= 1024
                 and text.shape[1] < tokens and not any(arg is not None for arg in args[5:]))
        key = (batch, tokens, text.shape[1], pct, cache)
        old = self.last.get(key)
        # The first visit to a bucket may need new allocator segments during
        # backward. Reserve a little more until we can observe fragmentation.
        if old is None:
            free -= 512 * _MIB
        affordable, retained = plan_counts(
            free, self.reserve_mib, batch, tokens, text.shape[1], width, depth, self.rank,
            compact=self.compact, minimum=depth - len(checked), cache=cache, lokr=self.lokr,
        )
        if old is not None and affordable == old[0] + 1 and affordable < depth:
            affordable = old[0]  # avoid jitter at an allocator boundary
            retained += int(cache)
        extra = extra_direct(depth, pct, affordable)
        self.bypass = frozenset(id(self.blocks[i]) for i in extra)
        # The first block often has a constant latent input. Its different
        # requires_grad flag would compile an extra graph for a single call.
        candidates = checked - extra
        if not x.requires_grad:
            candidates = candidates - {0}
        self.cached = frozenset(id(self.blocks[i]) for i in sorted(candidates, reverse=True)[:retained])
        retained = len(self.cached)
        if old != (affordable, retained):
            if len(self.last) >= 128:
                self.last.clear()
            self.last[key] = (affordable, retained)
            replay = len(checked) - len(extra)
            self.log(f"[Anima RS] batch={batch}, tokens={tokens}, text={text.shape[1]}, "
                     f"direct={depth - replay}/{depth}, checkpoint={replay}, cache_self={retained}, "
                     f"configured={pct}%, headroom={self.reserve_mib} MiB")

    def __call__(self, fn, *args, **kwargs):
        if not self.disabled and fn is self.blocks[0]:
            self.bypass = frozenset()
            self.cached = frozenset()
            if fn.training and torch.is_grad_enabled():
                self._plan(args)
        if id(fn) in self.bypass:
            return fn(*args, **kwargs)
        if (id(fn) in self.cached and not kwargs and args[0].requires_grad
                and not any(arg is not None for arg in args[5:])):
            result = self.replay(fn, args)
            if result is not None:
                return result
        return self.original(fn, *args, **kwargs)
