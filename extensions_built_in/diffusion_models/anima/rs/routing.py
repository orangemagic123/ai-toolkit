# SPDX-License-Identifier: Apache-2.0
# Adapted from RS Anima boost routing.py for ai-toolkit. See NOTICE.
"""Plan ordinary autograd vs. checkpoint replay outside compiled Cosmos blocks."""
from functools import lru_cache
from typing import NamedTuple

import torch

from toolkit.util.gradient_checkpointing import ResolutionCheckpointing, checkpoint_indices
from ..training_loop import _Reuse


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
    image: int = 0
    text: int = 0
    outside: int = 0


class TopKCost(NamedTuple):
    image: int
    text: int
    outside: int
    weights: int
    rank: int
    cast_per_block: int = 0

    def estimate(self, batch, tokens, context):
        # Dimensions are per token, per visit. Keep a separate allowance for
        # one replay, the topk indices, FP32 softmax and its backward scratch.
        per_block = batch * (self.image * tokens + self.text * context)
        longest = max(tokens if self.image or self.outside else 0, context if self.text else 0)
        workspace = (self.weights + per_block + batch * self.outside * max(tokens, context)
                     + 32 * self.rank * batch * longest)
        return per_block, workspace


def topk_cost(blocks, layers, opt):
    """Account for real TopK projections, including packed KV and layer exclusions.

    K can change on every optimizer step. Routing always consumes a full rank
    tensor, so size for the whole schedule, including its first full-rank step.
    """
    costs, casts = {}, {}
    weights = 0
    ste = opt.gradient == "ste" and opt.k < opt.rank
    for adapter in layers:
        # Up projection input plus a mask. STE also needs the gate input.
        # Ordinary autograd can retain the FP32 softmax and a dense mask.
        if getattr(adapter, "_anima_rs_topk", None) is not None:
            if opt.k == opt.rank:
                # No routing at full rank. A plain ReLU can retain its output.
                size = 2 + 2 * (opt.activation == "relu")
            else:
                size = 3 + 2 * ste
        else:
            size = 4 + 6 * ste + 2 * (opt.activation == "relu")
        if adapter.dropout or adapter.rank_dropout:
            size += 6
        layer = adapter.org_module[0]
        costs[layer] = size * adapter.lora_dim
        # One set of master gradients and BF16 cast weights per model.
        params = [p for p in adapter.parameters() if p.requires_grad]
        casts[layer] = sum(2 * p.numel() for p in params)
        weights += casts[layer] + sum(p.nbytes for p in params)
    image = text = cast_per_block = 0
    remaining = set(costs)
    for block in blocks:
        selected = costs.keys() & set(block.modules())
        remaining.difference_update(selected)
        # Joint attention already includes text and references in the sequence.
        kv = {block.attn2.to_k, block.attn2.to_v} if hasattr(block, "attn2") else set()
        text = max(text, sum(costs[m] for m in selected & kv))
        image = max(image, sum(costs[m] for m in selected - kv))
        cast_per_block = max(cast_per_block, sum(casts[m] for m in selected))
    return TopKCost(image, text, sum(costs[m] for m in remaining), weights, opt.rank, cast_per_block)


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
        if getattr(layer, "is_ostris_quantized", False):
            # Looking up .weight would dequantize the whole matrix for sizing.
            rows, elements, itemsize = layer.out_features, layer.out_features * layer.in_features, 4
        else:
            weight = layer.weight
            rows, elements, itemsize = weight.shape[0], weight.numel(), weight.element_size()
        largest = max(largest, elements)
        gradients += sum(p.numel() * p.element_size() for p in adapter.parameters() if p.requires_grad)
        saved = 12 * rows  # FP32 row statistics and gains
        if getattr(adapter, "_anima_rs_dora", None) is None:
            saved += (4 + itemsize) * elements
        if not adapter.use_w1:
            saved += 4 * adapter.lokr_w1_a.shape[0] * adapter.lokr_w1_b.shape[1]
        if not adapter.use_w2:
            saved += 4 * adapter.lokr_w2_a.shape[0] * adapter.lokr_w2_b.shape[1]
        costs[layer] = saved
    # Do not assume every block has the same layer filters. Allow space for
    # one replay, transient dense products/gradients and cleared grad buffers.
    per_block = max(sum(costs.get(m, 0) for m in b.modules()) for b in blocks)
    return LoKrCost(per_block, per_block + 16 * largest + gradients)


def factorized_cost(blocks, layers):
    """Budget actual LoKr factors or DoRA activations, including filtered KV."""
    costs, casts = {}, {}
    gradients = 0
    for adapter in layers:
        layer = adapter.org_module[0]
        params = [p for p in adapter.parameters() if p.requires_grad]
        gradients += sum(p.nbytes for p in params)
        casts[layer] = 2 * sum(p.numel() for p in params)
        compact = getattr(adapter, "_anima_rs_factorized", None) is not None
        if getattr(adapter, "_fast_linear", False):
            # Full LoKr uses a sentinel lora_dim, never a token dimension.
            features = adapter._in_m * adapter._out_k
            if not adapter.use_w2:
                features += adapter._in_m * adapter.lokr_w2_a.size(-1)
            costs[layer] = 0 if compact else 2 * features
        else:
            # Magnitude gradients need the base and, unless reconstructed,
            # the scaled residual. The down projection is always retained.
            costs[layer] = 2 * (adapter.lora_dim + (1 if compact else 2) * layer.out_features)
            casts[layer] += 12 * layer.out_features
    remaining = set(costs)
    image = text = per_block = 0
    for block in blocks:
        selected = costs.keys() & set(block.modules())
        remaining.difference_update(selected)
        kv = {block.attn2.to_k, block.attn2.to_v} if hasattr(block, "attn2") else set()
        image = max(image, sum(costs[m] for m in selected - kv))
        text = max(text, sum(costs[m] for m in selected & kv))
        per_block = max(per_block, sum(casts[m] for m in selected))
    return LoKrCost(per_block, gradients + sum(casts.values()), image, text, sum(costs[m] for m in remaining))


def _activation_cost(batch, tokens, context, width, rank, compact, lokr, topk):
    image = 2 * batch * tokens * width
    text = 2 * batch * context * width
    # Compact MLP backward regenerates the GELU output. Scratch is shared
    # across visits; the saved tensors remain live for each direct call.
    workspace = max(384 * _MIB, 32 * image + 4 * text)
    saved = (23 if compact else 27) * image + 4 * text + 2 * batch * (8 * tokens + 2 * context) * rank
    if lokr is not None:
        activations = batch * (tokens * lokr.image + context * lokr.text)
        workspace += lokr.workspace + activations + batch * max(tokens, context) * lokr.outside
        saved += lokr.per_block + activations
    if topk is not None:
        topk_block, scratch = topk.estimate(batch, tokens, context)
        workspace += scratch
        saved += topk_block
    return image, saved, workspace


def plan_counts(free, reserve_mib, batch, tokens, context, width, depth, rank, *,
                compact=False, minimum=0, cache=False, lokr=None, topk=None, looping=False):
    """Conservative BF16 cost model calibrated on Cosmos, including trainable AdaLN.

    Count only *additional* bytes relative to checkpointing every block. Each
    checkpoint still retains one input. Leave space for a transient backward
    workspace in addition to the user's headroom for the optimizer and allocator.
    """
    image, per_block, workspace = _activation_cost(batch, tokens, context, width, rank, compact, lokr, topk)
    checkpoint_inputs = depth * image
    if looping:
        # Depth already counts each visit. Also allow for the original
        # output, interpolation and mixed-row selection live at the same time.
        workspace += 3 * image
    spare = free - reserve_mib * _MIB - workspace - checkpoint_inputs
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


def reduced_routes(free, reserve_mib, batch, lengths, context, width, rank, checked, *,
                   compact=False, cache=False, first_grad=True, lokr=None, topk=None,
                   forward_only=(), detached=()):
    """Choose visit ordinals, not block IDs. Each grid has a different cost.

    lengths is grouped by outer slot so a repeated Range can traverse multiple
    grids while still respecting the user's resolution checkpoint selection.
    """
    tokens = tuple(n for group in lengths for n in group)
    costs = {n: _activation_cost(batch, n, context, width, rank, compact, lokr, topk)
             for n in set(tokens)}
    peak, _, workspace = costs[max(tokens)]
    # The two skip pairs, position tensors, and temporary expansion/selection
    # tensors remain outside the individual checkpoints.
    left = free - reserve_mib * _MIB - workspace - 4 * peak
    if len(tokens) > len(lengths):
        left -= 6 * peak  # initial and interpolated states, including skip rows
    for i, n in enumerate(tokens):
        if i in forward_only:
            continue
        image, saved, _ = costs[n]
        left -= image
        if i not in checked:
            left -= saved
    bypass, kept = set(), {}
    if cache:
        # The SDPA policy distinguishes self from cross by sequence lengths.
        # In particular a 256-token coarse grid must not cache a 512-token KV.
        for i in sorted(checked, key=lambda j: (tokens[j], j), reverse=True):
            n = tokens[i]
            if n < 1024 or n <= context or (i == 0 and not first_grad) or i in detached:
                continue
            image = costs[n][0]
            price = image + image // 8
            if price <= left:
                kept[i] = price
                left -= price
    # Prefer cheap coarse visits, then the suffix freed early in backward.
    for i in sorted(checked, key=lambda j: (tokens[j], -j)):
        upgrade = costs[tokens[i]][1] - kept.get(i, 0)
        if upgrade <= left:
            left -= upgrade
            kept.pop(i, None)
            bypass.add(i)
    return frozenset(bypass), frozenset(kept)


def loop_state_bytes(blocks, batch, tokens, width):
    """Extra BF16 reserve outside per-visit checkpoints, even at a final-block exit."""
    for block in blocks:
        if isinstance(block, _Reuse) and block.slot == block.opt.last_block:
            # One live input anchor. Each extra readout can retain grid skips,
            # restored tokens, output normalization and projection/loss buffers.
            grids = int(block.opt.inject) + 6 * block.supervised_passes
            return grids * 2 * batch * tokens * width
    return 0


def _loop_boundaries(blocks, counts):
    """Return forward-only calls and the first differentiable calls after a cut."""
    forward_only, detached = set(), set()
    start = 0
    for block, size in zip(blocks, counts):
        if isinstance(block, _Reuse) and block.opt.forward_only_passes:
            visits = block.forward_only_visits
            forward_only.update(start + i for i in visits)
            if not block.prefix_only:
                detached.add(start + visits.stop)
        start += size
    return frozenset(forward_only), frozenset(detached)


@lru_cache(maxsize=256)
def checked_calls(counts, percent):
    """Expand the user's resolution policy *after* selecting the outer slots."""
    slots = checkpoint_indices(len(counts), percent)
    if len(counts) == sum(counts):
        return slots
    checked = set()
    start = 0
    for i, size in enumerate(counts):
        if i in slots:
            checked.update(range(start, start + size))
        start += size
    return frozenset(checked)


@lru_cache(maxsize=256)
def extra_direct(depth, percent, affordable, counts=None):
    """Only bypass existing checkpoints. Keep all user-selected direct blocks."""
    checked = checked_calls(counts, percent) if counts else checkpoint_indices(depth, percent)
    additional = max(0, affordable - (depth - len(checked)))
    # Backward frees the suffix before replaying the first checkpoint.
    return frozenset(sorted(checked, reverse=True)[:additional])


class AdaptiveCheckpoints:
    """An instance belongs to a single transformer, never to an optimizer or a file."""
    def __init__(self, transformer, control, reserve_mib, rank, compact, log, replay=None, *,
                 lokr=None, topk=None, warmup=1):
        self.blocks = transformer.transformer_blocks  # live list, including after block compilation
        self.original = transformer._gradient_checkpointing_func
        self.inner = (getattr(self.original, "for_selected_block", self.original)
                      if isinstance(control, ResolutionCheckpointing) else self.original)
        self.control = control
        self.reserve_mib = reserve_mib
        self.rank = rank
        self.compact = compact
        self.lokr = lokr
        self.topk = topk
        self.warmup = warmup
        self.log = log
        self.replay = replay
        self._clear_routes()
        self.disabled = False
        self.last = {}
        self.warmed = False

    def _clear_routes(self):
        self.cached = frozenset()
        self.bypass = frozenset()
        self.loop_checked = frozenset()

    def on_oom(self):
        # Never retry an incomplete optimizer update or silently change the batch.
        if not self.disabled:
            self.disabled = True
            self._clear_routes()
            self.log("[Anima RS] OOM: reverting to configured checkpointing for the rest of this job")

    def _plan(self, args, lengths=None):
        pct = self.control.percent if self.control is not None else 100
        if not pct or len(args) < 2:
            return
        x, text = args[:2]
        if (not isinstance(x, torch.Tensor) or not isinstance(text, torch.Tensor)
                or not x.is_cuda or x.dtype != torch.bfloat16
                or x.ndim != 3 or text.ndim != 3 or text.shape[0] != x.shape[0]
                or (len(args) > 6 and args[6] is not None)):
            return
        # Loop scope changes the live list only for predictions that actually
        # repeat. A mixed row mask still executes each call on the full batch.
        counts = (tuple(map(len, lengths)) if lengths is not None else
                  tuple(b.call_count if isinstance(b, _Reuse) else 1 for b in self.blocks))
        depth = sum(counts)
        looping = depth != len(counts)
        if looping and lengths is None:
            # Even during warm-up, split a selected range into one checkpoint
            # per call so backward never has to materialize the whole range.
            self.loop_checked = frozenset(id(self.blocks[i]) for i in checkpoint_indices(len(counts), pct)
                                          if counts[i] > 1)
        if not self.warmed:
            # Adapters can have large optimizer states. Leave the first accumulation
            # window on the configured path before sampling available memory.
            self.warmup -= 1
            self.warmed = self.warmup <= 0
            return
        batch, tokens, width = x.shape
        try:
            free = memory_budget(x.device)
        except (AttributeError, KeyError, RuntimeError, NotImplementedError) as exc:
            self.disabled = True
            self._clear_routes()
            self.log(f"[Anima RS] No CUDA memory telemetry, keeping configured checkpoints: {exc}")
            return
        forward_only, detached = _loop_boundaries(self.blocks, counts) if looping else (frozenset(), frozenset())
        tracked = depth - len(forward_only)
        checked = checked_calls(counts, pct) - forward_only
        cache = (self.replay is not None and not self.replay.disabled and tokens >= 1024
                 and text.shape[1] < tokens and not any(arg is not None for arg in args[5:]))
        outside = loop_state_bytes(self.blocks, batch, tokens, width) if looping else 0
        free -= outside
        key = (batch, tokens, text.shape[1], pct, cache, lengths if lengths is not None else counts,
               forward_only, detached, outside)
        old = self.last.get(key)
        # The first visit to a bucket may need new allocator segments during
        # backward. Reserve a little more until we can observe fragmentation.
        if old is None:
            free -= 512 * _MIB
        if looping and self.topk is not None:
            # Repeated visits share master gradients, but can retain separate
            # BF16 casts of the same projection until the enclosing backward.
            free -= max(0, tracked - len(counts)) * self.topk.cast_per_block
        if lengths is not None:
            self.bypass, self.cached = reduced_routes(
                free, self.reserve_mib, batch, lengths, text.shape[1], width, self.rank, checked,
                compact=self.compact, cache=cache, first_grad=x.requires_grad, lokr=self.lokr, topk=self.topk,
                forward_only=forward_only, detached=detached,
            )
            self._report(key, old, batch, tokens, text.shape[1], pct, counts, checked, lengths, len(forward_only))
            return
        affordable, retained = plan_counts(
            free, self.reserve_mib, batch, tokens, text.shape[1], width, tracked, self.rank,
            compact=self.compact, minimum=tracked - len(checked), cache=cache,
            lokr=self.lokr, topk=self.topk, looping=looping,
        )
        if old is not None and affordable == old[0] + 1 and affordable < tracked:
            affordable = old[0]  # avoid jitter at an allocator boundary
            retained += int(cache)
        if forward_only:
            additional = max(0, affordable - (tracked - len(checked)))
            extra = frozenset(sorted(checked, reverse=True)[:additional])
        else:
            extra = extra_direct(depth, pct, affordable, counts)
        # A block can be visited many times with different inputs. Store only
        # the outer slot identity and local call ordinal, never a tensor.
        keys = []
        for block, size in zip(self.blocks, counts):
            if size == 1:
                keys.append(id(block))
            else:
                keys.extend((id(block), visit) for visit in range(size))
        self.bypass = frozenset(keys[i] for i in extra)
        # The first block often has a constant latent input. Its different
        # requires_grad flag would compile an extra graph for a single call.
        candidates = checked - extra - detached
        if not x.requires_grad:
            candidates = candidates - {0}
        self.cached = frozenset(keys[i] for i in sorted(candidates, reverse=True)[:retained])
        self._report(key, old, batch, tokens, text.shape[1], pct, counts, checked,
                     forward_only=len(forward_only))

    def _report(self, key, old, batch, tokens, context, pct, counts, checked, lengths=None, forward_only=0):
        depth = sum(counts)
        replay = len(checked) - len(self.bypass)
        affordable, retained = depth - replay - forward_only, len(self.cached)
        if old != (affordable, retained):
            if len(self.last) >= 128:
                self.last.clear()
            self.last[key] = (affordable, retained)
            self.log(f"[Anima RS] batch={batch}, tokens={tokens}, text={context}, "
                     f"direct={affordable}/{depth}, checkpoint={replay}, cache_self={retained}, "
                     f"configured={pct}%, headroom={self.reserve_mib} MiB"
                     + (f", loop_extra={depth - len(counts)}" if depth > len(counts) else "")
                     + (f", forward_only={forward_only}" if forward_only else "")
                     + (f", reduced_tokens={sum(map(sum, lengths))}" if lengths is not None else ""))

    def begin_reduced(self, args, lengths):
        """Fold/Route runs outside autograd replay and hands us plain blocks."""
        self._clear_routes()
        pct = self.control.percent if self.control is not None else 100
        checked = checked_calls(tuple(map(len, lengths)), pct)
        if not self.disabled and self.blocks[0].training and torch.is_grad_enabled():
            self._plan(args, lengths)

        def dispatch(ordinal, fn, inputs):
            if ordinal not in checked:
                return fn(*inputs)
            return self._dispatch(ordinal, fn, inputs, {}, self.inner)

        return dispatch

    def _dispatch(self, key, fn, args, kwargs, checkpoint):
        if key in self.bypass:
            return fn(*args, **kwargs)
        if (key in self.cached and not kwargs and args[0].requires_grad
                and not any(arg is not None for arg in args[5:])):
            result = self.replay(fn, args)
            if result is not None:
                return result
        return checkpoint(fn, *args, **kwargs)

    def __call__(self, fn, *args, **kwargs):
        if not self.disabled and fn is self.blocks[0]:
            self._clear_routes()
            if fn.training and torch.is_grad_enabled():
                self._plan(args)
        key = id(fn)
        split = key in self.loop_checked
        if isinstance(fn, _Reuse) and (fn.opt.forward_only_passes or fn.anchor is not None):
            # Even before warm-up, without telemetry or after an OOM, never
            # checkpoint the whole truncated recurrence and replay its prefix.
            pct = self.control.percent if self.control is not None else 100
            if (fn.prefix_only and fn.forward_only_visits) or fn.slot not in checkpoint_indices(len(self.blocks), pct):
                return fn(*args, **kwargs)
            split = True
        if split:
            # Checkpoint the original compiled block, never the temporary loop
            # wrapper. Each visit owns its own selective checkpoint context.
            def invoke(visit, block, inputs, kw):
                return self._dispatch(key if fn.call_count == 1 else (key, visit), block, inputs, kw, self.inner)

            return fn.run_checkpointed(args, kwargs, invoke)
        return self._dispatch(key, fn, args, kwargs, self.original)
