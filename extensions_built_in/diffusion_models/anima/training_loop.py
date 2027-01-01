"""Shared loop policy and per-prediction block reuse for image transformers."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import wraps
import math
import random

import torch
from torch import nn

from toolkit.util.anima_forward import forward_only_pass


@dataclass(frozen=True)
class LoopSettings:
    enabled: bool = False
    mode: str = "layer"
    first_block: int = 10
    last_block: int = 17
    passes: int = 2
    strength: float = 1.0
    probability: float = 1.0
    window: str = "progress"
    start_percent: float = 0.0
    end_percent: float = 0.4
    ref_steps: int = 30
    shift: float = 3.0
    min_timestep: int = 819
    max_timestep: int = 1000
    apply_to_samples: bool = False
    random_depth: bool = False
    min_passes: int = 1
    backprop_passes: int = 0
    input_injection: bool = False
    input_injection_strength: float = 0.1
    deep_supervision: bool = False
    deep_supervision_weight: float = 0.2

    @classmethod
    def parse(cls, raw, *, max_blocks=40):
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("train.anima_loop must be a mapping")
        try:
            opt = cls(**raw)
        except TypeError as exc:
            raise ValueError(f"Invalid train.anima_loop setting: {exc}") from exc
        if any(type(v) is not bool for v in (opt.enabled, opt.apply_to_samples, opt.random_depth,
                                             opt.input_injection, opt.deep_supervision)):
            raise ValueError("train.anima_loop switches must be booleans")
        if not opt.enabled:
            return opt
        if opt.mode not in ("layer", "range") or opt.window not in ("progress", "timestep"):
            raise ValueError("train.anima_loop: invalid mode or window")
        for key, lo, hi in (("first_block", 0, max_blocks - 1), ("last_block", 0, max_blocks - 1),
                           ("passes", 1, 8),
                           ("min_passes", 1, 8), ("backprop_passes", 0, 8),
                           ("ref_steps", 1, 1000), ("min_timestep", 1, 1000), ("max_timestep", 1, 1000)):
            value = getattr(opt, key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"train.anima_loop.{key} must be an integer in [{lo}, {hi}]")
        for key in ("strength", "probability", "start_percent", "end_percent", "shift",
                    "input_injection_strength", "deep_supervision_weight"):
            value = getattr(opt, key)
            lo, hi = (0.01, 100.) if key == "shift" else (0., 1.)
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"train.anima_loop.{key} must be in [{lo}, {hi}]")
        if opt.deep_supervision_weight == 1:
            raise ValueError("train.anima_loop.deep_supervision_weight must leave weight for the final prediction (< 1)")
        if opt.first_block > opt.last_block:
            raise ValueError("train.anima_loop: first_block exceeds last_block")
        if opt.random_depth and opt.min_passes > opt.passes:
            raise ValueError("train.anima_loop: min_passes exceeds passes")
        if opt.backprop_passes > opt.passes:
            raise ValueError("train.anima_loop: backprop_passes exceeds passes")
        if opt.window == "progress":
            if opt.start_percent >= opt.end_percent or opt.index(opt.start_percent) >= opt.index(opt.end_percent):
                raise ValueError("train.anima_loop: select at least one sampling step")
        elif opt.min_timestep > opt.max_timestep:
            raise ValueError("train.anima_loop: min_timestep exceeds max_timestep")
        return opt

    def index(self, percent):
        return math.ceil(self.ref_steps * percent - 1e-7)

    def boundary(self, percent):
        # ComfyUI ModelSamplingAuraFlow, 1000 discrete sigmas and simple scheduler.
        idx = self.index(percent)
        if idx >= self.ref_steps:
            return 0.
        u = 1. - int(idx * (1000 / self.ref_steps)) / 1000.
        return 1000 * self.shift * u / (1. + (self.shift - 1.) * u)

    def bounds(self):
        if self.window == "timestep":
            return self.min_timestep, self.max_timestep
        return self.boundary(self.end_percent), self.boundary(self.start_percent)

    def contains(self, t):
        lo, hi = self.bounds()
        if self.window == "timestep":
            return lo <= t <= hi
        return lo + 1e-7 < t <= hi + 1e-7

    @property
    def effective(self):
        return self.enabled and self.passes > 1 and self.strength > 0

    @property
    def forward_only_passes(self):
        """Number of whole passes preceding the differentiable suffix."""
        return max(0, self.passes - self.backprop_passes) if self.backprop_passes else 0

    @property
    def inject(self):
        return self.input_injection and self.input_injection_strength > 0 and self.effective

    @property
    def auxiliary_passes(self):
        # Never turn a deliberately truncated pass back into a training graph.
        if not self.effective or not self.deep_supervision or not self.deep_supervision_weight:
            return 0
        return self.passes - self.forward_only_passes - 1

    def check_depth(self, n):
        if self.enabled and self.last_block >= n:
            raise ValueError(f"train.anima_loop: last_block {self.last_block} outside loaded model (0..{n - 1})")


def _pairwise(fn, left, right):
    # Reduced Range loops carry the live skip tensors as well as the current
    # tokens. Interpolate and mask both, or an inactive row can change on unfold.
    if isinstance(left, tuple):
        return tuple(a if a is b else fn(a, b) for a, b in zip(left, right, strict=True))
    return fn(left, right)


def _cut_state(value, outer_pairs):
    if not isinstance(value, tuple):
        return value.detach()
    # A Fold/Route range may rebuild its skip pairs. Cut these together with
    # the tokens. Earlier skip connections that bypass the range stay live.
    return tuple(t if t is None or 0 < i <= 2 * outer_pairs else t.detach()
                 for i, t in enumerate(value))


@dataclass
class _RangeInput:
    """A live, prediction-local connection from the start of the repeated range."""
    value: torch.Tensor | None = None


class _Reuse(nn.Module):
    """Bind the original blocks and mask to this forward, including checkpoint replay."""

    def __init__(self, blocks, opt, mask, *, slot=None, prefix_only=False, anchor=None):
        super().__init__()
        # Preserve references, not copies. No new weights enter the optimizer.
        self.blocks = tuple(blocks)
        self.opt = opt
        self.mask = mask
        self.slot = slot
        self.prefix_only = prefix_only
        self.anchor = anchor
        self.supervised_passes = 0
        self.training = self.blocks[-1].training

    @property
    def call_count(self):
        # In range mode all but the last block of the first pass have already
        # run in their ordinary transformer slots.
        return 1 if self.prefix_only else 1 + (self.opt.passes - 1) * len(self.blocks)

    @property
    def forward_only_visits(self):
        """Local visit ordinals that must bypass checkpoints and replay."""
        if self.prefix_only:
            return range(int(bool(self.opt.forward_only_passes) and self.mask is None))
        skip = self.opt.forward_only_passes
        # In a mixed batch the normal pass is also the output for inactive
        # rows, so preserve its graph even when cutting the active recurrence.
        return range(int(self.mask is not None), 1 + (skip - 1) * len(self.blocks)) if skip else range(0)

    def visit_indices(self, slot):
        """Original block positions in the order run() will invoke them."""
        if self.prefix_only or self.opt.mode == "layer":
            return (slot,) * self.call_count
        return (slot,) + tuple(range(self.opt.first_block, slot + 1)) * (self.opt.passes - 1)

    def forward(self, hidden_states, *args, **kwargs):
        return self.run(hidden_states, lambda block, x: block(x, *args, **kwargs))

    def run_checkpointed(self, args, kwargs, dispatch):
        # Count every call, including untracked ones, in the same order used by RS.
        visits = iter(range(self.call_count))

        def invoke(block, hidden):
            visit = next(visits)
            if not torch.is_grad_enabled():
                return block(hidden, *args[1:], **kwargs)
            return dispatch(visit, block, (hidden, *args[1:]), kwargs)

        return self.run(args[0], invoke)

    def run(self, hidden_states, invoke, *, outer_pairs=0, align_input=None, observe=None):
        """Keep interpolation and row selection identical for every execution policy."""
        opt = self.opt
        last = self.blocks[-1]
        skip = opt.forward_only_passes
        if self.anchor is not None and self.slot == opt.first_block:
            # Capture outside the checkpoint and before any no-grad prefix.
            self.anchor.value = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
        with forward_only_pass() if skip and self.mask is None else nullcontext():
            first_output = invoke(last, hidden_states)
        if self.prefix_only:
            return first_output
        if opt.mode == "layer":
            base = first_output.detach() if skip else first_output
            with forward_only_pass() if skip else nullcontext():
                z = torch.lerp(hidden_states, base, 1. / opt.passes)
            for index in range(1, opt.passes):
                if observe is not None and index > skip:
                    observe(z if opt.strength == 1 else torch.lerp(base, z, opt.strength))
                with forward_only_pass() if index < skip else nullcontext():
                    if opt.inject:
                        z = torch.lerp(z, hidden_states, opt.input_injection_strength)
                    z = torch.lerp(z, invoke(last, z), 1. / opt.passes)
            result = z if opt.strength == 1 else torch.lerp(base, z, opt.strength)
        else:
            # Standard Anima passes the same conditioning to each Cosmos block.
            result = first_output
            for index in range(1, opt.passes):
                if observe is not None and index > skip:
                    observe(result)
                if index == skip:
                    result = _cut_state(result, outer_pairs)
                with forward_only_pass() if index < skip else nullcontext():
                    z = result
                    if self.anchor is not None:
                        # Restore the same grid before mixing. The restoration
                        # stack belongs to the current pass, not to the anchor.
                        if align_input is not None:
                            z = align_input(z)
                        hidden = z[0] if isinstance(z, tuple) else z
                        hidden = torch.lerp(hidden, self.anchor.value, opt.input_injection_strength)
                        z = (hidden, *z[1:]) if isinstance(z, tuple) else hidden
                    for block in self.blocks:
                        z = invoke(block, z)
                    result = z if opt.strength == 1 else _pairwise(
                        lambda a, b: torch.lerp(a, b, opt.strength), result, z)
        if self.mask is None:
            return result
        # When examples have different t, the inactive rows keep the normal output.
        def select(active, ordinary):
            mask = self.mask.view(-1, *([1] * (active.ndim - 1)))
            return torch.where(mask.to(active.device), active, ordinary)

        return _pairwise(select, result, first_output)


def _split_checkpoint(checkpoint, depth):
    """Manual Diffusers or resolution checkpointing, without an RS planner."""
    def call(fn, *args, **kwargs):
        if not isinstance(fn, _Reuse):
            return checkpoint(fn, *args, **kwargs)
        inner = checkpoint.for_slot(fn.slot, depth) if hasattr(checkpoint, "for_slot") else checkpoint
        if inner is None or (fn.prefix_only and fn.forward_only_visits):
            return fn(*args, **kwargs)
        return fn.run_checkpointed(args, kwargs, lambda _, b, a, kw: inner(b, *a, **kw))

    if hasattr(checkpoint, "for_slot"):
        call.for_slot = checkpoint.for_slot
    return call


def loop_slots(blocks, opt, mask):
    """Build per-prediction wrappers without modifying a registered ModuleList."""
    opt.check_depth(len(blocks))
    originals = tuple(blocks[i] for i in range(opt.first_block, opt.last_block + 1))
    if any(isinstance(b, _Reuse) for b in originals):
        raise RuntimeError("Anima training loop is already active")
    truncate = opt.forward_only_passes > 0
    # Range normally runs the first pass in the original slots. When every
    # example is active, also run its earlier slots without recording a graph.
    all_slots = opt.mode == "layer" or (truncate and mask is None)
    anchor = _RangeInput() if opt.mode == "range" and opt.inject else None
    slots = range(opt.first_block, opt.last_block + 1) if all_slots else (opt.last_block,)
    if anchor is not None and not all_slots and opt.first_block != opt.last_block:
        slots = (opt.first_block, opt.last_block)
    for idx in slots:
        prefix = opt.mode == "range" and idx < opt.last_block
        refs = originals if opt.mode == "range" and not prefix else (originals[idx - opt.first_block],)
        yield idx, _Reuse(refs, opt, mask, slot=idx, prefix_only=prefix, anchor=anchor)


def planned_visits(slots, supervision=None):
    """Include all shared decoder calls in the same per-prediction RS budget."""
    visits = [b.visit_indices(i) if isinstance(b, _Reuse) else (i,) for i, b in enumerate(slots)]
    if supervision is not None:
        for i, block in enumerate(slots):
            if isinstance(block, _Reuse) and i == block.opt.last_block:
                supervision.bind(block.opt, block.mask)
                block.supervised_passes = supervision.count
                for j in range(i + 1, len(slots)):
                    visits[j] = (j,) * (1 + supervision.count)
                break
    return tuple(visits)


@contextmanager
def reuse_blocks(transformer, opt, mask=None):
    blocks = transformer.transformer_blocks
    slots = dict(loop_slots(blocks, opt, mask))
    originals = {i: blocks[i] for i in slots}
    checkpoint = getattr(transformer, "_gradient_checkpointing_func", None)
    split = ((opt.forward_only_passes or (opt.inject and opt.mode == "range"))
             and callable(checkpoint) and not hasattr(checkpoint, "begin_reduced"))
    own = "_gradient_checkpointing_func" in vars(transformer)
    try:
        # Keep the very same list for ai-toolkit's per-resolution checkpoint selector.
        for idx, wrapper in slots.items():
            blocks[idx] = wrapper
        if split:
            transformer._gradient_checkpointing_func = _split_checkpoint(checkpoint, len(blocks))
        yield
    finally:
        if split:
            if own:
                transformer._gradient_checkpointing_func = checkpoint
            else:
                del transformer._gradient_checkpointing_func
        for idx in slots:
            blocks[idx] = originals[idx]


class AnimaTrainingLoop:
    def __init__(self, options, seed=None, *, label="Anima"):
        self.opt = options
        self.label = label
        seed = torch.initial_seed() if seed is None else seed
        self.rng = random.Random(seed)
        # Keep the probability gate, data/noise RNGs and Route stream independent.
        self.depth_rng = random.Random(seed ^ 0x414E494D41)
        self.depth_rows = {}
        self.truncated_rows = 0
        self.supervised_batches = self.auxiliary_exits = 0
        self.seen = self.eligible = self.looped = 0

    def new_supervision(self):
        if self.opt.auxiliary_passes and torch.is_grad_enabled():
            from .deep_supervision import LoopSupervision
            return LoopSupervision(self._record_supervision)
        return None

    def _record_supervision(self, count):
        # Count only actual loss mixtures, not previews or eligible depth draws.
        self.supervised_batches += 1
        self.auxiliary_exits += count
        if self.supervised_batches == 1:
            weight = self.opt.deep_supervision_weight
            print(f"[{self.label} Loop] Deep Supervision active: exits={count} "
                  f"final={1 - weight:g} auxiliary_total={weight:g}", flush=True)

    def report(self):
        opt = self.opt
        depths = f"{opt.min_passes}..{opt.passes}" if opt.random_depth else str(opt.passes)
        counts = ",".join(f"{p}:{n}" for p, n in sorted(self.depth_rows.items()))
        return (f"[{self.label} Loop] training rows={self.seen} in window={self.eligible} "
                f"looped={self.looped} mode={opt.mode} blocks={opt.first_block}.."
                f"{opt.last_block} passes={depths} probability={opt.probability:g}"
                + (f" depth_rows=[{counts}]" if opt.random_depth else "")
                + (f" backprop_passes={opt.backprop_passes} truncated_rows={self.truncated_rows}"
                   if opt.backprop_passes else "")
                + (f" injection={opt.input_injection_strength:g}" if opt.inject else "")
                + (f" supervision={opt.deep_supervision_weight:g} max_aux={opt.auxiliary_passes}"
                   f" supervised_batches={self.supervised_batches} auxiliary_exits={self.auxiliary_exits}"
                   if opt.deep_supervision else ""))

    def select(self, timestep, rows, scale=1., preview=False):
        """Draw once per prediction, independently of the block execution policy."""
        opt = self.opt
        if (not opt.effective or (preview and not opt.apply_to_samples)
                or (not preview and (not torch.is_grad_enabled() or opt.probability == 0))):
            return None, None
        # Compare before the training timestep is divided by 1000 and cast to bf16.
        values = timestep.detach().flatten().to(device="cpu", dtype=torch.float32).tolist()
        if len(values) == 1:
            values *= rows
        if len(values) != rows:
            raise ValueError(f"{self.label} loop requires one timestep per image or one shared timestep")
        selected = [opt.contains(t * scale) for t in values]
        count = sum(selected)
        if not preview:
            # One independent decision per eligible prediction. CFG pairs share it.
            if count and opt.probability < 1 and self.rng.random() >= opt.probability:
                selected = [False] * rows
            elif count:
                if opt.random_depth:
                    passes = (self.depth_rng.randint(opt.min_passes, opt.passes)
                              if opt.min_passes < opt.passes else opt.passes)
                    self.depth_rows[passes] = self.depth_rows.get(passes, 0) + count
                    # Bind this draw to the current forward. Checkpoint replay
                    # can occur after many other predictions have completed.
                    opt = replace(opt, passes=passes)
                if opt.forward_only_passes:
                    self.truncated_rows += count
                if opt.passes == 1:
                    selected = [False] * rows
            before = self.looped
            self.seen += rows
            self.eligible += count
            self.looped += sum(selected)
            if self.seen == rows or (self.looped and not before) or self.seen // 500 != (self.seen - rows) // 500:
                print(self.report(), flush=True)
        elif opt.backprop_passes:
            opt = replace(opt, backprop_passes=0)
        if not any(selected):
            return None, None
        mask = None if all(selected) else torch.tensor(selected, dtype=torch.bool, device=timestep.device)
        return opt, mask

    @contextmanager
    def scope(self, transformer, timestep, rows, scale=1., preview=False):
        opt, mask = self.select(timestep, rows, scale, preview)
        if opt is None:
            yield
            return
        with reuse_blocks(transformer, opt, mask):
            yield opt

    def sample(self, pipeline, **kwargs):
        """Optional deterministic training previews. Never consume the training RNG."""
        if not self.opt.effective or not self.opt.apply_to_samples:
            return pipeline(**kwargs)
        transformer = pipeline.transformer
        original = transformer.forward
        own = "forward" in vars(transformer)

        @wraps(original)
        def preview_forward(*args, **kw):
            x = kw["hidden_states"] if "hidden_states" in kw else args[0]
            t = kw["timestep"] if "timestep" in kw else args[1]
            # Diffusers Anima passes a rounded, normalized bf16 timestep to the
            # transformer. The guider still has the precise scheduler value.
            scale = 1000.
            get_state = getattr(getattr(pipeline, "guider", None), "get_state", None)
            if get_state is not None:
                raw = get_state().get("timestep")
                if torch.is_tensor(raw):
                    t = raw
                    scale /= pipeline.scheduler.config.num_train_timesteps
            with self.scope(transformer, t, x.shape[0], scale=scale, preview=True):
                return original(*args, **kw)

        transformer.forward = preview_forward
        try:
            return pipeline(**kwargs)
        finally:
            if own:
                transformer.forward = original
            else:
                delattr(transformer, "forward")
