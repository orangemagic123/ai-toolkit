"""Optional Anima block reuse. The training objective and exported weights stay unchanged."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
import math
import random

import torch
from torch import nn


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

    @classmethod
    def parse(cls, raw):
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("train.anima_loop must be a mapping")
        try:
            opt = cls(**raw)
        except TypeError as exc:
            raise ValueError(f"Invalid train.anima_loop setting: {exc}") from exc
        if type(opt.enabled) is not bool or type(opt.apply_to_samples) is not bool:
            raise ValueError("train.anima_loop switches must be booleans")
        if not opt.enabled:
            return opt
        if opt.mode not in ("layer", "range") or opt.window not in ("progress", "timestep"):
            raise ValueError("train.anima_loop: invalid mode or window")
        for key, lo, hi in (("first_block", 0, 39), ("last_block", 0, 39), ("passes", 1, 8),
                           ("ref_steps", 1, 1000), ("min_timestep", 1, 1000), ("max_timestep", 1, 1000)):
            value = getattr(opt, key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"train.anima_loop.{key} must be an integer in [{lo}, {hi}]")
        for key in ("strength", "probability", "start_percent", "end_percent", "shift"):
            value = getattr(opt, key)
            lo, hi = (0.01, 100.) if key == "shift" else (0., 1.)
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"train.anima_loop.{key} must be in [{lo}, {hi}]")
        if opt.first_block > opt.last_block:
            raise ValueError("train.anima_loop: first_block exceeds last_block")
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

    def check_depth(self, n):
        if self.enabled and self.last_block >= n:
            raise ValueError(f"train.anima_loop: last_block {self.last_block} outside loaded model (0..{n - 1})")


def _pairwise(fn, left, right):
    # Reduced Range loops carry the live skip tensors as well as the current
    # tokens. Interpolate and mask both, or an inactive row can change on unfold.
    if isinstance(left, tuple):
        return tuple(a if a is b else fn(a, b) for a, b in zip(left, right, strict=True))
    return fn(left, right)


class _Reuse(nn.Module):
    """Bind the original blocks and mask to this forward, including checkpoint replay."""

    def __init__(self, blocks, opt, mask):
        super().__init__()
        # Preserve references, not copies. No new weights enter the optimizer.
        self.blocks = tuple(blocks)
        self.opt = opt
        self.mask = mask
        self.training = self.blocks[-1].training

    @property
    def call_count(self):
        # In range mode all but the last block of the first pass have already
        # run in their ordinary transformer slots.
        return 1 + (self.opt.passes - 1) * len(self.blocks)

    def visit_indices(self, slot):
        """Original block positions in the order run() will invoke them."""
        if self.opt.mode == "layer":
            return (slot,) * self.call_count
        return (slot,) + tuple(range(self.opt.first_block, slot + 1)) * (self.opt.passes - 1)

    def forward(self, hidden_states, *args, **kwargs):
        return self.run(hidden_states, lambda block, x: block(x, *args, **kwargs))

    def run(self, hidden_states, invoke):
        """Keep interpolation and row selection identical for every execution policy."""
        opt = self.opt
        last = self.blocks[-1]
        first_output = invoke(last, hidden_states)
        if opt.mode == "layer":
            z = torch.lerp(hidden_states, first_output, 1. / opt.passes)
            for _ in range(1, opt.passes):
                z = torch.lerp(z, invoke(last, z), 1. / opt.passes)
            result = z if opt.strength == 1 else torch.lerp(first_output, z, opt.strength)
        else:
            # Standard Anima passes the same conditioning to each Cosmos block.
            result = first_output
            for _ in range(1, opt.passes):
                z = result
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


@contextmanager
def reuse_blocks(transformer, opt, mask=None):
    blocks = transformer.transformer_blocks
    opt.check_depth(len(blocks))
    originals = tuple(blocks[i] for i in range(opt.first_block, opt.last_block + 1))
    if any(isinstance(b, _Reuse) for b in originals):
        raise RuntimeError("Anima training loop is already active")
    slots = [opt.last_block] if opt.mode == "range" else range(opt.first_block, opt.last_block + 1)
    try:
        # Keep the very same list for ai-toolkit's per-resolution checkpoint selector.
        for idx in slots:
            refs = originals if opt.mode == "range" else (originals[idx - opt.first_block],)
            blocks[idx] = _Reuse(refs, opt, mask)
        yield
    finally:
        for idx in slots:
            blocks[idx] = originals[idx - opt.first_block]


class AnimaTrainingLoop:
    def __init__(self, options, seed=None):
        self.opt = options
        self.rng = random.Random(torch.initial_seed() if seed is None else seed)
        self.seen = self.eligible = self.looped = 0

    def report(self):
        return (f"[Anima Loop] training rows={self.seen} in window={self.eligible} "
                f"looped={self.looped} mode={self.opt.mode} blocks={self.opt.first_block}.."
                f"{self.opt.last_block} passes={self.opt.passes} probability={self.opt.probability:g}")

    @contextmanager
    def scope(self, transformer, timestep, rows, scale=1., preview=False):
        opt = self.opt
        if (not opt.effective or (preview and not opt.apply_to_samples)
                or (not preview and (not torch.is_grad_enabled() or opt.probability == 0))):
            yield
            return
        # Compare before the training timestep is divided by 1000 and cast to bf16.
        values = timestep.detach().flatten().to(device="cpu", dtype=torch.float32).tolist()
        if len(values) == 1:
            values *= rows
        if len(values) != rows:
            raise ValueError("Anima loop requires one timestep per image or one shared timestep")
        selected = [opt.contains(t * scale) for t in values]
        count = sum(selected)
        if not preview:
            # One independent decision per eligible prediction. CFG pairs share it.
            if count and opt.probability < 1 and self.rng.random() >= opt.probability:
                selected = [False] * rows
            before = self.looped
            self.seen += rows
            self.eligible += count
            self.looped += sum(selected)
            if self.seen == rows or (self.looped and not before) or self.seen // 500 != (self.seen - rows) // 500:
                print(self.report(), flush=True)
        if not any(selected):
            yield
            return
        mask = None if all(selected) else torch.tensor(selected, dtype=torch.bool, device=timestep.device)
        with reuse_blocks(transformer, opt, mask):
            yield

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
