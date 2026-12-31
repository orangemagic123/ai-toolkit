"""Training-only image token reduction for the 28-block Anima Base transformer.

Enter only for a training prediction. A checkpoint captures the individual block
and its already reduced inputs, so backward never resamples or repeats a fold.
"""
from contextlib import contextmanager

import torch


def check_transformer(transformer):
    if (len(transformer.transformer_blocks) != 28
            or tuple(transformer.config.patch_size) != (1, 2, 2)):
        raise ValueError("Anima Fold/Route requires Anima Base with 28 blocks and 1x2x2 patches")


def _pool(x, h, w):
    # Duplicate the final row/column on odd grids. Every original token then
    # belongs to exactly one cell, including in arbitrary aspect-ratio buckets.
    b, _, d = x.shape
    grid = x.reshape(b, h, w, d)
    if h % 2:
        grid = torch.cat((grid, grid[:, -1:]), dim=1)
    if w % 2:
        grid = torch.cat((grid, grid[:, :, -1:]), dim=2)
    cells = grid.reshape(b, (h + 1) // 2, 2, (w + 1) // 2, 2, d)
    return cells.mean((2, 4)).reshape(b, -1, d)


def _fold(x, rope, h, w):
    # Average the complex phases and return to the unit circle.
    c, s = (_pool(t.unsqueeze(0), h, w)[0] for t in rope)
    inv = (c.square() + s.square()).clamp_min(1e-12).rsqrt()
    return _pool(x, h, w), (c * inv, s * inv)


def _unfold(x, high, low, h, w):
    b, _, d = high.shape
    delta = (x - low).reshape(b, (h + 1) // 2, 1, (w + 1) // 2, 1, d)
    if h % 2 or w % 2:
        delta = delta.expand(-1, -1, 2, -1, 2, -1).flatten(1, 2).flatten(2, 3)
        return high + delta[:, :h, :w].reshape_as(high)
    return (high.reshape(b, h // 2, 2, w // 2, 2, d) + delta).reshape_as(high)


class _ReducedForward:
    """Own the two skip connections for just one forward, outside compiled blocks."""
    def __init__(self, blocks, h, w, rng, checkpoint):
        self.blocks = blocks
        self.h, self.w = h, w
        self.rng = rng
        self.checkpoint = checkpoint
        self.index = 0
        self.stack = []
        self.rope = None

    def __call__(self, block, x, text, timestep, temb, rope, *rest):
        i = self.index
        if i >= len(self.blocks) or block is not self.blocks[i]:
            raise RuntimeError("Anima Fold/Route received unexpected block order")
        self.index += 1
        if i == 0:
            if (x.ndim != 3 or x.shape[1] != self.h * self.w
                    or not isinstance(rope, tuple) or len(rope) != 2
                    or any(t.ndim != 2 or t.shape[0] != x.shape[1] for t in rope)
                    or timestep.ndim != 2 or temb.ndim != 2):
                raise ValueError("Anima Fold/Route requires a single image grid and per-image timestep")
            self.rope = rope
        if any(t is not None for t in rest):
            raise ValueError("Anima Fold/Route does not support extra positional, mask or ControlNet block inputs")

        # 2 full -> 2 quarter -> 18 sixteenth -> 4 quarter -> 2 full.
        if i in (2, 4):
            high, phases, indices = x, self.rope, None
            if self.rng is None:
                x, self.rope = _fold(high, phases, self.h, self.w)
            else:
                size = x.shape[1]
                keep = (size + 3) // 4
                indices = torch.randperm(size, device=x.device, generator=self.rng)[:keep].sort().values
                x = high.index_select(1, indices)
                self.rope = tuple(t.index_select(0, indices) for t in phases)
            self.stack.append((high, x, phases, self.h, self.w, indices))
            self.h, self.w = (self.h + 1) // 2, (self.w + 1) // 2
        elif i in (22, 26):
            high, low, self.rope, self.h, self.w, indices = self.stack.pop()
            if indices is None:
                x = _unfold(x, high, low, self.h, self.w)
            else:
                x = high.index_copy(1, indices, x)
        args = (x, text, timestep, temb, self.rope, *rest)
        if self.checkpoint is not None:
            return self.checkpoint(block, *args)
        return block(*args)


class TokenFolding:
    """Select the reduced phase by absolute training step and leave sampling untouched."""
    def __init__(self, transformer, options, steps, log):
        check_transformer(transformer)
        options.check_fold_steps(steps)
        self.mode = options.fold_mode
        self.until = steps - options.fold_dense_tail
        self.direct = options.fold_direct
        self.checkpoint = (transformer._gradient_checkpointing_func
                           if transformer.gradient_checkpointing else None)
        self.log = log
        self.active = False
        self.last_phase = None
        self.seed = torch.initial_seed()
        self.rng = None
        self.log(f"[Anima Fold] EXPERIMENTAL {self.mode}: 1..{self.until} of {steps} steps, "
                 f"full-grid tail={options.fold_dense_tail}, "
                 f"reduced-phase checkpoints={'off' if self.direct or self.checkpoint is None else 'configured'}. "
                 "Changes the training signal. Sampling and validation keep the full grid.")

    @contextmanager
    def for_step(self, step):
        self.active = step < self.until
        self.step = step
        if self.active != self.last_phase:
            self.last_phase = self.active
            phase = self.mode if self.active else "full grid"
            self.log(f"[Anima Fold] step {step + 1}: {phase}")
        try:
            yield
        finally:
            self.active = False
            self.rng = None

    def on_oom(self):
        if self.last_phase and self.direct and self.checkpoint is not None:
            self.direct = False
            self.log("[Anima Fold] OOM: restoring configured checkpointing for remaining reduced steps")

    @contextmanager
    def for_prediction(self, transformer, latent):
        if not self.active or not torch.is_grad_enabled():
            yield
            return
        if latent.ndim != 5 or latent.shape[2] != 1 or any(n % 2 for n in latent.shape[-2:]):
            raise ValueError("Anima Fold/Route expects single images with even VAE latent dimensions")
        if self.mode == "route" and self.rng is None:
            # A private stream per absolute step, advancing with each microbatch.
            # Do not perturb the noise or timestep RNG or draw again on replay.
            self.rng = torch.Generator(device=latent.device).manual_seed((self.seed + self.step) % (2**64))
        h, w = latent.shape[-2:]
        dispatch = _ReducedForward(transformer.transformer_blocks, h // 2, w // 2, self.rng,
                                   None if self.direct else self.checkpoint)
        # Cosmos enters its per-block dispatcher only when this flag is on.
        # Restore exactly what was present, including the RS planner or no hook.
        prior = transformer.gradient_checkpointing
        had_func = "_gradient_checkpointing_func" in vars(transformer)
        original = getattr(transformer, "_gradient_checkpointing_func", None)
        try:
            transformer.gradient_checkpointing = True
            transformer._gradient_checkpointing_func = dispatch
            yield
            if dispatch.index != 28 or dispatch.stack:
                raise RuntimeError("Anima Fold/Route did not traverse all 28 Cosmos blocks")
        finally:
            transformer.gradient_checkpointing = prior
            if had_func:
                transformer._gradient_checkpointing_func = original
            else:
                del transformer._gradient_checkpointing_func
