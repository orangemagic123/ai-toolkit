"""Per-visit dispatch for Anima Base token reduction and shared auxiliary exits.

Enter only for a training prediction. A checkpoint captures the individual block
and its already reduced inputs, so backward never resamples or repeats a fold.
"""
from contextlib import contextmanager

import torch

from .training_loop import _Reuse, planned_visits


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


# Two outer full-grid pairs, six intermediate blocks and 18 coarse blocks.
_LEVELS = (0,) * 2 + (1,) * 2 + (2,) * 18 + (1,) * 4 + (0,) * 2


class _ReducedForward:
    """Own one prediction's grids. Only the final per-visit call is checkpointed."""

    def __init__(self, blocks, h, w, rng, checkpoint, planner=None, *, dense=False, supervision=None):
        self.blocks = blocks
        self.supervision = supervision
        self.levels = (0,) * len(blocks) if dense else _LEVELS
        self.dense = dense
        self.grids = ((h, w), ((h + 1) // 2, (w + 1) // 2))
        first = h * w
        if rng is None:
            sizes = (first, self.grids[1][0] * self.grids[1][1], ((h + 3) // 4) * ((w + 3) // 4))
        else:
            sizes = (first, (first + 3) // 4, (first + 15) // 16)
        self.visits = planned_visits(blocks, supervision)
        self.lengths = tuple(tuple(sizes[self.levels[j]] for j in group) for group in self.visits)
        self.rng = rng
        self.routes = {}
        self.phases = {}
        self.stack = ()
        self.index = self.ordinal = 0
        self.checkpoint = checkpoint
        self.planner = planner
        self.dispatch = None

    def _move(self, state, target):
        # A repeated Range can cross either boundary in either direction.
        # Reuse positions and RoPE, but rebuild the skips from the new input.
        x, *stack = state
        while len(stack) // 2 > target:
            low, high = stack.pop(), stack.pop()
            level = len(stack) // 2
            if self.rng is None:
                x = _unfold(x, high, low, *self.grids[level])
            else:
                x = high.index_copy(1, self.routes[level], x)
        while len(stack) // 2 < target:
            level = len(stack) // 2
            high = x
            if self.rng is None:
                if level + 1 in self.phases:
                    x = _pool(high, *self.grids[level])
                else:
                    x, self.phases[level + 1] = _fold(high, self.phases[level], *self.grids[level])
                stack.extend((high, x))
            else:
                if level not in self.routes:
                    size = high.shape[1]
                    order = torch.randperm(size, device=x.device, generator=self.rng)
                    indices = self.routes[level] = order[:(size + 3) // 4].sort().values
                    self.phases[level + 1] = tuple(t.index_select(0, indices) for t in self.phases[level])
                x = high.index_select(1, self.routes[level])
                stack.extend((high, None))
        return (x, *stack)

    def __call__(self, block, x, text, timestep, temb, rope, *rest):
        i = self.index
        if i >= len(self.blocks) or block is not self.blocks[i]:
            raise RuntimeError("Anima Fold/Route received unexpected block order")
        self.index += 1
        if not self.dense and any(t is not None for t in rest):
            raise ValueError("Anima Fold/Route does not support extra positional, mask or ControlNet block inputs")
        if i == 0:
            if not self.dense and (x.ndim != 3 or x.shape[1] != self.lengths[0][0]
                    or not isinstance(rope, tuple) or len(rope) != 2
                    or any(t.ndim != 2 or t.shape[0] != x.shape[1] for t in rope)
                    or timestep.ndim != 2 or temb.ndim != 2):
                raise ValueError("Anima Fold/Route requires a single image grid and per-image timestep")
            self.phases[0] = rope
            self.output_condition = (timestep, temb)
            if self.planner is not None:
                self.dispatch = self.planner((x, text, timestep, temb, rope, *rest), self.lengths)

        # Layer lerp needs the input and output at the same resolution.
        level = self.levels[i]
        state = self._move((x, *self.stack), level)
        observe = self.supervision.observer(i, state[1:]) if self.supervision is not None else None
        checkpoint = self.checkpoint
        if self.dispatch is None and hasattr(checkpoint, "for_slot"):
            checkpoint = checkpoint.for_slot(i, len(self.blocks))

        def visit(fn, hidden, level):
            args = (hidden, text, timestep, temb, self.phases[level], *rest)
            self.ordinal += 1
            if not torch.is_grad_enabled():
                return fn(*args)
            if self.dispatch is not None:
                return self.dispatch(self.ordinal - 1, fn, args)
            if checkpoint is not None:
                return checkpoint(fn, *args)
            return fn(*args)

        if isinstance(block, _Reuse) and block.opt.mode == "range":
            positions = iter(self.visits[i])

            def invoke(fn, current):
                level = self.levels[next(positions)]
                hidden, *skips = self._move(current, level)
                return (visit(fn, hidden, level), *skips)

            # Only skip pairs that bypass every visit are outside the loop
            # state. Their gradients must survive a truncated Range.
            outer_pairs = min(self.levels[j] for j in self.visits[i])
            result = block.run(
                state, invoke, outer_pairs=outer_pairs,
                align_input=lambda current: self._move(current, self.levels[block.opt.first_block]),
                observe=observe,
            )
            self.stack = result[1:]
            return result[0]
        self.stack = state[1:]
        if isinstance(block, _Reuse):
            return block.run(state[0], lambda fn, hidden: visit(fn, hidden, level), observe=observe)
        output = visit(block, state[0], level)
        if self.supervision is not None:
            self.supervision.advance(i, self._move, level, lambda x: visit(block, x, level))
        return output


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

    def for_prediction(self, transformer, latent, supervision=None):
        return prediction_scope(transformer, latent, self, supervision)


@contextmanager
def prediction_scope(transformer, latent, folding=None, supervision=None):
    """Use the same visit scheduler on a reduced grid or during a dense tail."""
    reduced = folding is not None and folding.active
    if not torch.is_grad_enabled() or (not reduced and supervision is None):
        yield
        return
    pt, ph, pw = transformer.config.patch_size
    h, w = latent.shape[-2:]
    if latent.ndim != 5 or pt != 1 or latent.shape[2] != 1 or h % ph or w % pw:
        raise ValueError("Anima Fold/Route and supervision require single images aligned to the patch size")
    if reduced and folding.mode == "route" and folding.rng is None:
        # A private stream per absolute step. All exits share the same routes.
        folding.rng = torch.Generator(device=latent.device).manual_seed((folding.seed + folding.step) % (2**64))
    # Cosmos enters its per-block dispatcher only when this flag is on.
    # Restore exactly what was present, including the RS planner or no hook.
    prior = transformer.gradient_checkpointing
    had_func = "_gradient_checkpointing_func" in vars(transformer)
    original = getattr(transformer, "_gradient_checkpointing_func", None)
    checkpoint = original if prior else None
    if reduced:
        checkpoint = None if folding.direct else folding.checkpoint
    planner = getattr(original, "begin_reduced", None) if checkpoint is not None else None
    blocks = transformer.transformer_blocks
    dispatch = _ReducedForward(blocks, h // ph, w // pw, folding.rng if reduced else None,
                               checkpoint, planner, dense=not reduced, supervision=supervision)
    try:
        transformer.gradient_checkpointing = True
        transformer._gradient_checkpointing_func = dispatch
        yield
        if dispatch.index != len(blocks) or dispatch.stack or dispatch.ordinal != sum(map(len, dispatch.visits)):
            raise RuntimeError(f"Anima did not traverse all {len(blocks)} Cosmos blocks and scheduled visits")
        if supervision is not None:
            def readout(hidden):
                # Cosmos uses (patch_h, patch_w, patch_t, channel) for unpatchify.
                tokens = transformer.proj_out(transformer.norm_out(hidden, *dispatch.output_condition))
                grid = tokens.unflatten(2, (ph, pw, -1)).unflatten(1, (h // ph, w // pw))
                return grid.permute(0, 5, 1, 3, 2, 4).reshape(tokens.shape[0], -1, h, w)

            supervision.decode(readout, dispatch._move)
    finally:
        transformer.gradient_checkpointing = prior
        if had_func:
            transformer._gradient_checkpointing_func = original
        else:
            del transformer._gradient_checkpointing_func
