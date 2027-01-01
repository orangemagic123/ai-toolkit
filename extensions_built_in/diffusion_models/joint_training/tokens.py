"""Reduce only noisy image tokens. Text, references and their order stay intact."""
from contextlib import contextmanager

import torch

from ..anima.token_folding import _pool, _unfold


class JointReduction:
    def __init__(self, options, steps, log, label):
        options.check_fold_steps(steps)
        self.mode = options.fold_mode
        self.until = steps - options.fold_dense_tail
        self.direct = options.fold_direct
        self.log, self.label = log, label
        self.seed = torch.initial_seed()
        self.rng = None
        self.active = False
        self.last_phase = None
        log(f"[{label} Fold] EXPERIMENTAL {self.mode} through step {self.until}/{steps}, "
            f"full-grid tail={options.fold_dense_tail}. Only noisy image tokens are reduced.")

    @contextmanager
    def for_step(self, step):
        self.active = step < self.until
        self.step = step
        if self.active != self.last_phase:
            self.last_phase = self.active
            self.log(f"[{self.label} Fold] step {step + 1}: {self.mode if self.active else 'full grid'}")
        try:
            yield
        finally:
            self.active = False
            self.rng = None

    def generator(self, device):
        if self.mode == "route" and self.rng is None:
            self.rng = torch.Generator(device=device).manual_seed((self.seed + self.step) % (2 ** 64))
        return self.rng

    def on_oom(self):
        if self.last_phase and self.direct:
            self.direct = False
            self.log(f"[{self.label} Fold] OOM: restoring configured checkpointing")


def grid_levels(depth):
    """Scale Anima's 2/2/18/4/2 schedule to the actual number of blocks."""
    a, b, c, d = ((n * depth + 14) // 28 for n in (2, 4, 22, 26))
    return (0,) * a + (1,) * (b - a) + (2,) * (c - b) + (1,) * (d - c) + (0,) * (depth - d)


def _splice(x, start, count, insert):
    return torch.cat((x[:, :start], insert, x[:, start + count:]), dim=1)


def _pool_rope(rope, h, w, krea):
    # Krea carries interleaved 2x2 rotation matrices. MOSS keeps two halves
    # [sin, cos] per head. Pool phases in FP32, then restore unit length.
    flat = _pool(rope.flatten(2).float(), h, w)
    if krea:
        phase = flat.reshape(*flat.shape[:2], *rope.shape[2:])
        norm = phase[..., 0, :].square().sum(-1, keepdim=True).unsqueeze(-1)
    else:
        phase = flat
        s, c = phase.chunk(2, -1)
        norm = (s.square() + c.square()).repeat(1, 1, 2)
    return (phase * norm.clamp_min(1e-12).rsqrt()).to(rope.dtype)


class ImageGrids:
    """One prediction's token layouts, masks, RoPE and reusable Route indices."""
    def __init__(self, arch, start, grid, rope, modulation, mask, isolate_split, reduction, *, pack=False):
        self.krea = arch == "krea2"
        self.pack = pack
        self.start = start
        h, w = grid
        self.grids = (grid, ((h + 1) // 2, (w + 1) // 2))
        self.sizes = [h * w]
        self.routes = []
        self.args = []
        self._record(rope, modulation, mask, isolate_split)
        if reduction is None:
            return
        if start < 0 or start + h * w > rope.shape[1]:
            raise ValueError("Invalid image token span for joint Fold/Route")
        rng = reduction.generator(rope.device)
        for h, w in self.grids:
            n = self.sizes[-1]
            image = rope[:, start:start + n]
            if rng is None:
                reduced = _pool_rope(image, h, w, self.krea)
                route = None
            else:
                route = torch.randperm(n, device=rope.device, generator=rng)[:(n + 3) // 4].sort().values
                reduced = image.index_select(1, route)
            self.routes.append(route)
            size = reduced.shape[1]
            self.sizes.append(size)
            if mask is not None:
                # Every noisy image position has identical mask semantics.
                # Preserve both axes for asymmetric edit / reference isolation.
                select = torch.arange(rope.shape[1], device=rope.device)
                keep = torch.cat((select[:start + size], select[start + n:]))
                mask = mask.index_select(-1, keep)
                if mask.size(-2) != 1:
                    mask = mask.index_select(-2, keep)
            rope = _splice(rope, start, n, reduced)
            if isinstance(modulation, tuple):
                mod, ref, split = modulation
                modulation = (mod, ref, split - n + size)
            if isolate_split is not None:
                isolate_split = isolate_split - n + size
            self._record(rope, modulation, mask, isolate_split)

    def _record(self, rope, modulation, mask, isolate_split):
        if self.pack and mask is not None and mask.shape[-2] == 1:
            from .ops import packed_rows
            mask = packed_rows(mask, isolate_split)
            isolate_split = None
        if self.krea:
            self.args.append((modulation, rope, mask))
        else:
            self.args.append((rope, modulation, mask, isolate_split))

    def move(self, state, target):
        # Range loops can move backwards across grid boundaries. Rebuild
        # each skip on descent and keep only the image span in its stack.
        x, *stack = state
        level = len(stack) // 2
        if level == target:
            return state
        size = self.sizes[level]
        image = x[:, self.start:self.start + size]
        while level > target:
            level -= 1
            low, high = stack.pop(), stack.pop()
            route = self.routes[level]
            image = (_unfold(image, high, low, *self.grids[level]) if route is None
                     else high.index_copy(1, route, image))
        while level < target:
            high = image
            route = self.routes[level]
            if route is None:
                image = _pool(high, *self.grids[level])
                stack.extend((high, image))
            else:
                image = high.index_select(1, route)
                stack.extend((high, None))
            level += 1
        return (_splice(x, self.start, size, image), *stack)
