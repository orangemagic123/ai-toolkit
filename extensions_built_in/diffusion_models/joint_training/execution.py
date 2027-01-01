"""One immutable depth decision for an entire joint transformer prediction."""
from dataclasses import dataclass, replace

import torch
from torch.utils.checkpoint import checkpoint

from toolkit.util.gradient_checkpointing import checkpoint_indices
from ..anima.training_loop import _Reuse, loop_slots, planned_visits
from .tokens import ImageGrids, grid_levels


@dataclass
class JointPrediction:
    arch: str
    loop: object = None
    mask: object = None
    reduction: object = None
    memory: object = None
    checkpointing: object = None
    accelerated: bool = False
    supervision: object = None

    def _slots(self, blocks, skip):
        # The unconditional MOSS branch can omit layers. A repeated Range must
        # never reintroduce a skipped layer, even at either end of the range.
        positions = [i for i in range(len(blocks)) if i not in skip]
        slots = [blocks[i] for i in positions]
        opt = self.loop
        if opt is not None:
            opt.check_depth(len(blocks))
            selected = [j for j, i in enumerate(positions) if opt.first_block <= i <= opt.last_block]
            if selected:
                local = replace(opt, first_block=selected[0], last_block=selected[-1])
                for j, wrapper in loop_slots(slots, local, self.mask):
                    slots[j] = wrapper
        return positions, slots

    def run(self, model, blocks, x, rope, modulation, mask, grid, *,
            image_start=0, isolate_split=None, skip=()):
        positions, slots = self._slots(blocks, skip)
        if not slots:
            return x
        pack = self.accelerated and getattr(model, "_joint_flash", False)
        grids = ImageGrids(self.arch, image_start, grid, rope, modulation, mask, isolate_split,
                           self.reduction, pack=pack)
        levels = grid_levels(len(blocks)) if self.reduction else (0,) * len(blocks)
        target = [levels[i] for i in positions]
        visits = planned_visits(slots, self.supervision)
        enabled = (torch.is_grad_enabled() and model.gradient_checkpointing
                   and not (self.reduction and self.reduction.direct))
        pct = getattr(self.checkpointing, "percent", 100) if enabled else 0
        checked = checkpoint_indices(len(blocks), pct)
        direct = cached = frozenset()
        if checked and self.memory is not None:
            lengths = tuple(tuple(x.shape[1] - grids.sizes[0] + grids.sizes[target[j]] for j in group)
                            for group in visits)
            bounded = mask is None or (pack and mask.shape[-2] == 1)
            direct, cached = self.memory.plan(x, slots, lengths, pct, bounded)
        ordinal = 0
        state = (x,)
        for i, block in enumerate(slots):
            state = grids.move(state, target[i])
            observe = self.supervision.observer(i, state[1:]) if self.supervision is not None else None
            indices = iter(visits[i])
            check = positions[i] in checked

            def call(fn, hidden, level):
                nonlocal ordinal
                current = ordinal
                ordinal += 1
                args = (hidden, *grids.args[level])
                # Checkpoint only the original block and the already selected
                # tokens. Neither sampling nor grid transitions run on replay.
                if not check or current in direct or not torch.is_grad_enabled():
                    return fn(*args)
                if current in cached and hidden.requires_grad:
                    out = self.memory.replay(fn, args)
                    if out is not None:
                        return out
                return checkpoint(fn, *args, use_reentrant=False)

            if isinstance(block, _Reuse) and block.opt.mode == "range":
                def invoke(fn, current):
                    level = target[next(indices)]
                    hidden, *skips = grids.move(current, level)
                    return (call(fn, hidden, level), *skips)

                state = block.run(
                    state, invoke, outer_pairs=min(target[j] for j in visits[i]),
                    align_input=lambda current: grids.move(current, target[block.opt.first_block]),
                    observe=observe,
                )
            else:
                def run(fn, hidden):
                    return call(fn, hidden, target[next(indices)])

                hidden = (block.run(state[0], run, observe=observe) if isinstance(block, _Reuse)
                          else run(block, state[0]))
                state = (hidden, *state[1:])
            if self.supervision is not None:
                self.supervision.advance(i, grids.move, target[i], lambda x: call(block, x, target[i]))
        if ordinal != sum(map(len, visits)):
            raise RuntimeError("Unexpected joint transformer loop visit count")
        if self.supervision is not None:
            self.supervision.states = [grids.move(s, 0) for s in self.supervision.states]
        return grids.move(state, 0)[0]


def preview_options(model, timestep, scale=1.):
    """Samples always use full grids, the configured maximum and no training RNG."""
    loop = getattr(model, "training_loop", None)
    if loop is None or not loop.opt.apply_to_samples:
        return {}
    opt, mask = loop.select(timestep, timestep.numel(), scale=scale, preview=True)
    if opt is None:
        return {}
    return {"joint_prediction": JointPrediction(model.arch, opt, mask)}
