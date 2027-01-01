"""Auxiliary exits for one primary prediction. Never store graphs on a model."""
import torch


class LoopSupervision:
    """Decode intermediate states with the real shared suffix, head and loss.

    Exits live outside checkpointed functions. Each one carries its own skip
    tensors through the exact same grid transitions as the final prediction.
    """
    def __init__(self, on_mix=None):
        self.on_mix = on_mix
        self.count = 0
        self.exit_slot = None
        self.mask = None
        self.weight = 0.
        self.states = []
        self.predictions = []

    def bind(self, opt, mask):
        self.count = opt.auxiliary_passes
        self.exit_slot = opt.last_block
        self.mask = mask
        self.weight = opt.deep_supervision_weight

    def observer(self, slot, skips):
        if not self.count or slot != self.exit_slot:
            return None

        def capture(value):
            # Range returns the whole grid state. Layer repeats a single
            # block, so the skip stack is shared by its intermediate exits.
            self.states.append(value if isinstance(value, tuple) else (value, *skips))

        return capture

    def advance(self, slot, move, level, visit):
        if not self.count or slot <= self.exit_slot:
            return
        for i, state in enumerate(self.states):
            x, *skips = move(state, level)
            self.states[i] = (visit(x), *skips)

    def decode(self, head, restore=None):
        if len(self.states) != self.count:
            raise RuntimeError("Unexpected number of intermediate loop states")
        for state in self.states:
            if restore is not None:
                state = restore(state, 0)
            if len(state) != 1:
                raise RuntimeError("Loop supervision did not restore the full image grid")
            self.predictions.append(head(state[0]))
        self.states.clear()

    def transform(self, fn):
        self.predictions = [fn(p) for p in self.predictions]

    def mix(self, final_loss, loss_fn):
        """Blend per element before timestep weights, masks or batch reduction."""
        if not self.count:
            return final_loss
        if len(self.predictions) != self.count:
            raise RuntimeError("Loop supervision did not decode every exit")
        auxiliary = sum(loss_fn(p) for p in self.predictions) / self.count
        if auxiliary.shape != final_loss.shape:
            raise ValueError("Loop supervision requires matching loss shapes")
        blended = torch.lerp(final_loss, auxiliary, self.weight)
        if self.mask is not None:
            # The two halves of a CFG batch share timesteps and the depth draw.
            batch = final_loss.shape[0]
            if self.mask.numel() not in (batch, 2 * batch):
                raise ValueError("Inconsistent loop supervision batch mask")
            mask = self.mask[:batch].to(final_loss.device).reshape(batch, *([1] * (final_loss.ndim - 1)))
            blended = torch.where(mask, blended, final_loss)
        if self.on_mix is not None:
            self.on_mix(self.count)
        return blended
