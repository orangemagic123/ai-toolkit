"""Select Diffusers checkpoint calls per microbatch, including compiled blocks."""
from contextlib import contextmanager
from functools import lru_cache
import math

from torch.nn import ModuleList


@lru_cache(maxsize=256)
def checkpoint_indices(n, pct):
    amount = (n * pct + 50) // 100
    return frozenset(i for i in range(n) if ((i + 1) * amount) // n != (i * amount) // n)


class ResolutionCheckpointing:
    def __init__(self, config, resolutions, vae_scale=8):
        self.default = config.gradient_checkpointing_percent
        self.by_resolution = config.gradient_checkpointing_by_resolution
        self.resolutions = sorted(set(resolutions) or self.by_resolution.keys())
        self.vae_scale = vae_scale
        self.percent = 100

    @contextmanager
    def for_batch(self, batch):
        items = getattr(batch, "file_items", None)
        config = getattr(items[0], "dataset_config", None) if items else None
        resolution = getattr(config, "resolution", None)
        if resolution is None and self.resolutions:
            tensor = getattr(batch, "latents", None)
            scale = self.vae_scale
            if tensor is None:
                tensor, scale = getattr(batch, "tensor", None), 1
            if tensor is not None and tensor.ndim >= 3:
                size = math.sqrt(tensor.shape[-2] * tensor.shape[-1]) * scale
                resolution = min(self.resolutions, key=lambda res: abs(res - size))
        previous = self.percent
        self.percent = self.by_resolution.get(int(resolution), self.default) if resolution else self.default
        try:
            yield
        finally:
            self.percent = previous

    def _wrap(self, original, lists):
        def checkpoint(fn, *args, **kwargs):
            pct = self.percent
            if pct <= 0:
                return fn(*args, **kwargs)
            if pct < 100:
                # block_compile replaces entries after installation. Keep the lists live.
                for blocks in lists:
                    for i, block in enumerate(blocks):
                        if fn is block:
                            if i not in checkpoint_indices(len(blocks), pct):
                                return fn(*args, **kwargs)
                            return original(fn, *args, **kwargs)
            # Preserve checkpointing for calls that do not identify a block.
            return original(fn, *args, **kwargs)
        # A selected composite block can checkpoint its inner calls separately.
        # Do not re-select them by their positions in the outer ModuleList.
        checkpoint.for_selected_block = original
        # Fold/Route invokes the original blocks while a Loop slot is wrapped.
        # Resolve by outer position before running the individual visits.
        checkpoint.for_slot = lambda i, n: original if i in checkpoint_indices(n, self.percent) else None
        return checkpoint

    def install(self, model, log):
        counts = {}
        for path, module in model.named_modules():
            original = getattr(module, "_gradient_checkpointing_func", None)
            if not callable(original):
                continue
            lists = []
            for name, child in module.named_children():
                if isinstance(child, ModuleList) and (name.endswith(("blocks", "layers")) or name == "resnets"):
                    lists.append(child)
                    counts[f"{path}.{name}".lstrip(".")] = len(child)
            module._gradient_checkpointing_func = self._wrap(original, lists)
        resolved = {res: self.by_resolution.get(res, self.default) for res in self.resolutions}
        log(f"Gradient checkpointing (%) by resolution: {resolved}, default={self.default}%, "
            f"block counts: {counts or 'no recognized Diffusers block lists'}")
