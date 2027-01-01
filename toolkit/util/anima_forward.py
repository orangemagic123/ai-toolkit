"""Distinguish Anima's untracked training passes from validation and inference."""
from contextlib import contextmanager
from threading import local

import torch


# Dynamo can guard this thread-local boolean in a full-graph block. Keep the
# ordinary grad-enabled path independent of the flag and of the sampled depth.
_state = local()


def anima_training_forward():
    return torch.is_grad_enabled() or getattr(_state, "forward_only", False)


@contextmanager
def forward_only_pass():
    """Run the same training projections and attention without storing a graph."""
    previous = getattr(_state, "forward_only", False)
    cache = torch.is_autocast_cache_enabled()
    try:
        _state.forward_only = True
        # Never reuse a no-grad cast of a shared trainable weight in the tail.
        torch.set_autocast_cache_enabled(False)
        with torch.no_grad():
            yield
    finally:
        torch.set_autocast_cache_enabled(cache)
        _state.forward_only = previous
