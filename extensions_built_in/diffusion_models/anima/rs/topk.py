# SPDX-License-Identifier: Apache-2.0
"""Compact per-token TopKLoRA gates. Keep all learned projections and scales intact."""
from typing import Optional

import torch

from ..compiled_topk import hard_topk_mask


@torch.library.custom_op("aitk_anima::rs_topk_ste_grad", mutates_args=())
def _ste_grad(grad: torch.Tensor, z: torch.Tensor, keep: torch.Tensor,
              dynamic_k: Optional[torch.Tensor], k: int, temperature: float,
              relu: bool) -> torch.Tensor:
    # Keep softmax out of both the forward and AOTAutograd's saved tensors.
    # Match topk_features: round the mask gradient in the activation dtype
    # BEFORE promoting it, then cast back before adding the hard gradient.
    dtype = torch.float32 if z.dtype in (torch.bfloat16, torch.float16) else z.dtype
    prob = torch.softmax(z.to(dtype) / temperature, dim=-1)
    dp = (grad * z).to(dtype) * (dynamic_k if dynamic_k is not None else k)
    ds = torch.ops.aten._softmax_backward_data.default(dp, prob, -1, dtype)
    dz = grad * keep + (ds / temperature).to(z.dtype)
    return torch.ops.aten.threshold_backward.default(dz, z, 0.) if relu else dz


@_ste_grad.register_fake
def _ste_grad_fake(grad, z, keep, dynamic_k, k, temperature, relu):
    return torch.empty_like(z)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, host_k, dynamic_k, k, relu, ste, temperature):
        z = raw.relu() if relu else raw
        if host_k is None:
            indices = torch.topk(z, k, dim=-1, sorted=False).indices
            keep = torch.zeros_like(z, dtype=torch.bool).scatter_(-1, indices, True)
        else:
            # Identical tie breaking to the scheduled path. No device scalar
            # readback and no graph specialization on a changing K.
            keep = hard_topk_mask(z, host_k, True)
        ctx.ste = ste
        if ste:
            ctx.save_for_backward(z, keep, dynamic_k)
            ctx.k, ctx.temperature, ctx.relu = k, temperature, relu
        else:
            # In hard mode the whole derivative fits in one boolean mask.
            ctx.save_for_backward(keep & (z > 0) if relu else keep)
        return z * keep

    @staticmethod
    def backward(ctx, grad):
        if ctx.ste:
            z, keep, dynamic_k = ctx.saved_tensors
            dx = _ste_grad(grad, z, keep, dynamic_k, ctx.k, ctx.temperature, ctx.relu)
        else:
            (keep,) = ctx.saved_tensors
            dx = grad * keep
        return dx, None, None, None, None, None, None


def compact_gate(z, network):
    opt = network.topk_lora
    relu = opt.activation == "relu"
    ste = opt.gradient == "ste" and z.requires_grad
    schedule = getattr(network, "_anima_topk_schedule", None)
    if schedule is None:
        k = network.topk_k
        if k == z.shape[-1]:
            return z.relu() if relu else z
        host_k = dynamic_k = None
    else:
        k = 0
        host_k = schedule.host_k
        # Snapshot this visit's factor. At full rank there is no surrogate
        # term. Never save the scheduler's mutable scalar for backward.
        dynamic_k = schedule.scale * (schedule.scale < opt.rank) if ste else None
    return _Gate.apply(z, host_k, dynamic_k, k, relu, ste, float(opt.temperature))
