# SPDX-License-Identifier: Apache-2.0
"""Training-only activation savings for additive LoKr and standalone DoRA."""
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from toolkit.models.DoRA import DoRAModule
from toolkit.models.lokr import LokrModule
from ..optimizations import _dense_linear
from .adapters import _GeluDown, _plain, install_compact_mlp


def _factor_grad(x, weight, grad):
    # Match the eager einsum backward's operand order and strides. Swapping
    # the two sides of a reduction can change BF16 rounding at a midpoint.
    if weight.size(1) == 1:
        # A size-one contraction lowers to a broadcast product before sum.
        dw = (grad * x).sum((0, 1)).unsqueeze(-1)
        return (grad * weight[:, 0]).sum(-1, keepdim=True), dw
    rows = x.reshape(1, -1, weight.size(1))
    dy = grad.reshape(1, -1, weight.size(0))
    dw = torch.bmm(rows.transpose(1, 2), dy)[0].t()
    dx = torch.bmm(dy, weight.unsqueeze(0))
    return dx.reshape_as(x), dw.contiguous()


@torch.library.custom_op("aitk_anima::rs_kron_grad", mutates_args=())
def _kron_grad(grad: torch.Tensor, x: torch.Tensor, left: torch.Tensor,
               a: torch.Tensor, b: Optional[torch.Tensor], gelu: bool
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # The incoming gradient anchors reconstruction in the backward graph.
    # Rebuild only the right factor's projections, never a dense kron weight.
    act = F.gelu(x) if gelu else x
    rows = act.reshape(-1, left.size(1), act.size(-1) // left.size(1))
    dy = grad.reshape(-1, left.size(0), a.size(0))
    down = rows if b is None else torch.einsum("bqs,rs->bqr", rows, b)
    tmp = torch.einsum("bqs,os->bqo", down, a)
    dt, dleft = _factor_grad(tmp.transpose(1, 2), left, dy.transpose(1, 2))
    dx, da = _factor_grad(down, a, dt.transpose(1, 2))
    if b is None:
        return dx.reshape_as(x), dleft, da, x.new_empty(0)
    dx, db = _factor_grad(rows, b, dx)
    return dx.reshape_as(x), dleft, da, db


@_kron_grad.register_fake
def _kron_grad_fake(grad, x, left, a, b, gelu):
    return (x.new_empty(x.shape), left.new_empty(left.shape), a.new_empty(a.shape),
            x.new_empty(0) if b is None else b.new_empty(b.shape))


class _Kron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, act, pre, left, a, b, gelu):
        ctx.save_for_backward(pre, left, a, b)
        ctx.gelu = gelu
        rows = act.unflatten(-1, (left.size(1), act.size(-1) // left.size(1)))
        down = rows if b is None else torch.einsum("...qs,rs->...qr", rows, b)
        tmp = torch.einsum("...qs,os->...qo", down, a)
        return torch.einsum("...qo,pq->...po", tmp, left).flatten(-2)

    @staticmethod
    def backward(ctx, grad):
        pre, left, a, b = ctx.saved_tensors
        dx, dl, da, db = _kron_grad(grad, pre, left, a, b, ctx.gelu)
        # act owns the GELU derivative shared with the frozen base projection.
        return dx, None, dl, da, None if b is None else db, None


def compact_lokr(adapter, x, *, base_out=None, gelu=False):
    act = F.gelu(x) if gelu else x
    if base_out is None:
        base_out = adapter.org_forward(act)
    left, a, b = adapter._get_delta_factors()
    dtype = base_out.dtype
    pre = x.to(dtype)
    delta = _Kron.apply(act.to(dtype) if gelu else pre, pre, left.to(dtype) * adapter._runtime_scale,
                        a.to(dtype), None if b is None else b.to(dtype), gelu)
    multiplier = adapter.network_ref().torch_multiplier.mean().to(dtype)
    return (base_out + delta * multiplier).to(x.dtype)


@torch.library.custom_op("aitk_anima::rs_dora_gain_grad", mutates_args=())
def _gain_grad(grad: torch.Tensor, h: torch.Tensor, up: torch.Tensor,
               scale: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    return (grad * ((F.linear(h, up) * scale) * strength)).sum((0, 1), keepdim=True)


@_gain_grad.register_fake
def _gain_grad_fake(grad, h, up, scale, strength):
    return grad.new_empty((1, 1, grad.shape[-1]))


class _DoRAUp(torch.autograd.Function):
    """Keep rank-sized features instead of a second full-width DoRA output."""
    @staticmethod
    def forward(ctx, h, up, scale, strength, gain):
        ctx.save_for_backward(h, up, scale, strength, gain)
        return gain * ((F.linear(h, up) * scale) * strength)

    @staticmethod
    def backward(ctx, grad):
        h, up, scale, strength, gain = ctx.saved_tensors
        dg = _gain_grad(grad, h, up, scale, strength)
        dz = ((grad * gain) * strength) * scale
        return dz @ up, dz.flatten(0, 1).t() @ h.flatten(0, 1), None, None, dg


def compact_dora(adapter, x, *, gelu=False):
    down = adapter.lora_down.weight.to(x.dtype)
    if gelu:
        base, h = _GeluDown.apply(x, adapter.org_module[0].weight, down.contiguous(), False)
    else:
        base, h = adapter.org_forward(x), F.linear(x, down)
    multiplier = adapter.network_ref().torch_multiplier.to(h)
    if h.size(0) != multiplier.size(0):
        multiplier = multiplier.repeat_interleave(h.size(0) // multiplier.size(0))
    gain = adapter._magnitude_scale(base, multiplier, base.dtype == torch.bfloat16)
    delta = _DoRAUp.apply(h, adapter.lora_up.weight.to(h.dtype), adapter._runtime_scale,
                          multiplier.view(-1, 1, 1), gain)
    return base + ((gain - 1.0) * base + delta)


def _eligible(adapter):
    layer = adapter.org_module[0]
    if (not _dense_linear(layer) or layer._backward_hooks
            or getattr(layer.forward, "__self__", None) is not adapter
            or getattr(adapter.org_forward, "__func__", None) is not nn.Linear.forward
            or layer.weight.dtype not in (torch.bfloat16, torch.float32)
            or adapter._runtime_scale.requires_grad or getattr(adapter.network_ref().torch_multiplier, "requires_grad", False)
            or adapter.dropout or adapter.rank_dropout or adapter.module_dropout):
        return False
    if type(adapter) is DoRAModule:
        return _plain(adapter, DoRAModule)
    return type(adapter) is LokrModule and adapter._fast_linear and not adapter.weight_decompose


def install_factorized_linears(layers):
    dora = type(layers[0]) is DoRAModule
    count = 0
    for adapter in layers:
        if _eligible(adapter):
            adapter._anima_rs_factorized = compact_dora if dora else compact_lokr
            count += 1
    return count


def install_factorized(transformer, layers, log, device):
    dora = type(layers[0]) is DoRAModule
    count = install_factorized_linears(layers)
    mlps, _ = install_compact_mlp(transformer, device, log)
    log(f"[Anima RS] Compact {'DoRA' if dora else 'LoKr'} Linear={count}/{len(layers)}, "
        f"MLP={mlps}/{len(transformer.transformer_blocks)}")
    return mlps == len(transformer.transformer_blocks)
