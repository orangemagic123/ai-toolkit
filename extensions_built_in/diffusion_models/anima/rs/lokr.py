# SPDX-License-Identifier: Apache-2.0
"""Compact LoKr + DoRA projections on frozen Anima Linear layers."""
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from toolkit.models.lokr import LokrModule
from ..optimizations import _dense_linear
from .adapters import _gelu_weight_grad, install_compact_mlp


def _direction(base, left, right, scale, multiplier):
    delta = (left[:, None, :, None] * right[None, :, None, :]).reshape_as(base)
    if scale is not None:
        delta = delta * scale
    # The two BF16 rounding points precede DoRA's FP32 row normalization.
    return base + delta.to(base.dtype) * multiplier


@torch.library.custom_op("aitk_anima::rs_lokr_weight_grad", mutates_args=())
def _weight_grad(dy: torch.Tensor, x: torch.Tensor, base: torch.Tensor, left: torch.Tensor,
                 right: torch.Tensor, scale: Optional[torch.Tensor], multiplier: torch.Tensor,
                 gelu: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    # Couple reconstruction to the incoming gradient. A stand-alone opaque
    # operation can still be hoisted into the forward by AOTAutograd's min-cut
    # partitioner, retaining the dense direction through the entire block.
    act = F.gelu(x) if gelu else x
    dw = dy.t() @ act.to(dy.dtype).reshape(-1, x.shape[-1])
    return dw, _direction(base, left, right, scale, multiplier)


@_weight_grad.register_fake
def _weight_grad_fake(dy, x, base, left, right, scale, multiplier, gelu):
    return dy.new_empty(base.shape), base.new_empty(base.shape)


def _weight(direction, gain):
    return (direction.to(gain.dtype) * gain).to(direction.dtype)


class _DoRAProjection(torch.autograd.Function):
    """Retain neither the FP32 direction nor the effective BF16 weight.

    Keep the live direction and gain as differentiable inputs. PyTorch still
    computes the original Kronecker, rank factor and magnitude gradients.
    Only the frozen base and small factors are needed to rebuild the direction.
    """
    @staticmethod
    def forward(ctx, x, direction, gain, base, left, right, scale, multiplier, gelu, precision):
        ctx.save_for_backward(x, gain, base, left, right, scale, multiplier)
        ctx.gelu = gelu
        ctx.precision = precision
        return F.linear(F.gelu(x) if gelu else x, _weight(direction, gain))

    @staticmethod
    def backward(ctx, grad):
        x, gain, base, left, right, scale, multiplier = ctx.saved_tensors
        dy = grad.reshape(-1, grad.shape[-1])
        if ctx.precision is not None:
            from .lokr_triton import row_grad
            dw = _gelu_weight_grad(dy, x) if ctx.gelu else dy.t() @ x.reshape(-1, x.shape[-1])
            strength = multiplier.bfloat16().float() if ctx.precision == "bf16" else multiplier
            weight, ddirection, dgain = row_grad(base, left, right, strength, gain.contiguous(), dw.contiguous())
        else:
            dw, direction = _weight_grad(dy, x, base, left, right, scale, multiplier, ctx.gelu)
            weight = _weight(direction, gain) if ctx.needs_input_grad[0] else None
            dw = dw.to(base.dtype).to(gain.dtype)
            dgain = (dw * direction.to(gain.dtype)).sum(dim=1, keepdim=True)
            ddirection = (dw * gain).to(base.dtype)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = (dy @ weight.to(dy.dtype)).view_as(x).to(x.dtype)
            if ctx.gelu:
                dx = torch.ops.aten.gelu_backward.default(dx, x)
        return dx, ddirection, dgain, None, None, None, None, None, None, None


def compact_linear(adapter, x, gelu=False):
    base = adapter.org_module[0].weight.detach()
    multiplier = adapter.network_ref().torch_multiplier.mean()
    left, right, down = adapter._get_delta_factors()
    if down is not None:
        right = right @ down
    scale = None if getattr(adapter, "_anima_full_dora", False) else adapter._runtime_scale
    direction = _direction(base, left, right, scale, multiplier)
    magnitude = adapter.dora_scale
    norm = torch.linalg.vector_norm(direction.detach(), dim=1, keepdim=True, dtype=magnitude.dtype)
    gain = 1 + multiplier * (magnitude / norm.clamp_min(torch.finfo(magnitude.dtype).eps) - 1)
    precision = getattr(adapter, "_anima_rs_row_precision", None)
    if precision and (not base.is_cuda or base.dtype != torch.bfloat16 or scale is not None
                      or not base.is_contiguous() or any(t.dtype != torch.float32 or not t.is_contiguous()
                                                         for t in (left, right, multiplier, gain))):
        precision = None
    # Detached copies are views for replay only. Gradients flow through the
    # two live tensor arguments, including for factorized LoKr and non-unit alpha.
    return _DoRAProjection.apply(
        x.to(base.dtype), direction, gain, base, left.detach(), right.detach(),
        scale, multiplier.detach(), gelu, precision,
    ).to(x.dtype)


def _eligible(adapter):
    layer = adapter.org_module[0]
    return (type(adapter) is LokrModule and adapter.weight_decompose and not adapter.cp
            and _dense_linear(layer) and not layer._backward_hooks
            and getattr(layer.forward, "__self__", None) is adapter
            and getattr(adapter.org_forward, "__func__", None) is nn.Linear.forward
            and layer.weight.dtype in (torch.bfloat16, torch.float32)
            and adapter.dora_scale.dtype == torch.float32
            and not adapter._runtime_scale.requires_grad
            and not getattr(adapter.network_ref().torch_multiplier, "requires_grad", False)
            and not (adapter.dropout or adapter.rank_dropout or adapter.module_dropout))


def install_lokr_linears(layers, log, device=None):
    count = fused = 0
    kernels = None
    qualified = {}
    if device is not None and device.type == "cuda":
        try:
            from . import lokr_triton as kernels
        except (ImportError, RuntimeError, AttributeError, OSError) as exc:
            log(f"[Anima RS] Using PyTorch LoKr + DoRA gradients: {str(exc)[:160]}")
    for adapter in layers:
        if not _eligible(adapter):
            continue
        adapter._anima_rs_dora = compact_linear
        count += 1
        if kernels is None or not getattr(adapter, "_anima_full_dora", False):
            continue
        layout = kernels.layout(adapter.org_module[0].weight, adapter.lokr_w1, adapter.lokr_w2)
        if layout is None:
            continue
        if layout not in qualified:
            try:
                qualified[layout] = kernels.preflight(device, *layout)
            except Exception as exc:
                qualified[layout] = None
                log(f"[Anima RS] Using PyTorch LoKr + DoRA gradients at {layout}: {str(exc)[:160]}")
        if qualified[layout] is not None:
            adapter._anima_rs_row_precision = qualified[layout]
            fused += 1
    return count, fused


def install_lokr(transformer, layers, log, device=None):
    count, fused = install_lokr_linears(layers, log, device)
    mlps, routed = install_compact_mlp(transformer, device, log)
    log(f"[Anima RS] Compact LoKr+DoRA Linear={count}/{len(layers)}, "
        f"MLP={mlps}/{len(transformer.transformer_blocks)}, Triton gradients={fused}"
        + (f", Triton TopKLoRA projections={routed}" if routed else ""))
    return mlps == len(transformer.transformer_blocks)
