# SPDX-License-Identifier: Apache-2.0
# RS stages.py / projection.py adapted to ai-toolkit LoRA and Cosmos GELU.
"""Reduce saved activations without nesting checkpoints around compiled layers."""
import torch
from torch import nn
from torch.nn import functional as F
from diffusers.models.activations import GELU
from diffusers.models.attention import FeedForward

from toolkit.lora_special import LoRAModule, TopKLoRAModule
from toolkit.util.anima_forward import anima_training_forward
from ..optimizations import _projection_adapter


def _plain(adapter, kind=LoRAModule):
    if (type(adapter) is not kind or getattr(adapter, "full_rank", False) or adapter.nora_mode == "continuous"
            or adapter.org_module[0]._backward_hooks or adapter._runtime_scale.requires_grad
            or adapter.dropout or adapter.rank_dropout or adapter.module_dropout
            or hasattr(adapter, "scalar") or getattr(adapter, "lora_mid", None) is not None):
        return False
    for layer in (adapter.lora_down, adapter.lora_up):
        if (type(layer) is not nn.Linear or layer.bias is not None or "forward" in vars(layer)
                or layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks
                or hasattr(layer, "_hf_hook") or hasattr(layer, "_memory_manager")):
            return False
    return True


@torch.library.custom_op("aitk_anima::rs_gelu_weight_grad", mutates_args=())
def _gelu_weight_grad(dh: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # An opaque backward-only boundary keeps AOTAutograd from commoning this
    # GELU with the forward one and retaining the large activation anyway.
    return dh.t() @ F.gelu(x).flatten(0, 1)


@_gelu_weight_grad.register_fake
def _gelu_weight_grad_fake(dh, x):
    return dh.new_empty((dh.shape[1], x.shape[-1]))


class _ExpandRouted(torch.autograd.Function):
    """Fuse only the expansion. Autograd must pass dh through the Top-K gate."""
    @staticmethod
    def forward(ctx, base, h, up, scale, strength):
        from .projection import expand
        ctx.save_for_backward(h, up, scale, strength)
        return expand(base, h, up, scale, strength)

    @staticmethod
    def backward(ctx, grad):
        h, up, scale, strength = ctx.saved_tensors
        dz = ((grad * strength) * scale).flatten(0, 1)
        return grad, (dz @ up).view_as(h), dz.t() @ h.flatten(0, 1), None, None


class _GeluDown(torch.autograd.Function):
    """Keep Top-K routing outside this projection, including its STE derivative."""
    @staticmethod
    def forward(ctx, x, weight, down, fused):
        ctx.fused = fused
        ctx.save_for_backward(x, weight, down)
        act = F.gelu(x)
        return F.linear(act, weight), F.linear(act, down)

    @staticmethod
    def backward(ctx, grad, dh):
        x, weight, down = ctx.saved_tensors
        ddown = _gelu_weight_grad(dh.flatten(0, 1), x)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = grad @ weight
            if ctx.fused:
                from .projection import expand
                dx = expand(dx, dh.contiguous(), down, None, None)
            else:
                dx = dx + dh @ down
            dx = torch.ops.aten.gelu_backward.default(dx, x)
        return dx, None, ddown, None


class _Projection(torch.autograd.Function):
    """Save pre-GELU and low-rank features. Rebuild only GELU for dA, never the base GEMM."""
    @staticmethod
    def forward(ctx, x, weight, down, up, scale, strength, gelu, fused):
        ctx.gelu = gelu
        ctx.fused = fused
        act = F.gelu(x) if gelu else x
        h = F.linear(act, down)
        ctx.save_for_backward(x, weight, down, up, h, scale, strength)
        base = F.linear(act, weight)
        if fused and not gelu:
            from .projection import expand
            return expand(base, h, up, scale, strength)
        return base + (F.linear(h, up) * scale) * strength

    @staticmethod
    def backward(ctx, grad):
        x, weight, down, up, h, scale, strength = ctx.saved_tensors
        dy = grad.flatten(0, 1)
        dz = ((grad * strength) * scale).flatten(0, 1)
        dh = dz @ up
        dup = dz.t() @ h.flatten(0, 1)
        ddown = _gelu_weight_grad(dh, x) if ctx.gelu else dh.t() @ x.flatten(0, 1)
        dx = None
        if ctx.needs_input_grad[0]:
            base = dy @ weight
            if ctx.fused and ctx.gelu:
                from .projection import expand
                dx = expand(base.view_as(x), dh.view_as(h), down, None, None)
            else:
                dx = (base + (dh @ down)).view_as(x)
            if ctx.gelu:
                dx = torch.ops.aten.gelu_backward.default(dx, x)
        return dx, None, ddown, dup, None, None, None, None


def _active(net, batch):
    return (net.is_active and not net.is_merged_in and net._multiplier != 0
            and net.torch_multiplier.ndim == 1 and net.torch_multiplier.size(0) in (1, batch)
            and not net.torch_multiplier.requires_grad)


class CompactFeedForward:
    def __init__(self, ff, adapter):
        self.original = ff.forward
        self.project = ff.net[0].proj
        self.output = ff.net[2]
        self.adapter = adapter
        self.first = None

    @classmethod
    def create(cls, ff):
        if type(ff) is not FeedForward or "forward" in vars(ff) or len(ff.net) != 3:
            return None
        act, drop, output = ff.net
        if (type(act) is not GELU or act.approximate != "none" or type(drop) is not nn.Dropout
                or drop.p or "forward" in vars(act) or "forward" in vars(drop)
                or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                       or hasattr(m, "_hf_hook") or hasattr(m, "_memory_manager") for m in ff.net)):
            return None
        # A compact LoKr or DoRA projection owns its own backward pass.
        adapter = getattr(output.forward, "__self__", None)
        if (getattr(adapter, "_anima_rs_dora", None) is not None or
                getattr(adapter, "_anima_rs_factorized", None) is not None):
            return cls(ff, adapter)
        adapter = _projection_adapter(output)
        if getattr(adapter, "_anima_rs_topk", None) is not None and _plain(adapter, TopKLoRAModule):
            return cls(ff, adapter)
        return cls(ff, adapter) if _plain(adapter) else None

    def _can_fuse(self, x):
        return (self.first is not None and self.first.training and not self.project.weight.requires_grad
                and self.first._runtime_scale.device == x.device and x.is_cuda and x.dtype == torch.bfloat16
                and 0 < x.numel() < 2**28)

    def __call__(self, hidden_states, *args, **kwargs):
        adapter = self.adapter
        net = adapter.network_ref()
        if (args or kwargs or hidden_states.ndim != 3 or not anima_training_forward()
                or not adapter.training or not _active(net, hidden_states.size(0))
                or self.output.weight.requires_grad or hidden_states.dtype != self.output.weight.dtype):
            return self.original(hidden_states, *args, **kwargs)
        compact = getattr(adapter, "_anima_rs_dora", None) or getattr(adapter, "_anima_rs_factorized", None)
        if compact is not None:
            return compact(adapter, self.project(hidden_states), gelu=True)
        fused = self._can_fuse(hidden_states)
        strength = net.torch_multiplier.to(hidden_states).reshape(-1, 1, 1).contiguous()
        gate = getattr(adapter, "_anima_rs_topk", None)
        if gate is not None:
            if fused:
                h = F.linear(hidden_states, self.first.lora_down.weight.to(hidden_states.dtype))
                z = _ExpandRouted.apply(
                    F.linear(hidden_states, self.project.weight), gate(h, net).contiguous(),
                    self.first.lora_up.weight.to(hidden_states.dtype).contiguous(),
                    self.first._runtime_scale, strength,
                )
            else:
                z = self.project(hidden_states)
            base, down = _GeluDown.apply(
                z, self.output.weight, adapter.lora_down.weight.to(z.dtype).contiguous(), fused,
            )
            delta = F.linear(gate(down, net), adapter.lora_up.weight.to(z.dtype))
            return base + (delta * adapter._runtime_scale) * strength.to(delta)
        # Only the two width-8192 products warrant a separate Triton dispatch.
        # Narrow products remain native PyTorch operations.
        if fused:
            z = _Projection.apply(
                hidden_states, self.project.weight, self.first.lora_down.weight.to(hidden_states.dtype),
                self.first.lora_up.weight.to(hidden_states.dtype).contiguous(),
                self.first._runtime_scale, strength, False, True,
            )
        else:
            z = self.project(hidden_states)
        # Keep the original FP32 Parameters, optimizer, and per-sample multipliers.
        return _Projection.apply(
            z, self.output.weight, adapter.lora_down.weight.to(z.dtype).contiguous(),
            adapter.lora_up.weight.to(z.dtype), adapter._runtime_scale, strength, True, fused,
        )


def _enable_projection(forward, device, qualified, log):
    second = forward.adapter
    kind = type(second)
    if kind not in (LoRAModule, TopKLoRAModule):
        return
    first = _projection_adapter(forward.project)
    if kind is TopKLoRAModule and (getattr(first, "_anima_rs_topk", None) is None
                                   or first._anima_rs_topk is not second._anima_rs_topk):
        return
    if (not _plain(first, kind) or not _plain(second, kind) or first.network_ref() is not second.network_ref()
            or first.lora_dim != second.lora_dim or not 1 <= first.lora_dim <= 128
            or forward.project.weight.shape != (8192, 2048) or forward.output.weight.shape != (2048, 8192)
            or forward.project.weight.dtype != torch.bfloat16 or forward.output.weight.dtype != torch.bfloat16
            or first._runtime_scale.dtype not in (torch.float32, torch.bfloat16)):
        return
    rank = first.lora_dim
    if rank not in qualified:
        try:
            from .projection import preflight
            preflight(device, rank)
        except Exception as exc:
            qualified[rank] = False
            name = "TopKLoRA" if kind is TopKLoRAModule else "LoRA"
            log(f"[Anima RS] Using PyTorch {name} products at rank {rank}: {str(exc)[:180]}")
        else:
            qualified[rank] = True
    if qualified[rank]:
        forward.first = first


def install_compact_mlp(transformer, device, log):
    count = fused = 0
    qualified = {}
    for block in transformer.transformer_blocks:
        forward = CompactFeedForward.create(block.ff)
        if forward is not None:
            if device is not None and device.type == "cuda":
                _enable_projection(forward, device, qualified, log)
                fused += int(forward.first is not None)
            # Dynamo specializes a callable object on its identity. A bound
            # method lets all blocks with the same layout share one graph.
            block.ff.forward = forward.__call__
            count += 1
    return count, fused


def install_adapters(transformer, log, device=None):
    count, fused = install_compact_mlp(transformer, device, log)
    log(f"[Anima RS] Compact LoRA MLP={count}/{len(transformer.transformer_blocks)}, "
        f"Triton projections={fused}")
    return count == len(transformer.transformer_blocks)
