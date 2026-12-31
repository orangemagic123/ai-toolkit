# SPDX-License-Identifier: Apache-2.0
# Adapted from RS Anima boost norm.py, for Diffusers BSHD heads and separate
# cosine/sine tensors. Only used after a device-local forward/backward check.
"""Optional Triton kernel for the two frozen 128-channel RMSNorms in attention."""
import torch
import triton
import triton.language as tl
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.normalization import RMSNorm


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _heads(X, W, Cos, Sin, Y, Inv, Grad, length, EPS: tl.constexpr, ROTARY: tl.constexpr, BACK: tl.constexpr,
           ROWS: tl.constexpr):
    # Contiguous [batch, sequence, 16, 128]. Each program processes a divisor of
    # 16 heads, so even the last sequence tile is complete. A row never crosses
    # an image boundary.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, 64)
    idx = row[:, None] * 128 + c[None, :]
    x0 = tl.load(X + idx).to(tl.float32)
    x1 = tl.load(X + idx + 64).to(tl.float32)
    w0 = tl.load(W + c).to(tl.float32)[None, :]
    w1 = tl.load(W + c + 64).to(tl.float32)[None, :]
    if ROTARY:
        p = (row[:, None] // 16 % length) * 128 + c[None, :]
        c0 = tl.load(Cos + p)
        c1 = tl.load(Cos + p + 64)
        s0 = tl.load(Sin + p)
        s1 = tl.load(Sin + p + 64)
    if BACK:
        dy0 = tl.load(Grad + idx).to(tl.float32)
        dy1 = tl.load(Grad + idx + 64).to(tl.float32)
        if ROTARY:
            # The two halves need not be identical, so transpose the full map.
            g0 = _bf(_bf(dy0 * c0) + _bf(dy1 * s1))
            g1 = _bf(_bf(dy1 * c1) - _bf(dy0 * s0))
        else:
            g0 = dy0
            g1 = dy1
        g0 = _bf(g0 * w0)
        g1 = _bf(g1 * w1)
        inv = tl.load(Inv + row)
        dot = tl.sum(g0 * x0 + g1 * x1, axis=1)
        coef = (-dot / 128.0) * (inv * inv * inv)
        y0 = _bf(g0 * inv[:, None]) + _bf(x0 * coef[:, None])
        y1 = _bf(g1 * inv[:, None]) + _bf(x1 * coef[:, None])
    else:
        inv = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, axis=1) / 128.0 + EPS)
        tl.store(Inv + row, inv)
        a = _bf(_bf(x0 * inv[:, None]) * w0)
        b = _bf(_bf(x1 * inv[:, None]) * w1)
        if ROTARY:
            y0 = a * c0 - b * s0
            y1 = b * c1 + a * s1
        else:
            y0 = a
            y1 = b
    tl.store(Y + idx, y0)
    tl.store(Y + idx + 64, y1)


def _launch(x, w, cos, sin, inv, grad, eps=0.0):
    # torch.library ops can also be called outside normalize(). Check the
    # physical layout before launching an unmasked, fixed-width kernel.
    if (x.ndim != 3 or x.size(-1) != 2048 or not 0 < x.numel() < 2**30
            or w.shape != (128,) or inv.shape != (x.numel() // 128,) or inv.dtype != torch.float32
            or inv.device != x.device or not inv.is_contiguous() or (cos is None) != (sin is None)
            or (grad is not None and grad.shape != x.shape)
            or any(t.dtype != torch.bfloat16 or t.device != x.device or not t.is_contiguous()
                   for t in (x, w, grad) if t is not None)
            or (cos is not None and any(t.shape != (x.size(1), 128) or t.dtype != torch.float32
                                        or not t.is_contiguous() or t.device != x.device for t in (cos, sin)))):
        raise ValueError("Invalid RS RMSNorm tensor layout")
    y = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _heads[(x.numel() // (128 * 4),)](
            x, w, cos, sin, y, inv, grad, x.shape[1], eps, cos is not None, grad is not None,
            4, num_warps=4, enable_fp_fusion=False,
        )
    return y


@torch.library.custom_op("aitk_anima::rs_norm", mutates_args=(), device_types="cuda")
def _norm(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor | None,
          sin: torch.Tensor | None, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = x.new_empty((x.numel() // 128,), dtype=torch.float32)
    return _launch(x, w, cos, sin, inv, None, eps), inv


@_norm.register_fake
def _norm_fake(x, w, cos, sin, eps):
    return torch.empty_like(x), x.new_empty((x.numel() // 128,), dtype=torch.float32)


@torch.library.custom_op("aitk_anima::rs_norm_grad", mutates_args=(), device_types="cuda")
def _norm_grad(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None,
               inv: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    return _launch(x, w, cos, sin, inv, grad.contiguous())


@_norm_grad.register_fake
def _norm_grad_fake(x, w, cos, sin, inv, grad):
    return torch.empty_like(x)


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, cos, sin, eps):
        y, inv = _norm(x, w, cos, sin, eps)
        ctx.save_for_backward(x, w, cos, sin, inv)
        return y

    @staticmethod
    def backward(ctx, grad):
        return _norm_grad(*ctx.saved_tensors, grad), None, None, None, None


def _eligible(layer, x):
    return (type(layer) is RMSNorm and layer.eps in (1e-5, 1e-6) and layer.bias is None
            and "forward" not in vars(layer) and not layer._forward_hooks
            and not layer._forward_pre_hooks and not layer._backward_hooks
            and layer.weight is not None and not layer.weight.requires_grad
            and x.dtype == layer.weight.dtype == torch.bfloat16 and x.device == layer.weight.device
            and x.is_cuda and x.ndim == 3 and x.shape[-1] == 2048 and layer.weight.shape == (128,)
            and x.is_contiguous() and layer.weight.is_contiguous() and 0 < x.numel() < 2**30)


def normalize(attn, q, k, rope):
    if not (attn.heads == 16 and _eligible(attn.norm_q, q) and _eligible(attn.norm_k, k)):
        return None
    cos = sin = None
    if rope is not None:
        if (not isinstance(rope, tuple) or len(rope) != 2 or q.shape != k.shape
                or any(t.shape != (q.shape[1], 128) or t.device != q.device or not t.is_contiguous()
                       or t.requires_grad or t.dtype != torch.float32 for t in rope)):
            return None
        cos, sin = rope
    q = _Norm.apply(q, attn.norm_q.weight, cos, sin, attn.norm_q.eps)
    k = _Norm.apply(k, attn.norm_k.weight, cos, sin, attn.norm_k.eps)
    return q.unflatten(2, (16, 128)).transpose(1, 2), k.unflatten(2, (16, 128)).transpose(1, 2)


def preflight(device, eps=1e-5):
    """Use a private generator and the same BF16 rounding points as Diffusers."""
    rng = torch.Generator(device=device).manual_seed(812)
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float32, device=device, generator=rng)
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        x = rand(2, 37, 2048).bfloat16().requires_grad_()
        ref_norm = RMSNorm(128, eps=eps).to(device, torch.bfloat16).requires_grad_(False)
        w = ref_norm.weight.copy_(rand(128))
        pos = rand(37, 128)
        dy = rand(*x.shape).bfloat16()
        for rope in (None, (pos.cos(), pos.sin())):
            a = x.unflatten(2, (16, 128)).transpose(1, 2)
            normalized = ref_norm(a)
            if rope:
                normalized = apply_rotary_emb(normalized, rope, use_real=True, use_real_unbind_dim=-2)
            ref = normalized.transpose(1, 2).flatten(2)
            out = _Norm.apply(x, w, *(rope or (None, None)), eps)
            ref_dx = torch.autograd.grad(ref, x, dy)[0]
            dx = torch.autograd.grad(out, x, dy)[0]
            for v, gold in ((out, ref), (dx, ref_dx)):
                relative = (v.float() - gold.float()).norm() / gold.float().norm().clamp_min(1e-8)
                if not float(relative) < 0.002:
                    raise ValueError("RMSNorm/RoPE preflight exceeded relative L2 tolerance")
    return normalize
