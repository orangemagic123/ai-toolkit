# SPDX-License-Identifier: Apache-2.0
# Adapted from Anima RS norm.py for interleaved GQA and joint fused QKV.
"""Optional BF16 RMSNorm + rotation. Enabled only after a device-local check."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _heads(X, W, Rope, Y, Inv, Grad, token_stride, HEADS: tl.constexpr,
           KREA: tl.constexpr, BACK: tl.constexpr, ROWS: tl.constexpr):
    # Heads share a position within each token. The batch offset is part
    # of token, since each example can have different prompt positions.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = row // HEADS
    col = tl.arange(0, 64)
    if KREA:
        i = col * 2
        j = i + 1
        pos = token[:, None] * 256 + col[None, :] * 4
        c = tl.load(Rope + pos)
        s = tl.load(Rope + pos + 2)
        eps = 1.0e-5
    else:
        i = col
        j = i + 64
        pos = token[:, None] * 128 + col[None, :]
        s = tl.load(Rope + pos).to(tl.float32)
        c = tl.load(Rope + pos + 64).to(tl.float32)
        eps = 1.0e-6
    src = (token * token_stride + (row % HEADS) * 128)[:, None]
    dst = (row * 128)[:, None]
    x0 = tl.load(X + src + i[None, :]).to(tl.float32)
    x1 = tl.load(X + src + j[None, :]).to(tl.float32)
    w0 = tl.load(W + i).to(tl.float32)[None, :]
    w1 = tl.load(W + j).to(tl.float32)[None, :]
    if KREA:
        w0 = 1.0 + w0
        w1 = 1.0 + w1
    if BACK:
        dy0 = tl.load(Grad + dst + i[None, :]).to(tl.float32)
        dy1 = tl.load(Grad + dst + j[None, :]).to(tl.float32)
        if KREA:
            g0 = _bf(dy0 * c + dy1 * s) * w0
            g1 = _bf(dy1 * c - dy0 * s) * w1
        else:
            g0 = _bf(_bf(_bf(dy0 * c) + _bf(dy1 * s)) * w0)
            g1 = _bf(_bf(_bf(dy1 * c) - _bf(dy0 * s)) * w1)
        inv = tl.load(Inv + row)
        dot = tl.sum(g0 * x0 + g1 * x1, axis=1)
        coef = (-dot / 128.0) * inv * inv * inv
        y0 = g0 * inv[:, None] + x0 * coef[:, None]
        y1 = g1 * inv[:, None] + x1 * coef[:, None]
    else:
        inv = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, axis=1) / 128.0 + eps)
        tl.store(Inv + row, inv)
        if KREA:
            a = _bf(x0 * inv[:, None] * w0)
            b = _bf(x1 * inv[:, None] * w1)
            y0 = a * c - b * s
            y1 = b * c + a * s
        else:
            a = _bf(_bf(x0 * inv[:, None]) * w0)
            b = _bf(_bf(x1 * inv[:, None]) * w1)
            y0 = _bf(a * c) - _bf(b * s)
            y1 = _bf(b * c) + _bf(a * s)
    tl.store(Y + dst + i[None, :], y0)
    tl.store(Y + dst + j[None, :], y1)


def _launch(x, weight, rope, inv, krea, grad=None):
    # Read both standalone projections and views into a fused QKV tensor.
    # No masked tail tiles. Reject incompatible layouts before any device work.
    if (not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 3
            or x.shape[-1] % (4 * 128) or x.stride(-1) != 1
            or x.stride(1) < x.shape[2]
            or (x.shape[0] > 1 and x.stride(0) != x.shape[1] * x.stride(1))
            or x.shape[-1] == 0 or not 0 < x.shape[0] * x.shape[1] * x.stride(1) < 2**31
            or weight.shape != (128,) or weight.requires_grad
            or weight.dtype not in ((torch.float32, torch.bfloat16) if krea else (torch.bfloat16,))
            or rope.requires_grad or rope.dtype != (torch.float32 if krea else torch.bfloat16)):
        raise ValueError("Incompatible joint RMSNorm input")
    expected = (*x.shape[:2], 64, 2, 2) if krea else (*x.shape[:2], 128)
    if (rope.shape != expected or inv.shape != (x.numel() // 128,) or inv.dtype != torch.float32
            or (grad is not None and (grad.shape != x.shape or grad.dtype != x.dtype))
            or any(t.device != x.device or not t.is_contiguous()
                   for t in (weight, rope, inv, grad) if t is not None)):
        raise ValueError("Incompatible joint RMSNorm layout")
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    with torch.cuda.device(x.device):
        _heads[(x.numel() // (128 * 4),)](
            x, weight, rope, y, inv, grad, x.stride(1), x.shape[-1] // 128, krea,
            grad is not None, 4, num_warps=4, enable_fp_fusion=False,
        )
    return y


@torch.library.custom_op("aitk_joint::norm_rotate", mutates_args=())
def _norm(x: torch.Tensor, weight: torch.Tensor, rope: torch.Tensor,
          krea: bool) -> tuple[torch.Tensor, torch.Tensor]:
    inv = x.new_empty((x.numel() // 128,), dtype=torch.float32)
    return _launch(x, weight, rope, inv, krea), inv


@_norm.register_fake
def _fake(x, weight, rope, krea):
    return (torch.empty_like(x, memory_format=torch.contiguous_format),
            x.new_empty((x.numel() // 128,), dtype=torch.float32))


@torch.library.custom_op("aitk_joint::norm_rotate_grad", mutates_args=())
def _grad(x: torch.Tensor, weight: torch.Tensor, rope: torch.Tensor, inv: torch.Tensor,
          krea: bool, grad: torch.Tensor) -> torch.Tensor:
    return _launch(x, weight, rope, inv, krea, grad.contiguous())


@_grad.register_fake
def _fake_grad(x, weight, rope, inv, krea, grad):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, rope, krea):
        y, inv = _norm(x, w, rope, krea)
        ctx.save_for_backward(x, w, rope, inv)
        ctx.krea = krea
        return y

    @staticmethod
    def backward(ctx, grad):
        return _grad(*ctx.saved_tensors, ctx.krea, grad), None, None, None


def _normalize(q, k, qw, kw, rope, krea):
    rope = rope.contiguous()

    def single(x, w):
        # Some compiled linears return a non-standard leading stride.
        # Keep common QKV views zero-copy and materialize only irregular ones.
        if (x.stride(-1) != 1 or x.stride(1) < x.shape[2]
                or (x.shape[0] > 1 and x.stride(0) != x.shape[1] * x.stride(1))):
            x = x.contiguous()
        y = _Norm.apply(x, w, rope, krea)
        return y.unflatten(-1, (-1, 128)).transpose(1, 2)

    return single(q, qw), single(k, kw)


def preflight(device, blocks, krea):
    from functools import partial
    from torch.nn import functional as F

    if krea:
        norms = [norm for b in blocks for norm in (b.attn.qknorm.qnorm, b.attn.qknorm.knorm)]
        weights = [norm.scale for norm in norms]
        heads = {h for b in blocks for h in (b.attn.heads, b.attn.kvheads)}
        if any(n.eps != 1e-5 for n in norms):
            raise ValueError("Unexpected Krea RMSNorm epsilon")
    else:
        weights = [norm.weight for b in blocks for norm in (b.q_norm, b.k_norm)]
        heads = {b.heads for b in blocks}
    if (any(h % 4 for h in heads) or any(w.shape != (128,) or w.requires_grad or not w.is_contiguous()
                                       or w.dtype != weights[0].dtype for w in weights)):
        raise ValueError("Ineligible joint RMSNorm weights")
    rng = torch.Generator(device=device).manual_seed(812)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, device=device, dtype=torch.float32)

    with torch.enable_grad():
        for n in sorted(heads):
            # Include two batch rows, non-constant phases and non-contiguous
            # views into a wider projection, even for a standalone Q or K.
            x = rand(2, 7, 3 * n * 128).bfloat16().chunk(3, dim=-1)[1].detach().requires_grad_()
            w = (.1 * rand(128) + (0. if krea else 1.)).to(weights[0].dtype)
            phase = rand(2, 7, 64)
            c, s = phase.cos(), phase.sin()
            h = x.unflatten(-1, (n, 128))
            if krea:
                from ..krea2.src.mmdit import ropeapply
                rope = torch.stack((c, -s, s, c), -1).unflatten(-1, (2, 2))
                h = F.rms_norm(h.float(), (128,), 1. + w.float(), eps=1e-5).bfloat16().transpose(1, 2)
                ref = ropeapply(h, h, rope)[0]
            else:
                from ..moss_image.src.transformer import _rotate
                rope = torch.cat((s, c), -1).bfloat16()
                h = F.rms_norm(h.float(), (128,), eps=1e-6).bfloat16() * w
                ref = _rotate(h, rope).transpose(1, 2)
            actual = _Norm.apply(x, w, rope, krea).unflatten(-1, (n, 128)).transpose(1, 2)
            grad = rand(*ref.shape).bfloat16()
            expected_grad = torch.autograd.grad(ref, x, grad)[0]
            actual_grad = torch.autograd.grad(actual, x, grad)[0]
            torch.testing.assert_close(actual, ref, atol=.032, rtol=.02)
            torch.testing.assert_close(actual_grad, expected_grad, atol=.045, rtol=.03)
    return partial(_normalize, krea=krea)
