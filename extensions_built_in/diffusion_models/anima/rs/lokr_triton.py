# SPDX-License-Identifier: Apache-2.0
"""Optional fused backward for full, unit-scale LoKr + DoRA on Anima."""
import torch
import triton
import triton.language as tl


# AdaLN, cross-attention, transformer width and the expanded GELU input.
_WARPS = {256: 2, 1024: 4, 2048: 4, 8192: 8}


@triton.jit
def _row_grad(Base, Left, Right, Strength, Gain, DW, Weight, DDirection, DGain,
              height2, WIDTH: tl.constexpr, WIDTH2: tl.constexpr):
    # A row of kron(A, B) consists of one B row scaled by each element of
    # one A row. Keep the direction in registers for all three consumers.
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    idx = row * WIDTH + col
    a = tl.load(Left + (row // height2) * (WIDTH // WIDTH2) + col // WIDTH2)
    b = tl.load(Right + (row % height2) * WIDTH2 + col % WIDTH2)
    base = tl.load(Base + idx).to(tl.float32)
    strength = tl.load(Strength)
    delta = (a * b).to(tl.bfloat16).to(tl.float32)
    scaled = (delta * strength).to(tl.bfloat16).to(tl.float32)
    direction = (base + scaled).to(tl.bfloat16).to(tl.float32)
    gain = tl.load(Gain + row)
    grad = tl.load(DW + idx).to(tl.float32)
    tl.store(Weight + idx, (direction * gain).to(tl.bfloat16))
    tl.store(DDirection + idx, (grad * gain).to(tl.bfloat16))
    tl.store(DGain + row, tl.sum(direction * grad, axis=0))


def layout(base, left, right):
    if (base.ndim == left.ndim == right.ndim == 2 and base.dtype == torch.bfloat16
            and left.dtype == right.dtype == torch.float32 and base.shape[1] in _WARPS
            and 0 < base.numel() < 2**30 and right.shape[0] % 16 == 0
            and base.shape == (left.shape[0] * right.shape[0], left.shape[1] * right.shape[1])
            and all(t.is_contiguous() for t in (base, left, right))):
        return base.shape[1], right.shape[1]
    return None


@torch.library.custom_op("aitk_anima::rs_lokr_row_grad", mutates_args=(), device_types="cuda")
def row_grad(base: torch.Tensor, left: torch.Tensor, right: torch.Tensor, strength: torch.Tensor,
             gain: torch.Tensor, dw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = layout(base, left, right)
    if (shape is None or strength.ndim != 0 or strength.dtype != torch.float32
            or gain.shape != (base.shape[0], 1) or gain.dtype != torch.float32
            or dw.shape != base.shape or dw.dtype != base.dtype
            or any(t.device != base.device or not t.is_contiguous() for t in (left, right, strength, gain, dw))):
        raise ValueError("Invalid RS LoKr + DoRA gradient layout")
    width, width2 = shape
    weight, ddirection, dgain = torch.empty_like(base), torch.empty_like(base), torch.empty_like(gain)
    with torch.cuda.device(base.device):
        _row_grad[(base.shape[0],)](
            base, left, right, strength, gain, dw, weight, ddirection, dgain,
            right.shape[0], width, width2, num_warps=_WARPS[width], enable_fp_fusion=False,
        )
    return weight, ddirection, dgain


@row_grad.register_fake
def _row_grad_fake(base, left, right, strength, gain, dw):
    return torch.empty_like(base), torch.empty_like(base), torch.empty_like(gain)


def preflight(device, width, width2):
    """Exercise both Kronecker indices and BF16 rounding without training data."""
    gen = torch.Generator(device=device).manual_seed(7191)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float32, device=device, generator=gen)

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        left, right = rand(2, width // width2), rand(16, width2)
        base, dw = rand(32, width).bfloat16(), rand(32, width).bfloat16()
        gain = rand(32, 1)
        delta = torch.kron(left, right).bfloat16()
        precision = "fp32"
        for value in (1., -.745):
            multiplier = torch.tensor(value, device=device)
            scaled = delta * multiplier
            # Match ATen's scalar promotion on this device, including
            # builds that cast the zero-dimensional strength to BF16.
            if not torch.equal(scaled, (delta.float() * multiplier).bfloat16()):
                precision = "bf16"
                multiplier = multiplier.bfloat16().float()
            weight, ddirection, dgain = row_grad(base, left, right, multiplier, gain, dw)
            direction = (base + scaled).float()
            expected = (dw.float() * direction).sum(1, keepdim=True)
            if (not torch.equal(weight, (direction * gain).bfloat16())
                    or not torch.equal(ddirection, (dw.float() * gain).bfloat16())
                    or not float((dgain - expected).norm() / expected.norm().clamp_min(1e-8)) < 1e-5):
                raise ValueError("LoKr + DoRA gradient preflight mismatch")
        return precision
