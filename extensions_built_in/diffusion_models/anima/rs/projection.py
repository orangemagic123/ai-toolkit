# SPDX-License-Identifier: Apache-2.0
# RS projection.py adapted to Diffusers and per-sample multipliers.
import torch
import triton
import triton.language as tl


@triton.jit
def _epilogue(X, W, Base, Scale, Strength, Out, m, tokens, n: tl.constexpr, rank: tl.constexpr,
              ROWS: tl.constexpr, COLS: tl.constexpr, PER_SAMPLE: tl.constexpr):
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    j = tl.program_id(1) * COLS + tl.arange(0, COLS)
    pos = i[:, None] * n + j[None, :]
    valid = i[:, None] < m
    base = tl.load(Base + pos, valid, 0.0).to(tl.float32)
    acc = tl.full((ROWS, COLS), 0.0, tl.float32)
    for tile in range(tl.cdiv(rank, 32)):
        k = tile * 32 + tl.arange(0, 32)
        a = tl.load(X + i[:, None] * rank + k[None, :], valid & (k[None, :] < rank), 0.0)
        if Scale is not None:
            w = tl.trans(tl.load(W + j[:, None] * rank + k[None, :], k[None, :] < rank, 0.0))
        else:
            w = tl.load(W + k[:, None] * n + j[None, :], k[:, None] < rank, 0.0)
        acc = tl.dot(a, w, acc)
    z = acc.to(tl.bfloat16).to(tl.float32)
    if Scale is not None:
        z = (z * tl.load(Scale).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        if PER_SAMPLE:
            strength = tl.load(Strength + i // tokens, i < m, 0.0).to(tl.float32)[:, None]
        else:
            strength = tl.load(Strength).to(tl.float32)
        z = (z * strength).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + pos, base + z, valid)


@torch.library.custom_op("aitk_anima::rs_expand", mutates_args=(), device_types="cuda")
def expand(base: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor | None,
           strength: torch.Tensor | None) -> torch.Tensor:
    batch, tokens, width = base.shape
    rows = batch * tokens
    rank = x.size(-1)
    trans = scale is not None
    if (not (0 < base.numel() < 2**30) or not (0 < rank <= 128) or width != 8192
            or x.shape != (batch, tokens, rank)
            or weight.shape != ((width, rank) if trans else (rank, width))
            or any(t.device != base.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (base, x, weight)) or trans != (strength is not None)
            or (trans and (scale.dtype not in (torch.bfloat16, torch.float32) or strength.dtype != torch.bfloat16
                          or scale.numel() != 1 or scale.device != base.device
                          or strength.device != base.device or strength.numel() not in (1, batch)
                          or not strength.is_contiguous()))):
        raise ValueError("Invalid RS LoRA projection layout")
    out = torch.empty_like(base)
    with torch.cuda.device(base.device):
        _epilogue[(triton.cdiv(rows, 64), width // 128)](
            x, weight, base, scale, strength, out, rows, tokens, width, rank, 64, 128,
            trans and strength.numel() != 1, num_warps=4, enable_fp_fusion=False,
        )
    return out


@expand.register_fake
def _expand_fake(base, x, weight, scale, strength):
    return torch.empty_like(base)


def preflight(device, rank):
    """Check the two wide products against PyTorch, including the final partial tile."""
    gen = torch.Generator(device=device).manual_seed(3711)

    def rand(*size):
        return torch.randn(*size, device=device, generator=gen, dtype=torch.bfloat16)

    def check(actual, expected):
        ref = expected.float()
        rel = (actual.float() - ref).norm() / ref.norm().clamp_min(1e-8)
        if not float(rel) < 0.00025:
            raise ValueError(f"rank {rank} projection exceeded relative L2 tolerance")

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        w = rand(8192, rank)
        down = rand(rank, 8192)
        scale = torch.tensor(0.575, device=device)
        for batch in (1, 2):
            base, h = rand(batch, 137, 8192), rand(batch, 137, rank)
            strength = rand(batch, 1, 1)
            check(expand(base, h, w, scale, strength), base + ((h @ w.t()) * scale) * strength)
            check(expand(base, h, down, None, None), base + h @ down)
