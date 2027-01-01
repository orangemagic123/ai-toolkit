"""Joint DiT training primitives. Native inference and reference K/V stay independent."""
import torch
from torch.nn import functional as F

from toolkit.util.anima_forward import anima_training_forward
from ..anima.optimizations import _backend_context


class _Gated(torch.autograd.Function):
    """Retain the two projection outputs only. Recompute SiLU / SiTU on backward."""

    @staticmethod
    def forward(ctx, x, gate, situ):
        ctx.save_for_backward(x, gate)
        ctx.situ = situ
        if situ:
            return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(x / 25.0))
        return F.silu(gate) * x

    @staticmethod
    def backward(ctx, grad):
        x, gate = ctx.saved_tensors
        if not ctx.situ:
            return grad * F.silu(gate), torch.ops.aten.silu_backward(grad * x, gate), None
        t, h, s = torch.tanh(gate / 4.0), torch.tanh(x / 25.0), torch.sigmoid(gate)
        dy = grad * (25.0 * h)
        dx = torch.ops.aten.tanh_backward((grad * (4.0 * t * s)) * 25.0, h) / 25.0
        dg = torch.ops.aten.tanh_backward((dy * s) * 4.0, t) / 4.0
        dg = dg + torch.ops.aten.sigmoid_backward(dy * (4.0 * t), s)
        return dx, dg, None


def packed_rows(mask, split):
    """One index vector per row, shared by every visit to this grid.

    Reference spans always follow the live tokens. The reference boundary in
    the compact row is independent of padding in either section.
    """
    rows = []
    for valid in mask[:, 0, 0]:
        indices = valid.nonzero(as_tuple=True)[0]
        live = None
        if split is not None:
            count = int(valid[:split].sum().item())
            if count < indices.numel():
                live = count
        rows.append((indices, live))
    return tuple(rows)


def _attend(q, k, v, gqa, split):
    if split is None:
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=gqa)
    live = F.scaled_dot_product_attention(q[:, :, :split], k, v, enable_gqa=gqa)
    ref = F.scaled_dot_product_attention(
        q[:, :, split:], k[:, :, split:], v[:, :, split:], enable_gqa=gqa,
    )
    return torch.cat((live, ref), dim=2)


class JointOps:
    def __init__(self, backend, *, pack=None, compact=False, normalize=None):
        self.backend = backend
        self.pack = pack
        self.compact = compact
        self.normalize = normalize

    def active(self):
        return anima_training_forward()

    def can_normalize(self, q, k, rope, rope_dtype):
        # A quantizer or mixed-precision override may change the compute
        # dtype after preflight. In that case use the original RMSNorm.
        return (self.normalize is not None and q.is_cuda and q.dtype == k.dtype == torch.bfloat16
                and rope is not None and rope.dtype == rope_dtype and not rope.requires_grad)

    def gate(self, hidden, gate, situ):
        return _Gated.apply(hidden, gate, situ)

    def attend(self, q, k, v, mask, *, gqa=False, split=None):
        if isinstance(mask, torch.Tensor):
            # Native fallback, including arbitrary asymmetric user masks.
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        with _backend_context(self.backend):
            if mask is None:
                return _attend(q, k, v, gqa, split)
            rows = []
            for i, (indices, live) in enumerate(mask):
                a, b, c = (t[i:i + 1].index_select(2, indices) for t in (q, k, v))
                out = _attend(a, b, c, gqa, live)
                rows.append(torch.zeros_like(q[i:i + 1]).index_copy(2, indices, out))
            return torch.cat(rows, 0)
