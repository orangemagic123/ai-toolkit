"""Keep the scheduled K out of the block graph without changing topk tie-breaking."""
import torch


@torch.library.custom_op("aitk_anima::hard_topk_mask", mutates_args=())
def hard_topk_mask(scores: torch.Tensor, host_k: torch.Tensor, compact: bool = False) -> torch.Tensor:
    # The scheduler owns this CPU scalar. No readback from the training GPU.
    k = int(host_k.item())
    dtype = torch.bool if compact else scores.dtype
    if k == scores.shape[-1]:
        return torch.ones_like(scores, dtype=dtype)
    indices = torch.topk(scores, k, dim=-1, sorted=False).indices
    return torch.zeros_like(scores, dtype=dtype).scatter_(-1, indices, 1.)


@hard_topk_mask.register_fake
def _fake_mask(scores, host_k, compact=False):
    return torch.empty_like(scores, dtype=torch.bool if compact else scores.dtype)


class ScheduledTopK:
    """The outputs have fixed rank even as the internal index count changes."""
    def __init__(self, k, device):
        self.host_k = torch.tensor([k], device="cpu", dtype=torch.int64)
        self.scale = torch.tensor(float(k), device=device, dtype=torch.float32)

    def update(self, k):
        self.host_k.fill_(k)
        self.scale.fill_(k)

    def __call__(self, z, opt, training):
        if opt.activation == "relu":
            z = z.relu()
        mask = hard_topk_mask(z.detach(), self.host_k)
        if training and opt.gradient == "ste" and torch.is_grad_enabled() and z.requires_grad:
            scores = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
            # At K=rank the ordinary path is the identity with no STE term.
            scale = self.scale * (self.scale < opt.rank)
            soft = torch.softmax(scores / opt.temperature, dim=-1) * scale
            mask = mask + (soft - soft.detach()).to(z.dtype)
        return z * mask
