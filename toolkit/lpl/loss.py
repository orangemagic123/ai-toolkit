"""Latent perceptual loss (LPL) for image flow matching.

Adapted from sorryhyun/anima_lora, library/training/decoder_loss.py
(cd315fc22383d107a0a69cc03485ce74b5bfc589, MIT, see LICENSE.anima_lora.txt).
The bundled decoder_feat_std.safetensors is from networks/calibration at that commit.
"""

import torch
import torch.nn.functional as F

from . import DecoderLossConfig
from .decoder import DecoderFeatures


UNIT = 0.0042
EDGE = 4  # native decoder input cells (32 pixels)
CHUNK = 2 ** 22
FLOOR = 0.1


def inlier_mask(f: torch.Tensor, down: int, quant: float = 0.02) -> torch.Tensor:
    """1 where an activation of ``f`` (B, C, H, W) lies within two std of its channel's 2 - 98 %
    quantile range, smoothed by a closing and an opening. ``down`` is the picture's side over the
    map's. The quantiles and the std are read on 64 activations a side at most."""
    step = min(max(1, f.shape[-1] // 64), 2 * f.shape[-2] - 1)
    flat = f[..., step // 2 :: step, step // 2 :: step].flatten(-2).float()
    n, margin = flat.shape[-1], 2 * flat.std(-1, correction=int(flat.shape[-1] > 1))
    ranked = flat.sort(-1).values
    lo = (ranked[..., max(1, int(n * quant)) - 1] - margin)[..., None, None]
    hi = (ranked[..., int(n * (1 - quant)) - 1] + margin)[..., None, None]
    x = ((lo < f) & (f < hi)).float()
    k_open, k_close = {1: (5, 3), 2: (3, 1), 4: (3, 1), 8: (1, 1)}[down]
    if k_close > 1:
        x = F.max_pool2d(x, k_close, 1, k_close // 2)
    return -F.max_pool2d(-x, k_open, 1, k_open // 2) if k_open > 1 else x


def _feature_error(fa, fb, stds, mask, grad_scale):
    """Differentiate the variance-normalized error a few channels at a time."""
    h, w = fa[0].shape[-2:]
    edge = min(EDGE, (min(h, w) - 1) // 2)
    cells = slice(edge, -edge or None)
    total, grads = fa[0].new_zeros((), dtype=torch.float32), []
    for pred, target, std in zip(fa, fb, stds):
        k = pred.shape[-2] // h
        side = slice(edge * k, -edge * k or None)
        out = torch.zeros_like(pred)
        share = 1 / len(fa) / pred.shape[1]
        step = max(1, CHUNK // pred[0, 0].numel())
        spatial = None if mask is None else mask[..., cells, cells]
        valid = None if spatial is None else F.interpolate(spatial, scale_factor=k, mode="nearest") > 0
        for c in range(0, pred.shape[1], step):
            ch = slice(c, c + step)
            a = pred[:, ch, side, side].detach().float().requires_grad_(True)
            b = target[:, ch, side, side].detach().float()
            weights = inlier_mask(a.detach(), 8 // k)
            if valid is not None:
                weights = weights * valid
            n = weights.sum((2, 3), keepdim=True).clamp_min(1)
            mean = (a * weights).sum((2, 3), keepdim=True) / n
            var = ((a - mean).square() * weights).sum((2, 3), keepdim=True) / n
            if std is not None and std.shape[1] == pred.shape[1]:
                reference = std[:, ch]
            else:
                # FLUX.2 has different channels and feature scales. Estimate the
                # floor from the fixed target, never from trainable predictions.
                center = (b * weights).sum((2, 3), keepdim=True) / n
                reference = (((b - center).square() * weights).sum((2, 3), keepdim=True) / n).sqrt()
            floor = (FLOOR * reference).square().clamp_min(1e-8)
            error = (a - b).square() * weights / (var + floor)
            if spatial is not None:
                error = F.avg_pool2d(error, k) * spatial
            error = error.mean((0, 2, 3)).sum() * share
            (grad,) = torch.autograd.grad(error * grad_scale, a)
            out[:, ch, side, side] = grad.to(out.dtype)
            total = total + error.detach()
        grads.append(out)
    return total, grads


class DecoderLoss:
    """Return one auxiliary term per image, before the trainer weights and averages."""

    def __init__(self, vae, arch, config: DecoderLossConfig, device, seed):
        self.config = config
        self.features = DecoderFeatures(vae, arch, device)
        # Don't advance the noise, timestep, LoRA or loop RNG streams.
        self.rng = torch.Generator(device="cpu").manual_seed(int(seed or 0))

    def _crop(self, size):
        side = min(size, self.config.crop_size // self.features.stride)
        align = 16 // self.features.stride
        start = align * int(torch.randint((size - side) // align + 1, (1,),
                                          generator=self.rng, device="cpu"))
        return slice(start, start + side)

    def _grad(self, za, zb, mask):
        # No path through masked latent cells, even via conv/attention neighbors.
        # Spatial weighting alone would still let those cells affect other features.
        if mask is not None:
            keep = mask > 0
            za = torch.where(keep, za, 0.0)
            zb = torch.where(keep, zb, 0.0)
            if self.features.packed:
                mask = F.interpolate(mask, scale_factor=2, mode="nearest")
        grad_scale = 1024.0 if self.features.dtype == torch.float16 else 1.0
        with torch.enable_grad(), torch.autocast(za.device.type, enabled=False):
            za = za.detach().requires_grad_(True)
            with torch.no_grad():
                fb = self.features(zb)
            fa = self.features(za)
            loss, grads = _feature_error(fa, fb, self.features.std, mask, grad_scale)
            del fb
            (g,) = torch.autograd.grad(fa, za, grads)
        if mask is not None:
            g = torch.where(keep, g, 0.0)
        return loss, g.float() / grad_scale

    def __call__(self, prediction, clean, noise, timesteps, mask=None, num_train_timesteps=1000):
        if prediction.ndim != 4 or clean.shape != prediction.shape or noise.shape != prediction.shape:
            raise ValueError("Decoder LPL expects matching BCHW prediction, clean latent and noise")
        sigmas = (timesteps.detach().float().reshape(-1) / num_train_timesteps).expand(len(clean)).tolist()
        active = [i for i, sigma in enumerate(sigmas) if 0 < sigma <= self.config.sigma_max]
        if not active:
            return None
        if mask is not None and not torch.is_tensor(mask):
            mask = None if mask == 1.0 else clean.new_full((1, 1, 1, 1), mask)
        if mask is not None:
            mask = mask.detach()[:, :1].expand_as(clean[:, :1])
        terms = [prediction.new_zeros((), dtype=torch.float32)] * len(clean)
        for i in active:
            s = sigmas[i]
            weight = self.config.weight * UNIT / (s ** 2 * self.config.crops)
            for _ in range(self.config.crops):
                at = (slice(i, i + 1), slice(None), self._crop(clean.shape[-2]), self._crop(clean.shape[-1]))
                v = prediction[at].float()
                z = clean[at].detach().float()
                err = s * (noise[at].detach().float() - z - v.detach())
                value, g = self._grad(z + err, z, None if mask is None else mask[at].float())
                # Exact first derivative through x0 = z + sigma * (noise - z - v).
                # Free the decoder graph before the transformer's backward.
                terms[i] = terms[i] + weight * (value - s * (g * (v - v.detach())).sum())
        return torch.stack(terms)
