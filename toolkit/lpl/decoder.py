"""Frozen five-depth feature extractors for the image VAEs used by the trainer.

Qwen feature locations follow sorryhyun/anima_lora's decoder_loss.py.
See LICENSE.anima_lora.txt in this directory.
"""

import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from torch.utils.checkpoint import checkpoint


class _FrameConv(nn.Module):
    """Single image through Qwen's causal 3D convolution. Past frames are zero."""

    def __init__(self, conv):
        super().__init__()
        self.register_buffer("weight", conv.weight.detach()[:, :, -1].clone())
        self.register_buffer("bias", None if conv.bias is None else conv.bias.detach().clone())
        self.stride = conv.stride[1:]
        self.padding = (conv._padding[2], conv._padding[0])
        self.dilation = conv.dilation[1:]
        self.groups = conv.groups

    def forward(self, x):
        return F.conv2d(x.squeeze(2), self.weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups).unsqueeze(2)


def _frozen(module, device, dtype):
    # Copy just the decoder. The live VAE can move to/from CPU for latent caching
    # and sampling. Don't change its dtype, hooks, parameters or training mode.
    memo = {}
    for layer in module.modules():
        if isinstance(layer, nn.Conv3d) and hasattr(layer, "_padding"):
            pad = layer._padding
            if (pad[:4:2] == pad[1:4:2] and pad[4:] == (layer.kernel_size[0] - 1, 0)
                    and layer.dilation[0] == 1):
                memo[id(layer)] = _FrameConv(layer)
    return copy.deepcopy(module, memo).eval().requires_grad_(False).to(device=device, dtype=dtype)


def _residual(layer, x):
    # The transformer graph is still live. Recompute only the large decoder
    # activations in the local VJP. This does not change the RS block plan.
    if x.requires_grad and x.shape[-2] * x.shape[-1] >= 256 ** 2:
        return checkpoint(layer, x, use_reentrant=False, preserve_rng_state=False)
    return layer(x)


class DecoderFeatures:
    def __init__(self, vae, arch, device):
        if vae is None or not hasattr(vae, "decoder"):
            raise ValueError("Decoder LPL needs the VAE used to encode the training latents")
        self.packed = arch.split(":")[0] == "moss_image"
        self.stride = 16 if self.packed else 8
        self.dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        self.decoder = _frozen(vae.decoder, device, self.dtype)
        if self.packed:
            # FLUX.2 normalizes after packing 2x2 cells into the channel axis.
            if tuple(vae.ps) != (2, 2) or len(self.decoder.up) != 4:
                raise ValueError("MOSS-Image LPL expects the 2x2 packed FLUX.2 VAE")
            mean = vae.bn.running_mean.detach().float()
            scale = (vae.bn.running_var.detach().float() + vae.bn_eps).sqrt()
            self.std = [None] * 5  # use target channel statistics, not the Qwen table
        else:
            if len(self.decoder.up_blocks) != 4:
                raise ValueError("Anima and Krea2 LPL expect the Qwen-Image VAE")
            self.post_quant_conv = _frozen(vae.post_quant_conv, device, self.dtype)
            mean = torch.as_tensor(vae.config.latents_mean, dtype=torch.float32)
            scale = torch.as_tensor(vae.config.latents_std, dtype=torch.float32)
            table = load_file(Path(__file__).with_name("decoder_feat_std.safetensors"))
            self.std = [table[f"depth_{i}"].view(1, -1, 1, 1).to(device) for i in range(5)]
        self.mean = mean.view(1, -1, 1, 1).to(device, copy=True)
        self.scale = scale.view(1, -1, 1, 1).to(device, copy=True)

    def __call__(self, z):
        x = z.float() * self.scale + self.mean
        if self.packed:
            return self._flux2(F.pixel_shuffle(x, 2).to(self.dtype))
        return self._qwen(x.unsqueeze(2).to(self.dtype))

    def _qwen(self, x):
        d = self.decoder
        x = d.mid_block(d.conv_in(self.post_quant_conv(x)))
        out = [x[:, :, 0]]
        for block in d.up_blocks:
            for resnet in block.resnets:
                x = _residual(resnet, x)
            out.append(x[:, :, 0])
            if block.upsamplers is not None:
                x = block.upsamplers[0](x)
        return out

    def _flux2(self, x):
        d = self.decoder
        x = d.conv_in(d.post_quant_conv(x))
        x = d.mid.block_2(d.mid.attn_1(d.mid.block_1(x)))
        out = [x]
        for block in reversed(d.up):
            for i, resnet in enumerate(block.block):
                x = _residual(resnet, x)
                if len(block.attn):
                    x = block.attn[i](x)
            out.append(x)
            if hasattr(block, "upsample"):
                x = block.upsample(x)
        return out
