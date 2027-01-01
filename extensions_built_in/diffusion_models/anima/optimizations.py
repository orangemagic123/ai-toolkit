"""Anima training hot path. The original Diffusers modules own all weights.

Implements the QKV/KV packing and sequence-only compilation ideas described in
https://github.com/sorryhyun/anima_lora/blob/main/docs/anima/structure/anima-optimizations.md
against ai-toolkit's split adapters, without changing their ranks or file keys.
"""
import sys
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_cosmos import CosmosAttnProcessor2_0

from toolkit.lora_special import LoRAModule, TopKLoRAModule
from toolkit.models.lokr import LokrModule
from toolkit.util.anima_forward import anima_training_forward


def _backend_context(backend):
    if backend == "flash":
        return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    if backend == "cudnn":
        return sdpa_kernel(SDPBackend.CUDNN_ATTENTION)
    return nullcontext()


def choose_backend(requested, device, dtype, head_dim, log, *, group_size=1):
    """Probe both self/cross backward once, never change other models' SDPA policy."""
    if requested == "native" or device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return "native"
    candidates = [requested]
    if requested == "auto":
        # Linux torch CUDA wheels usually include FA2. Some Windows wheels omit it.
        candidates = ["flash", "cudnn"] if sys.platform != "win32" else ["cudnn", "flash"]
    for name in candidates:
        if name == "flash" and not torch.backends.cuda.is_flash_attention_available():
            log("[Anima] PyTorch Flash SDPA unavailable in this build")
            continue
        try:
            with torch.enable_grad(), _backend_context(name):
                for kv_len in (256, 512):
                    q, k, v = [torch.zeros(1, length, heads, head_dim, device=device, dtype=dtype,
                                           requires_grad=True).transpose(1, 2) for length, heads in
                               ((256, 2 * group_size), (kv_len, 2), (kv_len, 2))]
                    y = F.scaled_dot_product_attention(q, k, v, enable_gqa=group_size > 1)
                    torch.autograd.grad(y, (q, k, v), torch.ones_like(y))
            return name
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, NotImplementedError, ValueError) as exc:
            log(f"[Anima] {name} SDPA probe failed, trying fallback: {str(exc)[:180]}")
    return "native"


def _dense_linear(layer):
    return (type(layer) is nn.Linear and layer.bias is None and
            type(layer.weight) is nn.Parameter and not layer.weight.requires_grad and
            not layer._forward_pre_hooks and not layer._forward_hooks and
            not hasattr(layer, "_hf_hook") and not hasattr(layer, "_memory_manager"))


def _projection_adapter(layer):
    if not _dense_linear(layer):
        return False
    fn = layer.forward
    if getattr(fn, "__func__", None) is nn.Linear.forward:
        return None
    adapter = getattr(fn, "__self__", None)
    if type(adapter) in (LoRAModule, TopKLoRAModule, LokrModule):
        if type(adapter) is LokrModule and not adapter._fast_linear:
            return False
        if (adapter.org_module[0] is layer and
                getattr(adapter.org_forward, "__func__", None) is nn.Linear.forward and
                not adapter.network_ref().is_lorm):
            return adapter
    return False


class PackedProjection:
    """One frozen matmul with separate, fully trainable adapter branches.

    This is a transient tensor, never a Parameter or checkpoint entry. Refresh
    outside the compiled block if an in-place merge or placement changed weights.
    """
    def __init__(self, layers, adapters):
        self.layers = layers
        self.adapters = adapters
        self.sizes = tuple(l.out_features for l in layers)
        self.signature = None
        self.weight = None
        self.refresh()

    @classmethod
    def create(cls, layers, *, gqa=False):
        adapters = tuple(_projection_adapter(layer) for layer in layers)
        if any(adapter is False for adapter in adapters):
            return None
        if len({(l.in_features if gqa else l.weight.shape, l.weight.dtype, l.weight.device)
                for l in layers}) != 1:
            return None
        return cls(layers, adapters)

    def refresh(self):
        key = tuple((l.weight.data_ptr(), l.weight._version, l.weight.dtype, l.weight.device)
                    for l in self.layers)
        if key != self.signature:
            self.weight = torch.cat([l.weight.detach() for l in self.layers], dim=0)
            self.signature = key

    def __call__(self, x):
        outputs = F.linear(x, self.weight).split(self.sizes, dim=-1)
        result = []
        for output, adapter in zip(outputs, self.adapters):
            if adapter is not None:
                net = adapter.network_ref()
                if net.is_active and not net.is_merged_in and net._multiplier != 0:
                    output = adapter.add_to_base(x, output)
            result.append(output)
        return result


class AnimaAttention:
    """Cosmos image attention, without the two repeat_interleave(1) copies."""
    def __init__(self, original, backend, cross, pack):
        self.original = original
        self.backend = backend
        self.cross = cross
        self.pack = pack
        self.rs_norm = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, image_rotary_emb=None):
        # Preview/inference, custom masks and nonstandard calls keep their processor.
        if (not anima_training_forward() or attention_mask is not None or
                self.cross != (encoder_hidden_states is not None)):
            return self.original(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)
        context = encoder_hidden_states if self.cross else hidden_states
        if self.pack is None:
            q, k, v = attn.to_q(hidden_states), attn.to_k(context), attn.to_v(context)
        elif self.cross:
            q = attn.to_q(hidden_states)
            k, v = self.pack(context)
        else:
            q, k, v = self.pack(hidden_states)

        v = v.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        normed = self.rs_norm(attn, q, k, image_rotary_emb) if self.rs_norm is not None else None
        if normed is not None:
            q, k = normed
        else:
            q = attn.norm_q(q.unflatten(2, (attn.heads, -1)).transpose(1, 2))
            k = attn.norm_k(k.unflatten(2, (attn.heads, -1)).transpose(1, 2))
            if image_rotary_emb is not None:
                q = apply_rotary_emb(q, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
                k = apply_rotary_emb(k, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
        with _backend_context(self.backend):
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).flatten(2, 3).type_as(q)
        return attn.to_out[1](attn.to_out[0](out))


def mark_sequence(module, args):
    # Diffusers has already flattened the patch grid before calling a Cosmos block.
    # Soft marks allow kernel-specific guards (including the 4096 boundary).
    if not args or torch.compiler.is_compiling() or not anima_training_forward():
        return
    torch._dynamo.maybe_mark_dynamic(args[0], 1)
    if len(args) > 4 and isinstance(args[4], tuple):
        for pos in args[4]:
            torch._dynamo.maybe_mark_dynamic(pos, 0)


def install(transformer, options, model, train, network, log=print, *, device=None, checkpointing=None):
    if not options.enabled or getattr(transformer, "_anima_accelerated", False):
        return
    if train.attention_backend != "native" or train.xformers:
        log("[Anima] Preserving explicit attention backend, no processor replacement")
        return
    if model.layer_offloading or model.quantize or model.low_vram:
        log("[Anima] Quantization/low VRAM/offloading active, keeping original projections and attention")
        return
    if model.compile and not model.block_compile:
        log("[Anima] Whole-model compile requested, keeping original attention")
        return
    blocks = transformer.transformer_blocks
    ref = blocks[0].attn1.to_q.weight
    topk = getattr(network, "topk_lora", None)
    if (topk is not None and model.compile and options.dynamic_sequence and
            topk.anneal_fraction and topk.k_start != topk.k and
            getattr(model, "compile_mode", "default") == "default"):
        from .compiled_topk import ScheduledTopK
        network._anima_topk_schedule = ScheduledTopK(network.topk_k, device or ref.device)
        log("[Anima] TopK schedule uses a fixed output shape across K changes")
    # During text caching the transformer can be parked on CPU until the
    # trainer restores its training preset after compilation.
    backend = choose_backend(options.attention, torch.device(device or ref.device), ref.dtype,
                             ref.shape[0] // blocks[0].attn1.heads, log)
    packs = []
    processors = 0
    fast_dora = 0
    for block in blocks:
        for cross, attn in ((False, block.attn1), (True, block.attn2)):
            if type(attn.processor) is not CosmosAttnProcessor2_0:
                continue
            layers = (attn.to_k, attn.to_v) if cross else (attn.to_q, attn.to_k, attn.to_v)
            pack = PackedProjection.create(layers) if options.fuse_qkv and network is not None else None
            if pack is not None:
                packs.append(pack)
            attn.set_processor(AnimaAttention(attn.processor, backend, cross, pack))
            processors += 1
    if options.fast_lokr:
        for adapter in getattr(network, "unet_loras", ()):
            if (type(adapter) is LokrModule and adapter.weight_decompose and adapter.use_w1
                    and adapter.use_w2 and not adapter.rank_dropout and _dense_linear(adapter.org_module[0])
                    and adapter.scale == 1.0 and adapter.dora_scale.dtype == torch.float32):
                adapter._anima_full_dora = True
                fast_dora += 1
    if packs:
        def refresh(module, args):
            if torch.is_grad_enabled():
                for pack in packs:
                    pack.refresh()
        transformer.register_forward_pre_hook(refresh)
    transformer._anima_accelerated = True
    memory = sum(p.weight.numel() * p.weight.element_size() for p in packs) / 2**20
    log(f"[Anima] SDPA={backend}, processors={processors}, fused groups={len(packs)} "
        f"({memory:.0f} MiB), full LoKr+DoRA={fast_dora}, conditioning cache={options.cache_conditioning}")
    if options.rs_memory or options.rs_lora or options.rs_norm:
        from .rs import install_rs
        return install_rs(transformer, network, train, options, backend,
                          torch.device(device or ref.device), checkpointing, log, model=model)
