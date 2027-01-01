# SPDX-License-Identifier: Apache-2.0
# Anima boost adapted to Diffusers. See NOTICE for the upstream implementation.
"""Opt-in, model-local fast paths. Do not replace the training loop or optimizer."""
import torch
from diffusers.models.transformers.transformer_cosmos import CosmosTransformerBlock

from toolkit.lora_special import LoRAModule, TopKLoRAModule
from toolkit.models.DoRA import DoRAModule
from toolkit.models.lokr import LokrModule
from toolkit.topk_lora import TopKConfig
from ..optimizations import AnimaAttention
from .routing import AdaptiveCheckpoints, factorized_cost, lokr_cost, topk_cost


def _lokr_dora(layers):
    return bool(layers) and all(type(layer) is LokrModule and layer.weight_decompose for layer in layers)


def _standalone(layers):
    if layers and all(type(l) is LokrModule and not l.weight_decompose and l._fast_linear for l in layers):
        return "LoKr"
    if layers and all(type(l) is DoRAModule and l.nora_mode != "continuous" for l in layers):
        return "DoRA"
    return None


def _split_topk(layers):
    routed, other = [], []
    for layer in layers:
        (routed if type(layer) is TopKLoRAModule else other).append(layer)
    return routed, other


def _supported_adapters(network):
    layers = getattr(network, "unet_loras", None)
    if not layers or getattr(network, "is_lorm", False):
        return False
    opt = getattr(network, "topk_lora", None)
    if opt is None:
        return _lokr_dora(layers) or _standalone(layers) is not None or all(
            type(l) is LoRAModule and not l.full_rank and l.nora_mode != "continuous" and l.lora_dim <= 256
            for l in layers)
    if not isinstance(opt, TopKConfig):
        return False
    # Check the actual modules after exclusions. A hybrid's Full LoKr
    # sentinel is unrelated to the feature rank of the TopK projections.
    routed, rest = _split_topk(layers)
    if not routed or any(l.full_rank or l.nora_mode != "off" or l.lora_dim != opt.rank for l in routed):
        return False
    kind = getattr(network, "network_type", "").lower()
    dora = getattr(network, "use_dora", False)
    if kind == "topklora":
        return not rest and not dora
    return kind == "lokr" and dora and _lokr_dora(rest)


def _unsupported(transformer, network, train, device):
    blocks = transformer.transformer_blocks
    if len(blocks) != 28 or any(type(b) is not CosmosTransformerBlock for b in blocks):
        return "requires the 28-block Anima Base transformer"
    if device.type != "cuda" or torch.version.cuda is None:
        return "requires NVIDIA CUDA"
    if getattr(train, "dtype", "bf16") not in ("bf16", "bfloat16", torch.bfloat16):
        return "requires BF16 training"
    if any(b.attn1.to_q.weight.dtype != torch.bfloat16 or b.attn1.to_q.in_features != 2048
           or type(b.attn1.processor) is not AnimaAttention or type(b.attn2.processor) is not AnimaAttention
           for b in blocks):
        return "requires BF16 Cosmos attention with width 2048"
    if not _supported_adapters(network):
        return "requires regular LoRA (rank up to 256), LoKr, DoRA, TopKLoRA or LoKr + DoRA with optional TopKLoRA"
    if getattr(train, "train_text_encoder", False) or any(p.requires_grad for p in transformer.parameters()):
        return "requires frozen base weights and text encoder"
    return None


def _replay(model, network, options, log, **kwargs):
    if not options.rs_replay:
        return None
    if (not getattr(model, "compile", False) or not getattr(model, "block_compile", False)
            or getattr(model, "compile_mode", "default") != "default"
            or not options.dynamic_sequence or not getattr(model, "compile_dynamic", True)
            or any(l.dropout or l.rank_dropout or l.module_dropout for l in network.unet_loras)):
        log("[Anima RS] Self-attention cache requires default dynamic block compilation and no adapter dropout")
        return None
    try:
        from .replay import SelectiveReplay
        return SelectiveReplay(log, **kwargs)
    except (ImportError, RuntimeError, AttributeError, TypeError) as exc:
        log(f"[Anima RS] Self-attention cache unavailable: {str(exc)[:160]}")
        return None


def install_kernels(transformer, options, device, log, *, network=None):
    """Install requested kernels. Return whether every block has a compact MLP."""
    topk = getattr(network, "topk_lora", None)
    if topk is not None and not _supported_adapters(network):
        log("[Anima RS] Keeping original projections for unsupported TopKLoRA adapter layout")
        return False
    compact = False
    if options.rs_norm:
        try:
            from .norm import preflight
            epsilons = {norm.eps for b in transformer.transformer_blocks for a in (b.attn1, b.attn2)
                        for norm in (a.norm_q, a.norm_k)}
            if not epsilons.issubset({1e-5, 1e-6}):
                raise ValueError("unexpected RMSNorm epsilon")
            for eps in epsilons:
                normalize = preflight(device, eps)
        except Exception as exc:
            # No training state has been updated. A missing toolchain or a
            # numerical mismatch should only turn off this optional kernel.
            log(f"[Anima RS] RMSNorm/RoPE unavailable, using Diffusers: {str(exc)[:180]}")
        else:
            for b in transformer.transformer_blocks:
                b.attn1.processor.rs_norm = b.attn2.processor.rs_norm = normalize
            log(f"[Anima RS] Verified Triton Q/K RMSNorm + RoPE (eps={sorted(epsilons)})")
    if options.rs_lora:
        if hasattr(torch.library, "custom_op"):
            layers = getattr(network, "unet_loras", None)
            if topk is not None:
                from .topk import compact_gate
                from .adapters import install_compact_mlp
                # Register before wrapping the FF so a hybrid also supports
                # TopK on both MLP projections. Ordinary and packed attention
                # both call TopKLoRAModule._lora_down_forward.
                routed, layers = _split_topk(layers)
                for layer in routed:
                    layer._anima_rs_topk = compact_gate
                log(f"[Anima RS] Compact TopKLoRA gates={len(routed)}, "
                    f"gradient={topk.gradient}, LoKr+DoRA={len(layers)}")
                if not layers:
                    mlps, fused = install_compact_mlp(transformer, device, log)
                    log(f"[Anima RS] Compact TopKLoRA MLP={mlps}/{len(transformer.transformer_blocks)}, "
                        f"Triton projections={fused}")
                    return mlps == len(transformer.transformer_blocks)
            if _lokr_dora(layers):
                from .lokr import install_lokr
                return install_lokr(transformer, layers, log, device)
            if _standalone(layers):
                from .factorized import install_factorized
                return install_factorized(transformer, layers, log, device)
            from .adapters import install_adapters
            compact = install_adapters(transformer, log, device)
        else:
            log("[Anima RS] Compact adapters require torch.library.custom_op, keeping original projections")
    return compact


def install_rs(transformer, network, train, options, backend, device, checkpointing, log, *, model=None):
    reason = _unsupported(transformer, network, train, device)
    if reason:
        log(f"[Anima RS] Using existing path: {reason}")
        return None
    compact = install_kernels(transformer, options, device, log, network=network)
    if not options.rs_memory:
        return None
    if not getattr(train, "gradient_checkpointing", False) or not callable(
            getattr(transformer, "_gradient_checkpointing_func", None)):
        log("[Anima RS] Gradient checkpointing is off, keeping all blocks direct")
        return None
    if backend not in ("flash", "cudnn"):
        log("[Anima RS] Unbounded SDPA workspace, keeping configured checkpointing")
        return None
    layers = network.unet_loras
    cost = topk = None
    warmup = 1
    if getattr(network, "topk_lora", None) is not None:
        routed, layers = _split_topk(layers)
        topk = topk_cost(transformer.transformer_blocks, routed, network.topk_lora)
        log(f"[Anima RS] TopKLoRA rank={topk.rank}, bytes per image/text token={topk.image}/{topk.text}")
    standalone = _standalone(layers)
    if topk is not None or _lokr_dora(layers) or standalone:
        # Full LoKr stores a sentinel in lora_dim. Its trainable matrices
        # and temporary DoRA weights have no LoRA rank axis.
        rank = 0
        warmup = max(1, getattr(train, "gradient_accumulation", 1),
                     getattr(train, "gradient_accumulation_steps", 1))
        if layers:
            estimate = factorized_cost if standalone else lokr_cost
            cost = estimate(transformer.transformer_blocks, layers)
            log(f"[Anima RS] {standalone or 'LoKr+DoRA'} additional memory: {cost.per_block / 2**20:.1f} MiB/block, "
                f"{cost.workspace / 2**20:.1f} MiB workspace, warm-up={warmup} passes")
    else:
        rank = max(l.lora_dim for l in layers)
    plan = AdaptiveCheckpoints(transformer, checkpointing, options.rs_reserve_mib, rank, compact, log,
                               replay=_replay(model, network, options, log), lokr=cost, topk=topk, warmup=warmup)
    transformer._gradient_checkpointing_func = plan
    log("[Anima RS] Adaptive checkpointing enabled after warm-up")
    return plan
