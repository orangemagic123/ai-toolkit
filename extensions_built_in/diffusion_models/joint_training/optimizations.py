"""Training optimizations for Krea 2 and MOSS-Image, sharing the RS adapter kernels."""
import torch

from toolkit.models.lokr import LokrModule
from toolkit.util.anima_forward import anima_training_forward
from ..anima.optimizations import PackedProjection, _dense_linear, choose_backend
from ..anima.rs import _lokr_dora, _replay, _split_topk, _standalone, _supported_adapters
from .ops import JointOps


def mark_joint_sequence(module, args):
    if not args or torch.compiler.is_compiling() or not anima_training_forward():
        return
    torch._dynamo.maybe_mark_dynamic(args[0], 1)
    # Krea takes (x, modulation, rope, mask), MOSS (x, rope, modulation, mask, split).
    rope = args[2] if hasattr(getattr(module, "_orig_mod", module), "attn") else args[1]
    torch._dynamo.maybe_mark_dynamic(rope, 1)
    mask = args[3]
    if isinstance(mask, tuple):
        for indices, _ in mask:
            torch._dynamo.maybe_mark_dynamic(indices, 0)
    elif mask is not None:
        torch._dynamo.maybe_mark_dynamic(mask, mask.ndim - 1)
        if mask.shape[-2] > 1:
            torch._dynamo.maybe_mark_dynamic(mask, mask.ndim - 2)


def install_compact(network, device, log):
    routed, others = _split_topk(network.unet_loras)
    if routed:
        from ..anima.rs.topk import compact_gate
        for module in routed:
            module._anima_rs_topk = compact_gate
        log(f"Compact TopKLoRA gates={len(routed)}, gradient={network.topk_lora.gradient}")
    if _lokr_dora(others):
        from ..anima.rs.lokr import install_lokr_linears
        count, fused = install_lokr_linears(others, log, device)
        log(f"Compact LoKr+DoRA={count}/{len(others)}, Triton backward={fused}")
    elif _standalone(others):
        from ..anima.rs.factorized import install_factorized_linears
        count = install_factorized_linears(others)
        log(f"Compact {_standalone(others)}={count}/{len(others)}")
    log("Gated MLP activation recomputation enabled")


def install(sd, transformer, blocks, train, network):
    opt, cfg = sd.anima_options, sd.model_config
    device = torch.device(sd.device_torch)
    krea = sd.arch == "krea2"

    def log(message):
        sd.print_and_status_update(f"[{sd.joint_label} RS] " + message.removeprefix("[Anima RS] ").removeprefix("[Anima] "))

    if getattr(transformer, "_joint_accelerated", False):
        return sd.joint_memory
    if (train.attention_backend != "native" or train.xformers or cfg.layer_offloading
            or (cfg.compile and not cfg.block_compile)):
        log("Preserving explicit backend, layer offload or full-model compile. "
            "Using native projections and checkpointing.")
        return None
    if not blocks:
        raise ValueError(f"{sd.joint_label} has no transformer blocks")
    # Low VRAM parks components between phases. Quantized projections keep
    # their own forward and hooks. Never read an OstrisLinear.weight just to
    # ask for its dtype, since that can materialize a full dense matrix.
    quantized = cfg.quantize or getattr(transformer, "aitk_is_quantized", False)
    if krea:
        attn = blocks[0].attn
        projection = attn.wq
        head_dim, group = attn.headdim, attn.heads // attn.kvheads
    else:
        projection = blocks[0].proj["qkv"]
        head_dim, group = projection.in_features // blocks[0].heads, 1
    quantized = quantized or getattr(projection, "is_ostris_quantized", False)
    dtype = sd.torch_dtype if quantized else projection.weight.dtype
    backend = choose_backend(opt.attention, device, dtype, head_dim, log, group_size=group)
    topk = getattr(network, "topk_lora", None)
    if (topk is not None and cfg.compile and opt.dynamic_sequence and topk.anneal_fraction
            and topk.k_start != topk.k and getattr(cfg, "compile_mode", "default") == "default"):
        from ..anima.compiled_topk import ScheduledTopK
        network._anima_topk_schedule = ScheduledTopK(network.topk_k, device)
        log("Fixed-shape TopK schedule installed")
    supported = (_supported_adapters(network) and not getattr(train, "train_text_encoder", False)
                 and not any(p.requires_grad for p in transformer.parameters()))
    fast = 0
    if opt.fast_lokr:
        for adapter in getattr(network, "unet_loras", ()):
            if (type(adapter) is LokrModule and adapter.weight_decompose and adapter.use_w1
                    and adapter.use_w2 and not adapter.rank_dropout and _dense_linear(adapter.org_module[0])
                    and adapter.scale == 1.0 and adapter.dora_scale.dtype == torch.float32):
                adapter._anima_full_dora = True
                fast += 1
    compact = bool(supported and opt.rs_lora and hasattr(torch.library, "custom_op"))
    if compact:
        install_compact(network, device, log)
    elif opt.rs_lora:
        log("Unsupported adapter layout, unfrozen base or missing torch.library.custom_op. Keeping native adapters")
    cuda_bf16 = (device.type == "cuda" and torch.version.cuda is not None and dtype == torch.bfloat16
                 and getattr(train, "dtype", "bf16") in ("bf16", "bfloat16", torch.bfloat16))
    normalize = None
    if opt.rs_norm:
        if supported and cuda_bf16 and head_dim == 128:
            try:
                from .norm import preflight
                normalize = preflight(device, blocks, krea)
                log("Verified fused Triton Q/K RMSNorm and RoPE")
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                log(f"RMSNorm/RoPE preflight failed, using native operations ({str(exc)[:160]})")
        else:
            log("Fused RMSNorm/RoPE requires frozen 128-wide heads and NVIDIA BF16. Using native operations")
    packs = []
    for block in blocks:
        pack = None
        if krea and opt.fuse_qkv and network is not None and not (cfg.low_vram or quantized):
            attn = block.attn
            pack = PackedProjection.create((attn.wq, attn.wk, attn.wv), gqa=True)
            if pack is not None:
                packs.append(pack)
        ops = JointOps(backend, pack=pack, compact=compact, normalize=normalize)
        if krea:
            block.attn._joint_ops = block.mlp._joint_ops = ops
        else:
            block._joint_ops = ops
    if packs:
        def refresh(module, args):
            if torch.is_grad_enabled():
                for pack in packs:
                    pack.refresh()
        transformer.register_forward_pre_hook(refresh)
    transformer._joint_accelerated = True
    transformer._joint_flash = backend in ("flash", "cudnn")
    if cfg.low_vram or quantized:
        log("Keeping original weight storage and projection calls. Additional QKV weight packing is off")
    packed = (f"{len(packs)}/{len(blocks)} ({sum(p.weight.nbytes for p in packs) / 2**20:.0f} MiB)"
              if krea else "already fused")
    log(f"SDPA={backend}, QKV={packed}, full LoKr+DoRA={fast}, encoder cache={opt.cache_conditioning}")
    if not opt.rs_memory:
        if opt.rs_replay:
            log("Attention reuse requires rs_memory")
        return None
    if not (supported and cuda_bf16 and transformer._joint_flash and train.gradient_checkpointing):
        log("Adaptive checkpoints require a supported adapter, NVIDIA BF16, Flash/cuDNN SDPA "
            "and gradient checkpointing. Keeping configured checkpoints")
        return None
    from .memory import JointMemory, joint_checkpointed
    replay = _replay(cfg, network, opt, log, mark=mark_joint_sequence, checkpointed=joint_checkpointed)
    return JointMemory(blocks, network, train, opt, replay, compact, log, quantized=quantized)
