"""Vast.ai smoke test. Runs one synthetic Cosmos training block without model downloads."""
import argparse
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from diffusers.models.transformers.transformer_cosmos import CosmosTransformerBlock
from torch.utils.checkpoint import checkpoint

from extensions_built_in.diffusion_models.anima.optimizations import install, mark_sequence
from toolkit.anima_options import AnimaOptions
from toolkit.lora_special import LoRAModule, TopKLoRAModule
from toolkit.models.lokr import LokrModule
from toolkit.topk_lora import TopKConfig


TOPK_ADAPTERS = ("topklora", "lokr_dora_topklora")


class Adapters:
    is_lorm = is_merged_in = False
    is_active = True
    _multiplier = 1.0

    def __init__(self, block, kind, device, *, lokr_factor=4, topk_target="cross_v"):
        self.network_type = "lokr" if kind == "lokr_dora_topklora" else kind
        self.use_dora = kind in ("lokr_dora", "lokr_dora_topklora")
        self.topk_lora = TopKConfig.parse({"target": topk_target}) if kind in TOPK_ADAPTERS else None
        if self.topk_lora:
            # Use the final K for every timed step, including the reference.
            self.topk_k = self.topk_lora.k
        self.torch_multiplier = torch.ones(1, device=device)
        self.unet_loras = torch.nn.ModuleList()
        for name, layer in list(block.named_modules()):
            if type(layer) is not torch.nn.Linear:
                continue
            if self.topk_lora and self.topk_lora.selects(f"transformer.transformer_blocks.0.{name}"):
                adapter = TopKLoRAModule(name, layer, lora_dim=self.topk_lora.rank,
                                         alpha=self.topk_lora.resolved_alpha, network=self)
                torch.nn.init.normal_(adapter.lora_up.weight, std=0.001)
            elif kind == "topklora":
                continue
            elif kind == "lora":
                adapter = LoRAModule(name, layer, lora_dim=32, alpha=32, network=self)
                torch.nn.init.normal_(adapter.lora_up.weight, std=0.001)
            else:
                adapter = LokrModule(name, layer, lora_dim=100000, alpha=32, network=self,
                                     factor=lokr_factor, weight_decompose=self.use_dora)
                torch.nn.init.normal_(adapter.lokr_w2, std=0.001)
            adapter.apply_to()
            self.unet_loras.append(adapter)
        self.unet_loras.to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", choices=["lora", "lokr", "lokr_dora", *TOPK_ADAPTERS], default="lora")
    parser.add_argument("--topk-target", choices=["cross_v", "cross_kv", "cross_attention",
                                                  "attention", "attn_mlp", "all_linear"],
                        help="TopKLoRA target (default cross_v, rank 128, K 16, STE)")
    parser.add_argument("--lokr-factor", type=int, default=4,
                        help="LoKr factor, use -1 for the GUI's Auto setting")
    parser.add_argument("--attention", choices=["native", "auto", "flash", "cudnn"], default="auto")
    parser.add_argument("--compile", action="store_true", help="also compare both torch.compile paths")
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--rs", action="store_true",
                        help="check RS projections and Q/K kernels for BF16 LoRA, LoKr + DoRA and TopKLoRA")
    parser.add_argument("--no-fusion", action="store_true")
    parser.add_argument("--resolution", type=int, nargs="+", default=[1024])
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1 or any(r < 32 or r % 16 for r in args.resolution):
        parser.error("steps must be positive, resolutions must be multiples of 16 (>=32)")
    if args.lokr_factor < 1 and args.lokr_factor != -1:
        parser.error("--lokr-factor must be positive or -1 for automatic factorization")
    if args.topk_target and args.adapter not in TOPK_ADAPTERS:
        parser.error("--topk-target requires --adapter topklora or lokr_dora_topklora")
    if args.topk_target == "all_linear" and args.adapter != "topklora":
        parser.error("all_linear requires standalone TopKLoRA")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    if args.rs and (args.adapter not in ("lora", "lokr_dora", *TOPK_ADAPTERS)
                    or not torch.version.cuda or not torch.cuda.is_bf16_supported()):
        parser.error("--rs requires NVIDIA BF16 and LoRA, LoKr + DoRA, TopKLoRA or LoKr + DoRA + TopKLoRA")
    if args.compile:
        from torch.utils._triton import has_triton
        if not has_triton():
            parser.error("CUDA compilation requires a compatible Triton build. Retry without --compile.")
    torch.manual_seed(37)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, dtype, vars(args), flush=True)
    block = CosmosTransformerBlock(16, 128, 1024).requires_grad_(False).to(dtype=dtype)
    net = Adapters(block, args.adapter, device, lokr_factor=args.lokr_factor, topk_target=args.topk_target or "cross_v")
    block.to(device)
    options = AnimaOptions(enabled=True, attention=args.attention, fuse_qkv=not args.no_fusion)
    model = SimpleNamespace(layer_offloading=False, quantize=False, low_vram=False,
                            compile=args.compile, block_compile=True)
    train = SimpleNamespace(attention_backend="native", xformers=False)
    transformer = torch.nn.Module()
    transformer.transformer_blocks = torch.nn.ModuleList([block])
    references = {}

    def measure(label, fn, res, *, checkpoint_inside=False):
        torch.manual_seed(37 + res)
        def rand(*size):
            return torch.randn(*size, device=device, dtype=dtype)
        length = (res // 16) ** 2
        x = rand(1, length, 2048).requires_grad_(True)
        pos = torch.randn(length, 128, device=device)
        inputs = (x, rand(1, 512, 1024), rand(1, 2048), rand(1, 6144), (pos.cos(), pos.sin()))
        dy = rand(*x.shape)

        def step():
            x.grad = None
            net.unet_loras.zero_grad(set_to_none=True)
            if args.checkpoint and not checkpoint_inside:
                y = checkpoint(fn, *inputs, use_reentrant=False)
            else:
                y = fn(*inputs)
            y.backward(dy)
            return y.detach()

        y = step()
        grads = [p.grad for p in net.unet_loras.parameters()]
        if not all(g is not None and torch.isfinite(g).all() for g in [y, x.grad, *grads]):
            raise RuntimeError("non-finite output or invalid gradient")
        # Sample across the entire output and all parameter groups for a cheap drift check.
        values = [y, x.grad, torch.cat([g.flatten() for g in grads])]
        sample = [v.reshape(-1)[::max(v.numel() // 32768, 1)].float().cpu() for v in values]
        del values, grads, y
        if label == "original":
            references[res] = sample
        errors = [float((a - b).norm() / b.norm().clamp_min(1e-8))
                  for a, b in zip(sample, references[res])]
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for _ in range(3):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.steps):
                step()
            stop.record()
            stop.synchronize()
            timings.append(start.elapsed_time(stop) / args.steps)
        print(f"{label:12s} {res} median={statistics.median(timings):.2f} ms/block "
              f"peak={torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
              f"rel-L2(output, dx, adapters)={[round(e, 6) for e in errors]}", flush=True)
        if max(errors) > 0.08:
            raise RuntimeError("unexpected numerical drift, check the attention backend and dtype")

    for resolution in args.resolution:
        measure("original", block, resolution)
    if args.compile:
        if hasattr(torch._inductor.config.triton, "coalesce_tiling_analysis"):
            torch._inductor.config.triton.coalesce_tiling_analysis = False
        original_compiled = torch.compile(block, dynamic=True)
        for resolution in args.resolution:
            measure("orig-compile", original_compiled, resolution)
        del original_compiled
    install(transformer, options, model, train, net)
    for resolution in args.resolution:
        measure("optimized", block, resolution)
    if args.compile:
        compiled = torch.compile(block, dynamic=None)
        compiled.register_forward_pre_hook(mark_sequence)
        for resolution in args.resolution:
            measure("compiled", compiled, resolution)
    if args.rs:
        from extensions_built_in.diffusion_models.anima.rs import install_kernels
        print("RS single-block check. Adaptive scheduling and full trainer overhead are excluded.")
        install_kernels(transformer, AnimaOptions(enabled=True, rs_lora=True, rs_norm=True),
                        device, print, network=net)
        for resolution in args.resolution:
            measure("rs-eager", block, resolution)
        if args.compile:
            compiled_rs = torch.compile(block, dynamic=None)
            compiled_rs.register_forward_pre_hook(mark_sequence)
            for resolution in args.resolution:
                measure("rs-compiled", compiled_rs, resolution)
            if args.checkpoint and block.attn1.processor.backend in ("flash", "cudnn"):
                from extensions_built_in.diffusion_models.anima.rs.replay import SelectiveReplay
                replay = SelectiveReplay(print)
                def run_replay(*inputs):
                    y = replay(compiled_rs, inputs)
                    if y is None:
                        raise RuntimeError("Selective replay unavailable. See the compiler diagnostic above.")
                    return y
                for resolution in args.resolution:
                    if (resolution // 16) ** 2 >= 1024:
                        measure("rs-replay", run_replay, resolution, checkpoint_inside=True)


if __name__ == "__main__":
    main()
