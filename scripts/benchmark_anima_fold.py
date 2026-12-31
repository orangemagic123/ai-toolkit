"""Isolated Anima Base LoRA benchmark. Only synthetic data and fresh output paths.

This approximates the token schedule in a Fold32 diagram using Anima weights.
It changes gradients. All changes to training stay in the benchmark process.
Run from the ai-toolkit root with one visible GPU. See docs/anima-fold-probe-ko.md.
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H, W = 76, 52
TOKENS = H * W


def fold(x, rope, h, w):
    """Average 2x2 neighborhoods. Use the circular mean for the RoPE phases."""
    if h % 2 or w % 2 or x.shape[1] != h * w:
        raise ValueError("This probe requires an even patch grid")
    h, w = h // 2, w // 2
    b = x.shape[0]
    pooled = x.reshape(b, h, 2, w, 2, -1).mean((2, 4)).reshape(b, h * w, -1)
    c, s = (t.reshape(h, 2, w, 2, -1).mean((1, 3)).reshape(h * w, -1) for t in rope)
    inv = (c * c + s * s).clamp_min(1e-12).rsqrt()
    return pooled, (c * inv, s * inv)


def unfold(x, original, pooled, h, w):
    """Add only the coarse residual, retaining the high-resolution skip path."""
    b = x.shape[0]
    delta = (x - pooled).reshape(b, h, 1, w, 1, -1)
    return (original.reshape(b, h, 2, w, 2, -1) + delta).reshape_as(original)


class Pyramid:
    """One call per block in the benchmark process only. No replay on reduced grids."""

    def __init__(self, model, mode):
        self.blocks = model.transformer_blocks
        self.original = model._gradient_checkpointing_func
        if not model.gradient_checkpointing or len(self.blocks) != 28:
            raise ValueError("Requires 28 Anima Base blocks with checkpoint dispatch enabled")
        self.rng = None
        self.mode = mode
        self.calls = 0
        self.stack = []
        self.pos = 0
        model._gradient_checkpointing_func = self

    def __call__(self, block, x, text, ts, temb, rope, *rest):
        import torch
        if self.mode == "dense":
            return self.original(block, x, text, ts, temb, rope, *rest)
        i = self.pos
        if block is not self.blocks[i]:
            raise RuntimeError("Unexpected block order")
        if i == 0:
            if (x.shape[1:] != (TOKENS, 2048) or x.dtype != torch.bfloat16
                    or any(r is not None for r in rest) or len(rope) != 2
                    or ts.ndim != 2 or temb.ndim != 2):
                raise ValueError("Unexpected shape or conditioning in Anima benchmark")
            self.h, self.w, self.rope = H, W, rope
        if i in (22, 26):
            hi, lo, self.rope, idx = self.stack.pop()
            if self.mode == "route":
                x = hi.index_copy(1, idx, x)
            else:
                x = unfold(x, hi, lo, self.h, self.w)
            self.h *= 2
            self.w *= 2
        elif i in (2, 4):
            original, phases, idx = x, self.rope, None
            if self.mode == "route":
                if self.rng is None:
                    self.rng = torch.Generator(device=x.device).manual_seed(168)
                k = x.shape[1] // 4
                idx = torch.randperm(x.shape[1], device=x.device, generator=self.rng)[:k].sort().values
                x = x.index_select(1, idx)
                self.rope = tuple(t.index_select(0, idx) for t in phases)
            else:
                x, self.rope = fold(x, phases, self.h, self.w)
            self.stack.append((original, x, phases, idx))
            self.h //= 2
            self.w //= 2
        if x.shape[1] != self.h * self.w:
            raise RuntimeError("Invalid token count")
        x = block(x, text, ts, temb, self.rope, *rest)
        self.pos = (i + 1) % 28
        if not self.pos:
            self.calls += 1
            self.rope = None
        return x


def config(args, work):
    import numpy as np
    from PIL import Image

    d = work / "synthetic"
    d.mkdir()
    image = np.random.default_rng(123).integers(0, 255, (1216, 832, 3), dtype=np.uint8)
    Image.fromarray(image).save(d / "noise.png")
    caption = dict(caption=dict(short="A test.", medium="A synthetic test.",
                                long="Noise, with different colors across the image."),
                   tags=["white noise", "random", "blue", "green", "red", "gold", "yellow", "abstract"],
                   keep_tags=["test"])
    (d / "noise.json").write_text(json.dumps(caption), encoding="utf8")
    ordinary = args.mode == "dense" or args.dense_tail > 0
    reload = args.mode == "validate"
    opts = dict(enabled=not reload, cache_conditioning=not reload, fuse_qkv=False,
                rs_lora=not reload, rs_norm=not reload, rs_memory=ordinary, rs_replay=ordinary)
    train = dict(batch_size=args.batch, gradient_accumulation=args.accumulate, steps=args.steps,
                 train_unet=True, train_text_encoder=False, gradient_checkpointing=True,
                 gradient_checkpointing_by_resolution={1024: 100}, noise_scheduler="flowmatch",
                 timestep_type="weighted", optimizer="adamw", lr=0.0001, dtype="bf16",
                 disable_sampling=True, skip_first_sample=True, cache_text_embeddings=True,
                 anima_optimizations=opts)
    dataset = dict(folder_path=d.as_posix(), resolution=[1024], caption_format="moss_json",
                   caption_mode="mixed", caption_ext="json", mixed_weights={"tags_nl": 1},
                   caption_length_weights={"long": 1}, shuffle_caption=False, token_dropout_rate=0.,
                   caption_dropout_rate=0., protected_caption_dropout_rate=0.,
                   num_repeats=max(45, args.batch * args.accumulate * args.steps + 2),
                   cache_latents_to_disk=True, num_workers=0)
    model = dict(arch="anima", name_or_path=args.model.as_posix(), extras_name_or_path=args.extras.as_posix(),
                 quantize=False, quantize_te=False, compile=not args.eager, block_compile=True)
    network = dict(type="lora", linear=32, linear_alpha=16, transformer_only=True,
                   network_kwargs=dict(exclude_layer_groups=[]))
    process = dict(type="diffusion_trainer", training_folder=(work / "out").as_posix(),
                   device="cuda:0", network=network, datasets=[dataset], train=train,
                   model=model, training_seed=42,
                   save=dict(save_every=args.steps + 100, dtype="bf16", save_format="safetensors"),
                   sample=dict(sampler="flowmatch", sample_every=100, width=384, height=384,
                               sample_steps=2, samples=[]))
    return dict(job="extension", config=dict(name=args.mode, process=[process]))


def check_signals(trainer, predict, kw, router):
    """Use one latent, prompt, noise realization and identical initial LoRA parameters."""
    import torch

    params = [p for group in trainer.optimizer.param_groups for p in group["params"] if p.requires_grad]
    if sum(p.numel() for p in params) != 69_271_552:
        raise RuntimeError("Unexpected trainable parameter set")
    clean = kw["batch"].latents.detach().float()
    rng = torch.Generator(device=clean.device).manual_seed(1001)
    noise = torch.randn(clean.shape, generator=rng, device=clean.device)
    target = noise - clean

    def measure(k, mode):
        router.mode = mode
        pred = predict(trainer, **k).float()
        loss = (pred - target).square().mean()
        grads = torch.autograd.grad(loss, params)
        g = torch.cat([v.detach().flatten() for v in grads]).float()
        if not torch.isfinite(g).all():
            raise ValueError("Nonfinite gradient")
        return float(loss.detach()), pred.detach(), g

    records = []
    for t in (100, 300, 500, 700, 900):
        k = make_input(kw, clean, noise, t)
        mse0, y0, g0 = measure(k, "dense")
        for mode in ("fold", "route"):
            mse, y, g = measure(k, mode)
            records.append(dict(t=t, mode=mode, dense_mse=mse0, mse=mse,
                                rel_output_l2=float((y - y0).norm() / y0.norm()),
                                grad_cosine=float(torch.dot(g, g0) / (g.norm() * g0.norm())),
                                grad_norm_ratio=float(g.norm() / g0.norm())))
            del g
        del g0
    router.mode = "dense"
    return records


def make_input(kw, clean, noise, t):
    import torch
    return dict(kw, timesteps=torch.tensor([t], device=clean.device, dtype=torch.float32),
                noisy_latents=torch.lerp(clean, noise, t / 1000.).to(kw["noisy_latents"].dtype))


def validate(trainer, predict, kw, adapters):
    """Fresh noise on the same synthetic latent. This is not generation quality."""
    import torch
    from safetensors import safe_open

    net = trainer.network
    backup = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    records = []
    with torch.no_grad():
        clean = kw["batch"].latents.detach().float()
        for adapter in [None, *adapters]:
            if adapter is not None:
                net.load_state_dict(backup, strict=True)
                with safe_open(str(adapter), "pt", device="cpu") as f:
                    if len(f.keys()) != 1344:
                        raise ValueError("Expected 448 rank-32 Anima adapters with alpha")
                net.load_weights(str(adapter))
                ups = [v for k, v in net.state_dict().items() if k.endswith(".lora_up.weight")]
                if len(ups) != 448 or not torch.stack([v.ne(0).any() for v in ups]).all():
                    raise ValueError("Some trained LoRA weights were not loaded")
            for seed in (7247, 10367, 17321):
                rng = torch.Generator(device=clean.device).manual_seed(seed)
                noise = torch.randn(clean.shape, generator=rng, device=clean.device)
                for t in (100, 300, 500, 700, 900):
                    pred = predict(trainer, **make_input(kw, clean, noise, t)).float()
                    mse = float((pred - (noise - clean)).square().mean())
                    records.append(dict(adapter=str(adapter) if adapter else "initial", t=t, seed=seed, mse=mse))
        net.load_state_dict(backup, strict=True)
    return records


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Anima Base v1.0 safetensors")
    parser.add_argument("--extras", type=Path, required=True, help="Local Anima Diffusers snapshot")
    parser.add_argument("--output", type=Path, required=True, help="New, nonexistent directory")
    parser.add_argument("--mode", choices=("dense", "fold", "route", "check", "validate"), required=True)
    parser.add_argument("--adapter", type=Path, action="append", default=[],
                        help="A saved benchmark LoRA to evaluate in validate mode. Repeat to compare.")
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--accumulate", type=int, choices=(1, 8), default=1)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--dense-tail", type=int, default=0, help="Finish with this many full-grid updates")
    parser.add_argument("--eager", action="store_true", help="Skip torch.compile")
    args = parser.parse_args()
    if args.mode in ("check", "validate"):
        if (args.batch, args.accumulate) != (1, 1):
            parser.error("Diagnostic modes require batch=1, accumulate=1")
        args.steps, args.warmup, args.eager = 1, 0, True
    elif not 0 < args.warmup < args.steps:
        parser.error("Require 0 < warmup < steps")
    if not 0 <= args.dense_tail < args.steps or (args.dense_tail and args.mode not in ("fold", "route")):
        parser.error("Set a dense tail shorter than the job for fold or route only")
    if bool(args.adapter) != (args.mode == "validate"):
        parser.error("--adapter is required for validate and unavailable for all other modes")
    args.model, args.extras, args.output = (p.expanduser().resolve() for p in (args.model, args.extras, args.output))
    args.adapter = [p.expanduser().resolve() for p in args.adapter]
    if not args.model.is_file() or args.model.suffix != ".safetensors" or not args.extras.is_dir():
        parser.error("Use an existing local model file and local Diffusers snapshot directory")
    if any(not p.is_file() or p.suffix != ".safetensors" for p in args.adapter):
        parser.error("Each adapter must be a local safetensors file")
    if args.output.exists():
        parser.error("Choose a new output directory to avoid resuming or overwriting a job")
    return args


def main():
    args = arguments()
    sys.path.insert(0, str(ROOT))
    os.environ.update(SEED="42", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")
    import run
    import numpy as np
    import torch
    import yaml
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or int(os.getenv("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("Run this on one BF16-capable CUDA GPU in a single process")
    args.output.mkdir(parents=True)
    path = args.output / "probe.yaml"
    path.write_text(yaml.safe_dump(config(args, args.output), sort_keys=False), encoding="utf8")
    result = dict(mode=args.mode, batch=args.batch, accumulation=args.accumulate, steps=args.steps,
                  warmup=args.warmup, dense_tail=args.dense_tail, gpu=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__), compile=not args.eager, seconds=[], peak_gib=0.)
    diagnostic = args.mode in ("check", "validate")
    predict, end, train, save = (SDTrainer.predict_noise, SDTrainer.end_step_hook,
                                 SDTrainer.train_single_accumulation, SDTrainer.save)
    previous, router, calls = None, None, 0

    def start(trainer, batch):
        if not calls:
            random.seed(353)
            np.random.seed(353)
            torch.manual_seed(353)
            torch.cuda.manual_seed_all(353)
        return train(trainer, batch)

    def wrapped(trainer, *a, **kw):
        nonlocal calls, router
        if kw.get("is_primary_pred") and torch.is_grad_enabled():
            if a or tuple(kw["noisy_latents"].shape) != (args.batch, 16, H*2, W*2):
                raise ValueError("Expected only 832x1216 single-frame Anima inputs")
            if calls == 0:
                if args.mode in ("fold", "route", "check"):
                    router = Pyramid(trainer.sd.trainable_model.transformer, args.mode)
                if args.mode == "check":
                    result["signals"] = check_signals(trainer, predict, kw, router)
                if args.mode == "validate":
                    result["validation"] = validate(trainer, predict, kw, args.adapter)
            if args.dense_tail and calls >= (args.steps - args.dense_tail) * args.accumulate:
                router.mode = "dense"
            calls += 1
        return predict(trainer, *a, **kw)

    def after(trainer):
        nonlocal previous
        value = end(trainer)
        torch.cuda.synchronize()
        now = time.perf_counter()
        if not diagnostic:
            if trainer.step_num == args.warmup:
                torch.cuda.reset_peak_memory_stats()
            elif trainer.step_num > args.warmup:
                result["seconds"].append(now - previous)
                result["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        previous = now
        return value

    argv = sys.argv
    try:
        SDTrainer.predict_noise, SDTrainer.end_step_hook = wrapped, after
        SDTrainer.train_single_accumulation = start
        if diagnostic:
            # Probe before the trainer's first update. Discard its scratch model.
            SDTrainer.save = lambda self, step=None: None
        sys.argv = [str(ROOT / "run.py"), str(path)]
        run.main()
    finally:
        sys.argv = argv
        SDTrainer.predict_noise, SDTrainer.end_step_hook = predict, end
        SDTrainer.train_single_accumulation, SDTrainer.save = train, save
    if calls != args.steps * args.accumulate:
        raise RuntimeError(f"Unexpected number of training microbatches: {calls}")
    if router:
        expected = 10 if diagnostic else (args.steps - args.dense_tail) * args.accumulate
        if router.calls != expected or router.pos or router.stack:
            raise RuntimeError("Incomplete reduced-grid forward pass")
    if not diagnostic:
        times = result["seconds"]
        if len(times) != args.steps - args.warmup:
            raise RuntimeError("Unexpected number of measured updates")
        n = args.batch * args.accumulate
        result["images_per_second"] = n / statistics.mean(times)
        result["median_step_seconds"] = statistics.median(times)
    target = args.output / "result.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"Benchmark written to {target}")
    if not diagnostic:
        print(f'{result["images_per_second"]:.3f} images/s, {result["peak_gib"]:.2f} GiB peak allocated')


if __name__ == "__main__":
    main()
