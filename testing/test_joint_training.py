"""Offline CPU regression coverage with the actual Krea 2 and MOSS-Image classes."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
import yaml

from extensions_built_in.diffusion_models.krea2.krea2 import Krea2Model
from extensions_built_in.diffusion_models.krea2.src.mmdit import SingleMMDiTConfig, SingleStreamDiT
from extensions_built_in.diffusion_models.krea2.src.pipeline import Krea2Pipeline
from extensions_built_in.diffusion_models.moss_image.src.pipeline import MossImagePipeline
from extensions_built_in.diffusion_models.moss_image.moss_image import MossImageModel
from extensions_built_in.diffusion_models.moss_image.src.transformer import MossImageParams, MossImageTransformer
from extensions_built_in.diffusion_models.joint_training.execution import JointPrediction
from extensions_built_in.diffusion_models.joint_training import memory
from extensions_built_in.diffusion_models.joint_training.optimizations import mark_joint_sequence
from extensions_built_in.diffusion_models.anima.rs import replay
from extensions_built_in.diffusion_models.joint_training.tokens import JointReduction, grid_levels
from extensions_built_in.diffusion_models.anima.training_loop import LoopSettings
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.anima_options import AnimaOptions
from toolkit.config_modules import ModelConfig, NetworkConfig, TrainConfig
from toolkit.lora_special import LoRASpecialNetwork, TopKLoRAModule
from toolkit.inference_lora import InferenceLoRA
from toolkit.util.cache_identity import encoder_cache_identity
from toolkit.topk_lora import validate_training


ARCHES = ("krea2", "moss_image")
ALL = AnimaOptions(enabled=True, rs_memory=True, rs_replay=True, rs_lora=True, rs_norm=True)
LOOP = LoopSettings(enabled=True, mode="range", first_block=0, last_block=2,
                    passes=3, backprop_passes=1, strength=.8, apply_to_samples=True)


def make(arch, kind="topk", depth=3, target="cross_v", transformer_only=True, quantizer=None, **kwargs):
    torch.manual_seed(11)
    krea = arch == "krea2"
    sd = (Krea2Model if krea else MossImageModel)(
        "cpu", ModelConfig(arch=arch, name_or_path="offline"), dtype="fp32",
    )
    sd.messages = []
    sd.print_and_status_update = sd.messages.append
    if krea:
        model = SingleStreamDiT(SingleMMDiTConfig(
            features=32, tdim=16, txtdim=32, heads=2, kvheads=1, multiplier=2, layers=depth,
            patch=2, channels=4, txtheads=2, txtkvheads=2, txtlayers=2,
        ))
    else:
        model = MossImageTransformer(MossImageParams(
            dim=32, ffn_dim=64, num_heads=2, num_layers=depth, text_dim=24, freq_dim=16, latent_channels=4,
        ))
    sd.model = model.train().requires_grad_(False)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(.03 * torch.randn_like(p))
    if quantizer is not None:
        from toolkit.util.ostris_quant import convert_linear_to_ostris
        sd.model_config.quantize = sd.model_config.low_vram = True
        for layer in (model.blocks if krea else model.layers).modules():
            if type(layer) is torch.nn.Linear:
                assert convert_linear_to_ostris(layer, quantizer)
    if kind == "base":
        return sd
    cfg = NetworkConfig(
        type={"hybrid": "lokr", "topk": "topklora", "dora": "lora", "lokr_dora": "lokr"}.get(kind, kind),
        use_dora=kind in ("hybrid", "dora", "lokr_dora"), lokr_factor=4, lokr_full_rank=True,
        linear=4, linear_alpha=4,
        topk_lora=dict(target=target, rank=8, k=2, k_start=8, anneal_fraction=.5)
        if kind in ("topk", "hybrid") else None,
    )
    net = LoRASpecialNetwork(
        text_encoder=None, unet=sd.model, lora_dim=cfg.linear, alpha=cfg.linear_alpha,
        network_type=cfg.type, network_config=cfg, target_lin_modules=sd.target_lora_modules,
        train_unet=True, train_text_encoder=False, is_transformer=True, transformer_only=transformer_only,
        base_model=sd, **kwargs,
    )
    net.apply_to(None, sd.model, False, True)
    net.is_active = True
    net._update_torch_multiplier()
    if cfg.topk_lora is not None:
        net.topk_k = 2
    sd.network = net
    with torch.no_grad():
        for p in net.parameters():
            p.add_(.03 * torch.randn_like(p))
    return sd


def install(sd, options=ALL, *, percent=100):
    sd.anima_options = options
    sd.model.gradient_checkpointing = True
    sd.install_training_optimizations(TrainConfig(steps=12, gradient_checkpointing=True), sd.network,
                                      checkpointing=NS(percent=percent))


def data(arch):
    krea = arch == "krea2"
    x = torch.randn(2, 4, 6 if krea else 3, 10 if krea else 5, requires_grad=True)
    t = torch.tensor([940., 125.])
    width = 64 if krea else 24
    return x, t, AdvancedPromptEmbeds(text_embeds=[torch.randn(n, width) for n in (3, 5)])


def result(sd, x, out):
    grads = torch.autograd.grad(out.square().mean(), (x, *sd.network.parameters()), allow_unused=True)
    return (out.detach(), *grads)


class JointPaths(unittest.TestCase):
    def compare(self, left, right, tol=2e-5):
        self.assertEqual(len(left), len(right))
        self.assertTrue(any(g is not None and g.abs().max() > 0 for g in right[2:]))
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, rtol=tol, atol=tol)

    def test_default_and_accelerated(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                sd = make(arch)
                x, t, embeds = data(arch)
                ref = result(sd, x, sd.get_noise_prediction(x, t, embeds))
                install(sd)
                self.assertIn("native", " ".join(sd.messages))
                self.assertTrue(sd.model._joint_accelerated)
                block = sd.model.blocks[0].attn if arch == "krea2" else sd.model.layers[0]
                block._joint_ops.normalize = lambda *a: self.fail("CPU inputs reached a CUDA kernel")
                self.compare(ref, result(sd, x, sd.get_noise_prediction(x, t, embeds)))
                self.assertFalse(sd.model._joint_flash)
                self.assertIsNone(sd.joint_memory)

    def test_adapters_repeated_grids_and_masks(self):
        for arch in ARCHES:
            for kind in ("topk", "lora", "dora", "lokr", "lokr_dora", "hybrid"):
                with self.subTest(arch=arch, kind=kind):
                    sd = make(arch, kind, depth=7)
                    x, t, embeds = data(arch)
                    sd.is_edit = sd.kv_cache = True
                    refs = [[torch.randn(4, 2, 4)], []]
                    if arch == "krea2":
                        sd._batch_ref_latents_from_batch = lambda *a, **kw: refs
                    else:
                        sd._batch_ref_latents = lambda *a, **kw: refs
                    sd.configure_training_loop(vars(replace(LOOP, last_block=5)))
                    original = []
                    for mode in ("fold", "route"):
                        opt = replace(ALL, fold_mode=mode, fold_dense_tail=2)
                        sd.anima_options = opt
                        sd.token_folding = JointReduction(opt, 12, sd.messages.append, arch)
                        with sd.token_folding.for_step(3):
                            original.append(result(sd, x, sd.get_noise_prediction(x, t, embeds, batch=NS())))
                    install(sd, opt, percent=70)
                    # Execute the unpadded attention path with ordinary CPU math SDPA.
                    sd.model._joint_flash = True
                    for index, mode in enumerate(("fold", "route")):
                        sd.token_folding.mode = mode
                        with sd.token_folding.for_step(3):
                            y = sd.get_noise_prediction(x, t, embeds, batch=NS())
                        # Backprop only after leaving the scheduler, just as on a delayed loss.
                        self.compare(original[index], result(sd, x, y), tol=5e-5)
                    with sd.token_folding.for_step(10):
                        self.assertIsNone(sd.joint_prediction_options(t, 2)["joint_prediction"].reduction)
                    self.assertTrue(any("recomputation" in line for line in sd.messages))

    def test_serialization_resume_and_inference(self):
        for arch in ARCHES:
            for kind, target in (("topk", "cross_v"), ("topk", "cross_kv"), ("topk", "all_linear"),
                                 ("hybrid", "cross_v"), ("hybrid", "attention")):
                with self.subTest(arch=arch, kind=kind, target=target), TemporaryDirectory() as tmp:
                    def build(k):
                        return make(arch, k, depth=1, target=target, transformer_only=target != "all_linear")
                    sd, base, resumed = build(kind), build("base"), build(kind)
                    install(sd)
                    sd.network.set_topk_progress(2, 12)
                    sd.network.eval()
                    path = str(Path(tmp) / "joint.safetensors")
                    sd.network.save_weights(path, torch.float32)
                    self.assertIsNone(resumed.network.load_weights(path))
                    self.assertEqual(resumed.network.topk_k, sd.network.topk_k)
                    inference = InferenceLoRA(path).load(base)
                    self.assertEqual(inference.topk_info["arch"], arch)
                    self.assertEqual(len(inference.entries), len(sd.network.unet_loras))
                    with self.assertRaisesRegex(ValueError, "architecture"):
                        InferenceLoRA(path).load(NS(arch="anima"))
                    x, t, embeds = data(arch)
                    with torch.no_grad():
                        expected = base.get_noise_prediction(x, t, embeds)
                        inference.attach()
                        for strength in (1., -.4, 0.):
                            sd.network.multiplier = resumed.network.multiplier = inference.strength = strength
                            out = sd.get_noise_prediction(x, t, embeds)
                            torch.testing.assert_close(out, resumed.get_noise_prediction(x, t, embeds))
                            torch.testing.assert_close(out, base.get_noise_prediction(x, t, embeds),
                                                       atol=5e-5, rtol=5e-5)
                        inference.detach()
                        torch.testing.assert_close(expected, base.get_noise_prediction(x, t, embeds))

    def test_targets_and_frozen_qkv_rows(self):
        for arch in ARCHES:
            for target, count in zip(("cross_v", "cross_kv", "cross_attention", "attention", "attn_mlp", "all_linear"),
                                     (1, 2, 3, 5, 8, 8) if arch == "krea2" else (1, 1, 1, 2, 4, 4)):
                with self.subTest(arch=arch, target=target):
                    sd = make(arch, depth=1, target=target)
                    self.assertEqual(len(sd.network.unet_loras), count)
                    if arch != "moss_image" or not target.startswith("cross_"):
                        continue
                    adapter = sd.network.unet_loras[0]
                    self.assertIsInstance(adapter, TopKLoRAModule)
                    x = torch.randn(2, 9, 32)
                    rows = {"cross_v": 32, "cross_kv": 64, "cross_attention": 96}[target]
                    self.assertEqual(adapter.lora_up.weight.size(0), rows)
                    delta = adapter._call_forward(x)
                    self.assertEqual(delta[..., :96 - rows].count_nonzero(), 0)
                    self.assertGreater(delta[..., -rows:].count_nonzero(), 0)

    def test_unequal_text_cache_blank_dedupe_and_identity(self):
        for arch in ARCHES:
            with self.subTest(arch=arch), TemporaryDirectory() as folder:
                sd = make(arch, "base")
                initial = encoder_cache_identity(sd, "text")
                sd.anima_options = replace(ALL, cache_conditioning=True, cache_batch_size=4)
                self.assertNotEqual(initial, encoder_cache_identity(sd, "text"))
                calls = []

                def encode(captions):
                    calls.append(captions)
                    return AdvancedPromptEmbeds(text_embeds=[torch.ones(len(s) + 1, 4) for s in captions])

                sd.get_prompt_embeds = encode
                writer = sd.new_conditioning_cache_writer()
                entries = [(str(Path(folder) / f"{i}.safetensors"), s)
                           for i, s in enumerate(("hi", "longer", "", "hi", ""))]
                writer.add(entries)
                writer.flush()
                self.assertEqual(calls, [[""], ["hi", "longer"]])
                for path, s in entries:
                    embeds = AdvancedPromptEmbeds.load(path)
                    self.assertEqual(embeds.text_embeds[0].shape, (len(s) + 1, 4))

    def test_loop_samples_use_full_depth_without_touching_training_rng(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                sd = make(arch)
                krea = arch == "krea2"
                sd.configure_training_loop(vars(replace(
                    LOOP, random_depth=True, min_passes=1, probability=.05,
                    window="timestep", min_timestep=995, max_timestep=1000,
                )))
                install(sd, replace(ALL, fold_mode="route"))
                sd.kv_cache = True
                sd.decode_latents = lambda x, **kw: x[:, :3]
                blocks = sd.model.blocks if krea else sd.model.layers
                calls = [0] * len(blocks)
                for i, block in enumerate(blocks):
                    def count(module, args, i=i):
                        calls[i] += 1
                    block.register_forward_pre_hook(count)
                loop = sd.training_loop
                state = (loop.rng.getstate(), loop.depth_rng.getstate())
                prompt = AdvancedPromptEmbeds(text_embeds=[torch.randn(3, 64 if krea else 24)])
                pipe = Krea2Pipeline(sd) if krea else MossImagePipeline(sd)
                kwargs = {} if krea else {"uncond_skip_layers": [1], "isolate_refs": True}
                with sd.token_folding.for_step(1):
                    images = pipe(prompt, prompt, height=64, width=64, guidance_scale=3.,
                                  ref_latents=[[torch.randn(4, 2, 2)]], num_inference_steps=3, **kwargs)
                self.assertEqual(len(images), 1)
                # First step loops 3 times, second captures the regular K/V,
                # third reuses it. MOSS uncond omits the middle block entirely.
                self.assertEqual(calls, [10, 10 if krea else 5, 10])
                self.assertEqual(state, (loop.rng.getstate(), loop.depth_rng.getstate()))
                self.assertEqual(loop.seen, 0)

    def test_random_depth_and_backward_survive_later_predictions(self):
        for arch in ARCHES:
            for mode in ("layer", "range"):
                with self.subTest(arch=arch, mode=mode):
                    sd = make(arch, "hybrid")
                    opt = replace(LOOP, mode=mode, random_depth=True, min_passes=2)
                    sd.configure_training_loop(vars(opt))
                    install(sd, replace(ALL, fold_mode="route"))
                    x, t, inputs = data(arch)
                    t.fill_(950.)
                    with sd.token_folding.for_step(1):
                        y = sd.get_noise_prediction(x, t, inputs)
                    visits = sd.training_loop.depth_rows.copy()
                    for _ in range(12):
                        sd.joint_prediction_options(t, 2)
                    self.assertEqual(set(sd.training_loop.depth_rows), {2, 3})
                    before = sd.training_loop.depth_rows.copy()
                    actual = result(sd, x, y)
                    self.assertEqual(before, sd.training_loop.depth_rows)
                    sd.configure_training_loop(vars(replace(opt, passes=next(iter(visits)), random_depth=False)))
                    sd.model.gradient_checkpointing = False
                    with sd.token_folding.for_step(1):
                        expected = result(sd, x, sd.get_noise_prediction(x, t, inputs))
                    self.compare(expected, actual)

    def test_compiled_replay_and_topk_schedule(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                torch._dynamo.reset()
                sd = make(arch, "topk", depth=1)
                sd.model_config.compile = sd.model_config.block_compile = True
                install(sd)
                sd.model._joint_flash = True
                x, t, inputs = data(arch)
                sd.network.set_topk_progress(2, 12)
                expected = result(sd, x, sd.get_noise_prediction(x, t, inputs))
                blocks = sd.model.blocks if arch == "krea2" else sd.model.layers
                blocks[0] = torch.compile(blocks[0], backend="aot_eager", dynamic=None, fullgraph=True)
                blocks[0].register_forward_pre_hook(mark_joint_sequence)
                self.compare(expected, result(sd, x, sd.get_noise_prediction(x, t, inputs)))
                with patch.object(torch, "compile", wraps=lambda f, **kw: f):
                    cache = replay.SelectiveReplay(sd.messages.append, mark=mark_joint_sequence)
                cache.compiled = torch.compile(memory.joint_checkpointed, backend="aot_eager", dynamic=None, fullgraph=True)
                sd.joint_memory = NS(replay=cache, plan=lambda *a: (set(), {0}))
                self.compare(expected, result(sd, x, sd.get_noise_prediction(x, t, inputs)))
                self.assertTrue(cache.active, sd.messages)
                self.assertFalse(cache.disabled)
                torch._dynamo.reset()

    def test_quantized_native_projections_and_budget(self):
        from toolkit.util.convrot_quant import ConvRotInt8Quantizer
        from toolkit.util.float8_quant import Float8Quantizer
        for arch in ARCHES:
            for quantizer in (Float8Quantizer(), ConvRotInt8Quantizer()):
                with self.subTest(arch=arch, storage=type(quantizer).__name__):
                    sd = make(arch, depth=2, quantizer=quantizer)
                    x, t, inputs = data(arch)
                    expected = result(sd, x, sd.get_noise_prediction(x, t, inputs))
                    install(sd)
                    blocks = sd.model.blocks if arch == "krea2" else sd.model.layers
                    self.assertTrue(sd.model._joint_accelerated)
                    if arch == "krea2":
                        self.assertIsNone(blocks[0].attn._joint_ops.pack)
                    self.compare(expected, result(sd, x, sd.get_noise_prediction(x, t, inputs)))
                    plan = memory.JointMemory(blocks, sd.network, NS(), ALL, None, True,
                                              sd.messages.append, quantized=True)
                    self.assertGreater(plan.cost.per_block, 0)
                    self.assertGreater(plan.cost.workspace, plan.cost.per_block)

    def test_vast_examples_depth_and_guards(self):
        root = Path(__file__).resolve().parents[1] / "config" / "examples"
        for arch in ARCHES:
            depth = 28 if arch == "krea2" else 42
            path = root / f"train_topklora_{arch}_loop_rs_vast.yaml"
            proc = yaml.safe_load(path.read_text("utf-8"))["config"]["process"][0]
            model, train = ModelConfig(**proc["model"]), TrainConfig(**proc["train"])
            cfg = NetworkConfig(**proc["network"])
            opt = AnimaOptions.parse(train.anima_optimizations, arch=arch)
            self.assertFalse(AnimaOptions.parse({"enabled": True}, arch=arch).fuse_qkv)
            self.assertTrue(AnimaOptions.parse({"enabled": True}, arch="anima").fuse_qkv)
            validate_training(cfg, model, train)
            opt.configure(model, train, cfg)
            dataset = proc["datasets"][0]
            opt.prepare_dataset(dataset)
            self.assertEqual(dataset["_anima_caption_variants"], 2)
            self.assertTrue(train.cache_text_embeddings and train.gradient_checkpointing)
            self.assertTrue(model.block_compile and model.compile_dynamic and model.compile)
            self.assertTrue(opt.folding and opt.rs_lora and opt.rs_norm and opt.rs_replay and opt.rs_memory)
            self.assertEqual(grid_levels(depth).count(2), 18 if arch == "krea2" else 27)
            sd = make(arch, "base")
            sd.model_config = model
            sd.configure_training_loop(train.anima_loop)
            self.assertTrue(sd.training_loop.opt.random_depth)
            sd.configure_training_loop(dict(train.anima_loop, last_block=depth - 1))
            with self.assertRaises(ValueError):
                sd.configure_training_loop(dict(train.anima_loop, last_block=depth))
            with self.assertRaises(ValueError):
                replace(opt, fold_dense_tail=train.steps).configure(model, train, cfg)
            model.block_compile = False
            with self.assertRaises(ValueError):
                sd.configure_training_loop(train.anima_loop)
            with self.assertRaises(ValueError):
                opt.configure(model, train, cfg)
            model.block_compile = True
            model.layer_offloading = True
            model.layer_offloading_transformer_percent = .5
            with self.assertRaises(ValueError):
                sd.configure_training_loop(train.anima_loop)

    def test_memory_plan_repeated_boundaries_and_oom(self):
        for arch in ARCHES:
            for kind in ("topk", "hybrid", "lokr_dora", "dora", "lokr", "lora"):
                with self.subTest(arch=arch, kind=kind):
                    sd = make(arch, kind)
                    install(sd)
                    blocks = sd.model.blocks if arch == "krea2" else sd.model.layers
                    plan = memory.JointMemory(blocks, sd.network, NS(gradient_accumulation=2),
                                              ALL, NS(disabled=False), True, sd.messages.append)
                    _, slots = JointPrediction(arch, LOOP)._slots(blocks, ())
                    # Simulate the shape and budget only. No device query or allocation.
                    props = NS(is_cuda=True, dtype=torch.bfloat16, shape=(2, 4096, 32),
                               requires_grad=True, device=object())
                    groups = ((4096,), (2048,), (1024, 4096, 2048, 1024, 4096, 2048, 1024))
                    self.assertEqual(plan.plan(props, slots, groups, 100, True), (set(), set()))
                    self.assertEqual(plan.plan(props, slots, groups, 100, True), (set(), set()))
                    with patch.object(memory, "memory_budget", return_value=32 << 30):
                        full = plan.plan(props, slots, groups, 100, True)
                        self.assertEqual(full, ({6, 7, 8}, set()))
                        self.assertEqual(plan.plan(props, slots, groups, 100, False), (set(), set()))
                    with patch.object(memory, "memory_budget", return_value=0):
                        self.assertEqual(plan.plan(props, slots, groups, 100, True), (set(), set()))
                    plan.on_oom()
                    self.assertTrue(plan.disabled)
                    self.assertEqual(plan.plan(props, slots, groups, 100, True), (set(), set()))
        policy = memory._attention_policy
        self.assertIs(policy(None, torch.ops.aten._scaled_dot_product_flash_attention.default),
                      memory.CheckpointPolicy.MUST_SAVE)
        self.assertIs(policy(None, torch.ops.aten.mm.default), memory.CheckpointPolicy.PREFER_RECOMPUTE)

    def test_full_depth_visits_skips_and_reference_spans(self):
        # Exercise all 28 / 42 slots, without allocating any model weights.
        for arch in ARCHES:
            for reduction in ("fold", "route"):
                for mode in ("range", "layer"):
                    with self.subTest(arch=arch, reduction=reduction, mode=mode):
                        krea = arch == "krea2"
                        n = 28 if krea else 42
                        text, refs = 5, 2
                        start = text if krea else 0
                        full = 5 * 7 + text + refs
                        trace = []

                        class Block(torch.nn.Module):
                            def __init__(self, index):
                                super().__init__()
                                self.index = index

                            def forward(self, x, *args):
                                mod, pos, mask = args if krea else (args[1], args[0], args[2])
                                trace.append((self.index, torch.is_grad_enabled(), x.size(1),
                                              pos.size(1), mask.size(-1), mod[-1]))
                                return x + 1

                        blocks = [Block(i) for i in range(n)]
                        schedule = JointReduction(replace(ALL, fold_mode=reduction), 100, lambda s: None, arch)
                        x = torch.zeros(1, full, 8, requires_grad=True)
                        ones = torch.ones(1, full, 4)
                        rope = (torch.eye(2).expand(1, full, 4, 2, 2) if krea
                                else torch.cat((torch.zeros_like(ones), ones), -1))
                        mask = torch.ones(1, 1, 1, full, dtype=torch.bool)
                        opt = replace(LOOP, mode=mode, last_block=n - 1, strength=1.)
                        with schedule.for_step(0):
                            pred = JointPrediction(arch, opt, reduction=schedule)
                            out = pred.run(NS(gradient_checkpointing=False), blocks, x, rope,
                                           (None, None, full - refs), mask, (5, 7), image_start=start)
                        self.assertEqual(len(trace), n * 3)
                        expected = (list(range(n)) * 3 if mode == "range"
                                    else [i for i in range(n) for _ in range(3)])
                        self.assertEqual([r[0] for r in trace], expected)
                        self.assertEqual(sum(r[1] for r in trace), n)
                        for i, grad, size, length, valid, split in trace:
                            pixels = (35, 12, 4) if reduction == "fold" else (35, 9, 3)
                            self.assertEqual(size, pixels[grid_levels(n)[i]] + text + refs)
                            self.assertEqual((length, valid, split), (size, size, size - refs))
                        # Text and clean references participate in every call.
                        # Layer loops spread each residual over three passes.
                        non_image = torch.cat((out[:, :start], out[:, start + 35:]), 1)
                        torch.testing.assert_close(non_image, torch.full_like(non_image, n * (3 if mode == "range" else 1)))

    def test_joint_filter_validation_and_native_fallback(self):
        for arch in ARCHES:
            model = ModelConfig(arch=arch, name_or_path="offline")
            train = TrainConfig(train_text_encoder=False, train_unet=True)
            for kind, target, groups in (("topklora", "cross_v", ["self_attn"]),
                                         ("lokr", "attn_mlp", []), ("lokr", "attention", ["mlp"])):
                cfg = NetworkConfig(type=kind, use_dora=kind == "lokr", topk_lora={"target": target},
                                    network_kwargs={"exclude_layer_groups": groups})
                with self.assertRaises(ValueError):
                    validate_training(cfg, model, train)
            sd = make(arch, target="attn_mlp", depth=1, exclude_layer_groups=["self_attn"])
            self.assertEqual(len(sd.network.unet_loras), 3 if arch == "krea2" else 2)
            # Existing plain LoRA jobs use the legacy filter, even with Loop/RS.
            legacy = make(arch, kind="lora", depth=1, exclude_layer_groups=["self_attn"])
            before = [l.lora_name for l in legacy.network.unet_loras]
            # Krea's legacy substring search also includes four text-fusion
            # MLPs. MOSS legacy self_attn does not match proj.qkv/proj.o.
            self.assertEqual(len(before), 15 if arch == "krea2" else 4)
            legacy.configure_training_loop(vars(replace(LOOP, last_block=0)))
            install(legacy)
            self.assertEqual(before, [l.lora_name for l in legacy.network.unet_loras])
            sd.model_config.layer_offloading = True
            install(sd)
            self.assertFalse(sd.joint_accelerated)
            self.assertEqual(sd.joint_prediction_options(torch.tensor(800.), 1), {})

    def test_bf16_frozen_model_and_one_optimizer_update(self):
        for arch in ARCHES:
            for kind in ("topk", "hybrid"):
                with self.subTest(arch=arch, kind=kind):
                    sd = make(arch, kind, depth=2)
                    sd.model.bfloat16()
                    sd.torch_dtype = torch.bfloat16
                    base = {name: p.detach().clone() for name, p in sd.model.named_parameters()}
                    sd.configure_training_loop(vars(replace(LOOP, last_block=1, mode="layer")))
                    install(sd, replace(ALL, fold_mode="fold"))
                    x, t, inputs = data(arch)
                    x = x.detach().bfloat16()
                    opt = torch.optim.AdamW(sd.network.parameters(), lr=1.e-4)
                    with sd.token_folding.for_step(1):
                        pred = sd.get_noise_prediction(x, t, inputs)
                        loss = pred.float().square().mean()
                        loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    for p in sd.network.parameters():
                        if p.grad is not None:
                            self.assertTrue(torch.isfinite(p.grad).all())
                    up = next(l.lora_up.weight for l in sd.network.unet_loras if isinstance(l, TopKLoRAModule))
                    before = up.detach().clone()
                    opt.step()
                    self.assertFalse(torch.equal(before, up))
                    for name, p in sd.model.named_parameters():
                        self.assertIsNone(p.grad)
                        self.assertTrue(torch.equal(base[name], p))
