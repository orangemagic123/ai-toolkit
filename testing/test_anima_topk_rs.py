"""Small offline TopKLoRA + Anima RS regression tests. CPU tensors only."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml

from extensions_built_in.diffusion_models.anima import AnimaModel, rs
from extensions_built_in.diffusion_models.anima.compiled_topk import ScheduledTopK
from extensions_built_in.diffusion_models.anima.optimizations import AnimaAttention, install, mark_sequence
from extensions_built_in.diffusion_models.anima.rs import adapters, replay, routing
from extensions_built_in.diffusion_models.anima.rs.topk import compact_gate
from extensions_built_in.diffusion_models.anima.training_loop import AnimaTrainingLoop, LoopSettings
from testing.test_anima_lokr_rs import inputs
from testing.test_anima_loop_rs import cpu_qk, cuda_budget, ordinary, predict
from testing.test_anima_rs import Adapters, CosmosTransformerBlock, enable, model
from toolkit.anima_options import AnimaOptions
from toolkit.config_modules import ModelConfig, NetworkConfig, TrainConfig
from toolkit.lora_special import LoRASpecialNetwork, TopKLoRAModule
from toolkit.models.lokr import LokrModule
from toolkit.topk_lora import TopKConfig, topk_features, validate_training


CPU = torch.device("cpu")
ALL = AnimaOptions(enabled=True, rs_memory=True, rs_replay=True, rs_lora=True, rs_norm=True)


def make_network(hybrid=False, target="cross_v", *, depth=1, full=True, dora=True, cfg=None, **options):
    if cfg is None:
        cfg = NetworkConfig(
            type="lokr" if hybrid else "topklora", use_dora=hybrid and dora,
            lokr_factor=4, lokr_full_rank=full, linear=2, linear_alpha=1.5,
            topk_lora=dict(dict(target=target, rank=8, alpha=5.5, k_start=8, k=2,
                                anneal_fraction=.5, temperature=.73), **options),
        )
    sd = AnimaModel("cpu", ModelConfig(arch="anima", name_or_path="offline"), dtype="fp32")
    sd.model = nn.Module()
    sd.model.transformer = model(depth).to(torch.bfloat16)
    net = LoRASpecialNetwork(
        text_encoder=None, unet=sd.model, lora_dim=cfg.linear, alpha=cfg.linear_alpha,
        network_type=cfg.type, network_config=cfg, target_lin_modules=["CosmosTransformerBlock"],
        train_unet=True, train_text_encoder=False, is_transformer=True, transformer_only=True, base_model=sd,
    )
    net.apply_to(None, sd.model, False, True)
    net.is_active = True
    net.multiplier = [.375, -.8]
    sd.network = net
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * .03)
    return sd


def gradients(y, net, x, dy):
    return (y, *torch.autograd.grad(y, (x, *net.parameters()), dy))


class GateTest(unittest.TestCase):
    def test_rank_endpoints_ties_and_both_backward_rules(self):
        torch.manual_seed(534)
        for dtype in (torch.float32, torch.bfloat16):
            for activation in ("relu", "linear"):
                for rule in ("hard", "ste"):
                    for schedule in (None, ScheduledTopK(8, CPU)):
                        opt = TopKConfig.parse(dict(rank=8, k_start=8, k=1, activation=activation,
                                                    gradient=rule, temperature=.73))
                        net = NS(topk_lora=opt, _anima_topk_schedule=schedule)
                        x = torch.randn(2, 5, 8, dtype=dtype)
                        x[:, 0] = torch.tensor([-1., 0., 1., 1., 1., 1., 0., 2.])
                        x.requires_grad_()
                        dy = torch.randn_like(x)
                        for k in (8, 6, 3, 1):
                            net.topk_k = k
                            if schedule:
                                schedule.update(k)
                            ref = topk_features(x, k, opt, training=True)
                            actual = compact_gate(x, net)
                            # A later update must not mutate a saved mask or STE scale.
                            if schedule:
                                schedule.update(2)
                            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                            torch.testing.assert_close(torch.autograd.grad(actual, x, dy),
                                                       torch.autograd.grad(ref, x, dy), rtol=0, atol=0)

    def test_schedule_uses_one_compiled_graph(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        cfg = TopKConfig.parse(dict(rank=8, k_start=8, k=2))
        schedule = ScheduledTopK(8, CPU)
        net = NS(topk_lora=cfg, _anima_topk_schedule=schedule)
        graphs = []
        def backend(gm, _):
            graphs.append(gm)
            return gm.forward
        compiled = torch.compile(lambda x: compact_gate(x, net), backend=backend, fullgraph=True)
        x = torch.randn(2, 5, 8, requires_grad=True)
        for k in (8, 4, 2, 6):
            schedule.update(k)
            out = compiled(x)
            ref = topk_features(x, k, cfg, training=True)
            torch.testing.assert_close(out, ref)
            torch.testing.assert_close(torch.autograd.grad(out.sum(), x), torch.autograd.grad(ref.sum(), x))
        self.assertEqual(len(graphs), 1)

    def test_gate_reduces_saved_bytes_even_on_a_single_v_projection(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        x = torch.randn(2, 13, 64, dtype=torch.bfloat16, requires_grad=True)
        for rule in ("hard", "ste"):
            cfg = TopKConfig.parse(dict(rank=64, k=5, gradient=rule))
            net = NS(topk_lora=cfg, topk_k=5)
            def retained(fn):
                saved = []
                def pack(t):
                    saved.append(t.nbytes)
                    return t
                with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                    fn(x)
                return sum(saved)
            before = retained(lambda a: topk_features(a, 5, cfg, training=True))
            after = retained(lambda a: compact_gate(a, net))
            self.assertLess(after, before)
            self.assertEqual(after, x.numel() * (3 if rule == "ste" else 1))
            compiled = torch.compile(lambda a: compact_gate(a, net), backend="aot_eager", fullgraph=True)
            self.assertLessEqual(retained(compiled), after)


class ProjectionTest(unittest.TestCase):
    def test_routed_expansion_dispatch_and_compiled_gradients(self):
        torch.manual_seed(742)
        self.addCleanup(torch._dynamo.reset)
        # CPU reference at both Triton call sites. Only substitute the GEMM
        # epilogue, leaving both TopK gates and all backward functions live.
        def expand(base, h, weight, scale, strength):
            if scale is None:
                return base + h @ weight
            return base + ((h @ weight.t()) * scale) * strength

        projection = ModuleType(rs.__name__ + ".projection")
        projection.expand = expand
        for hybrid, rule in ((False, "ste"), (True, "hard")):
            torch._dynamo.reset()
            sd = make_network(hybrid, target="attn_mlp", gradient=rule)
            m, net = sd.model.transformer, sd.network
            enable(m, net)
            net.set_topk_progress(4, 10)
            ff = m.transformer_blocks[0].ff
            x = inputs()[0]
            dy = torch.randn_like(x)
            first, second = ff.net[0].proj.forward.__self__, ff.net[2].forward.__self__
            params = (x, *first.parameters(), *second.parameters())
            def run(fn):
                y = fn(x)
                return (y, *torch.autograd.grad(y, params, dy))
            reference = run(ff)
            rs.install_kernels(m, AnimaOptions(rs_lora=True), CPU, lambda _: None, network=net)
            wrapper = ff.forward.__self__
            self.assertIsNone(wrapper.first)
            wrapper.first = first
            with patch.dict("sys.modules", {projection.__name__: projection}), patch.object(
                    adapters.CompactFeedForward, "_can_fuse", lambda self, x: True):
                torch.testing.assert_close(run(ff), reference, rtol=0, atol=0)
                compiled = torch.compile(ff, backend="aot_eager", fullgraph=True)
                torch.testing.assert_close(run(compiled), reference, rtol=0, atol=0)

    def test_topk_fusion_requires_qualified_pair_and_one_preflight_per_rank(self):
        sd = make_network(True, "attn_mlp", depth=2)
        m, net = sd.model.transformer, sd.network
        enable(m, net)
        rs.install_kernels(m, AnimaOptions(rs_lora=True), CPU, lambda _: None, network=net)
        wrappers = [b.ff.forward.__self__ for b in m.transformer_blocks]
        for w in wrappers:
            for layer, shape in ((w.project, (8192, 2048)), (w.output, (2048, 8192))):
                layer.weight = nn.Parameter(torch.empty(shape, device="meta", dtype=torch.bfloat16), False)
        checked = []
        def preflight(device, rank):
            checked.append(rank)
            if len(checked) == 1:
                raise ValueError("CPU mock rejection")
        with patch.dict("sys.modules", {rs.__name__ + ".projection": NS(preflight=preflight)}):
            for success in (False, True):
                cache = {}
                for w in wrappers:
                    adapters._enable_projection(w, CPU, cache, lambda _: None)
                    self.assertEqual(w.first is not None, success)
            self.assertEqual(checked, [8, 8])
            w.first = None
            with patch.object(w.adapter, "lora_dim", 512):
                adapters._enable_projection(w, CPU, {}, lambda _: None)
            self.assertIsNone(w.first)
            self.assertEqual(checked, [8, 8])

    def test_dropout_hooks_and_inactive_adapter_keep_original_branch(self):
        torch.manual_seed(111)
        for dropout in (True, False):
            sd = make_network(target="attn_mlp", activation="linear")
            m, net = sd.model.transformer, sd.network
            enable(m, net)
            net.set_topk_progress(7, 10)
            ff = m.transformer_blocks[0].ff
            original = ff.forward
            adapter = ff.net[2].forward.__self__
            if dropout:
                adapter.rank_dropout = .25
            else:
                self.addCleanup(adapter.lora_down.register_forward_hook(lambda m, args, out: out * .7).remove)
            x = inputs()[0]
            def run():
                torch.manual_seed(42)
                y = ff(x)
                return y, *torch.autograd.grad(y.sum(), (x, *adapter.parameters()))
            expected = run()
            self.assertFalse(rs.install_kernels(m, AnimaOptions(rs_lora=True), CPU, lambda _: None, network=net))
            self.assertEqual(original, ff.forward)
            torch.testing.assert_close(run(), expected, rtol=0, atol=0)
            net.is_active = False
            with patch.object(adapter, "_anima_rs_topk", side_effect=AssertionError("inactive adapter")):
                ff(x)

    def test_real_cosmos_targets_packed_kv_and_hybrid_gradients(self):
        torch.manual_seed(954)
        for hybrid, target, full, rule in (
            (False, "cross_v", True, "ste"), (False, "cross_kv", True, "hard"),
            (False, "cross_attention", True, "ste"), (False, "attention", True, "ste"),
            (False, "attn_mlp", True, "hard"), (False, "all_linear", True, "ste"),
            (True, "cross_v", True, "ste"), (True, "cross_kv", False, "hard"),
            (True, "attn_mlp", True, "ste"),
        ):
            with self.subTest(hybrid=hybrid, target=target, rule=rule):
                sd = make_network(hybrid, target, full=full, gradient=rule)
                m, net = sd.model.transformer, sd.network
                self.assertTrue(rs._supported_adapters(net))
                net.set_topk_progress(4, 10)
                enable(m, net, fuse_qkv=True, fast_lokr=full)
                b = m.transformer_blocks[0]
                self.assertEqual(b.attn2.processor.pack is not None, not hybrid or target != "cross_v")
                args = inputs()
                dy = torch.randn_like(args[0])
                keys = list(net.state_dict())
                expected = gradients(b(*args), net, args[0], dy)
                with torch.no_grad():
                    preview = b(*args)
                logs = []
                mlp = rs.install_kernels(m, AnimaOptions(rs_lora=True), CPU, logs.append, network=net)
                self.assertEqual(mlp, hybrid or target in ("attn_mlp", "all_linear"))
                self.assertTrue(any("Compact TopKLoRA" in s for s in logs))
                for layer in net.unet_loras:
                    if type(layer) is TopKLoRAModule:
                        self.assertIs(layer._anima_rs_topk, compact_gate)
                        self.assertFalse(hasattr(layer, "_anima_rs_dora"))
                    else:
                        self.assertIs(type(layer), LokrModule)
                        self.assertTrue(hasattr(layer, "_anima_rs_dora"))
                        self.assertFalse(hasattr(layer, "_anima_rs_topk"))
                for y in (b(*args), ordinary(b, *args), replay._checkpointed(b, *args)):
                    torch.testing.assert_close(gradients(y, net, args[0], dy), expected, rtol=0, atol=0)
                self.assertEqual(list(net.state_dict()), keys)
                with torch.no_grad():
                    torch.testing.assert_close(b(*args), preview, rtol=0, atol=0)


class LoopTest(unittest.TestCase):
    def test_dynamic_k_compiled_replay_and_both_loop_modes(self):
        torch.manual_seed(842)
        self.addCleanup(torch._dynamo.reset)
        for hybrid, target in ((False, "cross_v"), (True, "attn_mlp"), (True, "cross_v")):
            with self.subTest(hybrid=hybrid, target=target):
                torch._dynamo.reset()
                sd = make_network(hybrid, target, depth=2)
                m, net = sd.model.transformer, sd.network
                m._gradient_checkpointing_func = ordinary
                train = NS(attention_backend="native", xformers=False, gradient_checkpointing=True,
                           gradient_accumulation=2, anima_loop={"enabled": True})
                config = NS(layer_offloading=False, quantize=False, low_vram=False, compile=True,
                            block_compile=True, compile_dynamic=True, compile_mode="default")
                logs = []
                install(m, AnimaOptions(enabled=True, fuse_qkv=True, fast_lokr=True),
                        config, train, net, logs.append)
                self.assertIsInstance(net._anima_topk_schedule, ScheduledTopK)
                args = inputs()
                dy = torch.randn_like(args[0])
                raw = tuple(m.transformer_blocks)
                loops = [AnimaTrainingLoop(LoopSettings(enabled=True, mode=mode, first_block=0,
                                                        last_block=1, passes=3, strength=.67))
                         for mode in ("layer", "range")]

                def run(i):
                    net.set_topk_progress((0, 4, 8)[i], 10)
                    times = [950., 400.] if i < 2 else [200., 400.]
                    y = predict(m, loops[i % 2], times, args)
                    return gradients(y, net, args[0], dy)

                def compile_blocks():
                    for j, block in enumerate(raw):
                        compiled = torch.compile(block, backend="aot_eager", fullgraph=True)
                        compiled.register_forward_pre_hook(mark_sequence)
                        m.transformer_blocks[j] = compiled

                eager = [run(i) for i in range(2)]
                compile_blocks()
                baseline = [run(i) for i in range(3)]
                for j, block in enumerate(raw):
                    m.transformer_blocks[j] = block
                # Keep the real checkpoint planner and compiled blocks. Only
                # substitute the CUDA-specific preflights and device telemetry.
                with patch.object(rs, "_unsupported", return_value=None), patch.dict(
                        "sys.modules", {rs.__name__ + ".norm": NS(preflight=lambda *_: cpu_qk)}):
                    plan = rs.install_rs(m, net, train, ALL, "flash", CPU, None, logs.append, model=config)
                self.assertEqual(plan.topk.rank, 8)
                self.assertEqual(plan.lokr is not None, hybrid)
                self.assertEqual(plan.compact, hybrid)
                self.assertTrue(all(b.attn1.processor.rs_norm is cpu_qk for b in raw))
                with cuda_budget(plan, 0) as read_budget:
                    for i, reference in enumerate(eager):
                        torch.testing.assert_close(run(i), reference, rtol=0, atol=0)
                    read_budget.assert_not_called()
                    self.assertTrue(plan.warmed)
                plan.replay.compiled = torch.compile(replay._checkpointed, backend="aot_eager", fullgraph=True)
                compile_blocks()
                blocks = tuple(m.transformer_blocks)
                with cuda_budget(plan, 4200):
                    for i, reference in enumerate(baseline):
                        actual = run(i)
                        self.assertEqual(len(plan.cached), 6 if i < 2 else 2, logs)
                        self.assertTrue(plan.replay.active and not plan.replay.disabled, logs)
                        self.assertEqual(tuple(m.transformer_blocks), blocks)
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


class RoutingTest(unittest.TestCase):
    def test_qualification_matches_actual_layers_and_frozen_base(self):
        # This is a meta tensor layout check. No model allocations or CUDA calls.
        with torch.device("meta"):
            block = CosmosTransformerBlock(16, 128, 1024).to(torch.bfloat16).requires_grad_(False)
        for attn, cross in ((block.attn1, False), (block.attn2, True)):
            attn.set_processor(AnimaAttention(attn.processor, "flash", cross, None))
        base = nn.Module()
        base.transformer_blocks = nn.ModuleList([block] * 28)
        train = NS(dtype="bf16", anima_loop={"enabled": True})
        device = NS(type="cuda")
        for hybrid in (False, True):
            sd = make_network(hybrid, rank=384)
            net = sd.network
            with patch.object(torch.version, "cuda", "mock"):
                self.assertIsNone(rs._unsupported(base, net, train, device))
                self.assertIn("CUDA", rs._unsupported(base, net, train, CPU))
                with patch.object(train, "dtype", "fp32"):
                    self.assertIn("BF16", rs._unsupported(base, net, train, device))
                with patch.object(net, "use_dora", not hybrid):
                    self.assertIn("TopKLoRA", rs._unsupported(base, net, train, device))
                with patch.object(net, "topk_lora", TopKConfig(rank=128)):
                    self.assertFalse(rs._supported_adapters(net))
            selected = [a for a in net.unet_loras if type(a) is TopKLoRAModule]
            with patch.object(net, "unet_loras", selected):
                self.assertEqual(rs._supported_adapters(net), not hybrid)
        self.assertFalse(rs._supported_adapters(make_network(True, dora=False).network))

    def test_cost_counts_each_projection_and_each_kind_separately(self):
        for hybrid, target, n_img, n_text in (
            (False, "cross_v", 0, 1), (True, "cross_kv", 0, 2),
            (False, "cross_attention", 2, 2), (True, "attn_mlp", 8, 2),
        ):
            sd = make_network(hybrid, target, depth=2)
            m, net = sd.model.transformer, sd.network
            enable(m, net)
            gates = [a for a in net.unet_loras if type(a) is TopKLoRAModule]
            lokrs = [a for a in net.unet_loras if type(a) is LokrModule]
            before = routing.topk_cost(m.transformer_blocks, gates, net.topk_lora)
            rs.install_kernels(m, AnimaOptions(rs_lora=True), CPU, lambda _: None, network=net)
            after = routing.topk_cost(m.transformer_blocks, gates, net.topk_lora)
            self.assertEqual((after.image, after.text, after.outside), (n_img * 8 * 5, n_text * 8 * 5, 0))
            self.assertGreater(after.weights, 0)
            self.assertEqual(after.cast_per_block, sum(p.numel() for a in gates for p in a.parameters()))
            self.assertLess(after.estimate(2, 4096, 512)[0], before.estimate(2, 4096, 512)[0])
            self.assertEqual(after.estimate(2, 4096, 512)[0], 2 * after.estimate(1, 4096, 512)[0])
            self.assertGreater(after.estimate(2, 4096, 512)[0], after.estimate(2, 4096, 128)[0])
            self.assertEqual(after.estimate(2, 2048, 512) == after.estimate(2, 4096, 512), n_img == 0)
            self.assertEqual(after.weights, sum(p.numel() * (p.element_size() + 2)
                                                for a in gates for p in a.parameters() if p.requires_grad))
            if hybrid:
                self.assertGreater(routing.lokr_cost(m.transformer_blocks, lokrs).per_block, 0)
        # A very wide adapter should leave less space for bypassing checkpoints.
        wide = routing.TopKCost(8192 * 5 * 8, 8192 * 5 * 2, 0, 1 << 29, 8192)
        dims = (18 << 30, 2048, 2, 4096, 512, 2048, 36, 0)
        direct = routing.plan_counts(*dims, looping=True)[0]
        routed = routing.plan_counts(*dims, looping=True, topk=wide)[0]
        self.assertLess(routed, direct)
        self.assertEqual(routing.plan_counts(*dims, looping=True, topk=wide, minimum=27), (27, 0))

    def test_opt_in_and_fallback_leave_original_paths_available(self):
        for hybrid in (False, True):
            sd = make_network(hybrid)
            m, net = sd.model.transformer, sd.network
            enable(m, net)
            logs = []
            train = NS(gradient_checkpointing=True)
            m._gradient_checkpointing_func = ordinary
            config = NS(compile=True, block_compile=True)
            self.assertIsNone(rs.install_rs(m, net, train, ALL, "flash", CPU, None, logs.append, model=config))
            self.assertTrue(any("existing path" in line for line in logs))
            self.assertIs(m._gradient_checkpointing_func, ordinary)
            with patch.object(rs, "_unsupported", return_value=None):
                plan = rs.install_rs(m, net, train, AnimaOptions(rs_memory=True), "flash",
                                     CPU, None, logs.append, model=config)
            self.assertIsNone(plan.replay)
            self.assertGreater(plan.topk.text, 0)
            self.assertTrue(all(not hasattr(a, "_anima_rs_topk") and not hasattr(a, "_anima_rs_dora")
                                for a in net.unet_loras))
            with patch.object(net.unet_loras[0], "rank_dropout", .1):
                self.assertIsNone(rs._replay(config, net, ALL, logs.append))
            self.assertIn("no adapter dropout", logs[-1])


class PresetTest(unittest.TestCase):
    def test_single_block_benchmark_uses_the_same_adapters(self):
        for kind, target in (("topklora", "cross_v"), ("lokr_dora_topklora", "attn_mlp")):
            m = model().to(torch.bfloat16)
            b = m.transformer_blocks[0]
            net = Adapters(b, kind, "cpu", topk_target=target)
            self.assertTrue(rs._supported_adapters(net))
            self.assertEqual(net.topk_k, 16)
            enable(m, net)
            args = inputs()
            dy = torch.randn_like(args[0])
            expected = gradients(b(*args), net.unet_loras, args[0], dy)
            rs.install_kernels(m, AnimaOptions(rs_lora=True), CPU, lambda _: None, network=net)
            torch.testing.assert_close(gradients(b(*args), net.unet_loras, args[0], dy), expected,
                                       rtol=0, atol=0)

    def test_vast_examples_and_resume_after_turning_off_rs(self):
        torch.manual_seed(312)
        examples = Path(__file__).resolve().parents[1] / "config/examples"
        for hybrid in (False, True):
            stem = "lokr_dora_topklora" if hybrid else "topklora"
            path = examples / f"train_{stem}_anima_loop_rs_vast.yaml"
            proc = yaml.safe_load(path.read_text("utf8"))["config"]["process"][0]
            cfg = NetworkConfig(**proc["network"])
            model_cfg, train = ModelConfig(**proc["model"]), TrainConfig(**proc["train"])
            validate_training(cfg, model_cfg, train)
            opts = AnimaOptions.parse(train.anima_optimizations)
            opts.configure(model_cfg, train, cfg)
            self.assertEqual(LoopSettings.parse(train.anima_loop), LoopSettings(enabled=True, probability=.5))
            self.assertTrue(opts.enabled and opts.rs_memory and opts.rs_lora and opts.rs_norm and opts.rs_replay)
            self.assertTrue(model_cfg.block_compile and model_cfg.compile and train.gradient_checkpointing)
            self.assertEqual(cfg.use_dora, hybrid)
            self.assertEqual(cfg.topk_lora, TopKConfig())
            sd = make_network(cfg=cfg)
            m, net = sd.model.transformer, sd.network
            self.assertTrue(rs._supported_adapters(net))
            enable(m, net, fast_lokr=opts.fast_lokr)
            rs.install_kernels(m, AnimaOptions(rs_lora=True), CPU, lambda _: None, network=net)
            opt = torch.optim.AdamW(net.parameters(), lr=1.e-3)
            args = inputs()

            def step(holder, optimizer, i):
                holder.network.set_topk_progress(i, 100)
                optimizer.zero_grad(set_to_none=True)
                y = holder.model.transformer.transformer_blocks[0](*args)
                y.float().square().mean().backward()
                optimizer.step()
                return y

            step(sd, opt, 5)
            other = make_network(cfg=cfg)
            other.model.load_state_dict(sd.model.state_dict())
            enable(other.model.transformer, other.network, fast_lokr=opts.fast_lokr)
            with TemporaryDirectory() as folder:
                file = str(Path(folder) / "adapter.safetensors")
                net.save_weights(file, torch.float32)
                self.assertIsNone(other.network.load_weights(file))
            self.assertEqual(other.network.topk_k, 40)
            second = torch.optim.AdamW(other.network.parameters())
            second.load_state_dict(copy.deepcopy(opt.state_dict()))
            torch.testing.assert_close(step(sd, opt, 10), step(other, second, 10), rtol=0, atol=0)
            self.assertEqual(other.network.topk_k, 16)
            torch.testing.assert_close(net.get_state_dict(dtype=torch.float32),
                                       other.network.get_state_dict(dtype=torch.float32), rtol=0, atol=0)
            torch.testing.assert_close(opt.state_dict(), second.state_dict(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
