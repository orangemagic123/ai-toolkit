"""Anima RS tests. CPU-only by default, no model downloads or training data."""
import importlib.util
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from scripts.benchmark_anima_training import Adapters, CosmosTransformerBlock
from extensions_built_in.diffusion_models.anima.optimizations import install
from extensions_built_in.diffusion_models.anima import rs
from extensions_built_in.diffusion_models.anima.rs import routing
from extensions_built_in.diffusion_models.anima.rs.adapters import CompactFeedForward, install_adapters
from toolkit.anima_options import AnimaOptions
from toolkit.util.gradient_checkpointing import checkpoint_indices


def model(depth=1):
    transformer = nn.Module()
    transformer.transformer_blocks = nn.ModuleList([
        CosmosTransformerBlock(2, 16, 16, mlp_ratio=2, adaln_lora_dim=16).requires_grad_(False)
        for _ in range(depth)
    ])
    return transformer


def enable(transformer, net, **kwargs):
    train = NS(attention_backend="native", xformers=False, gradient_checkpointing=True)
    config = NS(layer_offloading=False, quantize=False, low_vram=False, compile=False, block_compile=True)
    log = []
    controller = install(transformer, AnimaOptions(enabled=True, **kwargs), config, train, net, log.append)
    return controller, log


class RoutingTest(unittest.TestCase):
    def test_old_jobs_are_opt_out_and_config_types_are_strict(self):
        opt = AnimaOptions.parse({"enabled": True, "attention": "flash"})
        self.assertFalse(opt.rs_memory or opt.rs_lora or opt.rs_norm or opt.rs_replay)
        self.assertEqual(opt.rs_reserve_mib, 2048)
        for key in ["rs_memory", "rs_lora", "rs_norm", "rs_replay"]:
            for value in ["false", 0, None]:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    AnimaOptions.parse({key: value})
        for value in [-1, 0.1, True, "2048", None, 1048577]:
            with self.assertRaisesRegex(ValueError, "rs_reserve_mib"):
                AnimaOptions.parse({"rs_reserve_mib": value})
        self.assertEqual(AnimaOptions.parse({"rs_reserve_mib": 0}).rs_reserve_mib, 0)

    def test_budget_process_limit_and_allocator_fragmentation(self):
        self.assertEqual(routing.available_bytes(40, 100, 1, 30, 40, 3), 47)
        self.assertEqual(routing.available_bytes(40, 100, .5, 30, 40, 3), 17)
        self.assertEqual(routing.available_bytes(40, 100, 1, 30, 40, 999), 40)
        self.assertEqual(routing.available_bytes(40, 100, .2, 30, 40, 0), 0)
        self.assertEqual(routing.available_bytes(0, 100, 1, 42, 40, -1), 0)

    def test_cost_includes_caption_rank_batch_and_reserve(self):
        def count(free=10, reserve=2048, batch=1, tokens=3952, text=512, rank=32, compact=False):
            return routing.plan_counts(free << 30, reserve, batch, tokens, text, 2048, 28, rank,
                                       compact=compact)[0]
        self.assertEqual(count(0), 0)
        self.assertEqual(count(80), 28)
        self.assertEqual(count(reserve=1048576), 0)
        for other in (count(batch=2), count(tokens=8192), count(text=4096), count(rank=256)):
            self.assertLess(other, count())
        self.assertGreater(count(compact=True), count())

    def test_only_skip_existing_checkpoints(self):
        for pct in (0, 12, 50, 97, 100):
            checked = checkpoint_indices(28, pct)
            for affordable in (0, 8, 19, 28):
                skip = routing.extra_direct(28, pct, affordable)
                self.assertTrue(skip <= checked)
                self.assertEqual(28 - len(checked - skip), max(28 - len(checked), affordable))
                self.assertEqual(sorted(skip, reverse=True), sorted(checked, reverse=True)[:len(skip)])

    def test_warmup_live_blocks_manual_zero_and_oom(self):
        class Block(nn.Module):
            def forward(self, *args):
                return "direct"

        original = Mock(return_value="configured")
        blocks = nn.ModuleList([Block() for _ in range(28)])
        transformer = NS(transformer_blocks=blocks, _gradient_checkpointing_func=original)
        control = NS(percent=100)
        log = []
        plan = routing.AdaptiveCheckpoints(transformer, control, 2048, 32, True, log.append)
        blocks[0] = Block()  # a block may be replaced by torch.compile after installation
        def fake(length):
            return Mock(spec=torch.Tensor, is_cuda=True, dtype=torch.bfloat16, ndim=3,
                        shape=(1, length, 2048), device=torch.device("cuda"))
        x, text = fake(3952), fake(512)

        def step(*extra):
            return [plan(b, x, text, *extra) for b in blocks]

        with patch.object(routing, "memory_budget", return_value=64 << 30) as budget:
            self.assertEqual(set(step()), {"configured"})
            budget.assert_not_called()
            self.assertEqual(set(step()), {"direct"})
            self.assertEqual(budget.call_count, 1)
            with torch.no_grad():
                self.assertEqual(set(step()), {"configured"})
            self.assertEqual(set(step(None, None, None, None, object())), {"configured"})
            control.percent = 0
            self.assertEqual(set(step()), {"configured"})
            control.percent = 100
            budget.return_value = 0
            self.assertEqual(set(step()), {"configured"})
            budget.return_value = 64 << 30
            self.assertEqual(set(step()), {"direct"})
            plan.on_oom()
            plan.on_oom()
            self.assertEqual(set(step()), {"configured"})
            self.assertEqual(sum("OOM" in s for s in log), 1)
            self.assertTrue(plan.disabled)

    def test_self_attention_cache_uses_only_remaining_space(self):
        def counts(free, minimum, cache):
            return routing.plan_counts(free << 30, 2048, 1, 3952, 512, 2048, 28, 32,
                                       compact=True, minimum=minimum, cache=cache)
        self.assertEqual(counts(1, 13, True), (13, 0))
        self.assertEqual(counts(32, 0, True), (28, 0))
        for minimum in (0, 12, 17, 28):
            previous = minimum
            for free in range(1, 25):
                direct, keep = counts(free, minimum, True)
                self.assertLessEqual(direct + keep, 28)
                self.assertGreaterEqual(direct, previous)
                self.assertGreaterEqual(keep, 0)
                self.assertLessEqual(direct, counts(free, minimum, False)[0])
                previous = direct
        direct, keep = counts(9, 0, True)
        self.assertGreater(direct, 0)
        self.assertGreater(keep, 0)

    def test_replay_retains_only_selected_blocks_and_respects_manual_gc(self):
        class Block(nn.Module):
            def forward(self, *args):
                return "direct"
        blocks = nn.ModuleList([Block() for _ in range(28)])
        replay = Mock(disabled=False, return_value="cached")
        original = Mock(return_value="original")
        transformer = NS(transformer_blocks=blocks, _gradient_checkpointing_func=original)
        plan = routing.AdaptiveCheckpoints(transformer, NS(percent=50), 2048, 32, True,
                                           lambda _: None, replay=replay)
        x = Mock(spec=torch.Tensor, is_cuda=True, dtype=torch.bfloat16, ndim=3,
                 shape=(1, 3952, 2048), device=torch.device("cuda"))
        text = Mock(spec=torch.Tensor, ndim=3, shape=(1, 512, 1024))
        plan.warmed = True
        with patch.object(routing, "memory_budget", return_value=9 << 30):
            results = [plan(b, x, text) for b in blocks]
            checked = checkpoint_indices(28, 50)
            self.assertIn("cached", results)
            for i in set(range(28)) - checked:
                # Original resolution wrapper handles these unchanged.
                self.assertEqual(results[i], "original")
            replay.return_value = None
            self.assertNotIn("cached", [plan(b, x, text) for b in blocks])
            plan.on_oom()
            self.assertEqual(set(plan(b, x, text) for b in blocks), {"original"})

    def test_attention_replay_policy_and_backward(self):
        from extensions_built_in.diffusion_models.anima.rs.replay import _policy, _checkpointed
        from torch.utils.checkpoint import CheckpointPolicy
        q, k = torch.empty(1, 3, 9, 8), torch.empty(1, 3, 7, 8)
        for op in [torch.ops.aten._scaled_dot_product_flash_attention.default,
                   torch.ops.aten._scaled_dot_product_cudnn_attention.default]:
            self.assertIs(_policy(None, op, q, q), CheckpointPolicy.MUST_SAVE)
            self.assertIs(_policy(None, op, q, k), CheckpointPolicy.PREFER_RECOMPUTE)
        self.assertIs(_policy(None, torch.ops.aten.mm.default), CheckpointPolicy.PREFER_RECOMPUTE)
        m = model()
        net = Adapters(m, "lora", "cpu")
        enable(m, net)
        self.assertTrue(install_adapters(m, lambda _: None))
        pos = torch.randn(9, 16)
        args = (torch.randn(2, 9, 32, requires_grad=True), torch.randn(2, 6, 16),
                torch.randn(2, 32), torch.randn(2, 96), (pos.cos(), pos.sin()))
        block = m.transformer_blocks[0]
        params = (args[0], *net.unet_loras.parameters())
        def collect(y):
            return y, *torch.autograd.grad(y.square().mean(), params)
        expected = collect(block(*args))
        torch.testing.assert_close(collect(_checkpointed(block, *args)), expected)

    def test_unavailable_telemetry_keeps_original_function(self):
        blocks = nn.ModuleList([nn.Identity()])
        original = Mock(return_value="fallback")
        transformer = NS(transformer_blocks=blocks, _gradient_checkpointing_func=original)
        plan = routing.AdaptiveCheckpoints(transformer, None, 0, 8, False, lambda _: None)
        x = Mock(spec=torch.Tensor, is_cuda=True, dtype=torch.bfloat16, ndim=3,
                 shape=(1, 16, 2048), device=torch.device("cuda"))
        plan.warmed = True
        with patch.object(routing, "memory_budget", side_effect=RuntimeError("unsupported")):
            self.assertEqual(plan(blocks[0], x, x), "fallback")
        self.assertTrue(plan.disabled)
        original.assert_called_once_with(blocks[0], x, x)


class ModelTest(unittest.TestCase):
    def test_vast_example_preserves_full_lora_and_disables_rs_in_older_example(self):
        from pathlib import Path
        import yaml
        from toolkit.config_modules import TrainConfig, ModelConfig, NetworkConfig

        folder = Path(__file__).resolve().parents[1] / "config/examples"
        for name, selected in [("train_lora_anima_vast.yaml", False), ("train_lora_anima_rs_vast.yaml", True)]:
            config = yaml.safe_load((folder / name).read_text("utf8"))["config"]["process"][0]
            train = TrainConfig(**config["train"])
            network = NetworkConfig(**config["network"])
            opts = AnimaOptions.parse(train.anima_optimizations)
            opts.configure(ModelConfig(**config["model"]), train, network)
            self.assertTrue(train.cache_text_embeddings)
            self.assertEqual(network.type, "lora")
            self.assertEqual(network.linear, 32)
            self.assertFalse((network.network_kwargs or {}).get("exclude_layer_groups"))
            for key in ("rs_memory", "rs_lora", "rs_replay", "rs_norm"):
                self.assertIs(getattr(opts, key), selected)

    def test_only_frozen_base_supported_adapters_get_rs(self):
        from extensions_built_in.diffusion_models.anima.optimizations import AnimaAttention
        with torch.device("meta"):
            block = CosmosTransformerBlock(16, 128, 1024).to(torch.bfloat16).requires_grad_(False)
        for attn, cross in [(block.attn1, False), (block.attn2, True)]:
            attn.set_processor(AnimaAttention(attn.processor, "flash", cross, None))
        transformer = nn.Module()
        transformer.transformer_blocks = nn.ModuleList([block] * 28)
        small = model()
        net = Adapters(small, "lora", "cpu")
        train = NS(dtype="bf16")
        device = torch.device("cuda")
        def reason():
            return rs._unsupported(transformer, net, train, device)
        with patch.object(torch.version, "cuda", "13.0"):
            self.assertIsNone(reason())
            train.anima_loop = {"enabled": True}
            self.assertIsNone(reason())
            train.train_text_encoder = True
            self.assertIn("frozen", reason())
            train.train_text_encoder = False
            block.norm1.linear_1.weight.requires_grad_(True)
            self.assertIn("frozen", reason())
            block.norm1.linear_1.weight.requires_grad_(False)
            for value in (257, 1024):
                with patch.object(net.unet_loras[0], "lora_dim", value):
                    self.assertIn("regular LoRA", reason())
            with patch.object(net.unet_loras[0], "nora_mode", "continuous"):
                self.assertIn("regular LoRA", reason())
            with patch.object(net, "topk_lora", object(), create=True):
                self.assertIn("regular LoRA", reason())
            net = Adapters(model(), "lokr_dora", "cpu")
            self.assertIsNone(reason())
            with patch.object(net, "topk_lora", object(), create=True):
                self.assertIn("regular LoRA", reason())
            net.unet_loras.append(Adapters(model(), "lora", "cpu").unet_loras[0])
            self.assertIn("regular LoRA", reason())
            net = Adapters(model(), "lokr", "cpu")
            self.assertIsNone(reason())
            net = Adapters(model(), "dora", "cpu")
            self.assertIsNone(reason())
            with patch.object(net.unet_loras[0], "nora_mode", "continuous"):
                self.assertIn("regular LoRA", reason())

    def test_replay_compile_failure_does_not_hide_real_execution_errors(self):
        from extensions_built_in.diffusion_models.anima.rs.replay import SelectiveReplay
        fn = NS(_orig_mod=nn.Identity(), _forward_hooks={}, _backward_hooks={}, _forward_pre_hooks={})
        inputs = (torch.randn(1, 3, 4),)
        with patch.object(torch, "compile", return_value=Mock(side_effect=torch._dynamo.exc.Unsupported("test"))):
            replay = SelectiveReplay(lambda _: None)
            self.assertIsNone(replay(fn, inputs))
            self.assertTrue(replay.disabled)
            self.assertIsNone(replay(fn, inputs))
            self.assertEqual(replay.compiled.call_count, 1)
        with patch.object(torch, "compile", return_value=Mock(side_effect=RuntimeError("invalid projection"))):
            replay = SelectiveReplay(lambda _: None)
            with self.assertRaisesRegex(RuntimeError, "invalid projection"):
                replay(fn, inputs)

    def test_missing_sample_negative_prompt_is_an_empty_string(self):
        from extensions_built_in.diffusion_models.anima.anima import AnimaModel
        from toolkit.config_modules import SampleConfig
        sample = SampleConfig(samples=[{"prompt": "test"}]).samples[0]
        normalize = AnimaModel._normalize_prompts
        self.assertEqual(normalize([sample.neg]), [""])
        self.assertEqual(normalize(sample.neg), [""])
        self.assertEqual(normalize(["False", None, False, "low quality"]), ["False", "", "", "low quality"])

    def test_opt_in_and_unsupported_model_do_not_replace_feed_forward(self):
        for opt in ({}, {"rs_memory": True, "rs_lora": True, "rs_norm": True}):
            m = model()
            net = Adapters(m, "lora", "cpu")
            original = m.transformer_blocks[0].ff.forward
            controller, lines = enable(m, net, **opt)
            self.assertIsNone(controller)
            self.assertEqual(m.transformer_blocks[0].ff.forward, original)
            self.assertIsNone(m.transformer_blocks[0].attn1.processor.rs_norm)
            self.assertEqual(any("[Anima RS]" in line for line in lines), bool(opt))

    def test_handles_unavailable_kernel_before_training(self):
        m = model()
        net = Adapters(m, "lora", "cpu")
        enable(m, net)
        logs = []
        with patch.object(rs, "_unsupported", return_value=None), patch.dict(
                "sys.modules", {rs.__name__ + ".norm": None}):
            plan = rs.install_rs(m, net, NS(), AnimaOptions(rs_norm=True), "native",
                                 torch.device("cpu"), None, logs.append)
        self.assertIsNone(plan)
        self.assertIsNone(m.transformer_blocks[0].attn1.processor.rs_norm)
        self.assertTrue(any("unavailable" in msg for msg in logs))

    def test_compact_mlp_matches_input_and_all_adapter_gradients(self):
        torch.manual_seed(1704)
        for dtype in [torch.float32, torch.bfloat16]:
            m = model().to(dtype)
            net = Adapters(m, "lora", "cpu")
            net.torch_multiplier = torch.tensor([.57, -.91])
            ff = m.transformer_blocks[0].ff
            original = ff.forward
            x = torch.randn(2, 9, 32, dtype=dtype, requires_grad=True)
            dy = torch.randn_like(x)
            layers = [layer for layer in net.unet_loras if ".ff." in layer.lora_name]
            self.assertEqual(len(layers), 2)
            params = [x] + [p for layer in layers for p in layer.parameters()]
            keys = (list(m.state_dict()), list(net.unet_loras.state_dict()))

            def run(fn):
                y = fn(x)
                return y, *torch.autograd.grad(y, params, dy)

            self.assertTrue(install_adapters(m, lambda _: None))
            self.assertEqual(keys, (list(m.state_dict()), list(net.unet_loras.state_dict())))
            for scale in (.5, .75):
                layers[-1]._set_runtime_scale(scale)
                expected = run(original)
                for fn in (ff, lambda z: checkpoint(ff, z, use_reentrant=False)):
                    torch.testing.assert_close(run(fn), expected, rtol=0, atol=0)
            if dtype == torch.float32:
                compiled = torch.compile(ff, backend="aot_eager", fullgraph=True)
                torch.testing.assert_close(run(compiled), expected)
            net.is_active = False
            torch.testing.assert_close(ff(x), original(x))
            net.is_active = True
            with torch.no_grad():
                torch.testing.assert_close(ff(x), original(x))

    def test_skip_nonstandard_adapter_and_hooks(self):
        m = model()
        net = Adapters(m, "lora", "cpu")
        ff = m.transformer_blocks[0].ff
        layer = ff.net[2].forward.__self__
        self.assertIn(layer, net.unet_loras)
        for key, value in [("nora_mode", "continuous"), ("dropout", .1), ("rank_dropout", .1),
                           ("module_dropout", .1), ("full_rank", True)]:
            with patch.object(layer, key, value):
                self.assertIsNone(CompactFeedForward.create(ff))
        for obj in (layer.lora_up, layer.lora_down, ff.net[0], ff.net[2]):
            with obj.register_forward_hook(lambda *args: None):
                self.assertIsNone(CompactFeedForward.create(ff))

    def test_dynamo_reuses_one_graph_for_multiple_blocks(self):
        m = model(4)
        net = Adapters(m, "lora", "cpu")
        enable(m, net)
        self.assertTrue(install_adapters(m, lambda _: None))
        graphs = []
        def backend(gm, _):
            graphs.append(gm)
            return gm.forward

        pos = torch.randn(9, 16)
        args = (torch.randn(2, 9, 32, requires_grad=True), torch.randn(2, 6, 16),
                torch.randn(2, 32), torch.randn(2, 96), (pos.cos(), pos.sin()))
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        for block in m.transformer_blocks:
            torch.compile(block, backend=backend, fullgraph=True)(*args).sum().backward()
        self.assertEqual(len(graphs), 1)


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda and torch.cuda.is_bf16_supported()
                     and importlib.util.find_spec("triton"), "requires NVIDIA BF16 and Triton")
class KernelTest(unittest.TestCase):
    def test_fused_mlp_matches_output_and_all_adapter_gradients(self):
        from diffusers.models.attention import FeedForward
        device = torch.device("cuda:0")
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(123)
            ff = FeedForward(2048, mult=4, activation_fn="gelu", bias=False)
            ff.requires_grad_(False).to(device, torch.bfloat16)
            net = Adapters(ff, "lora", device)
            net.torch_multiplier = torch.tensor([.71, -.625], device=device)
            for layer in net.unet_loras:
                layer._set_runtime_scale(.575)
            x = torch.randn(2, 137, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn_like(x)
            params = (x, *net.unet_loras.parameters())
            def step():
                y = ff(x)
                return y, *torch.autograd.grad(y, params, dy)
            ref = step()
            rng = torch.cuda.get_rng_state(device)
            self.assertTrue(install_adapters(NS(transformer_blocks=[NS(ff=ff)]), print, device))
            self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state(device)))
            self.assertIsNotNone(ff.forward.__self__.first)
            for actual, gold in zip(step(), ref):
                rel = (actual.float() - gold.float()).norm() / gold.float().norm().clamp_min(1e-8)
                self.assertLess(float(rel), 0.002)

    def test_preflight_preserves_rng_and_rejects_unknown_shapes(self):
        from extensions_built_in.diffusion_models.anima.rs.norm import preflight, RMSNorm
        device = torch.device("cuda:0")
        state = torch.cuda.get_rng_state(device)
        for eps in (1e-5, 1e-6):
            normalize = preflight(device, eps)
            self.assertTrue(torch.equal(state, torch.cuda.get_rng_state(device)))
            norm = RMSNorm(128, eps=eps).to(device, torch.bfloat16).requires_grad_(False)
            attn = NS(heads=16, norm_q=norm, norm_k=norm)
            x = torch.zeros(1, 7, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
            self.assertIsNone(normalize(attn, x[:, :, :1024], x, None))
            self.assertIsNone(normalize(attn, x, x, (x, x)))
            q, k = normalize(attn, x, x[:, :4], None)
            self.assertEqual(q.shape, (1, 16, 7, 128))
            self.assertEqual(k.shape, (1, 16, 4, 128))
            (q.sum() + k.sum()).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            norm.requires_grad_(True)
            self.assertIsNone(normalize(attn, x, x, None))


if __name__ == "__main__":
    unittest.main()
