"""Small CPU-only checks for Anima RS with full and factorized LoKr + DoRA."""
import copy
import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
import yaml
from torch import nn
from torch.utils.checkpoint import checkpoint

from extensions_built_in.diffusion_models.anima import AnimaModel, rs
from extensions_built_in.diffusion_models.anima.rs import routing
from extensions_built_in.diffusion_models.anima.rs.lokr import compact_linear, install_lokr
from extensions_built_in.diffusion_models.anima.rs.replay import _checkpointed
from testing.test_anima_rs import Adapters, enable, model
from toolkit.anima_options import AnimaOptions
from toolkit.config_modules import ModelConfig, NetworkConfig, TrainConfig
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.models.lokr import LokrModule


def inputs(dtype=torch.bfloat16, length=9):
    pos = torch.randn(length, 16)
    return (torch.randn(2, length, 32, dtype=dtype, requires_grad=True),
            torch.randn(2, 6, 16, dtype=dtype), torch.randn(2, 32, dtype=dtype),
            torch.randn(2, 96, dtype=dtype), (pos.cos(), pos.sin()))


def example():
    path = Path(__file__).resolve().parents[1] / "config/examples/train_lokr_dora_anima_rs_vast.yaml"
    return yaml.safe_load(path.read_text("utf8"))["config"]["process"][0]


def training_network(config):
    sd = AnimaModel("cpu", ModelConfig(arch="anima", name_or_path="offline"), dtype="fp32")
    sd.model = nn.Module()
    sd.model.transformer = model().to(torch.bfloat16)
    net = LoRASpecialNetwork(
        text_encoder=None, unet=sd.model, lora_dim=config.linear, alpha=config.linear_alpha,
        network_type=config.type, network_config=config, target_lin_modules=["CosmosTransformerBlock"],
        is_transformer=True, transformer_only=True, train_text_encoder=False, train_unet=True, base_model=sd,
    )
    net.apply_to(None, sd.model, False, True)
    net._update_torch_multiplier()
    net.is_active = True
    sd.network = net
    return sd


class LoKrProjectionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(947)

    def test_full_and_decomposed_factors_keep_alpha_magnitude_and_average_multiplier(self):
        for rank, both in [(100000, False), (1, False), (1, True)]:
            for dtype, autocast in [(torch.float32, False), (torch.float32, True),
                                    (torch.bfloat16, False), (torch.bfloat16, True)]:
                with self.subTest(rank=rank, both=both, dtype=dtype, autocast=autocast):
                    net = Adapters(nn.Identity(), "lokr_dora", "cpu")
                    net.torch_multiplier = torch.tensor([-.15, .91])
                    layer = nn.Linear(32, 48, bias=False, dtype=dtype).requires_grad_(False)
                    adapter = LokrModule("proj", layer, network=net, weight_decompose=True, factor=4,
                                         lora_dim=rank, alpha=.35, decompose_both=both)
                    adapter.apply_to()
                    nn.init.normal_(adapter.lokr_w2 if adapter.use_w2 else adapter.lokr_w2_b, std=.12)
                    nn.init.uniform_(adapter.dora_scale, a=.1, b=.8)
                    x = torch.randn(2, 7, 32, requires_grad=True)
                    dy = torch.randn(2, 7, 48)
                    def run(features):
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                            y = layer(features)
                        params = [features] if features.requires_grad else []
                        return (y, *torch.autograd.grad(y, [*params, *adapter.parameters()], dy))
                    expected = run(x)
                    cross = run(x.detach())
                    adapter._anima_rs_dora = compact_linear
                    torch.testing.assert_close(run(x), expected, rtol=0, atol=0)
                    # Cross-attention can receive features with no input gradient.
                    torch.testing.assert_close(run(x.detach()), cross, rtol=0, atol=0)

    def test_all_block_gradients_and_replay_with_and_without_fast_lokr(self):
        for fast, dtype in [(True, torch.bfloat16), (False, torch.float32)]:
            m = model().to(dtype)
            net = Adapters(m, "lokr_dora", "cpu")
            net.torch_multiplier = torch.tensor([.37, -.8])
            enable(m, net, fast_lokr=fast)
            block = m.transformer_blocks[0]
            self.assertIsNone(block.attn1.processor.pack)
            args = inputs(dtype)
            dy = torch.randn_like(args[0])
            def run(fn):
                y = fn(*args)
                return y, *torch.autograd.grad(y, (args[0], *net.unet_loras.parameters()), dy)
            expected = run(block)
            self.assertTrue(install_lokr(m, net.unet_loras, lambda _: None))
            for fn in (block, lambda *a: checkpoint(block, *a, use_reentrant=False),
                       lambda *a: _checkpointed(block, *a)):
                torch.testing.assert_close(run(fn), expected, rtol=0, atol=0)
            if fast:
                compiled = torch.compile(_checkpointed, backend="aot_eager", fullgraph=True)
                torch.testing.assert_close(run(lambda *a: compiled(block, *a)), expected)

    def test_no_dense_weight_saved_in_eager_or_compiled_backward(self):
        m = model().to(torch.bfloat16)
        net = Adapters(m, "lokr_dora", "cpu")
        enable(m, net)
        ff = m.transformer_blocks[0].ff
        x = torch.randn(2, 7, 32, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        params = (x, *(p for a in net.unet_loras if ".ff." in a.lora_name for p in a.parameters()))
        known = {t.untyped_storage().data_ptr() for t in (*params, *ff.parameters())}
        def run(fn):
            saved = {}
            def pack(t):
                storage = t.untyped_storage()
                if storage.data_ptr() not in known:
                    saved[storage.data_ptr()] = storage.nbytes()
                return t
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                y = fn(x)
            return (y, *torch.autograd.grad(y, params, dy)), saved
        expected, before = run(ff)
        self.assertTrue(install_lokr(m, net.unet_loras, lambda _: None))
        for fn in (ff, torch.compile(ff, backend="aot_eager", fullgraph=True)):
            actual, saved = run(fn)
            torch.testing.assert_close(actual, expected)
            self.assertLess(sum(saved.values()), sum(before.values()))
            self.assertLess(max(saved.values()), ff.net[2].weight.nbytes)
            self.assertEqual(list(saved.values()).count(x.numel() * 2 * x.element_size()), 1)

    def test_inactive_inference_and_custom_projections_keep_their_behavior(self):
        m = model()
        net = Adapters(m, "lokr_dora", "cpu")
        enable(m, net)
        block = m.transformer_blocks[0]
        hooked = block.attn1.to_q
        drop = block.attn1.to_k.forward.__self__
        drop.module_dropout = .2
        original = block.ff.forward
        x = torch.randn(2, 3, 32)
        with torch.no_grad():
            preview = block.ff(x)
        with hooked.register_forward_hook(lambda *_: None):
            install_lokr(m, net.unet_loras, lambda _: None)
        self.assertFalse(hasattr(hooked.forward.__self__, "_anima_rs_dora"))
        self.assertFalse(hasattr(drop, "_anima_rs_dora"))
        self.assertTrue(hasattr(block.attn1.to_v.forward.__self__, "_anima_rs_dora"))
        with torch.no_grad():
            torch.testing.assert_close(block.ff(x), preview, rtol=0, atol=0)
        output = block.ff.net[2].forward.__self__
        with patch.object(output, "_anima_rs_dora", side_effect=AssertionError("unexpected training path")):
            for key, value in [("is_active", False), ("is_merged_in", True), ("_multiplier", 0)]:
                with patch.object(net, key, value):
                    torch.testing.assert_close(block.ff(x), original(x))
            with torch.no_grad():
                torch.testing.assert_close(block.ff(x), preview)
            net.unet_loras.eval()
            torch.testing.assert_close(block.ff(x), preview)

    def test_compiled_blocks_share_one_graph(self):
        m = model(3).to(torch.bfloat16)
        net = Adapters(m, "lokr_dora", "cpu", lokr_factor=-1)
        enable(m, net)
        install_lokr(m, net.unet_loras, lambda _: None)
        graphs = []
        def backend(gm, _):
            graphs.append(gm)
            return gm.forward
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        for b in m.transformer_blocks:
            torch.compile(b, backend=backend, fullgraph=True)(*inputs()).sum().backward()
        self.assertEqual(len(graphs), 1)

    def test_vast_config_save_and_resume_without_rs(self):
        proc = example()
        cfg = NetworkConfig(**proc["network"])
        train = TrainConfig(**proc["train"])
        opts = AnimaOptions.parse(train.anima_optimizations)
        opts.configure(ModelConfig(**proc["model"]), train, cfg)
        self.assertTrue(cfg.type == "lokr" and cfg.use_dora and cfg.lokr_full_rank)
        self.assertTrue(opts.rs_memory and opts.rs_replay and opts.rs_norm and opts.rs_lora)
        sd = training_network(cfg)
        net = sd.network
        m = sd.model.transformer
        keys = list(net.state_dict())
        enable(m, net)
        self.assertTrue(rs.install_kernels(m, AnimaOptions(rs_lora=True), torch.device("cpu"),
                                           lambda _: None, network=net))
        self.assertEqual(keys, list(net.state_dict()))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        args = inputs()
        def step(holder, optimizer):
            optimizer.zero_grad(set_to_none=True)
            y = holder.model.transformer.transformer_blocks[0](*args)
            y.float().square().mean().backward()
            optimizer.step()
            return y
        step(sd, opt)
        resumed = training_network(cfg)
        resumed.model.load_state_dict(sd.model.state_dict())
        enable(resumed.model.transformer, resumed.network)
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "rs.safetensors")
            net.save_weights(path, torch.float32)
            resumed.network.load_weights(path)
        # The legacy full-rank alpha sentinel is rounded on export. Compare
        # the actual file representation, all live weights and the unit scale.
        def compare():
            torch.testing.assert_close(resumed.network.get_state_dict(dtype=torch.float32),
                                       net.get_state_dict(dtype=torch.float32), rtol=0, atol=0)
            torch.testing.assert_close(dict(resumed.network.named_parameters()),
                                       dict(net.named_parameters()), rtol=0, atol=0)
            for a, b in zip(net.unet_loras, resumed.network.unet_loras):
                torch.testing.assert_close(a._runtime_scale, b._runtime_scale)
        compare()
        second = torch.optim.AdamW(resumed.network.parameters())
        second.load_state_dict(copy.deepcopy(opt.state_dict()))
        torch.testing.assert_close(step(sd, opt), step(resumed, second))
        compare()
        torch.testing.assert_close(opt.state_dict(), second.state_dict())


class LoKrRoutingTest(unittest.TestCase):
    def test_all_switches_together_with_accumulation_and_sentinel_rank(self):
        m = model(2).to(torch.bfloat16)
        net = Adapters(m, "lokr_dora", "cpu")
        enable(m, net)
        for layer in net.unet_loras:
            layer.lora_dim = 9999999999
        config = NS(compile=True, block_compile=True, compile_dynamic=True, compile_mode="default")
        train = NS(gradient_checkpointing=True, gradient_accumulation=3)
        opts = AnimaOptions(rs_lora=True, rs_memory=True, rs_norm=True, rs_replay=True)
        m._gradient_checkpointing_func = Mock()
        normalize = Mock(return_value=None)
        preflight = Mock(return_value=normalize)
        log = []
        # Only mock hardware qualification. The production installer, adapter
        # calls, processor dispatch and planning use the normal objects.
        with patch.object(rs, "_unsupported", return_value=None), patch.dict(
                "sys.modules", {rs.__name__ + ".norm": NS(preflight=preflight)}):
            plan = rs.install_rs(m, net, train, opts, "flash", torch.device("cpu"),
                                 None, log.append, model=config)
        self.assertIs(plan, m._gradient_checkpointing_func)
        self.assertEqual(plan.rank, 0)
        self.assertTrue(plan.compact)
        self.assertIsNotNone(plan.replay)
        self.assertGreater(plan.lokr.workspace, 0)
        self.assertLess(plan.lokr.per_block, 1 << 20)
        self.assertTrue(any("Compact LoKr+DoRA" in line for line in log))
        self.assertTrue(all(hasattr(a, "_anima_rs_dora") for a in net.unet_loras))
        m.transformer_blocks[0](*inputs()).sum().backward()
        self.assertEqual(normalize.call_count, 2)
        x = Mock(spec=torch.Tensor, is_cuda=True, dtype=torch.bfloat16, ndim=3, requires_grad=True,
                 shape=(1, 4096, 2048), device=torch.device("cuda"))
        text = Mock(spec=torch.Tensor, ndim=3, shape=(1, 512, 1024))
        with patch.object(routing, "memory_budget", return_value=3 << 30) as budget:
            for _ in range(3):
                plan._plan((x, text))
            budget.assert_not_called()
            budget.return_value = 3300 << 20
            plan._plan((x, text))
            self.assertTrue(plan.cached)
            self.assertFalse(plan.bypass)
            budget.return_value = 32 << 30
            plan._plan((x, text))
            self.assertEqual(len(plan.bypass), 2)
            self.assertFalse(plan.cached)
            plan.on_oom()
            self.assertFalse(plan.bypass or plan.cached)

    def test_partial_projection_fallback_and_layer_filters_change_cost(self):
        m = model(2)
        net = Adapters(m, "lokr_dora", "cpu")
        blocks = m.transformer_blocks
        ordinary = routing.lokr_cost(blocks, net.unet_loras)
        out = blocks[0].ff.net[2]
        with out.register_forward_pre_hook(lambda *_: None):
            self.assertFalse(install_lokr(m, net.unet_loras, lambda _: None))
        partial = routing.lokr_cost(blocks, net.unet_loras)
        self.assertLess(partial.per_block, ordinary.per_block)
        remaining = [a for a in net.unet_loras if a.org_module[0] is not out]
        filtered = routing.lokr_cost(blocks, remaining)
        self.assertGreater(partial.per_block, filtered.per_block)
        self.assertGreater(partial.workspace, filtered.workspace)
        def counts(cost, free=10, cache=False):
            return routing.plan_counts(free << 30, 2048, 1, 4096, 512, 2048, 28, 0, lokr=cost, cache=cache)
        heavy = routing.LoKrCost(per_block=400 << 20, workspace=900 << 20)
        self.assertLess(counts(heavy)[0], counts(filtered)[0])
        self.assertEqual(counts(heavy, free=2, cache=True), (0, 0))
        self.assertEqual(counts(heavy, free=64, cache=True), (28, 0))

    def test_independent_switches_and_fallbacks(self):
        for key in ("rs_lora", "rs_memory", "rs_norm", "rs_replay"):
            m = model()
            net = Adapters(m, "lokr_dora", "cpu")
            enable(m, net)
            m._gradient_checkpointing_func = Mock()
            opts = AnimaOptions(**{key: True})
            with patch.object(rs, "_unsupported", return_value=None), patch.dict(
                    "sys.modules", {rs.__name__ + ".norm": None}):
                plan = rs.install_rs(m, net, NS(gradient_checkpointing=True), opts, "cudnn",
                                     torch.device("cpu"), None, lambda _: None)
            self.assertEqual(plan is not None, key == "rs_memory")
            self.assertEqual(hasattr(net.unet_loras[0], "_anima_rs_dora"), key == "rs_lora")
            self.assertIsNone(m.transformer_blocks[0].attn1.processor.rs_norm)
        opts = AnimaOptions(rs_replay=True)
        config = NS(compile=True, block_compile=True)
        with patch.object(net.unet_loras[0], "module_dropout", .1):
            self.assertIsNone(rs._replay(config, net, opts, lambda _: None))
        for field, value in [("compile", False), ("block_compile", False), ("compile_mode", "fastest"),
                             ("compile_dynamic", False)]:
            with patch.object(config, field, value, create=True):
                self.assertIsNone(rs._replay(config, net, opts, lambda _: None))

    def test_triton_failure_is_local_and_checked_once_per_shape(self):
        m = model(2).to(torch.bfloat16)
        net = Adapters(m, "lokr_dora", "cpu")
        enable(m, net)
        def preflight(device, width, width2):
            if width == 64:
                raise ValueError("mismatch")
            return "fp32"
        kernels = NS(layout=lambda w, a, b: (w.shape[1], b.shape[1]),
                     preflight=Mock(side_effect=preflight))
        log = []
        with patch.object(rs, "lokr_triton", kernels, create=True):
            install_lokr(m, net.unet_loras, log.append, torch.device("cuda"))
        calls = kernels.preflight.call_args_list
        self.assertEqual(len(calls), len({tuple(c.args) for c in calls}))
        self.assertTrue(any("mismatch" in msg for msg in log))
        for a in net.unet_loras:
            self.assertTrue(hasattr(a, "_anima_rs_dora"))
            self.assertEqual(hasattr(a, "_anima_rs_row_precision"), a.org_module[0].in_features != 64)


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda and torch.cuda.is_bf16_supported()
                     and importlib.util.find_spec("triton"), "requires NVIDIA BF16 and Triton")
class LoKrKernelTest(unittest.TestCase):
    def test_full_backward_including_compiled_gelu(self):
        from extensions_built_in.diffusion_models.anima.rs.lokr_triton import preflight
        device = torch.device("cuda")
        torch.manual_seed(4172)
        for width, factor in [(256, -1), (1024, -1), (2048, 4), (8192, -1)]:
            net = Adapters(nn.Identity(), "lokr_dora", device)
            net.torch_multiplier = torch.tensor([.31, -.83], device=device)
            layer = nn.Linear(width, 256, dtype=torch.bfloat16, bias=False).requires_grad_(False)
            adapter = LokrModule("proj", layer, network=net, weight_decompose=True, factor=factor, lora_dim=100000)
            precision = preflight(device, width, adapter.lokr_w2.shape[1])
            adapter.apply_to()
            nn.init.normal_(adapter.lokr_w2, std=.02)
            layer.to(device)
            adapter.to(device)
            adapter._anima_full_dora = True
            x = torch.randn(2, 11, width, dtype=torch.bfloat16, device=device, requires_grad=True)
            dy = torch.randn(2, 11, 256, dtype=x.dtype, device=device)
            def collect(fn):
                y = fn(x)
                return y, *torch.autograd.grad(y, (x, *adapter.parameters()), dy)
            expected = collect(lambda t: layer(nn.functional.gelu(t)))
            adapter._anima_rs_row_precision = precision
            def run(t):
                return compact_linear(adapter, t, gelu=True)
            for fn in (run, torch.compile(run, fullgraph=True)):
                for actual, ref in zip(collect(fn), expected):
                    rel = (actual.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)
                    self.assertLess(float(rel), .035)
