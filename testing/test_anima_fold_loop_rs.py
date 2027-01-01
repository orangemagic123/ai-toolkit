"""CPU checks for simultaneous Anima Loop, reduced tokens and RS."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
import yaml
from diffusers.models.transformers.transformer_cosmos import CosmosTransformer3DModel

from extensions_built_in.diffusion_models.anima import AnimaModel, rs
from extensions_built_in.diffusion_models.anima.rs import replay, routing
from extensions_built_in.diffusion_models.anima.token_folding import TokenFolding
from extensions_built_in.diffusion_models.anima.training_loop import AnimaTrainingLoop, LoopSettings, _Reuse
from testing.test_anima_folding import TinyCosmos, options
from testing.test_anima_lokr_rs import inputs
from testing.test_anima_loop_rs import cpu_qk, ordinary
from testing.test_anima_rs import Adapters, enable
from testing.test_anima_topk_rs import make_network
from toolkit.anima_options import AnimaOptions
from toolkit.config_modules import ModelConfig, NetworkConfig, TrainConfig
from toolkit.util.gradient_checkpointing import ResolutionCheckpointing, checkpoint_indices


def tiny(gc=True):
    m = TinyCosmos(gc)
    for block in m.transformer_blocks:
        block.training = True
    return m


def active(mode="layer", first=10, last=17, passes=2, **kw):
    return AnimaTrainingLoop(LoopSettings(enabled=True, mode=mode, first_block=first,
                                          last_block=last, passes=passes, **kw))


def reduced_prediction(m, fold, loop, x, times, step=0):
    with fold.for_step(step), loop.scope(m, torch.tensor(times), len(x)):
        return m.predict(fold, x, 7, 5)


@contextmanager
def simulated_memory(plan, mib):
    # Use only CPU tensors for the real computations. Scale a tiny 8x8 test
    # grid to a 64x64 production grid for the memory planner alone.
    original = plan._plan
    def measure(args, lengths=None):
        scale = 4096 // args[0].size(1)
        mock = Mock(spec=torch.Tensor, dtype=torch.bfloat16, is_cuda=True, ndim=3,
                    shape=(len(args[0]), 4096, 2048), device=args[0].device,
                    requires_grad=args[0].requires_grad)
        scaled = None if lengths is None else tuple(tuple(scale * n for n in group) for group in lengths)
        return original((mock, *args[1:]), scaled)
    with patch.object(plan, "_plan", measure), patch.object(routing, "memory_budget", return_value=mib << 20):
        yield


class ReducedLoopTest(unittest.TestCase):
    def test_vast_example_parses_and_keeps_the_previous_template_unmodified(self):
        folder = Path(__file__).resolve().parents[1] / "config/examples"
        def read(name):
            return yaml.safe_load((folder / name).read_text("utf8"))["config"]["process"][0]
        proc = read("train_topklora_anima_fold_loop_rs_vast.yaml")
        train, model = TrainConfig(**proc["train"]), ModelConfig(**proc["model"])
        network = NetworkConfig(**proc["network"])
        opt = AnimaOptions.parse(train.anima_optimizations)
        opt.configure(model, train, network)
        self.assertTrue(LoopSettings.parse(train.anima_loop).effective)
        self.assertTrue(opt.folding and opt.rs_memory and opt.rs_replay and opt.rs_lora and opt.rs_norm)
        self.assertTrue(train.gradient_checkpointing and model.compile and model.block_compile)
        self.assertEqual((opt.fold_mode, opt.fold_dense_tail, opt.fold_direct), ("fold", 200, False))
        self.assertEqual(proc["datasets"][0]["resolution"], [768, 1024, 1536])
        for key in ("fold_mode", "fold_dense_tail", "fold_direct"):
            del proc["train"]["anima_optimizations"][key]
        proc["datasets"][0]["resolution"] = [1024]
        self.assertEqual(proc, read("train_topklora_anima_loop_rs_vast.yaml"))

    def test_odd_grids_layer_and_cross_boundary_ranges_keep_unselected_rows(self):
        torch.manual_seed(131)
        for mode in ("fold", "route"):
            for style, first, last in (("layer", 0, 27), ("range", 0, 3), ("range", 1, 5),
                                       ("range", 2, 23), ("range", 5, 26), ("range", 0, 27),
                                       ("range", 9, 18), ("range", 21, 24)):
                with self.subTest(mode=mode, style=style, bounds=(first, last)):
                    m = tiny()
                    originals = tuple(m.transformer_blocks)
                    hook = m._gradient_checkpointing_func
                    f = TokenFolding(m, options(mode), 10, lambda _: None)
                    loop = active(style, first, last, 3, strength=.67)
                    x = torch.randn(2, 35, 4, requires_grad=True, dtype=torch.float64)
                    before = torch.get_rng_state()
                    with patch.object(torch, "randperm", wraps=torch.randperm) as sample:
                        y = reduced_prediction(m, f, loop, x, [925, 100])
                        self.assertEqual(tuple(m.transformer_blocks), originals)
                        self.assertIs(m._gradient_checkpointing_func, hook)
                        self.assertFalse(f.active)
                        count = 28 + 2 * (last - first + 1)
                        self.assertEqual(len(m.calls), count)
                        self.assertEqual(m.replays, count)
                        grids = {0: 35, 1: 12 if mode == "fold" else 9, 2: 4 if mode == "fold" else 3}
                        for i, tokens in m.calls:
                            self.assertEqual(tokens, grids[0 if i < 2 or i >= 26 else 2 if 4 <= i < 22 else 1])
                        if style == "layer":
                            visits = [i for i in range(28) for _ in range(3 if first <= i <= last else 1)]
                        else:
                            visits = list(range(first)) + list(range(first, last + 1)) * 3 + list(range(last + 1, 28))
                        self.assertEqual([i for i, _ in m.calls], visits)
                        grad = torch.autograd.grad(y.square().sum(), x)[0]
                        self.assertEqual(sample.call_count, 2 if mode == "route" else 0)
                    self.assertTrue(torch.equal(torch.get_rng_state(), before))
                    f.direct = True
                    expected = torch.cat([reduced_prediction(m, f, loop, x[:1], [925]),
                                          reduced_prediction(m, f, active(probability=0), x[1:], [100])])
                    torch.testing.assert_close(y, expected)
                    torch.testing.assert_close(grad, torch.autograd.grad(expected.square().sum(), x)[0])

    def test_manual_checkpoint_policy_direct_oom_dense_tail_and_scope_restoration(self):
        m = tiny()
        original = tuple(m.transformer_blocks)
        control = ResolutionCheckpointing(NS(gradient_checkpointing_percent=100,
            gradient_checkpointing_by_resolution={768: 0, 1024: 50, 1536: 100}), [768, 1024, 1536])
        m._gradient_checkpointing_func = control._wrap(m.recompute, [m.transformer_blocks])
        manual = m._gradient_checkpointing_func
        f = TokenFolding(m, options("route", fold_direct=True, fold_dense_tail=2), 10, lambda _: None)
        x = torch.randn(2, 35, 4, requires_grad=True)
        loop = active("range", 1, 5, 3)
        reduced_prediction(m, f, loop, x, [950])
        self.assertEqual(m.replays, 0)
        f.on_oom()
        self.assertFalse(f.direct)
        for resolution, pct in control.by_resolution.items():
            m.replays = 0
            batch = NS(file_items=[NS(dataset_config=NS(resolution=resolution))])
            with control.for_batch(batch):
                reduced_prediction(m, f, loop, x, [950])
            slots = checkpoint_indices(28, pct)
            self.assertEqual(m.replays, len(slots) + (10 if 5 in slots else 0))
        m.calls.clear()
        reduced_prediction(m, f, loop, x, [950], step=8)
        self.assertEqual(len(m.calls), 38)
        self.assertTrue(all(n == 35 for _, n in m.calls))
        m.calls.clear()
        with torch.no_grad():
            reduced_prediction(m, f, loop, x, [950])
        self.assertEqual(m.calls, [(i, 35) for i in range(28)])
        with self.assertRaisesRegex(RuntimeError, "test"):
            with f.for_step(0), loop.scope(m, torch.tensor([950]), 2):
                with f.for_prediction(m, x.new_empty(2, 16, 1, 14, 10)):
                    raise RuntimeError("test")
        self.assertEqual(tuple(m.transformer_blocks), original)
        self.assertIs(m._gradient_checkpointing_func, manual)
        self.assertTrue(m.gradient_checkpointing)
        self.assertFalse(f.active)
        self.assertIsNone(f.rng)

    def test_model_prediction_installs_both_scopes_and_removes_dispatcher_without_gc(self):
        m = tiny(gc=False)
        m.device = torch.device("cpu")
        f = TokenFolding(m, options(), 5, lambda _: None)
        loop = active("range", 1, 5)
        def model(hidden_states, encoder_hidden_states, **kw):
            x = hidden_states.reshape(2, 35, 4)
            rope = (torch.ones(35, 4), torch.zeros(35, 4))
            t = x.new_zeros(2, 4)
            for block in m.transformer_blocks:
                x = m._gradient_checkpointing_func(block, x, encoder_hidden_states, t, t, rope)
            return (x.transpose(1, 2).reshape(2, 4, 1, 7, 5),)
        sd = NS(trainable_model=NS(transformer=m), training_loop=loop, token_folding=f, device_torch=m.device,
                noise_scheduler=NS(config=NS(num_train_timesteps=1000)), torch_dtype=torch.float32,
                anima_options=options(), _condition_prompt_embeds=lambda t, **kw: t, model=model)
        # patch=2, so provide 35 tokens after the toy patch embedding.
        x = torch.randn(2, 1, 14, 10, requires_grad=True)
        with f.for_step(0):
            y = AnimaModel.get_noise_prediction(sd, x, torch.tensor([925, 100]), torch.ones(2, 9, 4))
        self.assertEqual(len(m.calls), 33)
        self.assertIn((5, 4), m.calls)
        self.assertFalse(m.gradient_checkpointing)
        self.assertFalse(hasattr(m, "_gradient_checkpointing_func"))
        self.assertFalse(any(isinstance(b, _Reuse) for b in m.transformer_blocks))
        self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(), x)[0]).all())


class ReducedRoutingTest(unittest.TestCase):
    def test_separate_grid_costs_preserve_manual_checkpoint_selection_and_short_kv(self):
        lengths = ((4096,), (4096, 1024, 256), (1024,), (256,), (256,), (4096,))
        checked = routing.checked_calls(tuple(map(len, lengths)), 100)
        def choose(free, context=512, policy=checked, **kwargs):
            return routing.reduced_routes(free << 20, 2048, 2, lengths, context, 2048, 32,
                                          policy, cache=True, **kwargs)
        self.assertEqual(choose(0), (set(), set()))
        self.assertEqual(choose(16000), (checked, set()))
        partial = routing.checked_calls(tuple(map(len, lengths)), 50)
        self.assertEqual(choose(16000, policy=partial), (partial, set()))
        direct, cached = choose(3800, first_grad=False)
        self.assertTrue(direct and cached)
        self.assertFalse(direct & cached)
        self.assertTrue(cached <= {1, 2, 4, 7})
        self.assertTrue(direct <= {3, 5, 6})
        self.assertTrue(choose(3800, context=1024)[1] <= {0, 1, 7})
        self.assertFalse(choose(3800, context=4096)[1])
        self.assertLess(len(choose(3800, lokr=routing.LoKrCost(1 << 28, 1 << 28))[0]), len(direct))

    def test_warmup_direct_low_memory_oom_and_tail_handoff(self):
        m = tiny()
        control = ResolutionCheckpointing(NS(gradient_checkpointing_percent=50,
                                              gradient_checkpointing_by_resolution={}), [])
        control.percent = 50
        m._gradient_checkpointing_func = control._wrap(m.recompute, [m.transformer_blocks])
        f = TokenFolding(m, options("route", fold_dense_tail=1), 10, lambda _: None)
        logs = []
        plan = routing.AdaptiveCheckpoints(m, control, 2048, 32, False, logs.append, warmup=2)
        m._gradient_checkpointing_func = plan
        x = torch.randn(2, 35, 4, requires_grad=True)
        loop = active("range", 0, 5, 2)
        def run(step):
            m.replays = 0
            y = reduced_prediction(m, f, loop, x, [950, 400], step=step)
            self.assertIs(m._gradient_checkpointing_func, plan)
            self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(), x)[0]).all())
            return m.replays
        with simulated_memory(plan, 100000):
            self.assertEqual(run(0), 20)
            self.assertEqual(run(1), 20)
            self.assertEqual(run(2), 0)
            self.assertIn("reduced_tokens=", logs[-1])
            self.assertEqual(len(plan.bypass), 20)
            self.assertEqual(run(9), 0)
            self.assertNotIn("reduced_tokens=", logs[-1])
        with simulated_memory(plan, 0):
            self.assertEqual(run(3), 20)
            self.assertFalse(plan.bypass or plan.cached)
        plan.on_oom()
        with simulated_memory(plan, 100000):
            self.assertEqual(run(4), 20)
        self.assertTrue(plan.disabled)
        self.assertFalse(plan.bypass or plan.cached)


class ReducedAdapterTest(unittest.TestCase):
    def test_diffusers_end_to_end_training_and_full_grid_preview(self):
        torch.manual_seed(684)
        m = CosmosTransformer3DModel(num_attention_heads=2, attention_head_dim=16, num_layers=28,
                                      mlp_ratio=2, text_embed_dim=16, adaln_lora_dim=16,
                                      extra_pos_embed_type=None, max_size=(1, 32, 32)).requires_grad_(False)
        m.to(torch.bfloat16).train()
        m.enable_gradient_checkpointing()
        net = Adapters(m.transformer_blocks, "dora", "cpu")
        logs = []
        train = NS(steps=10, attention_backend="native", xformers=False, gradient_checkpointing=True)
        sd = NS(trainable_model=NS(transformer=m), training_loop=active("range", 1, 24),
                device_torch=m.device, print_and_status_update=logs.append,
                noise_scheduler=NS(config=NS(num_train_timesteps=1000)), torch_dtype=torch.bfloat16,
                anima_options=options("route", rs_memory=True, rs_lora=True, fold_dense_tail=2),
                model_config=NS(compile=False, low_vram=False, quantize=False, layer_offloading=False),
                _condition_prompt_embeds=lambda t, **kw: t, model=m)
        with patch.object(rs, "_unsupported", return_value=None):
            AnimaModel.install_training_optimizations(sd, train, net)
        f = sd.token_folding
        x = torch.randn(2, 16, 14, 10)
        times = torch.tensor([925., 100.])
        text = torch.randn(2, 6, 16, dtype=torch.bfloat16)
        calls = []
        with m.transformer_blocks[5].register_forward_pre_hook(lambda _, a: calls.append(a[0].shape[1])):
            with f.for_step(2):
                y = AnimaModel.get_noise_prediction(sd, x, times, text)
            self.assertEqual(calls, [3, 3])
            self.assertEqual(y.shape, x.shape)
            grads = torch.autograd.grad(y.float().square().mean(), tuple(net.unet_loras.parameters()))
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.count_nonzero() for g in grads))
            calls.clear()
            with torch.no_grad(), f.for_step(3):
                AnimaModel.get_noise_prediction(sd, x, times, text)
            self.assertEqual(calls, [35])
            calls.clear()
            with f.for_step(8):
                AnimaModel.get_noise_prediction(sd, x, times, text)
            self.assertEqual(calls, [35, 35])
            # Exercise actual Diffusers checkpoint dispatch for both Route and
            # the dense tail, with the original blocks restored before backward.
            sd.training_loop = active("range", 1, 24, 4, random_depth=True, backprop_passes=2)
            rng = sd.training_loop.depth_rng = Mock()
            rng.randint.side_effect = (4, 4, 1)
            for step, lengths in ((4, [3] * 4), (9, [35] * 4), (5, [3])):
                calls.clear()
                with f.for_step(step):
                    y = AnimaModel.get_noise_prediction(sd, x, times, text)
                self.assertEqual(calls, lengths)
                grads = torch.autograd.grad(y.float().square().mean(), tuple(net.unet_loras.parameters()))
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(g.count_nonzero() for g in grads))
            self.assertEqual(rng.randint.call_count, 3)
            self.assertEqual(sd.training_loop.truncated_rows, 2)

    def test_fold_route_loop_and_all_rs_projections_on_frozen_cosmos(self):
        # Every layout uses real ai-toolkit network creation and 28 small,
        # distinct Cosmos blocks. No weights, GPU kernels or GPU probes.
        for kind in ("lora", "lokr", "dora", "lokr_dora", "topklora", "topklora_v", "hybrid"):
            with self.subTest(kind=kind):
                self.check_layout(kind)

    def check_layout(self, kind):
        torch.manual_seed(444)
        if kind in ("topklora", "topklora_v", "hybrid"):
            sd = make_network(kind == "hybrid", "all_linear" if kind == "topklora" else "cross_v", depth=28)
        else:
            cfg = NetworkConfig(type="lokr" if kind.startswith("lokr") else "lora",
                                use_dora="dora" in kind, lokr_full_rank=True, lokr_factor=4,
                                linear=4, linear_alpha=3)
            sd = make_network(cfg=cfg, depth=28)
        net, m = sd.network, sd.model.transformer
        self.assertTrue(rs._supported_adapters(net))
        m.config = NS(patch_size=(1, 2, 2))
        m.gradient_checkpointing = True
        m._gradient_checkpointing_func = ordinary
        enable(m, net, fuse_qkv=True, fast_lokr=True)
        keys = list(m.state_dict()), list(net.state_dict())
        raw = tuple(m.transformer_blocks)
        args = inputs(length=64)
        latent = args[0].new_empty(2, 16, 1, 16, 16)
        dy = torch.randn_like(args[0])
        opts = options(rs_memory=True, rs_replay=True, rs_norm=True, rs_lora=True)
        f = TokenFolding(m, opts, 10, lambda _: None)

        def run(mode, style, depth):
            f.mode = mode
            step = 4 if mode == "fold" else 8
            if net.topk_lora is not None:
                net.set_topk_progress(step, 10)
            depth_args = dict(passes=4, min_passes=1, random_depth=True, backprop_passes=2) if depth else {}
            loop = (active("layer", **depth_args) if style == "layer"
                    else active("range", 1, 5, strength=.67, **depth_args))
            if depth:
                loop.depth_rng = Mock()
                loop.depth_rng.randint.return_value = 4
            times = [925, 950 if depth == "all" else 100]
            x = args[0]
            with f.for_step(step), loop.scope(m, torch.tensor(times), 2), f.for_prediction(m, latent):
                for block in m.transformer_blocks:
                    x = m._gradient_checkpointing_func(block, x, *args[1:])
            self.assertEqual(tuple(m.transformer_blocks), raw)
            gradients = torch.autograd.grad(x, (args[0], *net.parameters()), dy, allow_unused=depth == "all")
            if depth:
                loop.depth_rng.randint.assert_called_once_with(1, 4)
                self.assertEqual(loop.truncated_rows, 2 if depth == "all" else 1)
            return x, *gradients

        f.direct = True
        reference = {(mode, style, depth): run(mode, style, depth)
                     for mode in ("fold", "route") for style in ("layer", "range")
                     for depth in (None, "mixed", "all")}
        f.direct = False
        train = NS(gradient_checkpointing=True, gradient_accumulation_steps=2)
        config = NS(compile=True, block_compile=True, compile_dynamic=True)
        logs = []
        selective = Mock(disabled=False, side_effect=lambda fn, a: replay._checkpointed(fn, *a))
        # Substitute CPU normalization and selective checkpoint dispatch only.
        with patch.object(rs, "_unsupported", return_value=None), patch.dict(
                "sys.modules", {rs.__name__ + ".norm": NS(preflight=lambda *_: cpu_qk)}), patch.object(
                replay, "SelectiveReplay", return_value=selective):
            plan = rs.install_rs(m, net, train, opts, "flash", torch.device("cpu"),
                                 None, logs.append, model=config)
        self.assertIs(plan.replay, selective)
        self.assertTrue(all(b.attn1.processor.rs_norm is cpu_qk for b in raw))
        if kind.startswith("lokr") or kind == "dora":
            self.assertEqual(plan.rank, 0)
            self.assertLess(plan.lokr.per_block, 1 << 20)
            self.assertEqual(plan.warmup, 2)
        plan.warmed = True
        with simulated_memory(plan, 4650):
            for (mode, style, depth), expected in reference.items():
                with self.subTest(mode=mode, style=style, depth=depth):
                    selective.reset_mock()
                    result = run(mode, style, depth)
                    self.assertTrue(plan.bypass and plan.cached, logs)
                    self.assertTrue(plan.bypass.isdisjoint(plan.cached))
                    self.assertEqual(selective.call_count, len(plan.cached))
                    self.assertIn("loop_extra=", logs[-1])
                    self.assertIn("reduced_tokens=", logs[-1])
                    if depth:
                        self.assertIn("forward_only=", logs[-1])
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertEqual(keys, (list(m.state_dict()), list(net.state_dict())))
