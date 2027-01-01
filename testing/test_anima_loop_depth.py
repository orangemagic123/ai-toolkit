"""CPU-only oracles for random depth, truncated gradients and per-visit checkpoints."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
import yaml

from extensions_built_in.diffusion_models.anima import rs
from extensions_built_in.diffusion_models.anima.optimizations import install, mark_sequence
from extensions_built_in.diffusion_models.anima.rs import replay, routing
from extensions_built_in.diffusion_models.anima.token_folding import TokenFolding
from extensions_built_in.diffusion_models.anima.training_loop import AnimaTrainingLoop, LoopSettings, _Reuse
from testing.test_anima_fold_loop_rs import active, reduced_prediction, simulated_memory, tiny
from testing.test_anima_folding import options
from testing.test_anima_lokr_rs import inputs
from testing.test_anima_loop_rs import cpu_qk, cuda_budget, ordinary, predict
from testing.test_anima_topk_rs import make_network
from testing.test_anima_training_loop import Toy, settings
from toolkit.anima_options import AnimaOptions
from toolkit.config_modules import ModelConfig, NetworkConfig, TrainConfig
from toolkit.util.anima_forward import anima_training_forward
from toolkit.util.gradient_checkpointing import ResolutionCheckpointing


def reference(m, opt, x, c):
    """Independent unroll, recording everything and explicitly cutting the recurrent state."""
    blocks = list(m.transformer_blocks)
    stop = max(opt.passes - opt.backprop_passes, 0) if opt.backprop_passes else 0
    for b in blocks[:opt.first_block]:
        x = b(x, c)
    group = blocks[opt.first_block:opt.last_block + 1]
    if opt.mode == "range":
        for i in range(opt.passes):
            z = x
            for block in group:
                z = block(z, c)
            x = z if i == 0 else torch.lerp(x, z, opt.strength)
            if i + 1 == stop:
                x = x.detach()
    else:
        for block in group:
            for i in range(opt.passes):
                out = block(x, c)
                if i == 0:
                    base = out.detach() if stop else out
                x = torch.lerp(x, out, 1 / opt.passes)
                if i + 1 == stop:
                    x = x.detach()
            x = torch.lerp(base, x, opt.strength)
    for b in blocks[opt.last_block + 1:]:
        x = b(x, c)
    return x


def values(y, params):
    grads = torch.autograd.grad(y.square().sum(), params, allow_unused=True)
    return (y.detach(), *(g if g is not None else torch.zeros_like(p) for p, g in zip(params, grads)))


class RandomDepthTest(unittest.TestCase):
    def test_validation_and_legacy_defaults(self):
        self.assertEqual(settings(), LoopSettings(enabled=True))
        self.assertFalse(settings().random_depth)
        self.assertEqual(settings().forward_only_passes, 0)
        self.assertEqual(settings(passes=4, backprop_passes=2).forward_only_passes, 2)
        for bad in (dict(random_depth=1), dict(random_depth="true"), dict(min_passes=True),
                    dict(min_passes=0), dict(min_passes=9), dict(random_depth=True, min_passes=3),
                    dict(backprop_passes=-1), dict(backprop_passes=3), dict(backprop_passes=False),
                    dict(backprop_passes=1.5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                settings(**bad)

    def test_seed_gate_and_prediction_local_depth(self):
        m = Toy(4)
        original = tuple(m.transformer_blocks)
        opt = settings(first_block=0, last_block=3, passes=4, probability=.63, random_depth=True,
                       backprop_passes=2, apply_to_samples=True)
        fixed = AnimaTrainingLoop(replace(opt, random_depth=False), seed=719)
        rng = torch.get_rng_state()
        observations = []
        for _ in range(2):
            loop = AnimaTrainingLoop(opt, seed=719)
            initial = loop.depth_rng.getstate(), loop.rng.getstate()
            with loop.scope(m, torch.tensor([100]), 2):
                self.assertEqual(tuple(m.transformer_blocks), original)
            with torch.no_grad(), loop.scope(m, torch.tensor([950]), 2):
                self.assertEqual(tuple(m.transformer_blocks), original)
            with loop.scope(m, torch.tensor([950]), 2, preview=True):
                self.assertTrue(all(b.call_count == 4 and not b.forward_only_visits for b in m.transformer_blocks))
            self.assertEqual(initial, (loop.depth_rng.getstate(), loop.rng.getstate()))
            draws = []
            for i in range(90):
                before = sum(loop.depth_rows.values())
                with loop.scope(m, torch.tensor([950, 900, 200]), 3):
                    if before == sum(loop.depth_rows.values()):
                        draws.append(None)
                    elif m.transformer_blocks[0] is original[0]:
                        draws.append(1)
                    else:
                        depth = m.transformer_blocks[0].opt.passes
                        self.assertTrue(all(b.call_count == depth for b in m.transformer_blocks))
                        draws.append(depth)
                    if draws[-1] in (None, 1):
                        self.assertEqual(tuple(m.transformer_blocks), original)
                if not observations:
                    with fixed.scope(m, torch.tensor([950, 900, 200]), 3):
                        self.assertEqual(draws[-1] is not None, isinstance(m.transformer_blocks[0], _Reuse))
            self.assertEqual(set(draws), {None, 1, 2, 3, 4})
            self.assertEqual(loop.looped, 2 * sum(draws.count(i) for i in (2, 3, 4)))
            self.assertEqual(loop.truncated_rows, 2 * (draws.count(3) + draws.count(4)))
            self.assertIn("passes=1..4", loop.report())
            self.assertIn("depth_rows=", loop.report())
            self.assertEqual(loop.opt, opt)
            observations.append(draws)
        self.assertEqual(observations[0], observations[1])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_multiple_graphs_keep_their_draw_and_never_resample_on_backward(self):
        for mode in ("range", "layer"):
            m = Toy(5)
            m._gradient_checkpointing_func = ordinary
            x = torch.rand(2, 3, 1, requires_grad=True)
            c = torch.rand_like(x, requires_grad=True)
            params = (x, c, *m.parameters())
            loop = active(mode, 1, 3, 4, random_depth=True, strength=.65, backprop_passes=2)
            with patch.object(loop.depth_rng, "randint", side_effect=[4, 2, 1, 3]) as draw:
                graphs = [predict(m, loop, [950], (x, c)) for _ in range(4)]
                for depth, y in zip([4, 2, 1, 3], graphs):
                    expected = reference(m, replace(loop.opt, passes=depth), x, c)
                    torch.testing.assert_close(values(y, params), values(expected, params))
                self.assertEqual(draw.call_count, 4)
            self.assertEqual(loop.depth_rows, {1: 2, 2: 2, 3: 2, 4: 2})
            self.assertEqual(loop.looped, 6)
            self.assertEqual(loop.truncated_rows, 4)


class TruncatedLoopTest(unittest.TestCase):
    def test_last_k_reduces_saved_activations_without_changing_predictions(self):
        # Count real autograd saves on the CPU, excluding any allocator assumptions.
        x = torch.linspace(-1, 1, 48).reshape(2, 24, 1).requires_grad_()
        c = torch.zeros_like(x)
        for mode in ("range", "layer"):
            m = Toy(1)
            results, retained = [], []
            for k in (0, 2, 1):
                sizes = []
                def capture(t):
                    sizes.append(t.numel())
                    return t
                loop = active(mode, 0, 0, 4, backprop_passes=k)
                with torch.autograd.graph.saved_tensors_hooks(capture, lambda t: t):
                    with loop.scope(m, torch.tensor([950]), 2):
                        y = m(x, c)
                self.assertEqual(len(m.visits), 4)
                m.visits.clear()
                results.append(y.detach())
                retained.append(sum(sizes))
                self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(), m.transformer_blocks[0].w)[0]))
            torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
            torch.testing.assert_close(results[0], results[2], rtol=0, atol=0)
            self.assertGreater(retained[0], retained[1])
            self.assertGreater(retained[1], retained[2])

    def test_strict_gradients_and_unaffected_rows(self):
        torch.manual_seed(130)
        m = Toy(5).double()
        x = torch.rand(2, 2, 1, dtype=torch.float64, requires_grad=True)
        c = torch.rand_like(x, requires_grad=True)
        params = (x, c, *m.parameters())
        with redirect_stdout(io.StringIO()):
            for mode in ("layer", "range"):
                for k in (0, 1, 2, 3, 4):
                    for strength in (1., .4):
                        for mixed in (False, True):
                            loop = active(mode, 1, 3, 4, strength=strength, backprop_passes=k)
                            times = [999, 100 if mixed else 950]
                            with self.subTest(mode=mode, k=k, strength=strength, mixed=mixed):
                                # Compute each row separately so a shared mask or detached normal
                                # path cannot pass simply by matching its own batched implementation.
                                out = [reference(m, loop.opt, x[:1], c[:1])]
                                out.append(m(x[1:], c[1:]) if mixed else reference(m, loop.opt, x[1:], c[1:]))
                                expected = values(torch.cat(out), params)
                                with loop.scope(m, torch.tensor(times), 2):
                                    result = m(x, c)
                                actual = values(result, params)
                                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                                if k in (1, 2, 3):
                                    self.assertEqual(actual[1][0].abs().sum().item(), 0)
                                    if mixed:
                                        self.assertGreater(actual[1][1].abs().sum().item(), 0)
                                    elif mode == "range":
                                        self.assertTrue(all(g.abs().item() > 0 for g in actual[4:7]))
                                    else:
                                        self.assertEqual(actual[5].item(), 0)
                                        self.assertGreater(actual[6].abs().item(), 0)

    def test_forward_only_visits_do_not_replay_even_in_fallback(self):
        for mode in ("range", "layer"):
            for mixed in (False, True):
                for policy in ("manual", "warm", "disabled", "direct"):
                    with self.subTest(mode=mode, mixed=mixed, policy=policy):
                        m = Toy(3)
                        visits, checks = [], []
                        for b in m.transformer_blocks:
                            b.register_forward_pre_hook(
                                lambda b, _: visits.append((b.index, torch.is_grad_enabled())))
                        def record(block, *a):
                            self.assertTrue(torch.is_grad_enabled())
                            checks.append(block.index)
                            return ordinary(block, *a)
                        m._gradient_checkpointing_func = record
                        if policy != "manual":
                            control = ResolutionCheckpointing(
                                NS(gradient_checkpointing_percent=100, gradient_checkpointing_by_resolution={}), [])
                            control.install(m, lambda _: None)
                            control.percent = 0 if policy == "direct" else 100
                            plan = routing.AdaptiveCheckpoints(m, control, 2048, 4, False, lambda _: None)
                            plan.disabled = policy == "disabled"
                            m._gradient_checkpointing_func = plan
                        prior = m._gradient_checkpointing_func
                        loop = active(mode, 0, 2, 4, backprop_passes=2)
                        x = torch.rand(2, 3, 1, requires_grad=True)
                        y = predict(m, loop, [950, 150 if mixed else 920], (x, torch.rand_like(x)))
                        self.assertIs(m._gradient_checkpointing_func, prior)
                        self.assertEqual(len(visits), 12)
                        self.assertEqual(len(checks), 0 if policy == "direct" else (9 if mixed else 6))
                        y.sum().backward()
                        self.assertEqual(sum(not grad for _, grad in visits), 3 if mixed else 6)
                        self.assertTrue(torch.isfinite(m.transformer_blocks[-1].w.grad))

    def test_cpu_autocast_shared_weights_and_failure_restore(self):
        m = Toy(1)
        b = nn.Linear(4, 4, bias=False)
        m.transformer_blocks[0] = b
        x = torch.randn(2, 4, requires_grad=True)
        loop = active("range", 0, 0, 3, backprop_passes=1)
        m._gradient_checkpointing_func = ordinary
        states = []
        b.register_forward_pre_hook(lambda *_: states.append(
            (torch.is_grad_enabled(), torch.is_autocast_cache_enabled())))
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
            with loop.scope(m, torch.tensor([950]), 2):
                y = m.transformer_blocks[0](x)
            self.assertTrue(torch.is_autocast_cache_enabled())
        self.assertEqual(states, [(False, False), (False, False), (True, True)])
        self.assertIsNone(torch.autograd.grad(y.sum(), x, allow_unused=True, retain_graph=True)[0])
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            expected = b(b(b(x).detach()).detach())
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), b.weight),
                                   torch.autograd.grad(expected.sum(), b.weight))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with loop.scope(m, torch.tensor([950]), 2):
                def fail(*_):
                    self.assertFalse(torch.is_grad_enabled())
                    raise RuntimeError("interrupted")
                m.transformer_blocks[0].run(x, fail)
        self.assertIs(m.transformer_blocks[0], b)
        self.assertIs(m._gradient_checkpointing_func, ordinary)
        self.assertTrue(torch.is_grad_enabled() and torch.is_autocast_cache_enabled())
        with torch.no_grad():
            self.assertFalse(anima_training_forward())

    def test_fullgraph_uses_training_fast_path_and_dynamic_topk_in_prefix(self):
        torch.manual_seed(163)
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        sd = make_network(True, "cross_v")
        m, net = sd.model.transformer, sd.network
        m._gradient_checkpointing_func = ordinary
        config = NS(layer_offloading=False, quantize=False, low_vram=False, compile=True,
                    block_compile=True, compile_dynamic=True, compile_mode="default")
        train = NS(attention_backend="native", xformers=False, gradient_checkpointing=True)
        install(m, AnimaOptions(enabled=True, fuse_qkv=True, fast_lokr=True), config, train, net)
        rs.install_kernels(m, AnimaOptions(rs_lora=True), torch.device("cpu"), lambda _: None, network=net)
        block = m.transformer_blocks[0]
        for attn in (block.attn1, block.attn2):
            attn.processor.rs_norm = cpu_qk
        args = inputs()
        loop = active("range", 0, 0, 4, backprop_passes=2, random_depth=True)
        loop.depth_rng = Mock()
        loop.depth_rng.randint.return_value = 4
        params = (args[0], *net.parameters())

        def run(k):
            net.set_topk_progress(k, 10)
            return values(predict(m, loop, [950], args), params)

        baseline = [run(k) for k in (0, 4, 8)]
        graphs = []
        def backend(graph, _):
            graphs.append(graph)
            return graph.forward

        compiled = torch.compile(block, fullgraph=True, backend=backend)
        compiled.register_forward_pre_hook(mark_sequence)
        m.transformer_blocks[0] = compiled
        for k, expected in zip((0, 4, 8), baseline):
            out = run(k)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            if not k:
                count = len(graphs)
                self.assertGreater(count, 0)
            else:
                self.assertEqual(len(graphs), count)
        # Grad-enabled custom autograd functions keep the operation in the
        # nested forward FX graph. The prefix may inline the same operation.
        for graph in graphs:
            ops = [str(n.target) for sub in graph.modules() if isinstance(sub, torch.fx.GraphModule)
                   for n in sub.graph.nodes if n.op == "call_function"]
            self.assertTrue(any("hard_topk_mask" in op for op in ops), ops)
        with torch.no_grad():
            self.assertFalse(anima_training_forward())

    def test_rs_plans_exclude_detached_and_forward_only_calls(self):
        for mode in ("layer", "range"):
            for mixed in (False, True):
                m = Toy(3)
                m._gradient_checkpointing_func = ordinary
                cache = Mock(disabled=False, side_effect=lambda fn, a: replay._checkpointed(fn, *a))
                logs = []
                plan = routing.AdaptiveCheckpoints(m, None, 2048, 4, False, logs.append, replay=cache)
                m._gradient_checkpointing_func = plan
                plan.warmed = True
                loop = active(mode, 0, 2, 4, backprop_passes=2)
                x = torch.rand(2, 4, 1, requires_grad=True)
                with cuda_budget(plan, 4000), patch.object(routing, "plan_counts", return_value=(0, 99)) as cost:
                    y = predict(m, loop, [920, 100 if mixed else 999], (x, torch.rand_like(x)))
                tracked = 9 if mixed else 6
                self.assertEqual(cost.call_args.args[6], tracked)
                self.assertIn(f"forward_only={12 - tracked}", logs[-1])
                self.assertEqual(len(plan.cached), tracked - (3 if mode == "layer" else 1))
                self.assertEqual(len(plan.cached), cache.call_count)
                y.sum().backward()


class ReducedDepthTest(unittest.TestCase):
    def test_reduced_grids_mixed_rows_skip_boundaries_and_dense_tail(self):
        torch.manual_seed(502)
        with redirect_stdout(io.StringIO()):
            for grid in ("fold", "route"):
                for mode, first, last in (("layer", 2, 5), ("range", 1, 5), ("range", 2, 23),
                                          ("range", 10, 17), ("range", 21, 26), ("range", 0, 27)):
                    with self.subTest(grid=grid, mode=mode, bounds=(first, last)):
                        m = tiny()
                        f = TokenFolding(m, options(grid, fold_dense_tail=2), 10, lambda _: None)
                        loop = active(mode, first, last, 4, random_depth=True, min_passes=2,
                                      strength=.74, backprop_passes=2)
                        loop.depth_rng = Mock()
                        loop.depth_rng.randint.return_value = 4
                        x = torch.randn(2, 35, 4, dtype=torch.float64, requires_grad=True)
                        original = tuple(m.transformer_blocks)
                        prior = m._gradient_checkpointing_func
                        size = last - first + 1
                        for step in (3, 9):
                            m.calls.clear()
                            m.replays = 0
                            f.direct = False
                            with patch.object(torch, "randperm", wraps=torch.randperm) as sample:
                                y = reduced_prediction(m, f, loop, x, [950, 250], step)
                                self.assertEqual(len(m.calls), 28 + 3 * size)
                                self.assertEqual(m.replays, 28 + 2 * size)
                                actual = values(y, (x,))
                                self.assertEqual(sample.call_count, 2 if grid == "route" and step == 3 else 0)
                            self.assertEqual(tuple(m.transformer_blocks), original)
                            self.assertIs(m._gradient_checkpointing_func, prior)
                            f.direct = True
                            expected = torch.cat([
                                reduced_prediction(m, f, loop, x[:1], [950], step),
                                reduced_prediction(m, f, active(probability=0), x[1:], [250], step)
                            ])
                            torch.testing.assert_close(actual, values(expected, (x,)), rtol=1e-12, atol=1e-12)
                            # Cutting the recurrent state must preserve every forward value.
                            full = active(mode, first, last, 4, strength=.74)
                            uncut = reduced_prediction(m, f, full, x, [950, 250], step)
                            torch.testing.assert_close(y, uncut, rtol=0, atol=0)
                            if step == 3 and mode == "range":
                                # A range beginning on the full grid cuts all paths to the
                                # input. One inside a coarse grid leaves the outer skips live.
                                if first < 2:
                                    self.assertEqual(actual[1][0].abs().sum().item(), 0)
                                elif last < 26:
                                    self.assertGreater(actual[1][0].abs().sum().item(), 0)

    def test_reduced_budget_and_manual_resolution_selection(self):
        for grid in ("fold", "route"):
            m = tiny()
            control = ResolutionCheckpointing(NS(gradient_checkpointing_percent=50,
                                                 gradient_checkpointing_by_resolution={}), [])
            control.percent = 50
            m._gradient_checkpointing_func = control._wrap(m.recompute, [m.transformer_blocks])
            f = TokenFolding(m, options(grid, fold_dense_tail=1), 10, lambda _: None)
            logs = []
            plan = routing.AdaptiveCheckpoints(m, control, 2048, 32, False, logs.append)
            plan.warmed = True
            m._gradient_checkpointing_func = plan
            loop = active("range", 0, 5, 4, backprop_passes=1)
            x = torch.randn(2, 35, 4, requires_grad=True)
            for step in (1, 9):
                for mixed in (True, False):
                    for mib in (0, 100000):
                        m.replays = 0
                        times = [950, 200 if mixed else 950]
                        with simulated_memory(plan, mib):
                            y = reduced_prediction(m, f, loop, x, times, step)
                        # Selected base slots 1/3/5 remain live only for mixed rows.
                        count = 11 + 6 + 3 * mixed
                        self.assertEqual(m.replays, 0 if mib else count)
                        self.assertEqual(len(plan.bypass), count if mib else 0)
                        self.assertIn(f"forward_only={12 if mixed else 18}", logs[-1])
                        self.assertIs(m._gradient_checkpointing_func, plan)
                        self.assertEqual(y.shape, x.shape)

    def test_vast_template_end_to_end_options(self):
        path = Path(__file__).resolve().parents[1] / "config/examples/train_topklora_anima_loop_depth_rs_vast.yaml"
        cfg = yaml.safe_load(path.read_text("utf8"))["config"]["process"][0]
        train, model = TrainConfig(**cfg["train"]), ModelConfig(**cfg["model"])
        network = NetworkConfig(**cfg["network"])
        opt = AnimaOptions.parse(train.anima_optimizations)
        opt.configure(model, train, network)
        loop = LoopSettings.parse(train.anima_loop)
        self.assertTrue(loop.random_depth and loop.effective)
        self.assertEqual((loop.mode, loop.min_passes, loop.passes, loop.backprop_passes), ("range", 1, 4, 2))
        self.assertTrue(opt.folding and opt.rs_memory and opt.rs_replay and opt.rs_lora and opt.rs_norm)
        self.assertTrue(train.gradient_checkpointing and model.compile and model.block_compile)
        self.assertEqual(cfg["datasets"][0]["resolution"], [768, 1024, 1536])


if __name__ == "__main__":
    unittest.main()
