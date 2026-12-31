"""CPU regressions for RS over repeated Anima calls, without any model downloads."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
import yaml
from torch.utils.checkpoint import checkpoint
from diffusers.models.embeddings import apply_rotary_emb

from extensions_built_in.diffusion_models.anima import rs
from extensions_built_in.diffusion_models.anima.optimizations import mark_sequence
from extensions_built_in.diffusion_models.anima.rs import replay, routing
from extensions_built_in.diffusion_models.anima.training_loop import AnimaTrainingLoop, LoopSettings, _Reuse
from testing.test_anima_lokr_rs import inputs
from testing.test_anima_rs import Adapters, enable, model
from testing.test_anima_training_loop import Toy
from toolkit.anima_options import AnimaOptions
from toolkit.config_modules import ModelConfig, NetworkConfig, TrainConfig
from toolkit.util.gradient_checkpointing import ResolutionCheckpointing, checkpoint_indices


def predict(m, loop, times, args):
    with loop.scope(m, torch.tensor(times), len(args[0])):
        x = args[0]
        for block in m.transformer_blocks:
            x = m._gradient_checkpointing_func(block, x, *args[1:])
        return x


@contextmanager
def cuda_budget(plan, mib):
    """Simulate only the telemetry and image shape seen by the cost model."""
    plan_calls = plan._plan

    def measured(args):
        x = Mock(spec=torch.Tensor, is_cuda=True, dtype=torch.bfloat16, ndim=3,
                 shape=(len(args[0]), 4096, 2048), device=torch.device("cuda"),
                 requires_grad=args[0].requires_grad)
        plan_calls((x, *args[1:]))

    with patch.object(plan, "_plan", measured), patch.object(routing, "memory_budget", return_value=mib << 20) as free:
        yield free


def ordinary(fn, *args):
    return checkpoint(fn.__call__, *args, use_reentrant=False)


def cpu_qk(attn, q, k, pos):
    """Reference for the Triton dispatch point on machines without CUDA."""
    def norm(x, layer):
        y = layer(x.unflatten(2, (attn.heads, -1)).transpose(1, 2))
        return y if pos is None else apply_rotary_emb(y, pos, use_real=True, use_real_unbind_dim=-2)
    return norm(q, attn.norm_q), norm(k, attn.norm_k)


class LoopAdapterTest(unittest.TestCase):
    def test_vast_example_enables_rs_without_changing_existing_preset(self):
        folder = Path(__file__).resolve().parents[1] / "config/examples"
        def read(name):
            return yaml.safe_load((folder / name).read_text("utf8"))["config"]["process"][0]
        proc = read("train_lokr_dora_anima_loop_rs_vast.yaml")
        train = TrainConfig(**proc["train"])
        model_cfg = ModelConfig(**proc["model"])
        network = NetworkConfig(**proc["network"])
        opt = AnimaOptions.parse(train.anima_optimizations)
        opt.configure(model_cfg, train, network)
        loop = LoopSettings.parse(train.anima_loop)
        self.assertEqual(loop, LoopSettings(enabled=True, probability=.5))
        self.assertTrue(network.type == "lokr" and network.use_dora)
        self.assertTrue(opt.enabled and opt.rs_memory and opt.rs_lora and opt.rs_norm and opt.rs_replay)
        self.assertFalse(opt.folding)
        self.assertTrue(train.gradient_checkpointing and model_cfg.compile and model_cfg.block_compile)
        del proc["train"]["anima_loop"]
        self.assertEqual(proc, read("train_lokr_dora_anima_rs_vast.yaml"))

    def test_compiled_cosmos_predictions_and_all_adapter_gradients(self):
        torch.manual_seed(713)
        self.addCleanup(torch._dynamo.reset)
        for kind in ("lora", "lokr_dora"):
            torch._dynamo.reset()
            m = model(2).to(torch.bfloat16)
            net = Adapters(m, kind, "cpu")
            enable(m, net, fuse_qkv=False, fast_lokr=True)
            m._gradient_checkpointing_func = ordinary
            args = inputs()
            dy = torch.randn_like(args[0])
            params = (args[0], *net.unet_loras.parameters())
            def collect(y):
                return (y, *torch.autograd.grad(y, params, dy))
            loops = [AnimaTrainingLoop(LoopSettings(enabled=True, mode=mode, first_block=0,
                                                   last_block=1, passes=3, strength=.67))
                     for mode in ("layer", "range")]
            times = [950., 400.]
            eager = [collect(predict(m, loop, times, args)) for loop in loops]
            # AOTAutograd can change the order of BF16 gradient additions.
            # Compare each implementation with and without RS on the SAME backend.
            raw = tuple(m.transformer_blocks)
            def compile_blocks():
                for i, block in enumerate(raw):
                    compiled = torch.compile(block, backend="aot_eager", fullgraph=True)
                    compiled.register_forward_pre_hook(mark_sequence)
                    m.transformer_blocks[i] = compiled
            compile_blocks()
            expected = [collect(predict(m, loop, times, args)) for loop in loops]
            for i, block in enumerate(raw):
                m.transformer_blocks[i] = block
            train = NS(gradient_checkpointing=True, anima_loop={"enabled": True})
            opts = AnimaOptions(rs_memory=True, rs_replay=True, rs_norm=True, rs_lora=True)
            config = NS(compile=True, block_compile=True)
            logs = []
            # Exercise the actual installers, compiled blocks, selective checkpoint
            # and autograd. Substitute CPU equivalents for hardware-only gates.
            with patch.object(rs, "_unsupported", return_value=None), patch.dict(
                    "sys.modules", {rs.__name__ + ".norm": NS(preflight=lambda *_: cpu_qk)}):
                plan = rs.install_rs(m, net, train, opts, "flash", torch.device("cpu"),
                                     None, logs.append, model=config)
            self.assertTrue(plan.compact)
            self.assertTrue(all(b.attn1.processor.rs_norm is cpu_qk for b in m.transformer_blocks))
            plan.warmed = True
            with cuda_budget(plan, 0):
                for loop, reference in zip(loops, eager):
                    torch.testing.assert_close(collect(predict(m, loop, times, args)), reference, rtol=0, atol=0)
            plan.replay.compiled = torch.compile(replay._checkpointed, backend="aot_eager", fullgraph=True)
            compile_blocks()
            blocks = tuple(m.transformer_blocks)
            keys = list(m.state_dict()), list(net.unet_loras.state_dict())
            with cuda_budget(plan, 3668):
                results = []
                for loop in loops:
                    results.append(predict(m, loop, times, args))
                    self.assertEqual(len(plan.cached), 6, logs)
                    self.assertTrue(plan.replay.active and not plan.replay.disabled, logs)
                    self.assertEqual(tuple(m.transformer_blocks), blocks)
            self.assertEqual(keys, (list(m.state_dict()), list(net.unet_loras.state_dict())))
            # Backward runs after the original slots are restored and another
            # loop has used the same blocks, including different row inputs.
            for actual, reference in zip(results, expected):
                torch.testing.assert_close(collect(actual), reference, rtol=0, atol=0)


class LoopRoutingTest(unittest.TestCase):
    def test_checkpoint_cache_is_local_to_each_visit_even_after_another_forward(self):
        m = Toy(2)
        m._gradient_checkpointing_func = ordinary
        plan = routing.AdaptiveCheckpoints(m, None, 2048, 32, False, lambda _: None,
                                          replay=Mock(disabled=False, side_effect=lambda f, a: replay._checkpointed(f, *a)))
        loop = AnimaTrainingLoop(LoopSettings(enabled=True, mode="range", first_block=0, last_block=1, passes=3))
        x = torch.rand(2, 4, 1, requires_grad=True)
        c = torch.rand_like(x)
        params = (x, *m.parameters())
        def loss():
            y = predict(m, loop, [900., 400.], (x, c))
            z = predict(m, loop, [400., 900.], (x, c * 2))
            return (y.square() + z).sum()
        reference = torch.autograd.grad(loss(), params)
        m._gradient_checkpointing_func = plan
        plan.warmed = True
        # CPU has no CUDA flash op. Save the input product used by sin()
        # instead so the real selective cache must supply each distinct value.
        calls = []
        def policy(ctx, op, *args, **kwargs):
            if op == torch.ops.aten.mul.Tensor:
                calls.append(ctx.is_recompute)
                return replay.CheckpointPolicy.MUST_SAVE
            return replay.CheckpointPolicy.PREFER_RECOMPUTE
        with patch.object(replay, "_policy", policy), cuda_budget(plan, 4180):
            result = torch.autograd.grad(loss(), params)
        self.assertEqual(plan.replay.call_count, 12)
        self.assertGreaterEqual(calls.count(True), 12)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)

    def test_user_direct_slots_stay_direct_at_every_budget(self):
        for counts in ((1,) * 28, (1,) * 10 + (2,) * 8 + (1,) * 10, (1,) * 17 + (9,) + (1,) * 10,
                       (8,) * 28, (1,) * 27 + (197,)):
            for pct in (0, 12, 50, 97, 100):
                outer = checkpoint_indices(28, pct)
                slots = [i for i, n in enumerate(counts) for _ in range(n)]
                allowed = {j for j, i in enumerate(slots) if i in outer}
                self.assertEqual(routing.checked_calls(counts, pct), allowed)
                for affordable in (0, 12, 28, sum(counts)):
                    extra = routing.extra_direct(sum(counts), pct, affordable, counts)
                    self.assertTrue(extra <= allowed)
                    self.assertEqual(sum(counts) - len(allowed - extra),
                                     max(affordable, sum(counts) - len(allowed)))

    def test_real_resolution_selector_warmup_and_fallback(self):
        for mode, end, expected in (("layer", 3, [1, 1, 3, 3]), ("range", 3, [1, 3, 0, 1, 2, 3]),
                                    ("range", 2, [1, 3])):
            m = Toy(4)
            loop = AnimaTrainingLoop(LoopSettings(enabled=True, first_block=0, last_block=end, mode=mode))
            seen = []
            def record(block, *args):
                seen.append(block.index if not isinstance(block, _Reuse) else "wrapper")
                return ordinary(block, *args)
            m._gradient_checkpointing_func = record
            cfg = NS(gradient_checkpointing_percent=50, gradient_checkpointing_by_resolution={512: 0, 1024: 50})
            control = ResolutionCheckpointing(cfg, [512, 1024])
            control.install(m, lambda _: None)
            plan = routing.AdaptiveCheckpoints(m, control, 2048, 32, False, lambda _: None)
            m._gradient_checkpointing_func = plan
            args = (torch.rand(2, 3, 1, requires_grad=True), torch.rand(2, 3, 1))
            def run(res):
                seen.clear()
                with control.for_batch(NS(file_items=[NS(dataset_config=NS(resolution=res))])):
                    y = predict(m, loop, [900., 100.], args)
                return y
            with cuda_budget(plan, 0) as free:
                baseline = run(512)
                self.assertFalse(seen)
                self.assertFalse(plan.warmed)
                y = run(1024)
                free.assert_not_called()
                self.assertEqual(seen, expected)
                self.assertEqual(y.shape, baseline.shape)
                z = run(1024)
                self.assertEqual(seen, expected)
                free.return_value = 256 << 30
                direct = run(1024)
                self.assertFalse(seen)
                plan.on_oom()
                self.assertFalse(plan.loop_checked or plan.cached or plan.bypass)
                fallback = run(1024)
                self.assertEqual(len(seen), 2)
            # Multiple graphs survive loop teardown, routing changes and OOM.
            params = (args[0], *m.parameters())
            grads = torch.autograd.grad(baseline.sum(), params)
            for out in (y, z, direct, fallback):
                torch.testing.assert_close(out, baseline)
                torch.testing.assert_close(torch.autograd.grad(out.sum(), params), grads)

    def test_active_mixed_inactive_and_failed_replay_use_distinct_visits(self):
        for mode in ("layer", "range"):
            m = Toy()
            m._gradient_checkpointing_func = ordinary
            blocks = tuple(m.transformer_blocks)
            records = []
            def selective(block, args):
                self.assertIn(block, blocks)
                records.append(block.index)
                return replay._checkpointed(block, *args)
            cache = Mock(disabled=False, side_effect=selective)
            log = []
            plan = routing.AdaptiveCheckpoints(m, None, 2048, 32, False, log.append, replay=cache)
            m._gradient_checkpointing_func = plan
            plan.warmed = True
            loop = AnimaTrainingLoop(LoopSettings(enabled=True, mode=mode))
            args = (torch.rand(2, 3, 1, requires_grad=True), torch.rand(2, 3, 1))
            with cuda_budget(plan, 6300):
                active = predict(m, loop, [990., 950.], args)
                self.assertTrue(any('direct=0/36' in line and 'loop_extra=8' in line for line in log))
                self.assertEqual(records, m.visits)
                self.assertEqual(len(records), 36)
                records.clear()
                mixed = predict(m, loop, [990., 300.], args)
                self.assertEqual(len(records), 36)
                plain = predict(m, loop, [200., 300.], args)
                self.assertFalse(plan.loop_checked)
                self.assertEqual(len(plan.last), 2)
                self.assertTrue(any('/28,' in line for line in log))
                torch.testing.assert_close(mixed[0], active[0])
                torch.testing.assert_close(mixed[1], plain[1])
                cache.side_effect = None
                cache.return_value = None
                fallback = predict(m, loop, [990., 300.], args)
                torch.testing.assert_close(fallback, mixed)
                cache.side_effect = RuntimeError("invalid projection")
                with self.assertRaisesRegex(RuntimeError, "invalid projection"):
                    predict(m, loop, [990., 300.], args)
                self.assertEqual(tuple(m.transformer_blocks), blocks)
            params = (args[0], *m.parameters())
            torch.testing.assert_close(torch.autograd.grad(fallback.sum(), params),
                                       torch.autograd.grad(mixed.sum(), params))

    def test_same_block_can_use_three_different_routes(self):
        m = Toy(1)
        m._gradient_checkpointing_func = Mock(side_effect=ordinary)
        cache = Mock(disabled=False, side_effect=lambda fn, args: replay._checkpointed(fn, *args))
        plan = routing.AdaptiveCheckpoints(m, None, 2048, 32, False, lambda _: None, replay=cache)
        plan.warmed = True
        m._gradient_checkpointing_func = plan
        loop = AnimaTrainingLoop(LoopSettings(enabled=True, first_block=0, last_block=0, passes=3))
        x = torch.rand(2, 3, 1)  # the first call has no input gradient
        c = torch.rand_like(x)
        with cuda_budget(plan, 8000), patch.object(routing, "plan_counts", return_value=(1, 2)):
            y = predict(m, loop, [999.], (x, c))
        self.assertEqual(len(plan.bypass), 1)
        self.assertEqual(len(plan.cached), 1)
        self.assertFalse(plan.cached & plan.bypass)
        self.assertEqual(plan.original.call_count, 1)
        self.assertEqual(cache.call_count, 1)
        self.assertIs(cache.call_args.args[0], m.transformer_blocks[0])
        y.sum().backward()
        self.assertTrue(torch.isfinite(m.transformer_blocks[0].w.grad))


if __name__ == "__main__":
    unittest.main()
