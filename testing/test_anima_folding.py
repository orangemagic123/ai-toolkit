"""Tiny CPU fixtures for the production Anima token-reduction path."""
import unittest
from types import SimpleNamespace as NS

import torch
from torch.utils.checkpoint import checkpoint

from extensions_built_in.diffusion_models.anima.token_folding import TokenFolding, _fold, _unfold
from toolkit.anima_options import AnimaOptions


def options(mode="fold", **kw):
    return AnimaOptions.parse(dict(enabled=True, fold_mode=mode, **kw))


class TinyCosmos:
    def __init__(self, gc=True, depth=28):
        self.config = NS(patch_size=(1, 2, 2))
        self.gradient_checkpointing = gc
        self.transformer_blocks = [self.block(i) for i in range(depth)]
        self.calls = []
        self.replays = 0
        if gc:
            self._gradient_checkpointing_func = self.recompute

    def recompute(self, block, *args):
        self.replays += 1
        return checkpoint(block, *args, use_reentrant=False)

    def block(self, i):
        def forward(x, text, ts, temb, rope, *extra):
            self.calls.append((i, x.shape[1]))
            assert rope[0].shape == rope[1].shape == (x.shape[1], 4)
            assert text.shape[1] == 9
            return x + 0.03 * (x + rope[0]).sin()
        return forward

    def predict(self, plan, x, h, w):
        latent = x.new_empty(x.shape[0], 16, 1, h * 2, w * 2)
        text = x.new_zeros(x.shape[0], 9, 4)
        t = x.new_zeros(x.shape[0], 4)
        phase = torch.arange(h*w, dtype=x.dtype).reshape(-1, 1).expand(-1, 4) * 0.01
        rope = (phase.cos(), phase.sin())
        with plan.for_prediction(self, latent):
            for block in self.transformer_blocks:
                args = (x, text, t, t, rope, None, None, None)
                if self.gradient_checkpointing and torch.is_grad_enabled():
                    x = self._gradient_checkpointing_func(block, *args)
                else:
                    x = block(*args)
        return x


class AnimaFoldTest(unittest.TestCase):
    def test_config(self):
        self.assertFalse(AnimaOptions.parse(dict(enabled=True, rs_memory=True)).folding)
        self.assertFalse(options().fold_direct)
        self.assertFalse(AnimaOptions.parse(dict(fold_mode="fold")).folding)
        for patch in (dict(fold_mode=True), dict(fold_mode="fast"), dict(fold_dense_tail=True),
                      dict(fold_dense_tail=-1), dict(fold_dense_tail=0.5), dict(fold_direct=1)):
            with self.assertRaises(ValueError):
                AnimaOptions.parse(patch)
        model = NS(arch="anima", compile=False, block_compile=False, layer_offloading=False)
        train = NS(steps=35, train_unet=True, anima_loop=None)
        opt = options(fold_dense_tail=11)
        opt.configure(model, train, NS())
        with self.assertRaisesRegex(ValueError, "Base"):
            opt.configure(model, train, NS(), arch="anima:2.9b")
        with self.assertRaisesRegex(ValueError, "adapter"):
            opt.configure(model, train, None)
        train.steps = 11
        with self.assertRaisesRegex(ValueError, "fold_dense_tail"):
            opt.configure(model, train, NS())
        train.train_duration_unit = "epochs"
        opt.configure(model, train, NS())
        with self.assertRaisesRegex(ValueError, "fold_dense_tail"):
            TokenFolding(TinyCosmos(), opt, 11, lambda _: None)
        train.anima_loop = {"enabled": True}
        opt.configure(model, train, NS())
        for o, key, value in ((train, "anima_loop", "invalid"),
                              (model, "compile", True), (model, "layer_offloading", True)):
            old = getattr(o, key)
            setattr(o, key, value)
            with self.assertRaises(ValueError):
                opt.configure(model, train, NS())
            setattr(o, key, old)
        with self.assertRaisesRegex(ValueError, "28 blocks"):
            TokenFolding(TinyCosmos(depth=40), opt, 35, lambda _: None)

    def test_folding_edges_and_full_resolution_residual(self):
        for h, w in ((76, 52), (7, 5), (6, 5), (3, 8), (1, 1)):
            x = torch.arange(h*w, dtype=torch.float64).view(1, -1, 1).requires_grad_()
            theta = torch.arange(h*w, dtype=torch.float64).view(-1, 1) * 0.1
            lo, (c, s) = _fold(x, (theta.cos(), theta.sin()), h, w)
            expected = torch.nn.functional.avg_pool2d(x.view(1, 1, h, w), 2, ceil_mode=True)
            torch.testing.assert_close(expected.reshape_as(lo), lo)
            torch.testing.assert_close(c.square() + s.square(), torch.ones_like(c))
            restored = _unfold(lo + 3, x, lo, h, w)
            torch.testing.assert_close(restored, x + 3)
            torch.testing.assert_close(torch.autograd.grad(restored.sum(), x)[0], torch.ones_like(x))

    def test_schedule_replay_gradients_and_buckets(self):
        for mode in ("fold", "route"):
            for h, w in ((76, 52), (7, 5)):
                src = torch.randn(2, h*w, 4)
                results = []
                for direct in (True, False):
                    x = src.clone().requires_grad_()
                    m = TinyCosmos()
                    plan = TokenFolding(m, options(mode, fold_direct=direct), 12, lambda _: None)
                    # Simulate the subsequently installed RS planner and block compilation.
                    m.transformer_blocks = [m.block(i) for i in range(28)]
                    def planner(*a):
                        raise AssertionError("full-grid planner entered during reduced forward")
                    m._gradient_checkpointing_func = planner
                    rng = torch.get_rng_state()
                    with plan.for_step(3):
                        y = m.predict(plan, x, h, w)
                    self.assertIs(m._gradient_checkpointing_func, planner)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    n = h*w
                    q = ((h+1)//2) * ((w+1)//2) if mode == "fold" else (n+3)//4
                    k = ((h+3)//4) * ((w+3)//4) if mode == "fold" else (q+3)//4
                    self.assertEqual([t for i, t in m.calls], [n]*2 + [q]*2 + [k]*18 + [q]*4 + [n]*2)
                    self.assertEqual(m.replays, 0 if direct else 28)
                    grad = torch.autograd.grad(y.square().mean(), x)[0]
                    self.assertTrue(grad.isfinite().all())
                    results.append((y.detach(), grad))
                torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)

    def test_tail_resume_no_grad_and_multiple_microbatches(self):
        x = torch.randn(1, 24, 4)
        messages = []
        m = TinyCosmos(gc=False)
        plan = TokenFolding(m, options("route", fold_dense_tail=11), 35, messages.append)
        dense = m.predict(plan, x, 6, 4)
        with plan.for_step(23):
            with torch.no_grad():
                torch.testing.assert_close(m.predict(plan, x, 6, 4), dense)
            one = m.predict(plan, x, 6, 4)
            two = m.predict(plan, x, 6, 4)
            self.assertFalse(torch.equal(one, two))
        self.assertFalse(m.gradient_checkpointing)
        self.assertNotIn("_gradient_checkpointing_func", vars(m))
        with plan.for_step(24):
            torch.testing.assert_close(m.predict(plan, x, 6, 4), dense)
        self.assertIn("step 25: full grid", messages[-1])
        resumed = TokenFolding(m, options("route", fold_dense_tail=11), 35, messages.append)
        with resumed.for_step(30):
            torch.testing.assert_close(m.predict(resumed, x, 6, 4), dense)
        with resumed.for_step(23):
            torch.testing.assert_close(m.predict(resumed, x, 6, 4), one)
        torch.testing.assert_close(m.predict(resumed, x, 6, 4), dense)

    def test_restore_on_failure_and_use_user_checkpoints_after_oom(self):
        m = TinyCosmos()
        original = m._gradient_checkpointing_func
        plan = TokenFolding(m, options(fold_direct=True), 4, lambda _: None)
        with self.assertRaisesRegex(RuntimeError, "test error"):
            with plan.for_step(0), plan.for_prediction(m, torch.zeros(1, 16, 1, 14, 10)):
                raise RuntimeError("test error")
        self.assertFalse(plan.active)
        self.assertIs(m._gradient_checkpointing_func, original)
        plan.on_oom()
        with plan.for_step(1):
            m.predict(plan, torch.randn(2, 35, 4), 7, 5)
        self.assertEqual(m.replays, 28)
        with self.assertRaisesRegex(RuntimeError, "28 Cosmos"):
            with plan.for_step(2), plan.for_prediction(m, torch.zeros(1, 16, 1, 8, 8)):
                pass
        self.assertIs(m._gradient_checkpointing_func, original)


if __name__ == "__main__":
    unittest.main()
