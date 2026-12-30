"""CPU tests. Run with python -m unittest testing.test_anima_training_loop."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from extensions_built_in.diffusion_models.anima.training_loop import (
    LoopSettings, AnimaTrainingLoop, reuse_blocks,
)


def settings(**kw):
    return LoopSettings.parse(dict(enabled=True, **kw))


class Block(nn.Module):
    def __init__(self, index, visits):
        super().__init__()
        self.index = index
        self.visits = visits
        self.w = nn.Parameter(torch.tensor((index + 1.) / 37.))

    def forward(self, x, c):
        self.visits.append(self.index)
        return x + torch.sin(self.w * x + c) / 4.


class Toy(nn.Module):
    def __init__(self, count=28):
        super().__init__()
        self.visits = []
        self.transformer_blocks = nn.ModuleList(Block(i, self.visits) for i in range(count))

    def forward(self, hidden_states, timestep, use_checkpoint=False):
        x = hidden_states
        for block in self.transformer_blocks:
            if use_checkpoint:
                x = checkpoint(block.__call__, x, timestep, use_reentrant=False)
            else:
                x = block(x, timestep)
        return x


def reference(net, opt, x, c):
    blocks = list(net.transformer_blocks)
    for i, f in enumerate(blocks):
        normal = f(x, c)
        if opt.mode == "layer" and opt.first_block <= i <= opt.last_block:
            for _ in range(opt.passes):
                x = x + (f(x, c) - x) / opt.passes
            x = normal + opt.strength * (x - normal)
        elif opt.mode == "range" and i == opt.last_block:
            x = normal
            for _ in range(opt.passes - 1):
                r = x
                for b in blocks[opt.first_block:i + 1]:
                    r = b(r, c)
                x = x + opt.strength * (r - x)
        else:
            x = normal
    return x


class TestTrainingLoop(unittest.TestCase):
    def test_bounds_and_validation(self):
        self.assertFalse(LoopSettings.parse(None).effective)
        opt = settings()
        self.assertEqual([t for t in range(1, 1001) if opt.contains(t)], list(range(819, 1001)))
        self.assertFalse(opt.contains(818.18))
        self.assertTrue(opt.contains(818.19))
        self.assertTrue(settings(end_percent=1).contains(1))
        single = settings(window="timestep", min_timestep=50, max_timestep=50)
        self.assertEqual([single.contains(t) for t in (49, 50, 51)], [False, True, False])
        settings(last_block=39).check_depth(40)
        with self.assertRaises(ValueError):
            settings(last_block=28).check_depth(28)
        for args in (dict(first_block=19), dict(passes=0), dict(passes=9), dict(passes=2.3),
                     dict(mode="recurse"), dict(shift=float("nan")), dict(shift=0),
                     dict(probability=1.2), dict(strength=-1), dict(end_percent=0),
                     dict(start_percent=.001, end_percent=.002), dict(window="timestep", min_timestep=999, max_timestep=22)):
            with self.assertRaises(ValueError):
                settings(**args)

    def test_gradients_and_replay(self):
        x, c = torch.tensor([[.16]]), torch.tensor([[.11]])
        for mode in ("layer","range"):
            for passes,strength in ((2,1.),(3,.25),(4,.7)):
                opt = settings(mode=mode, passes=passes, strength=strength, first_block=10,last_block=12)
                m = Toy()
                params = list(m.parameters())
                before = tuple(m.state_dict())
                expected = reference(m,opt,x,c)
                want = torch.autograd.grad(expected.sum(), params)
                for use_ckpt in (True,False):
                    m.visits.clear()
                    with reuse_blocks(m, opt):
                        got = m(x,c,use_ckpt)
                    subset = [10,11,12]*passes if mode == "range" else [i for i in (10,11,12) for _ in range(passes)]
                    self.assertEqual(m.visits, list(range(10)) + subset + list(range(13,28)))
                    self.assertEqual(before, tuple(m.state_dict()))
                    torch.testing.assert_close(got,expected,rtol=2.e-5,atol=1.e-6)
                    grads = torch.autograd.grad(got.sum(),params)
                    for grad, ref in zip(grads, want):
                        torch.testing.assert_close(grad,ref,rtol=1.e-4,atol=2.e-6)

    def test_per_row_off_and_recovery(self):
        m = Toy()
        x, c = torch.ones(2,1), torch.tensor([[.1],[.2]])
        original = m(x,c)
        order = list(m.transformer_blocks)
        for mode in ("layer","range"):
            loop = AnimaTrainingLoop(settings(mode=mode))
            with loop.scope(m,torch.tensor([818.,819.]),2):
                y = m(x,c)
            active = reference(m,loop.opt,x,c)
            torch.testing.assert_close(y[0],original[0], rtol=0, atol=0)
            torch.testing.assert_close(y[1],active[1])
            self.assertEqual((loop.seen,loop.eligible,loop.looped),(2,1,1))
            with self.assertRaises(InterruptedError):
                with loop.scope(m,torch.tensor([1000.]),2):
                    raise InterruptedError()
            self.assertEqual(list(m.transformer_blocks),order)
        for opt in (settings(passes=1),settings(strength=0),settings(probability=0),LoopSettings()):
            with AnimaTrainingLoop(opt).scope(m,torch.tensor([999.]),2):
                torch.testing.assert_close(m(x,c),original,rtol=0,atol=0)

    def test_mixed_rng(self):
        state = torch.get_rng_state()
        m = Toy()
        results = []
        for _ in range(2):
            loop = AnimaTrainingLoop(settings(probability=.5),seed=47)
            res = []
            for _ in range(100):
                with loop.scope(m,torch.tensor([860]),1):
                    res.append(m.transformer_blocks[10].__class__.__name__)
            self.assertGreater(loop.looped,25)
            self.assertLess(loop.looped,75)
            results.append(res)
        self.assertEqual(results[0],results[1])
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    def test_preview_uses_precise_time_and_restores_forward(self):
        model = Toy()
        time = torch.tensor(819.)
        def pipeline(**kwargs):
            output = model(**kwargs)
            if float(time) == 818.:
                raise RuntimeError("sample interrupted")
            return output
        pipeline.transformer = model
        pipeline.scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
        pipeline.guider = SimpleNamespace(get_state=lambda: {"timestep": time})
        loop = AnimaTrainingLoop(settings(apply_to_samples=True, probability=0.))
        args = dict(hidden_states=torch.ones(1, 1), timestep=torch.tensor([.816]))
        with torch.no_grad():
            loop.sample(pipeline, **args)
            self.assertEqual(len(model.visits), 36)
            model.visits.clear()
            time.fill_(818.)
            args["timestep"] = torch.tensor([.820])
            with self.assertRaises(RuntimeError):
                loop.sample(pipeline, **args)
            self.assertEqual(len(model.visits), 28)
        self.assertNotIn("forward", vars(model))
        self.assertEqual(loop.seen, 0)

    def test_no_grad_and_preview(self):
        t = Toy()
        def pipeline(**kwargs):
            return t(**kwargs)
        pipeline.transformer = t
        loop = AnimaTrainingLoop(settings(apply_to_samples=True,probability=.5))
        kwargs = dict(hidden_states=torch.ones(1,1),timestep=torch.tensor([.92]))
        with torch.no_grad():
            with loop.scope(t,torch.tensor([920.]),1):
                raw = t(**kwargs)
            self.assertEqual(len(t.visits),28)
            t.visits.clear()
            output = loop.sample(pipeline,**kwargs)
            self.assertEqual(len(t.visits),36)
            self.assertFalse(torch.equal(raw,output))
            self.assertNotIn("forward",vars(t))
            self.assertEqual(loop.seen,0)
            kwargs["timestep"]=torch.tensor([.1])
            t.visits.clear()
            loop.sample(pipeline,**kwargs)
            self.assertEqual(len(t.visits),28)

if __name__ == "__main__":
    unittest.main()
