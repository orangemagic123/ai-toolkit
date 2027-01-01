"""Offline CPU tests for shared loop math and the primary trainer loss."""
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from extensions_built_in.diffusion_models.anima.deep_supervision import LoopSupervision
from extensions_built_in.diffusion_models.anima.training_loop import (
    AnimaTrainingLoop, LoopSettings, _Reuse, loop_slots, planned_visits, reuse_blocks,
)
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from toolkit.config_modules import TrainConfig
from toolkit.models.base_model import BaseModel


OPT = LoopSettings(enabled=True, mode="range", first_block=1, last_block=2, passes=4,
                   input_injection=True, input_injection_strength=.15,
                   deep_supervision=True, deep_supervision_weight=.25)


class LoopMath(unittest.TestCase):
    def test_config_and_disabled_paths(self):
        default = LoopSettings.parse(dict(enabled=True))
        self.assertFalse(default.inject)
        self.assertIsNone(AnimaTrainingLoop(default).new_supervision())
        self.assertEqual(LoopSettings.parse(vars(OPT)), OPT)
        self.assertEqual(LoopSettings.parse(dict(enabled=True, deep_supervision=True)).auxiliary_passes, 1)
        for key, value in (("input_injection", 1), ("input_injection_strength", -1),
                           ("input_injection_strength", float("nan")), ("input_injection_strength", 1.01),
                           ("deep_supervision", "true"), ("deep_supervision_weight", True),
                           ("deep_supervision_weight", 1), ("deep_supervision_weight", -.01)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                LoopSettings.parse({**vars(OPT), key: value})
        for opt in (replace(OPT, passes=1), replace(OPT, deep_supervision_weight=0),
                    replace(OPT, backprop_passes=1), replace(OPT, enabled=False)):
            self.assertIsNone(AnimaTrainingLoop(opt).new_supervision())
        self.assertFalse(replace(OPT, input_injection_strength=0).inject)
        loop = AnimaTrainingLoop(replace(OPT, apply_to_samples=True, backprop_passes=1, random_depth=True))
        with torch.no_grad():
            self.assertIsNone(loop.new_supervision())
            preview, _ = loop.select(torch.tensor([910.]), 1, preview=True)
            self.assertTrue(preview.inject)
            self.assertEqual(preview.passes, 4)
            self.assertEqual(preview.backprop_passes, 0)
            self.assertEqual(loop.seen, 0)

    def test_recurrence_and_gradient_against_explicit_unroll(self):
        for mode in ("layer", "range"):
            for keep in (0, 1, 2, 3):
                for mixed in (True, False):
                    with self.subTest(mode=mode, keep=keep, mixed=mixed):
                        self.compare_unroll(mode, keep, mixed)

    def compare_unroll(self, mode, keep, mixed):
        torch.manual_seed(13)
        blocks = [nn.Sequential(nn.Linear(3, 3), nn.Tanh()).double() for _ in range(5)]
        opt = replace(OPT, mode=mode, strength=.83, backprop_passes=keep)
        x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([True, False]) if mixed else None
        slots = list(blocks)
        for i, block in loop_slots(slots, opt, mask):
            slots[i] = block
        aux = LoopSupervision()
        visits = planned_visits(slots, aux)
        self.assertEqual(sum(map(len, visits)), 5 + 6 + 2 * opt.auxiliary_passes)
        actual = x
        for i, block in enumerate(slots):
            if isinstance(block, _Reuse):
                actual = block.run(actual, lambda fn, z: fn(z), observe=aux.observer(i, ()))
            else:
                actual = block(actual)
                aux.advance(i, lambda s, _: s, 0, block)
        aux.decode(lambda z: z)
        target = torch.randn_like(x)
        loss = aux.mix((actual - target).square(), lambda y: (y - target).square())

        # Independent implementation. No checkpoint, slot or grid helpers.
        expected = blocks[0](x)
        skip = opt.passes - keep if keep else 0
        for group in ([[1], [2]] if mode == "layer" else [[1, 2]]):
            anchor = expected
            states = []
            z = anchor
            for index in range(opt.passes):
                if index:
                    if index == skip:
                        z = z.detach()
                    z = .85 * z + .15 * anchor
                out = z
                for j in group:
                    out = blocks[j](out)
                if not index:
                    ordinary = out
                if mode == "range":
                    z = out if not index else .17 * z_before + .83 * out
                    state = z
                else:
                    z = .75 * z + .25 * out
                    state = .17 * (ordinary.detach() if skip else ordinary) + .83 * z
                if skip and index + 1 == skip:
                    z = z.detach()
                z_before = z
                if index >= skip:
                    states.append(state)
            expected = torch.where(mask[:, None], state, ordinary) if mixed else state
        tail = lambda v: blocks[4](blocks[3](v))
        expected = tail(expected)
        expected_loss = (expected - target).square()
        if len(states) > 1:
            branch = sum((tail(z) - target).square() for z in states[:-1]) / (len(states) - 1)
            blended = .75 * expected_loss + .25 * branch
            expected_loss = torch.where(mask[:, None], blended, expected_loss) if mixed else blended
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(loss, expected_loss)
        params = [x, *(p for b in blocks for p in b.parameters())]
        grads = torch.autograd.grad(loss.mean(), params)
        ref = torch.autograd.grad(expected_loss.mean(), params)
        torch.testing.assert_close(grads, ref)
        self.assertTrue(grads[0][0].abs().sum() > 0)

    def test_two_live_anchors_and_checkpoint_replay(self):
        # A second prediction must not overwrite the first one's input.
        torch.manual_seed(20)
        model = nn.Module()
        model.transformer_blocks = nn.ModuleList(nn.Linear(4, 4) for _ in range(4))
        raw = tuple(model.transformer_blocks)
        ckpt = model._gradient_checkpointing_func = lambda fn, *a: checkpoint(fn, *a, use_reentrant=False)
        for start in (1, 2):
            opt = replace(OPT, first_block=start, deep_supervision=False)
            def predict(value, checked):
                with reuse_blocks(model, opt):
                    for block in model.transformer_blocks:
                        value = model._gradient_checkpointing_func(block, value) if checked else block(value)
                return value
            data = [torch.randn(2, 4, requires_grad=True) for _ in range(2)]
            losses = [sum(predict(v, checked).square().mean() for v in data) for checked in (True, False)]
            self.assertEqual(tuple(model.transformer_blocks), raw)
            self.assertIs(model._gradient_checkpointing_func, ckpt)
            torch.testing.assert_close(*losses)
            torch.testing.assert_close(*(torch.autograd.grad(loss, [*data, *model.parameters()]) for loss in losses))

    def test_random_depth_and_empty_prediction(self):
        loop = AnimaTrainingLoop(replace(OPT, backprop_passes=2, random_depth=True), seed=42)
        depths = set()
        for _ in range(20):
            opt, _ = loop.select(torch.tensor([999.]), 1)
            p = opt.passes if opt is not None else 1
            depths.add(p)
            self.assertEqual(opt.auxiliary_passes if opt else 0, int(p > 1))
        self.assertEqual(depths, {1, 2, 3, 4})
        aux = loop.new_supervision()
        self.assertIsNone(loop.select(torch.tensor([10.]), 1)[0])
        final = torch.ones(1, 2)
        self.assertIs(aux.mix(final, lambda _: self.fail()), final)

    def test_preview_keeps_injection_without_collecting_auxiliary_graphs(self):
        from testing.test_anima_training_loop import Toy
        from extensions_built_in.diffusion_models.joint_training.execution import preview_options
        torch.manual_seed(29)
        model = Toy(count=4)
        x = torch.randn(2, 3)
        t = torch.tensor([[.95], [.1]])
        opt = replace(OPT, probability=0., apply_to_samples=True, backprop_passes=1)
        loop = AnimaTrainingLoop(opt)
        holder = NS(arch="krea2", training_loop=loop)
        pipe = NS(transformer=model)
        with torch.no_grad():
            with loop.scope(model, t, 2, scale=1000., preview=True):
                expected = model(x, t)
            opts = preview_options(holder, t, scale=1000.)["joint_prediction"]
            self.assertTrue(opts.loop.inject)
            self.assertIsNone(opts.supervision)
            self.assertEqual(opts.loop.forward_only_passes, 0)
            class Pipeline:
                transformer = pipe.transformer
                def __call__(self):
                    return self.transformer(x, t)
            result = loop.sample(Pipeline())
            torch.testing.assert_close(result, expected)
            normal = model(x, t)
            torch.testing.assert_close(result[1], normal[1])
            self.assertFalse(torch.equal(result[0], normal[0]))
        self.assertEqual((loop.seen, loop.supervised_batches), (0, 0))


class TrainerLoss(unittest.TestCase):
    def test_guidance_applies_to_every_exit_and_keeps_conditional_output(self):
        torch.manual_seed(10)
        x = torch.randn(2, 2, 4, 4)
        aux = LoopSupervision()
        aux.bind(replace(OPT, passes=2), torch.tensor([True, False] * 2))
        pred, intermediate = [torch.randn(4, 2, 4, 4, requires_grad=True) for _ in range(2)]
        def predict(loop_supervision=None, **kwargs):
            if loop_supervision is None:
                return intermediate
            loop_supervision.predictions.append(intermediate)
            return pred
        sd = NS(unet=x, device_torch=x.device, torch_dtype=x.dtype, get_noise_prediction=predict)
        embeds = NS(text_embeds=torch.empty(4, 3, 4), to=lambda *_: embeds)
        kwargs = dict(text_embeddings=embeds, timestep=torch.tensor([900., 20.]), is_input_scaled=True,
                      guidance_scale=2., rescale_cfg=1., guidance_rescale=.3, detach_unconditional=True)
        ref = BaseModel.predict_noise(sd, x, **kwargs)
        final, conditional = BaseModel.predict_noise(sd, x, loop_supervision=aux,
                                                     return_conditional_pred=True, **kwargs)
        torch.testing.assert_close(conditional, pred[2:])
        torch.testing.assert_close(aux.predictions[0], ref)
        loss = aux.mix(final.square(), torch.square)
        loss.sum().backward()
        self.assertEqual(intermediate.grad[:2].count_nonzero(), 0)
        self.assertGreater(intermediate.grad[2].count_nonzero(), 0)
        self.assertEqual(intermediate.grad[3].count_nonzero(), 0)

    def test_primary_training_loss_mask_timestep_and_batch_weights(self):
        torch.manual_seed(5)
        noise = torch.randn(2, 2, 4, 4)
        batch = NS(get_is_reg_list=lambda: [False, False], latents=torch.randn_like(noise),
                   loss_multiplier_list=[.8, .5], mask_tensor=None, sigmas=torch.full((2, 1, 1, 1), .7))
        scheduler = NS(config=NS(prediction_type='epsilon'), sigmas=torch.linspace(.95, 0., 81),
                       get_weights_for_timesteps=lambda t, **kw: torch.tensor([1.7, .2]))
        scheduler._init_step_index = lambda t: setattr(scheduler, "step_index", 0 if t.item() > 500 else 20)
        sd = NS(noise_scheduler=scheduler, prediction_type="epsilon", is_flow_matching=True,
                x0_pred=False, scale_loss=lambda value: value * 1.5)
        mask = torch.ones(2, 1, 4, 4)
        mask[:, :, :2, :2] = 0
        ts = torch.tensor([940., 80.])
        for kind in ('mse', 'pseudo_huber', 'mae', 'wavelet', 'stepped', 'source', 't0'):
            with self.subTest(kind=kind):
                if kind == "wavelet" and not (find_spec("pytorch_wavelets") and find_spec("pkg_resources")):
                    self.skipTest("Optional pytorch-wavelets 1.3 requires pkg_resources")
                cfg = TrainConfig(dtype='float32', timestep_type='weighted', pred_scaler=.9,
                                  loss_type=kind if kind not in ('source', 't0') else 'mse',
                                  loss_target='source' if kind == 'source' else 'noise',
                                  t0_loss_target=kind == 't0')
                trainer = NS(sd=sd, train_config=cfg, device_torch='cpu', dfe=None, adapter=None)
                def calculate(pred, **kw):
                    return SDTrainer.calculate_loss(trainer, pred, noise, noise, ts, batch,
                                                    mask_multiplier=mask, **kw)
                y, a, b = [torch.randn_like(noise, requires_grad=True) for _ in range(3)]
                aux = LoopSupervision()
                aux.bind(replace(OPT, passes=3), torch.tensor([True, False]))
                aux.predictions = [a, b]
                actual = calculate(y, loop_supervision=aux)
                expected = .75 * calculate(y) + .125 * sum(calculate(torch.cat((z[:1], y[1:]))) for z in (a, b))
                torch.testing.assert_close(actual, expected)
                grads = torch.autograd.grad(actual, (y, a, b))
                torch.testing.assert_close(grads, torch.autograd.grad(expected, (y, a, b)))
                self.assertGreater(grads[1][0].count_nonzero(), 0)
                self.assertEqual(grads[1][1].count_nonzero(), 0)
                for g in grads:
                    self.assertEqual(g[:, :, :2, :2].count_nonzero(), 0)


if __name__ == "__main__":
    unittest.main()
