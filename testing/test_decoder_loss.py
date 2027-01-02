"""Offline CPU tests for the decoder objective, including actual tiny VAE blocks."""

from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage

from extensions_built_in.diffusion_models.anima.deep_supervision import LoopSupervision
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from testing.test_loop_supervision import OPT
from toolkit.anima_options import AnimaOptions
from toolkit.config_modules import TrainConfig
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.lpl import DecoderLossConfig
from toolkit.lpl.loss import DecoderLoss, inlier_mask
from toolkit.models.v2.vae.flux2_kl import AutoEncoder, AutoEncoderParams
from toolkit.samplers.custom_flowmatch_sampler import CustomFlowMatchEulerDiscreteScheduler
from toolkit.timer import Timer


OPTS = DecoderLossConfig(weight=1, crop_size=128, crops=1)
ARCHES = ("anima", "krea2", "moss_image")


def tiny_vae(arch, channels):
    if arch == "moss_image":
        vae = AutoEncoder(AutoEncoderParams(ch=32, num_res_blocks=0, ch_mult=[1] * 4, z_channels=channels // 4))
        vae.bn.running_mean.copy_(torch.linspace(-.7, .9, channels))
        vae.bn.running_var.copy_(torch.linspace(.7, 1.6, channels))
        return vae.eval()
    return AutoencoderKLQwenImage(
        base_dim=4, z_dim=channels, num_res_blocks=1, latents_mean=[.2] * channels, latents_std=[1.5] * channels,
    ).eval()


def decoder(arch="anima", channels=4, config=OPTS):
    return DecoderLoss(tiny_vae(arch, channels), arch, config, "cpu", seed=32)


def trainer(config=None, lpl=None):
    schedule = NS(config=NS(num_train_timesteps=1000, prediction_type="epsilon"),
                  get_weights_for_timesteps=lambda t, **kw: torch.full_like(t, 1.35))
    sd = NS(noise_scheduler=schedule, is_flow_matching=True, prediction_type="epsilon", x0_pred=False,
            scale_loss=lambda v: v)
    return NS(sd=sd, train_config=config or TrainConfig(dtype="float32", timestep_type="weighted"),
              device_torch="cpu", dfe=None, adapter=None, decoder_loss=lpl,
              timer=Timer(), additional_logs={})


def dense_reference(features, v, z, noise, sigma):
    """Direct autograd through the full scalar, independent of the local VJP."""
    a = features(z + sigma * (noise - z - v))
    b = features(z)
    values = []
    for left, right, std in zip(a, b, features.std):
        k = left.shape[-1] // z.shape[-1]
        border = 4 * k
        left = left[..., border:-border, border:-border].float()
        right = right[..., border:-border, border:-border].float()
        mask = inlier_mask(left.detach(), 8 // k)
        n = mask.sum((-2, -1), keepdim=True).clamp_min(1)
        avg = (mask * left).sum((-2, -1), keepdim=True) / n
        var = ((left - avg).square() * mask).sum((-2, -1), keepdim=True) / n
        values.append(((left - right).square() * mask / (var + (.1 * std).square())).mean())
    return .0042 * torch.stack(values).mean() / sigma ** 2


class DecoderMath(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_opt_in_and_guards(self):
        self.assertEqual(DecoderLossConfig.from_train(TrainConfig(), "sd1").weight, 0)
        cfg = TrainConfig(decoder_loss_weight=1)
        for arch in ("anima", "anima:2.9b", "moss_image:edit", "krea2:o_edit_turbo"):
            self.assertEqual(DecoderLossConfig.from_train(cfg, arch), DecoderLossConfig(1, .5, 512, 2))
        for key, value in (("weight", -1), ("weight", True), ("weight", float("nan")), ("sigma_max", 0),
                           ("sigma_max", 1.1), ("crop_size", 96), ("crop_size", 257), ("crops", 0), ("crops", .5)):
            values = {"decoder_loss_weight": 1, "decoder_loss_" + key: value}
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                DecoderLossConfig.from_train(TrainConfig(**values), "anima")
        with self.assertRaises(ValueError):
            DecoderLossConfig.from_train(cfg, "flux")
        with self.assertRaises(ValueError):
            DecoderLossConfig.from_train(TrainConfig(loss_type="mean_flow", decoder_loss_weight=1), "anima")
        self.assertEqual(OPTS.workspace_mib("anima"), replace(OPTS, crops=7).workspace_mib("anima"))
        self.assertGreater(OPTS.workspace_mib("moss_image"), OPTS.workspace_mib("anima"))

    def test_decoder_matches_native_features_and_never_mutates_live_vae(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                channels = 16 if arch == "anima" else 4
                vae = tiny_vae(arch, channels)
                old = {key: value.clone() for key, value in vae.state_dict().items()}
                state = torch.get_rng_state()
                model = DecoderLoss(vae, arch, OPTS, "cpu", 11)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                self.assertFalse(any(p.requires_grad for p in model.features.decoder.parameters()))
                self.assertTrue(all(p.requires_grad for p in vae.decoder.parameters()))
                if arch == "moss_image":
                    nodes = [vae.decoder.mid.block_2] + [b.block[-1] for b in reversed(vae.decoder.up)]
                    self.assertEqual(model.features.std, [None] * 5)
                else:
                    nodes = [vae.decoder.mid_block] + [b.resnets[-1] for b in vae.decoder.up_blocks]
                    self.assertEqual([t.numel() for t in model.features.std], [384, 384, 384, 192, 96])
                seen = []
                hooks = [n.register_forward_hook(lambda m, a, y: seen.append(y.detach())) for n in nodes]
                z = torch.randn(1, channels, 6, 10)
                with torch.no_grad():
                    vae.decode(z if arch == "moss_image" else (z * 1.5 + .2).unsqueeze(2))
                for handle in hooks:
                    handle.remove()
                actual = model.features(z)
                self.assertEqual(len(seen), 5)
                self.assertEqual(len(actual), 5)
                for a, b in zip(actual, seen):
                    torch.testing.assert_close(a, b.squeeze(2) if b.ndim == 5 else b, atol=2e-5, rtol=1e-4)
                torch.testing.assert_close(vae.state_dict(), old)
                # Updating or offloading the sampling VAE cannot corrupt LPL.
                vae.decoder.to(dtype=torch.float64)
                torch.testing.assert_close(model.features(z), actual)

    def test_value_and_velocity_gradient_against_dense_autograd(self):
        lpl = decoder()
        # Reuse a few calibrated channels in this miniature Qwen network.
        z = torch.randn(1, 4, 12, 14)
        lpl.features.std = [s[:, :f.shape[1]] for s, f in zip(lpl.features.std, lpl.features(z))]
        v = torch.randn_like(z, requires_grad=True)
        noise = torch.randn_like(z)
        sigma = .25
        ref = dense_reference(lpl.features, v, z, noise, sigma)
        state = torch.get_rng_state()
        with patch("toolkit.lpl.loss.CHUNK", 1024), torch.autocast("cpu", dtype=torch.bfloat16):
            got = lpl(v, z, noise, torch.tensor([250.])).mean()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(ref.item(), 0)
        torch.testing.assert_close(got, ref)
        torch.testing.assert_close(torch.autograd.grad(got, v), torch.autograd.grad(ref, v), atol=2e-7, rtol=5e-4)

    def test_frame_gate_crop_alignment_weights_and_flat_activations(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                model = decoder(arch)
                for _ in range(20):
                    sl = model._crop(33)
                    self.assertEqual(sl.start * model.features.stride % 16, 0)
                    self.assertEqual((sl.stop - sl.start) * model.features.stride, 128)
                    self.assertLessEqual(sl.stop, 33)
                z = torch.zeros(3, 4, 6, 6)
                t = torch.tensor([0., 500., 501.])
                v = torch.randn_like(z, requires_grad=True)
                self.assertIsNone(model(v, z, z, torch.tensor([900.])))
                term = model(v, z, z, t)
                self.assertTrue(torch.isfinite(term).all())
                self.assertEqual(term.nonzero().flatten().tolist(), [1])
                model.config = replace(OPTS, crops=2, weight=.5)
                torch.testing.assert_close(model(v, z, z, t), term * .5)
                self.assertEqual(torch.autograd.grad(term.mean(), v)[0][[0, 2]].count_nonzero(), 0)
                self.assertEqual(model(z, z, z, t).sum().item(), 0)

    def test_large_crop_recomputation_matches_uncheckpointed_gradient(self):
        model = decoder(config=replace(OPTS, crop_size=256))
        z = torch.randn(1, 4, 32, 32)
        noise = torch.randn_like(z)
        v = torch.randn_like(z, requires_grad=True)
        t = torch.tensor([350.])
        with patch("toolkit.lpl.decoder._residual", side_effect=lambda layer, x: layer(x)):
            ref = model(v, z, noise, t)
        with patch("toolkit.lpl.decoder.checkpoint", wraps=torch.utils.checkpoint.checkpoint) as cp:
            result = model(v, z, noise, t)
            self.assertTrue(cp.called)
        torch.testing.assert_close(result, ref)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), v), torch.autograd.grad(ref.sum(), v))

    def test_mask_removes_context_and_gradient_even_near_decoder_neighbors(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                lpl = decoder(arch)
                # Leave valid cells inside the four-cell border after 2x2 unpacking.
                shape = (2, 4, 12, 12) if arch != "moss_image" else (2, 4, 8, 8)
                z, noise, v = [torch.randn(shape) for _ in range(3)]
                midpoint = shape[-1] // 2
                def region(h, w):
                    area = torch.zeros(h, w)
                    area[midpoint - 1:midpoint + 1, midpoint - 1:midpoint + 1] = 1
                    return area
                rows = [NS(watermark_boxes=[1], watermark_mask=region),
                        NS(watermark_boxes=[1], watermark_mask=lambda h, w: torch.ones(h, w))]
                mask = DataLoaderBatchDTO.get_watermark_loss_mask(NS(file_items=rows), z)
                mask = mask.expand_as(z) * .7  # additionally apply a soft focus mask
                v.requires_grad_()
                t = torch.tensor([100., 300.])
                term = lpl(v, z, noise, t, mask)
                (g,) = torch.autograd.grad(term.mean(), v)
                self.assertTrue(torch.isfinite(g).all())
                self.assertEqual(g[mask == 0].count_nonzero(), 0)
                self.assertGreater(g[mask > 0].count_nonzero(), 0)
                self.assertGreater(term[0].item(), 0)
                self.assertEqual(term[1].item(), 0)
                changed = [x.masked_fill(mask == 0, 1000) for x in (v, z, noise)]
                other = lpl(*changed, t, mask)
                torch.testing.assert_close(term, other)
                torch.testing.assert_close(g, torch.autograd.grad(other.mean(), v)[0])
                torch.testing.assert_close(lpl(v, z, noise, t, mask * .5), term * .5)


class TrainerIntegration(unittest.TestCase):
    def test_primary_losses_keep_full_grid_mask_for_lpl(self):
        torch.manual_seed(3)
        z = torch.randn(1, 4, 12, 12)
        noise = torch.randn_like(z)
        v = torch.randn_like(z, requires_grad=True)
        mask = torch.ones_like(z[:, :1])
        mask[:, :, 5, 5] = 0
        batch = NS(get_is_reg_list=lambda: [False], latents=z, loss_multiplier_list=[1.], mask_tensor=None)
        schedule = CustomFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
        t = schedule.timesteps[790:791]
        noisy = schedule.add_noise(z, noise, t)
        lpl = decoder()
        expected = lpl(v, z, noise, t, mask).mean()
        self.assertGreater(expected.item(), 0)
        kinds = ["mse", "mae", "pseudo_huber", "stepped", "t0"]
        if find_spec("pytorch_wavelets") and find_spec("pkg_resources"):
            kinds.append("wavelet")
        for kind in kinds:
            with self.subTest(kind=kind):
                cfg = TrainConfig(dtype="float32", loss_type=kind if kind != "t0" else "mse", t0_loss_target=kind == "t0")
                tr = trainer(cfg)
                tr.sd.noise_scheduler = schedule

                def run():
                    return SDTrainer.calculate_loss(tr, v, noise, noisy, t, batch, mask_multiplier=mask)

                base = run()
                tr.decoder_loss = lpl
                result = run()
                torch.testing.assert_close(result, base + expected)
                (g,) = torch.autograd.grad(result, v)
                self.assertEqual(g[:, :, 5, 5].count_nonzero(), 0)

    def test_setup_memory_metadata_and_release(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                vae = tiny_vae(arch, 4)
                sd = NS(vae=vae, get_base_model_version=lambda: arch)
                base = AnimaOptions(enabled=True, rs_memory=True, rs_norm=True, rs_replay=True, rs_lora=True,
                                    rs_reserve_mib=3072, fold_mode="route")
                meta = {}
                obj = object.__new__(SDTrainer)
                obj.__dict__.update(sd=sd, model_config=NS(arch=arch), decoder_loss_config=OPTS, training_seed=9,
                                    device_torch="cpu", accelerator=NS(unwrap_model=lambda m: m),
                                    anima_options=base, raw_process_config={}, trigger_word=None,
                                    job=NS(name="test"), add_meta=meta.update, get_training_info=lambda: {})
                with patch("extensions_built_in.sd_trainer.SDTrainer.print_acc"):
                    obj._setup_decoder_loss()
                self.assertIsInstance(obj.decoder_loss, DecoderLoss)
                self.assertIs(obj.sd.vae, vae)
                self.assertIs(obj.sd.anima_options, obj.anima_options)
                self.assertEqual(obj.anima_options, replace(base, rs_reserve_mib=3072 + OPTS.workspace_mib(arch)))
                BaseSDTrainProcess.update_training_metadata(obj)
                self.assertEqual(float(meta["ss_decoder_loss_weight"]), 1)
                obj.done_hook()
                self.assertIsNone(obj.decoder_loss)
                meta.clear()
                obj.decoder_loss_config = DecoderLossConfig()
                BaseSDTrainProcess.update_training_metadata(obj)
                self.assertNotIn("ss_decoder_loss_weight", meta)

    def test_once_on_final_prediction_after_reduction_before_batch_weight(self):
        torch.manual_seed(43)
        z, noise = [torch.randn(2, 4, 12, 14) for _ in range(2)]
        v, a, b = [torch.randn_like(z, requires_grad=True) for _ in range(3)]
        t = torch.tensor([400., 800.])
        mask = torch.ones_like(z[:, :1])
        mask[:, :, 5, 5] = 0
        batch = NS(get_is_reg_list=lambda: [False] * 2, latents=z, loss_multiplier_list=[.7, 1.5], mask_tensor=None)
        lpl = decoder()
        opt = replace(OPT, passes=3)
        tr = trainer()

        def run(**kw):
            aux = LoopSupervision()
            aux.bind(opt, torch.tensor([True, False]))
            aux.predictions = [a, b]
            # Match the outer timing scope used by train_single_accumulation.
            with tr.timer("calculate_loss"):
                return SDTrainer.calculate_loss(tr, v, noise, noise, t, batch, mask_multiplier=mask,
                                                loop_supervision=aux, **kw)

        baseline = run()
        term = lpl(v, z, noise, t, mask)
        self.assertGreater(term[0].item(), 0)
        expected = baseline + (term * torch.tensor(batch.loss_multiplier_list)).mean()
        tr.decoder_loss = Mock(wraps=lpl)
        actual = run()
        tr.decoder_loss.assert_called_once()
        self.assertEqual(len(tr.timer.timers["calculate_loss"]), 2)
        self.assertEqual(len(tr.timer.timers["decoder_loss"]), 1)
        self.assertFalse(tr.timer.active_timers)
        self.assertAlmostEqual(tr.additional_logs["loss/lpl"], term.mean().item(), places=7)
        torch.testing.assert_close(actual, expected)
        got = torch.autograd.grad(actual, (v, a, b))
        torch.testing.assert_close(got, torch.autograd.grad(expected, (v, a, b)))
        for g in got:
            self.assertEqual(g[:, :, 5, 5].count_nonzero(), 0)
        tr.decoder_loss.reset_mock()
        run(prior_pred=noise)
        tr.decoder_loss.assert_not_called()

    def test_single_item_and_paired_captions_match_individual_images(self):
        torch.manual_seed(14)
        z, noise = [torch.randn(2, 4, 10, 10) for _ in range(2)]
        v = torch.randn_like(z, requires_grad=True)
        tr = trainer(lpl=decoder())
        batch = NS(get_is_reg_list=lambda: [False] * 2, latents=z, loss_multiplier_list=[.2, 2.], mask_tensor=None)
        t = torch.tensor([500., 123.])
        mask = torch.ones_like(z[:, :1])
        mask[1, :, 1:3] = 0

        def run(p, n, times, m, index=0):
            return SDTrainer.calculate_loss(tr, p, n, n, times, batch, mask_multiplier=m, batch_index=index)

        joint = run(v, noise, t, mask)
        split = torch.stack([run(v[i:i+1], noise[i:i+1], t[i:i+1], mask[i:i+1], i) for i in range(2)]).mean()
        doubled = run(*(torch.cat((x, x)) for x in (v, noise, t, mask)))
        torch.testing.assert_close(joint, split)
        torch.testing.assert_close(joint, doubled)
        self.assertIs(batch.latents, z)
        self.assertEqual(batch.loss_multiplier_list, [.2, 2.])
        g = torch.autograd.grad(joint, v)[0]
        torch.testing.assert_close(g, torch.autograd.grad(split, v)[0])
        torch.testing.assert_close(g, torch.autograd.grad(doubled, v)[0])


if __name__ == "__main__":
    unittest.main()
