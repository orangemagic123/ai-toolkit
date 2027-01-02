"""Small, offline CPU models. No device discovery, pretrained weights or training jobs."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
from diffusers.models.transformers.transformer_cosmos import CosmosTransformer3DModel

from extensions_built_in.diffusion_models.anima import AnimaModel, AnimaPromptEmbeds, rs
from extensions_built_in.diffusion_models.anima.anima import AnimaTrainableModel
from extensions_built_in.diffusion_models.anima.rs import replay, routing
from extensions_built_in.diffusion_models.anima.training_loop import AnimaTrainingLoop
from extensions_built_in.diffusion_models.anima.token_folding import TokenFolding
from extensions_built_in.diffusion_models.joint_training import memory
from extensions_built_in.diffusion_models.joint_training.tokens import JointReduction
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from testing.test_anima_fold_loop_rs import simulated_memory
from testing.test_anima_loop_rs import cpu_qk, ordinary
from testing.test_anima_rs import enable
from testing.test_anima_topk_rs import make_network
from testing.test_joint_training import ALL, ARCHES, data, install, make
from testing.test_loop_supervision import OPT
from toolkit.config_modules import NetworkConfig, TrainConfig

ADAPTERS = ("lora", "lokr", "dora", "lokr_dora", "topk", "hybrid")


def cosmos(depth=28, dtype=torch.float32):
    return CosmosTransformer3DModel(num_attention_heads=2, attention_head_dim=16, num_layers=depth,
                                    mlp_ratio=2, text_embed_dim=16, adaln_lora_dim=16,
                                    extra_pos_embed_type=None, max_size=(1, 32, 32)).to(dtype).train().requires_grad_(False)


def anima_sd(model):
    return NS(trainable_model=NS(transformer=model), model=model, device_torch=model.device,
              noise_scheduler=NS(config=NS(num_train_timesteps=1000)), torch_dtype=model.dtype,
              anima_options=ALL, _condition_prompt_embeds=lambda t, dtype: t.to(dtype))


def anima_data():
    return (torch.randn(2, 16, 14, 10, requires_grad=True), torch.tensor([955., 125.]),
            torch.randn(2, 6, 16))


def read(sd, args, step, opt, *, collect=True, edit=False):
    loop = sd.training_loop = AnimaTrainingLoop(opt, seed=4)
    if opt.random_depth:
        loop.depth_rng = Mock()
        loop.depth_rng.randint.return_value = opt.passes
    aux = loop.new_supervision() if collect else None
    reduction = getattr(sd, "token_folding", None)
    with reduction.for_step(step) if reduction else nullcontext():
        if hasattr(sd, "get_noise_prediction"):
            y = sd.get_noise_prediction(*args, batch=NS() if edit else None, loop_supervision=aux)
        else:
            y = AnimaModel.get_noise_prediction(sd, *args, loop_supervision=aux)
    if opt.random_depth:
        loop.depth_rng.randint.assert_called_once_with(1, 4)
    return y, aux


def gradients(sd, args, step, opt, net, edit=False, lpl=None):
    y, aux = read(sd, args, step, opt, edit=edit)
    assert len(aux.predictions) == 1 and not aux.states
    assert y.shape == aux.predictions[0].shape == args[0].shape
    assert aux.mask.tolist() == [True, False]
    loss = aux.mix(y.float().square(), lambda v: v.float().square()).mean()
    if lpl is not None:
        mask = torch.ones_like(y[:, :1])
        mask[:, :, 0] = 0
        term = lpl(y, args[0].detach(), torch.zeros_like(y), args[1], mask)
        assert term is not None and (term > 0).all() and term.requires_grad
        loss = loss + term.mean()
    grads = torch.autograd.grad(loss, (args[0], *net.parameters()), allow_unused=True)
    assert any(g is not None and g.count_nonzero() for g in grads[1:])
    assert all(g is None or torch.isfinite(g).all() for g in grads)
    return (y.detach(), aux.predictions[0].detach(), *grads)


class ModelExits(unittest.TestCase):
    def check_exits(self, sd, args, first, last, *, step=2):
        # Re-running with a shorter Range gives the exact same intermediate
        # state, grids, real suffix and output head. Compare full image tensors.
        opts = replace(OPT, passes=3, first_block=first, last_block=last, strength=.73)
        y, aux = read(sd, args, step, opts)
        self.assertEqual(len(aux.predictions), 2)
        self.assertFalse(aux.states)
        self.assertEqual(y.shape, args[0].shape)
        refs = [read(sd, args, step, replace(opts, passes=p), collect=False)[0] for p in (1, 2, 3)]
        torch.testing.assert_close(y, refs[2])
        torch.testing.assert_close(y[1], refs[0][1])
        for i, out in enumerate(aux.predictions):
            self.assertEqual(out.shape, y.shape)
            torch.testing.assert_close(out[0], refs[i][0])
        loss = aux.mix(y.square(), torch.square)
        goal = torch.stack((.75 * refs[2][0].square() + .125 * (refs[0][0].square() + refs[1][0].square()),
                            refs[2][1].square()))
        torch.testing.assert_close(loss, goal)
        # Backward runs after three other predictions and module restoration.
        torch.testing.assert_close(torch.autograd.grad(loss.mean(), args[0]),
                                   torch.autograd.grad(goal.mean(), args[0]), atol=2e-6, rtol=3e-5)

    def test_cosmos_full_and_reduced_with_native_output_projection(self):
        torch.manual_seed(21)
        m = cosmos()
        sd, args = anima_sd(m), anima_data()
        self.check_exits(sd, args, 3, 27)
        self.assertFalse(m.gradient_checkpointing)
        m.enable_gradient_checkpointing()
        original, blocks = m._gradient_checkpointing_func, tuple(m.transformer_blocks)
        for grid, start, end, step in (("fold", 0, 6, 2), ("route", 6, 23, 2), ("route", 3, 3, 9)):
            with self.subTest(grid=grid, step=step):
                sd.token_folding = TokenFolding(m, replace(ALL, fold_mode=grid, fold_dense_tail=2), 10, print)
                self.check_exits(sd, args, start, end, step=step)
                self.assertIs(m._gradient_checkpointing_func, original)
                self.assertEqual(tuple(m.transformer_blocks), blocks)
        self.check_exits(anima_sd(cosmos(40)), args, 33, 35)

    def test_joint_full_and_reduced_with_native_output_projection(self):
        for arch in ARCHES:
            sd, args = make(arch, "base", depth=8), data(arch)
            self.check_exits(sd, args, 1, 7)
            sd.model.gradient_checkpointing = True
            for grid, start, end in (("fold", 0, 3), ("route", 2, 6)):
                with self.subTest(arch=arch, grid=grid):
                    sd.token_folding = JointReduction(replace(ALL, fold_mode=grid), 12, print, arch)
                    self.check_exits(sd, args, start, end)

    def test_cleanup_on_readout_failure_and_inactive_rows(self):
        m = cosmos(4)
        sd, args = anima_sd(m), anima_data()
        blocks = tuple(m.transformer_blocks)
        original = m.proj_out.forward
        with patch.object(m.proj_out, "forward", side_effect=[original(torch.ones(2, 35, 32)),
                                                               RuntimeError("aux readout failure")]):
            with self.assertRaisesRegex(RuntimeError, "aux readout failure"):
                read(sd, args, 1, OPT)
        self.assertEqual(tuple(m.transformer_blocks), blocks)
        self.assertFalse(m.gradient_checkpointing)
        y, aux = read(sd, (args[0], torch.ones(2), args[2]), 1, OPT)
        self.assertEqual(aux.count, 0)
        self.assertFalse(aux.predictions)
        self.assertEqual(y.shape, args[0].shape)

    def test_independent_switches_keep_primary_prediction_and_random_routes(self):
        for arch in ("anima", *ARCHES):
            with self.subTest(arch=arch):
                opts = replace(ALL, fold_mode="route", fold_dense_tail=1)
                if arch == "anima":
                    sd, args = anima_sd(cosmos()), anima_data()
                    sd.token_folding = TokenFolding(sd.model, opts, 10, print)
                else:
                    sd, args = make(arch, "base", depth=8), data(arch)
                    sd.token_folding = JointReduction(opts, 10, print, arch)
                for mode in ("range", "layer"):
                    opt = replace(OPT, mode=mode, first_block=0, last_block=3, passes=2)
                    results = {}
                    for inject in (False, True):
                        for deep in (False, True):
                            case = replace(opt, input_injection=inject, deep_supervision=deep)
                            out, aux = read(sd, args, 2, case)
                            self.assertEqual(aux is not None, deep)
                            if deep:
                                self.assertEqual(len(aux.predictions), 1)
                                torch.testing.assert_close(out, results[inject])
                            results[inject] = out.detach()
                    torch.testing.assert_close(results[False][1], results[True][1])
                    self.assertFalse(torch.equal(results[False][0], results[True][0]))

    def test_compiled_suffix_is_independent_of_the_number_of_exits(self):
        # Capture CPU graphs only. Loop control and state collection belong
        # outside the compiled transformer block, including on replay.
        self.addCleanup(torch._dynamo.reset)
        for arch in ("anima", *ARCHES):
            with self.subTest(arch=arch):
                torch._dynamo.reset()
                if arch == "anima":
                    sd, args = anima_sd(cosmos(4)), anima_data()
                    sd.model.enable_gradient_checkpointing()
                    blocks = sd.model.transformer_blocks
                else:
                    sd, args = make(arch, "topk", depth=4), data(arch)
                    install(sd)
                    blocks = sd.model.blocks if arch == "krea2" else sd.model.layers
                def run(depth):
                    y, aux = read(sd, args, 0, replace(OPT, passes=depth))
                    self.assertEqual(len(aux.predictions), depth - 1)
                    loss = aux.mix(y.square(), torch.square).mean()
                    return y.detach(), loss.detach(), torch.autograd.grad(loss, args[0])[0]
                refs = [run(depth) for depth in (2, 4)]
                graphs = []
                def capture(graph, inputs):
                    graphs.append(graph)
                    return graph.forward
                blocks[3] = torch.compile(blocks[3], fullgraph=True, backend=capture)
                torch.testing.assert_close(run(2), refs[0])
                first = len(graphs)
                self.assertGreater(first, 0)
                torch.testing.assert_close(run(4), refs[1])
                self.assertEqual(len(graphs), first)


class AdapterExits(unittest.TestCase):
    def decoder_for(self, arch):
        return None

    def test_trainer_update_with_cached_embeddings_and_watermark(self):
        for arch in ("anima", *ARCHES):
            with self.subTest(arch=arch):
                if arch == "anima":
                    model = cosmos()
                    with patch("testing.test_anima_topk_rs.model", return_value=model):
                        sd = make_network(hybrid=True, depth=28)
                    model.enable_gradient_checkpointing()
                    sd.model = AnimaTrainableModel(model.float(), NS(config=NS(min_sequence_length=6)))
                    sd.print_and_status_update = lambda _: None
                    x, times, features = anima_data()
                    ids = torch.ones(2, 6, dtype=torch.long)
                    text = AnimaPromptEmbeds(features, ids, ids, ids, conditioned=features)
                else:
                    sd = make(arch, "hybrid", depth=4)
                    x, times, text = data(arch)
                sd.configure_training_loop(vars(replace(OPT, passes=3)))
                sd.vae, sd.text_encoder = NS(dtype=sd.vae_torch_dtype), []
                sd.noise_scheduler = NS(config=NS(num_train_timesteps=1000), scale_model_input=lambda x, t: x,
                                        get_weights_for_timesteps=lambda t, **kw: torch.ones_like(t))
                install(sd, replace(ALL, cache_conditioning=True, fold_mode="route", fold_dense_tail=1))
                mask = torch.ones_like(x[:, :1])
                mask[:, :, 0] = 0
                noise = torch.randn_like(x)
                batch = NS(latents=torch.randn_like(x), prompt_embeds=text, unconditional_latents=None,
                           control_tensor=None, clip_image_tensor=None, clip_image_embeds=None, mask_tensor=None,
                           get_is_reg_list=lambda: [False, False], get_network_weight_list=lambda: [1., 1.],
                           loss_multiplier_list=[1., 1.], get_watermark_loss_mask=lambda _: mask,
                           file_items=[NS(is_reg=False, prior_reg=False) for _ in range(2)])
                params = list(sd.network.parameters())
                saved = [p.detach().clone() for p in params]
                trainer = NS(sd=sd, adapter=None, assistant_adapter=None, embedding=None, adapter_config=None,
                             decorator=None, do_guided_loss=False, do_prior_prediction=False, dfe=None,
                             network=sd.network, device_torch="cpu", timer=Mock(return_value=nullcontext()),
                             train_config=TrainConfig(dtype="float32", timestep_type="weighted"),
                             decoder_loss=self.decoder_for(arch), additional_logs={},
                             process_general_training_batch=lambda _: (x, noise, times, ["a", "b"], None),
                             is_caching_text_embeddings=True, optimizer=torch.optim.SGD(params, lr=.01),
                             accelerator=NS(backward=lambda loss: loss.backward()))
                for name in ("preprocess_batch", "before_unet_predict", "after_unet_predict",
                             "predict_noise", "_backward"):
                    setattr(trainer, name, getattr(SDTrainer, name).__get__(trainer))
                losses = []
                def loss_fn(**kw):
                    aux = kw["loop_supervision"]
                    self.assertEqual(len(aux.predictions), 2)
                    self.assertTrue(all(p.requires_grad for p in aux.predictions))
                    torch.testing.assert_close(kw["mask_multiplier"], mask)
                    plain = SDTrainer.calculate_loss(trainer, **{**kw, "loop_supervision": None})
                    value = SDTrainer.calculate_loss(trainer, **kw)
                    losses.append((plain.item(), value.item()))
                    return value
                trainer.calculate_loss = loss_fn
                with sd.token_folding.for_step(3):
                    result = SDTrainer.train_single_accumulation(trainer, batch)
                self.assertEqual(len(losses), 1)
                self.assertNotEqual(*losses[0])
                self.assertEqual(result.item(), losses[0][1])
                if trainer.decoder_loss is not None:
                    self.assertGreater(trainer.additional_logs["loss/lpl"], 0)
                self.assertEqual(sd.training_loop.seen, 2)
                self.assertIn("supervised_batches=1 auxiliary_exits=2", sd.training_loop.report())
                trainer.optimizer.step()
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(saved, params)))

    def test_joint_adapter_matrix_with_live_image_references(self):
        for arch in ARCHES:
            lpl = self.decoder_for(arch)
            for kind in ADAPTERS:
                with self.subTest(arch=arch, kind=kind):
                    target = "all_linear" if lpl is not None and kind == "topk" else "cross_v"
                    sd, args = make(arch, kind, depth=8, target=target), data(arch)
                    sd.is_edit = sd.kv_cache = True
                    refs = [[torch.randn(4, 2, 4)], []]
                    sd._batch_ref_latents_from_batch = sd._batch_ref_latents = lambda *a, **kw: refs
                    opts = replace(ALL, fold_mode="fold", fold_dense_tail=1)
                    install(sd, opts, percent=75)
                    raw = tuple(sd.model.state_dict()), tuple(sd.network.state_dict())
                    for grid, mode in (("fold", "range"), ("route", "layer"), ("route", "range"), ("fold", "layer")):
                        sd.token_folding.mode = grid
                        opt = replace(OPT, first_block=0, last_block=4, mode=mode,
                                      random_depth=True, backprop_passes=2)
                        sd.token_folding.direct = True
                        ref = gradients(sd, args, 2, opt, sd.network, edit=True, lpl=lpl)
                        sd.token_folding.direct = False
                        calls = []
                        def plan(x, slots, groups, percent, bounded):
                            self.assertEqual(tuple(map(len, groups[5:])), (2, 2, 2))
                            self.assertEqual(sum(map(len, groups)), 26)
                            self.assertGreater(routing.loop_state_bytes(slots, *x.shape), 0)
                            return set(), set(range(26))
                        def selective(fn, a):
                            calls.append(fn)
                            return memory.joint_checkpointed(fn, *a)
                        sd.joint_memory = NS(plan=plan, replay=selective)
                        sd.model._joint_flash = True  # packed path with CPU SDPA
                        actual = gradients(sd, args, 2, opt, sd.network, edit=True, lpl=lpl)
                        self.assertTrue(calls)
                        torch.testing.assert_close(actual, ref, atol=5e-5, rtol=5e-5)
                    self.assertEqual(raw, (tuple(sd.model.state_dict()), tuple(sd.network.state_dict())))

    def test_anima_adapter_matrix_with_rs_dispatch(self):
        for kind in ADAPTERS:
            with self.subTest(kind=kind):
                self.check_anima(kind)

    def check_anima(self, kind):
        torch.manual_seed(220)
        lpl = self.decoder_for("anima")
        m = cosmos(dtype=torch.bfloat16)
        config = None if kind in ("topk", "hybrid") else NetworkConfig(
            type="lokr" if kind.startswith("lokr") else "lora", use_dora="dora" in kind,
            lokr_full_rank=True, lokr_factor=4, linear=4, linear_alpha=3)
        target = "all_linear" if lpl is not None and kind == "topk" else "cross_v"
        with patch("testing.test_anima_topk_rs.model", return_value=m):
            net = make_network(kind == "hybrid", target, cfg=config, depth=28).network
        sd, args = anima_sd(m), anima_data()
        m.gradient_checkpointing = True
        m._gradient_checkpointing_func = ordinary
        enable(m, net, fuse_qkv=True, fast_lokr=True)
        opts = replace(ALL, fold_mode="fold", fold_dense_tail=2)
        f = sd.token_folding = TokenFolding(m, opts, 10, print)
        raw = tuple(m.state_dict()), tuple(net.state_dict())
        cases = [("range", "fold", 0, 5), ("layer", "route", 19, 23),
                 ("range", "route", 0, 5), ("layer", "fold", 19, 23)]
        refs = []
        f.direct = True
        for mode, grid, start, end in cases:
            f.mode = grid
            opt = replace(OPT, mode=mode, first_block=start, last_block=end, random_depth=True, backprop_passes=2)
            refs.append((opt, gradients(sd, args, 2, opt, net, lpl=lpl)))
        f.direct = False
        train = NS(gradient_checkpointing=True, gradient_accumulation_steps=1)
        model = NS(compile=True, block_compile=True, compile_dynamic=True)
        logs = []
        selective = Mock(disabled=False, side_effect=lambda fn, a: replay._checkpointed(fn, *a))
        with patch.object(rs, "_unsupported", return_value=None), patch.dict(
                "sys.modules", {rs.__name__ + ".norm": NS(preflight=lambda *_: cpu_qk)}), patch.object(
                replay, "SelectiveReplay", return_value=selective):
            plan = rs.install_rs(m, net, train, opts, "flash", torch.device("cpu"), None, logs.append, model=model)
        self.assertIs(plan.replay, selective)
        plan.warmed = True
        for (_, grid, _, _), (opt, expected) in zip(cases, refs):
            f.mode = grid
            selective.reset_mock()
            with simulated_memory(plan, 5450):
                actual = gradients(sd, args, 2, opt, net, lpl=lpl)
            self.assertTrue(plan.bypass or plan.cached, logs)
            self.assertTrue(plan.bypass.isdisjoint(plan.cached))
            self.assertEqual(selective.call_count, len(plan.cached))
            self.assertIn("loop_extra=", logs[-1])
            self.assertIn("forward_only=", logs[-1])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(any("cache_self=0," not in line for line in logs if "loop_extra=" in line), logs)
        self.assertEqual(raw, (tuple(m.state_dict()), tuple(net.state_dict())))


class DecoderAdapterExits(AdapterExits):
    """Run the same checkpoint/replay matrix with LPL active on looped AND plain rows."""
    def decoder_for(self, arch):
        from testing.test_decoder_loss import decoder, OPTS
        with torch.random.fork_rng(devices=[]):
            return decoder(arch, 16 if arch == "anima" else 4, replace(OPTS, sigma_max=1))


if __name__ == "__main__":
    unittest.main()
