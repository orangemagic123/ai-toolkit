"""CPU integration tests. Set COMFYUI_PYTHON to also run the portable ComfyUI loader."""
import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from diffusers.loaders.lora_pipeline import AnimaLoraLoaderMixin
from safetensors.torch import load_file

from extensions_built_in.diffusion_models.anima import AnimaModel
from extensions_built_in.diffusion_models.anima.anima import AnimaTrainableModel, CosmosTransformer3DModel
from scripts.convert_lora_to_peft_format import convert_to_peft
from toolkit.config_modules import NetworkConfig, TrainConfig
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.lycoris_special import LycorisSpecialNetwork
from toolkit.util.layer_filter import layer_groups
from toolkit.util.training_state import load_training_state, restore_training_parameters, save_training_state


QUERY = "diffusion_model.blocks.0.self_attn.q_proj"
ONLY_QUERY = {"only_if_contains": ["attn1.to_q"]}


def cosmos(layers=1):
    torch.manual_seed(101)
    return CosmosTransformer3DModel(
        num_attention_heads=1, attention_head_dim=32, num_layers=layers,
        text_embed_dim=16, adaln_lora_dim=4, extra_pos_embed_type=None,
    ).requires_grad_(False)


def anima(layers=1, **kwargs):
    # Use the trainer's real wrapper and converters without loading a VAE or text encoders.
    base = AnimaModel.__new__(AnimaModel)
    base.use_old_lokr_format = False
    base.train_text_conditioner = False
    model = AnimaTrainableModel(cosmos(layers), None)
    cfg = NetworkConfig(**kwargs)
    cls = LycorisSpecialNetwork if cfg.type == "lycoris" else LoRASpecialNetwork
    log = io.StringIO()
    with redirect_stdout(log):
        net = cls(
            None, model, train_text_encoder=False, is_transformer=True, base_model=base,
            target_lin_modules=["CosmosTransformer3DModel"], network_config=cfg, network_type=cfg.type,
            transformer_only=cfg.transformer_only, lora_dim=cfg.linear, alpha=cfg.linear_alpha,
            conv_lora_dim=cfg.conv, conv_alpha=cfg.conv_alpha, **cfg.network_kwargs,
        )
        net.apply_to(None, model, False, True)
        net._update_torch_multiplier()
        net.is_active = True
    return base, net, log.getvalue()


def projection(**kwargs):
    return anima(network_kwargs=ONLY_QUERY, **kwargs)


def randomize(module):
    with torch.no_grad():
        module.lora_up.weight.normal_(std=0.03)


class PeftAlphaTests(unittest.TestCase):
    def test_anima_forward_backward_export_resume_and_merge(self):
        base, net, log = projection(linear=128, linear_alpha=64)
        self.assertIn("128R / 64A (scale=0.5)", log)
        self.assertTrue(net.peft_format)
        module, = net.unet_loras
        self.assertEqual((module.alpha.item(), module.scale, module._runtime_scale.item()), (64, .5, .5))
        randomize(module)
        x = torch.randn(3, 2, 32)
        layer = module.org_module[0]
        delta = module.lora_up.weight @ module.lora_down.weight
        expected = module.org_forward(x) + .5 * (x @ delta.T)
        actual = layer(x)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        grad = torch.autograd.grad(expected.sum(), module.lora_up.weight)[0]
        torch.testing.assert_close(module.lora_up.weight.grad, grad)

        sd = net.get_state_dict(dtype=torch.float32)
        self.assertEqual(set(sd), {QUERY + s for s in (".alpha", ".lora_A.weight", ".lora_B.weight")})
        self.assertEqual(sd[QUERY + ".alpha"].shape, ())
        self.assertEqual(sd[QUERY + ".alpha"].item(), 64)
        self.assertIn("transformer.transformer.transformer_blocks.0.attn1.to_q.alpha",
                      base.convert_lora_weights_before_load(sd))
        other_base, loaded, _ = projection(linear=128, linear_alpha=128)
        self.assertIsNone(loaded.load_weights(sd))
        restored, = loaded.unet_loras
        self.assertEqual((restored.alpha.item(), restored.scale, restored._runtime_scale.item()), (64, .5, .5))
        torch.testing.assert_close(restored(x), expected)
        loaded.merge_in()
        torch.testing.assert_close(restored.org_module[0](x), expected)
        loaded.merge_out()
        torch.testing.assert_close(restored(x), expected)

    def test_defaults_explicit_alias_and_old_checkpoint(self):
        for options, alpha in [({}, 128), ({"linear_alpha": 128}, 128), ({"alpha": 1}, 1),
                               ({"alpha": 9, "linear_alpha": 64}, 64), ({"linear_alpha": 0}, 0)]:
            with self.subTest(options=options):
                base, net, _ = projection(linear=128, **options)
                self.assertEqual(net.unet_loras[0].scale, alpha / 128)
                sd = net.get_state_dict()
                self.assertEqual(QUERY + ".alpha" in sd, alpha != 128)
        for dora in (False, True):
            base, original, _ = projection(linear=128, use_dora=dora)
            old = original.get_state_dict()
            self.assertNotIn(QUERY + ".alpha", old)
            target_base, target, _ = projection(linear=128, linear_alpha=64, use_dora=dora)
            target.load_weights(old)
            m = target.unet_loras[0]
            self.assertEqual((m.alpha.item(), m.scale, m._runtime_scale.item()), (128, 1, 1))
            self.assertEqual(set(target.get_state_dict()), set(old))
        self.assertEqual(TrainConfig(attention_backend=None).attention_backend, "native")

    def test_bare_cosmos_accepts_wrapped_checkpoint(self):
        base, net, _ = projection(linear=8, linear_alpha=4)
        model = cosmos()
        bare = LoRASpecialNetwork(
            None, model, train_text_encoder=False, is_transformer=True, base_model=base,
            target_lin_modules=["CosmosTransformer3DModel"], lora_dim=8, **ONLY_QUERY,
        )
        bare.apply_to(None, model, False, True)
        self.assertIsNone(bare.load_weights(net.get_state_dict()))
        self.assertEqual(bare.unet_loras[0].scale, .5)
        self.assertEqual(set(bare.get_state_dict()), set(net.get_state_dict()))

    def test_factorized_lokr_and_legacy_flux_conversion(self):
        options = dict(type="lokr", lokr_full_rank=False, lokr_factor=2, linear=2, network_kwargs=ONLY_QUERY)
        base, src, _ = anima(linear_alpha=1, **options)
        target_base, dst, _ = anima(**options)
        self.assertIsNone(dst.load_weights(src.get_state_dict()))
        self.assertEqual(dst.unet_loras[0].scale, .5)
        prefix = "lora_transformer_single_transformer_blocks_0_attn_to_k"
        converted = convert_to_peft({
            prefix + ".alpha": torch.tensor(1.),
            prefix + ".lora_down.weight": torch.ones(2, 4),
            prefix + ".lora_up.weight": torch.ones(4, 2),
        })
        prefix = "transformer.single_transformer_blocks.0.attn.to_k"
        self.assertEqual(converted[prefix + ".lora_A.weight"].mean().item(), 1.)
        self.assertEqual(converted[prefix + ".lora_B.weight"].mean().item(), .5)

    def test_conv_fractional_alpha_and_partial_load(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Conv2d(3, 4, 3))
        def make(peft, **kwargs):
            cfg = NetworkConfig(linear=8, conv=4, **kwargs)
            net = LoRASpecialNetwork(
                None, model, train_text_encoder=False, peft_format=peft, target_lin_modules=["Sequential"],
                target_conv_modules=[], lora_dim=8, conv_lora_dim=4, network_config=cfg,
                alpha=cfg.linear_alpha, conv_alpha=cfg.conv_alpha,
            )
            net.apply_to(None, model, False, True)
            return net
        self.assertEqual(make(False).unet_loras[0].scale, 1 / 8)
        src = make(True, conv_alpha=1.234375)
        sd = src.get_state_dict(dtype=torch.float16)
        self.assertNotIn("unet.0.alpha", sd)
        self.assertEqual(sd["unet.1.alpha"].dtype, torch.float32)
        dst = make(True, linear_alpha=2)
        dst.load_weights({k: v for k, v in sd.items() if k.startswith("unet.1.")})
        self.assertEqual([m.scale for m in dst.unet_loras], [.25, 1.234375 / 4])
        dst.load_weights(sd)
        self.assertEqual(dst.unet_loras[0].scale, 1)

    def test_per_module_block_and_rank_expansion(self):
        base, net, _ = anima(layers=2, linear=4, network_kwargs={
            **ONLY_QUERY, "block_dims": [4, 8], "block_alphas": [2, 8],
        })
        sd = net.get_state_dict(dtype=torch.float32)
        self.assertEqual(sd[QUERY + ".alpha"].item(), 2)
        self.assertEqual(sum(k.endswith(".alpha") for k in sd), 1)
        dims = {m.lora_name: 8 for m in net.unet_loras}
        other_base, dst, _ = anima(layers=2, network_kwargs={
            "modules_dim": dims, "modules_alpha": {net.unet_loras[1].lora_name: 3},
        })
        self.assertEqual([m.scale for m in dst.unet_loras], [1, 3 / 8])
        dst.load_weights(sd)
        self.assertEqual([m.scale for m in dst.unet_loras], [.5, 1])

    def test_dora_nora_and_paired_training_state(self):
        for dora in (False, True):
            for nora in ("off", "init", "continuous"):
                with self.subTest(dora=dora, nora=nora), tempfile.TemporaryDirectory() as tmp:
                    base, net, _ = projection(linear=8, linear_alpha=4, use_dora=dora, nora=nora)
                    m = net.unet_loras[0]
                    randomize(m)
                    x = torch.randn(2, 3, 32)
                    expected = m(x)
                    path = str(Path(tmp) / "adapter.safetensors")
                    net.save_weights(path, dtype=torch.float32)
                    sd = load_file(path)
                    self.assertEqual(sd[QUERY + ".alpha"].item(), 4)
                    self.assertEqual(QUERY + ".dora_scale" in sd, dora)
                    torch.testing.assert_close(sd[QUERY + ".lora_A.weight"], m._get_lora_down_weight())
                    opt = torch.optim.AdamW(net.parameters())
                    save_training_state(path, opt, None, None, None, {"step": 5})
                    new_base, target, _ = projection(linear=8, use_dora=dora, nora=nora)
                    self.assertIsNone(target.load_weights(path))
                    loaded = target.unet_loras[0]
                    self.assertEqual(loaded.scale, .5)
                    torch.testing.assert_close(loaded(x), expected)
                    restore_training_parameters(load_training_state(path), torch.optim.AdamW(target.parameters()))
                    torch.testing.assert_close(loaded.lora_down.weight, m.lora_down.weight, atol=0, rtol=0)
                    torch.testing.assert_close(loaded(x), expected)
                    if dora:
                        target.merge_in()
                        self.assertFalse(target.is_merged_in)
                    else:
                        target.merge_in()
                        torch.testing.assert_close(loaded.org_module[0](x), expected)

    def test_diffusers_inference_copy(self):
        for dora in (False, True):
            with self.subTest(dora=dora):
                base, net, _ = projection(linear=8, linear_alpha=4, use_dora=dora)
                m = net.unet_loras[0]
                randomize(m)
                x = torch.randn(2, 3, 32)
                sd = net.get_state_dict(dtype=torch.float32)
                pipe = AnimaLoraLoaderMixin()
                pipe.transformer = cosmos()
                pipe.hf_device_map = None
                pipe.components = {"transformer": pipe.transformer}
                converted = convert_to_peft(sd)
                self.assertIn(QUERY + ".alpha", sd)
                self.assertNotIn(QUERY + ".alpha", converted)
                pipe.load_lora_weights(converted, adapter_name="test")
                torch.testing.assert_close(pipe.transformer.transformer_blocks[0].attn1.to_q(x), m(x))

    @unittest.skipUnless(os.getenv("COMFYUI_PYTHON"), "Set COMFYUI_PYTHON to the ComfyUI interpreter")
    def test_comfyui_real_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            for alpha in (64, 128):
                base, net, _ = projection(linear=128, linear_alpha=alpha)
                randomize(net.unet_loras[0])
                net.save_weights(str(Path(tmp) / f"{alpha}.safetensors"), dtype=torch.float32)
            subprocess.run([os.environ["COMFYUI_PYTHON"], "-B", "-c", """
from comfy.cli_args import args
args.cpu = True
import torch, comfy.lora, sys
from comfy.weight_adapter.lora import LoRAAdapter
from safetensors.torch import load_file
from pathlib import Path
key = sys.argv[2]
for alpha in (64, 128):
    sd = load_file(str(Path(sys.argv[1]) / f"{alpha}.safetensors"))
    adapter = comfy.lora.load_lora(sd, {key: "q.weight"})["q.weight"]
    assert isinstance(adapter, LoRAAdapter)
    delta = sd[key + ".lora_B.weight"] @ sd[key + ".lora_A.weight"]
    result = adapter.calculate_weight(torch.zeros_like(delta), "q.weight", 1, 1, None, lambda x: x)
    torch.testing.assert_close(result, delta * (alpha / 128))
""", tmp, QUERY], check=True)


class LayerExclusionTests(unittest.TestCase):
    def test_real_diffusers_block_names(self):
        from diffusers import (
            FluxTransformer2DModel, Lumina2Transformer2DModel, QwenImageTransformer2DModel,
            SD3Transformer2DModel, UNet2DConditionModel, WanTransformer3DModel, ZImageTransformer2DModel,
        )

        common = dict(num_layers=1, num_attention_heads=1, attention_head_dim=32)
        flux = FluxTransformer2DModel(**common, num_single_layers=1, joint_attention_dim=32,
                                     pooled_projection_dim=32, axes_dims_rope=(8, 12, 12))
        sd3 = SD3Transformer2DModel(**common, dual_attention_layers=(0,), joint_attention_dim=32,
                                   caption_projection_dim=32, pooled_projection_dim=32, pos_embed_max_size=8)
        qwen = QwenImageTransformer2DModel(**common, joint_attention_dim=32, axes_dims_rope=(8, 12, 12))
        wan = WanTransformer3DModel(**common, text_dim=32, freq_dim=32, ffn_dim=64)
        lumina = Lumina2Transformer2DModel(hidden_size=32, num_layers=1, num_refiner_layers=1,
                                          num_attention_heads=1, num_kv_heads=1, axes_dim_rope=(8, 12, 12))
        zimage = ZImageTransformer2DModel(dim=32, n_layers=1, n_refiner_layers=1, n_heads=1, n_kv_heads=1,
                                         axes_dims=[8, 12, 12], cap_feat_dim=16)
        unet = UNet2DConditionModel(
            block_out_channels=(32,), layers_per_block=1, cross_attention_dim=32,
            down_block_types=("CrossAttnDownBlock2D",), up_block_types=("CrossAttnUpBlock2D",),
        )
        joint = {
            "transformer_blocks.0.attn.to_q": "self_attn",
            "transformer_blocks.0.attn.add_k_proj": "cross_attn",
            "transformer_blocks.0.attn.add_v_proj": "cross_attn",
        }
        for model, expected in [
            (flux, {**joint, "transformer_blocks.0.attn.to_add_out": "cross_attn",
                    "transformer_blocks.0.norm1_context.linear": "adaln",
                    "transformer_blocks.0.ff_context.net.2": "mlp", "single_transformer_blocks.0.norm.linear": "adaln",
                    "single_transformer_blocks.0.proj_mlp": "mlp", "single_transformer_blocks.0.proj_out": None,
                    "proj_out": "io_embedders"}),
            (sd3, {**joint, "transformer_blocks.0.attn2.to_q": "self_attn",
                   "transformer_blocks.0.norm1.linear": "adaln", "pos_embed.proj": "io_embedders"}),
            (qwen, {**joint, "transformer_blocks.0.img_mod.1": "adaln", "transformer_blocks.0.txt_mod.1": "adaln",
                    "transformer_blocks.0.txt_mlp.net.2": "mlp", "txt_in": "io_embedders"}),
            (wan, {"blocks.0.attn1.to_k": "self_attn", "blocks.0.attn2.to_v": "cross_attn",
                   "blocks.0.ffn.net.2": "mlp", "condition_embedder.time_proj": "adaln io_embedders"}),
            (lumina, {"layers.0.norm1.linear": "adaln", "layers.0.attn.to_q": "self_attn",
                      "norm_out.linear_2": "io_embedders"}),
            (zimage, {"layers.0.adaLN_modulation.0": "adaln", "layers.0.feed_forward.w1": "mlp",
                      "layers.0.attention.to_q": "self_attn", "t_embedder.mlp.0": "io_embedders"}),
            (unet, {"conv_in": "io_embedders", "conv_out": "io_embedders",
                    "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q": "self_attn",
                    "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k": "cross_attn",
                    "down_blocks.0.attentions.0.transformer_blocks.0.ff.net.2": "mlp"}),
        ]:
            for path, groups in expected.items():
                with self.subTest(model=type(model).__name__, path=path):
                    self.assertIsInstance(model.get_submodule(path), (torch.nn.Linear, torch.nn.Conv2d))
                    self.assertEqual(layer_groups(path, sd3=model is sd3, lumina2=model is lumina),
                                     set(groups.split()) if groups else set())

    def test_anima_28_blocks(self):
        base, net, log = anima(layers=28, network_kwargs={"exclude_layer_groups": ["adaln"]})
        self.assertIn("excluded 168 modules, 280 modules remaining", log)
        self.assertEqual(len(net.unet_loras), 280)
        names = [m.lora_name.replace("$$", ".") for m in net.unet_loras]
        for i in range(28):
            block = [n for n in names if f".transformer_blocks.{i}." in n]
            self.assertEqual([sum(role in n for n in block) for role in (".attn1.", ".attn2.", ".ff.")], [4, 4, 2])
        self.assertFalse(any("adaln_modulation" in key for key in net.get_state_dict()))

    def test_individual_groups_and_aliases(self):
        for group, count, absent in [
            ("adaln", 14, ("adaln_modulation",)), ("self_attn", 18, (".self_attn.",)),
            ("cross_attn", 18, (".cross_attn.",)), ("mlp", 20, (".mlp.",)),
            ("io_embedders", 16, ("x_embedder", "t_embedder", "final_layer")),
        ]:
            with self.subTest(group=group):
                base, net, _ = anima(transformer_only=False, network_kwargs={"exclude_layer_groups": [group]})
                self.assertEqual(len(net.unet_loras), count)
                self.assertFalse(any(word in key for key in net.get_state_dict() for word in absent))
        for custom, count in [(["adaln"], 14), (["adaln", "embedder", "final_layer"], 10),
                              (["attn1.to_q", "cross_attn.k_proj"], 20)]:
            base, net, _ = anima(transformer_only=False, network_kwargs={"ignore_if_contains": custom})
            self.assertEqual(len(net.unet_loras), count)
        with self.assertRaisesRegex(ValueError, "Unknown exclude_layer_groups"):
            anima(network_kwargs={"exclude_layer_groups": ["typo"]})

    def test_other_adapter_types(self):
        for kind, dora in [("lora", True), ("lokr", False), ("lokr", True), ("lycoris", False)]:
            with self.subTest(kind=kind, dora=dora):
                base, net, _ = anima(type=kind, use_dora=dora, network_kwargs={
                    "exclude_layer_groups": ["adaln", "mlp"], "ignore_if_contains": ["cross_attn.k_proj"],
                })
                self.assertEqual(len(net.unet_loras), 7)
                sd = net.get_state_dict(dtype=torch.float32)
                self.assertEqual(QUERY + ".alpha" in sd, kind == "lokr")
                self.assertIsNone(net.load_weights(sd))

    def test_wan_custom_alias_and_alpha(self):
        from toolkit.models.wan21.wan21 import Wan21
        from toolkit.util.layer_filter import LayerFilter
        wan = Wan21.__new__(Wan21)
        custom = LayerFilter([], ["cross_attn.k_img"], wan)
        name = "transformer.blocks.0.attn2.add_k_proj"
        self.assertTrue(custom.excludes(name))
        sd = {name + ".alpha": torch.tensor(2.)}
        saved = wan.convert_lora_weights_before_save(sd)
        self.assertIn("diffusion_model.blocks.0.cross_attn.k_img.alpha", saved)
        self.assertEqual(wan.convert_lora_weights_before_load(saved), sd)
