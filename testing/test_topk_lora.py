"""Offline CPU checks for token routing, Anima targets, schedules and save/resume."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from safetensors import safe_open
from torch import nn
from torch.utils.checkpoint import checkpoint

from toolkit.config_modules import NetworkConfig, ModelConfig
from toolkit.lora_special import LoRASpecialNetwork, TopKLoRAModule
from toolkit.models.lokr import LokrModule
from toolkit.inference_lora import InferenceLoRA, LoRAStack
from toolkit.topk_lora import TopKConfig, topk_features, unpack_adapter, validate_training
from extensions_built_in.diffusion_models.anima import AnimaModel


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        for attr in ("attn1", "attn2"):
            layer = nn.Module()
            layer.to_q = nn.Linear(16, 16, bias=False)
            layer.to_k = nn.Linear(16, 16, bias=False)
            layer.to_v = nn.Linear(16, 16, bias=True)
            layer.to_out = nn.Sequential(nn.Linear(16, 16))
            setattr(self, attr, layer)
        self.ff = nn.Module()
        self.ff.net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
        self.norm1 = nn.Module()
        self.norm1.linear_1 = nn.Linear(16, 16)

    def forward(self, x):
        for attn in (self.attn1, self.attn2):
            x = x + attn.to_out(attn.to_k(x) + attn.to_v(x) + attn.to_q(x)) / 3
        return x + self.ff.net(self.norm1.linear_1(x))


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([Block(), Block()])

    def forward(self, x):
        for block in self.transformer_blocks:
            x = block(x)
        return x


def holder():
    sd = AnimaModel("cpu", ModelConfig(arch="anima", name_or_path="offline"), dtype="fp32")
    sd.model = nn.Module()
    sd.model.transformer = TinyTransformer().requires_grad_(False)
    return sd


def network(sd, mode="topklora", target="cross_v", dora=False, **kw):
    cfg = NetworkConfig(type=mode, use_dora=dora, lokr_factor=4, transformer_only=True,
                        topk_lora=dict(rank=12, alpha=10.5, k_start=9, k=3,
                                       anneal_fraction=.2, target=target))
    net = LoRASpecialNetwork(
        text_encoder=None, unet=sd.model, lora_dim=cfg.linear, alpha=cfg.linear_alpha,
        network_type=cfg.type, network_config=cfg, target_lin_modules=["TinyTransformer"],
        is_transformer=True, transformer_only=True, train_text_encoder=False,
        train_unet=True, base_model=sd, **kw,
    )
    net.apply_to(None, sd.model, False, True)
    net._update_torch_multiplier()
    net.is_active = True
    sd.network = net
    return net


class TopKTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(145)

    def test_per_token_forward_and_ste(self):
        z = torch.tensor([[[1., 3., 2., -1.], [-2., 1., 4., 5.]]], requires_grad=True)
        opt = TopKConfig.parse(dict(rank=4, k=2, temperature=.8))
        routed = topk_features(z, 2, opt, training=True)
        expected = torch.tensor([[[0., 3., 2., 0.], [0., 0., 4., 5.]]])
        torch.testing.assert_close(routed, expected, atol=0, rtol=0)
        self.assertTrue(torch.equal(routed, topk_features(z, 2, opt, training=False)))
        mask = (expected > 0).float()
        soft = 2 * torch.softmax(z.relu() / .8, -1)
        ref = z.relu() * (mask + soft - soft.detach())
        grad = torch.autograd.grad(routed.sum(), z)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(ref.sum(), z)[0])
        self.assertNotEqual(grad[0, 0, 0].item(), 0.)
        self.assertEqual(grad[0, 0, 3].item(), 0.)
        hard = TopKConfig.parse(dict(rank=4, k=2, gradient="hard"))
        torch.testing.assert_close(torch.autograd.grad(topk_features(z, 2, hard, training=True).sum(), z)[0], mask)
        linear = TopKConfig.parse(dict(rank=4, k=4, activation="linear"))
        self.assertTrue(torch.equal(z, topk_features(z, 4, linear, training=True)))

    def test_config_and_schedule(self):
        opt = TopKConfig.parse({})
        self.assertEqual([opt.k_at(s, 29400) for s in (0, 1470, 2940, 29399)], [64, 40, 16, 16])
        self.assertEqual(opt.k_at(0, 1), 16)
        self.assertEqual(TopKConfig.parse({"k": 8}).k_at(0, 12), 8)
        self.assertEqual(TopKConfig.parse({"anneal_fraction": 0}).k_at(0, 12), 16)
        self.assertEqual(TopKConfig.parse({"anneal_fraction": 1}).k_at(9, 10), 16)
        for args in (dict(rank=0), dict(rank=True), dict(k_start=4, k=8), dict(k=0),
                     dict(k_start=129), dict(temperature=0), dict(temperature=float("inf")),
                     dict(alpha=-1), dict(activation="relu2"), dict(gradient="mystery"),
                     dict(target="other"), dict(anneal_fraction=2), dict(other=True)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TopKConfig.parse(args)
        self.assertIsNone(NetworkConfig(type="lora").topk_lora)
        self.assertIsNone(NetworkConfig(type="lokr", use_dora=True).topk_lora)
        for args in (dict(type="lora", topk_lora={}), dict(type="topklora", use_dora=True),
                     dict(type="lokr", network_kwargs={"topk_lora": {}})):
            with self.assertRaises(ValueError):
                NetworkConfig(**args)
        cfg = NetworkConfig(type="topklora")
        for arch, merge, te in (("flux", False, False), ("anima", True, False), ("anima", False, True)):
            with self.assertRaises(ValueError):
                validate_training(cfg, SimpleNamespace(arch=arch), SimpleNamespace(
                    train_unet=True, train_text_encoder=te, merge_network_on_save=merge))

    def test_incomplete_or_conflicting_adapter(self):
        with self.assertRaisesRegex(ValueError, "standalone"):
            NetworkConfig(type="lokr", topk_lora={"target": "all_linear"})
        with self.assertRaisesRegex(ValueError, "No LoKr"):
            network(holder(), "lokr", target="attn_mlp", exclude_layer_groups=["adaln"])
        sd = holder()
        net = network(sd)
        state = net.get_state_dict(dtype=torch.float32)
        data, info = unpack_adapter(state)
        self.assertEqual(info["tensor_count"], len(data))
        # Losing a whole projection must also fail, even if every surviving pair matches.
        for key in list(state):
            if "blocks.0." in key:
                del state[key]
        self.assertLess(len(state), len(data) + 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            unpack_adapter(state)
        del state["aitk_topklora.manifest"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            unpack_adapter(state)

    def test_precision_and_checkpoint(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            opt = TopKConfig.parse({"rank": 128, "k": 16, "temperature": .01})
            z = torch.randn(2, 3, 8, 128, dtype=dtype, requires_grad=True)
            result = checkpoint(lambda t: topk_features(t, 16, opt, training=True), z, use_reentrant=False)
            self.assertEqual(result.dtype, dtype)
            self.assertTrue(torch.equal(result, topk_features(z.detach(), 16, opt, training=False)))
            self.assertTrue((result.count_nonzero(dim=-1) <= 16).all())
            result.float().square().mean().backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertGreater(z.grad.abs().sum().item(), 0.)

    def test_targets(self):
        for target, count in (("cross_v", 2), ("cross_kv", 4), ("cross_attention", 8),
                              ("attention", 16), ("attn_mlp", 20), ("all_linear", 22)):
            sd = holder()
            net = network(sd, target=target)
            self.assertEqual(len(net.unet_loras), count)
            self.assertTrue(all(isinstance(m, TopKLoRAModule) for m in net.unet_loras))
            self.assertFalse(net.can_merge_in)
            with self.assertRaises(ValueError):
                net.merge_in()
        with self.assertRaisesRegex(ValueError, "No TopKLoRA"):
            network(holder(), mode="lokr", exclude_layer_groups=["cross_attn"])
        sd = holder()
        net = network(sd, "lokr", dora=True, exclude_layer_groups=["self_attn", "adaln", "mlp"])
        self.assertEqual(sum(isinstance(m, TopKLoRAModule) for m in net.unet_loras), 2)
        dense = [m for m in net.unet_loras if isinstance(m, LokrModule)]
        self.assertEqual(len(dense), 6)
        self.assertTrue(all(m.weight_decompose for m in dense))

    def test_hook_inference(self):
        for mode, dora in (("topklora", False), ("lokr", False), ("lokr", True)):
            with self.subTest(mode=mode, dora=dora), TemporaryDirectory() as tmp:
                model1, model2 = holder(), holder()
                model2.model.load_state_dict(model1.model.state_dict())
                x = torch.randn(2, 4, 16)
                plain = model2.model.transformer(x)
                net = network(model1, mode, dora=dora)
                net.set_topk_progress(10, 100)
                with torch.no_grad():
                    for p in net.parameters():
                        p.add_(torch.randn_like(p) * .04)
                net.eval()
                file = Path(tmp) / "test.safetensors"
                net.save_weights(str(file), torch.float32)
                runtime = InferenceLoRA(str(file)).load(model2)
                self.assertEqual(len(runtime.entries), len(net.unet_loras))
                self.assertEqual(runtime.num_skipped_keys, 0)
                with self.assertRaises(ValueError):
                    runtime.merge()
                stack = LoRAStack(model2, "merge")
                stack.loras = [runtime]
                with self.assertRaises(ValueError):
                    stack.apply()
                runtime.attach()
                for scale in (0., 1., .75, -0.5, 1.):
                    net.multiplier = runtime.strength = scale
                    torch.testing.assert_close(model2.model.transformer(x), model1.model.transformer(x),
                                               rtol=3.e-5, atol=1.e-6)
                runtime.detach()
                self.assertTrue(torch.equal(plain, model2.model.transformer(x)))

    def test_save_resume_and_mixed_gradients(self):
        for mode, dora in [("topklora", False), ("lokr", False), ("lokr", True)]:
            with self.subTest(mode=mode, dora=dora), TemporaryDirectory() as tmp:
                model1, model2 = holder(), holder()
                model2.model.load_state_dict(model1.model.state_dict())
                x = torch.randn(2, 4, 16)
                plain = model1.model.transformer(x)
                net = network(model1, mode, dora=dora)
                net.set_topk_progress(10, 100)
                self.assertEqual(net.topk_k, 6)
                torch.testing.assert_close(model1.model.transformer(x), plain)
                opt = torch.optim.AdamW(net.prepare_optimizer_params(None, 1.e-3, 1.e-3), lr=1.e-3)
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    y = checkpoint(model1.model.transformer, x, use_reentrant=False)
                    y.square().mean().backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
                    opt.step()
                for m in net.unet_loras:
                    if isinstance(m, TopKLoRAModule):
                        self.assertGreater(m.lora_down.weight.grad.abs().sum().item(), 0.)
                        self.assertGreater(m.lora_up.weight.grad.abs().sum().item(), 0.)
                trained = model1.model.transformer(x)
                self.assertFalse(torch.equal(trained, plain))
                net.multiplier = 0.
                self.assertTrue(torch.equal(model1.model.transformer(x), plain))
                net.multiplier = 1.
                file = Path(tmp) / "adapter.safetensors"
                net.save_weights(str(file), torch.float32)
                with safe_open(str(file), framework="pt", device="cpu") as disk:
                    self.assertEqual(json.loads(disk.metadata()["aitk_topklora"])["k"], 6)
                    self.assertTrue(all(k.startswith("aitk_topklora.") for k in disk.keys()))
                other = network(model2, mode, dora=dora)
                self.assertIsNone(other.load_weights(str(file)))
                self.assertEqual(other.topk_k, 6)
                torch.testing.assert_close(model2.model.transformer(x), trained, atol=0, rtol=0)
                other.set_topk_progress(20, 100)
                self.assertEqual(other.topk_k, 3)
                with self.assertRaises(ValueError):
                    other.load_weights({"not_topk": torch.ones(1)})
                state = net.get_state_dict(dtype=torch.float32)
                state.pop(next(key for key in state if key.endswith("lora_A.weight")))
                with self.assertRaises(ValueError):
                    other.load_weights(state)


if __name__ == "__main__":
    unittest.main()
