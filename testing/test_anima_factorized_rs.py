"""CPU-only standalone LoKr / DoRA parity with ordinary ai-toolkit adapters."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from extensions_built_in.diffusion_models.anima import rs
from extensions_built_in.diffusion_models.anima.rs import replay
from extensions_built_in.diffusion_models.anima.rs.factorized import compact_dora, compact_lokr, _eligible
from extensions_built_in.diffusion_models.anima.rs.routing import factorized_cost
from testing.test_anima_lokr_rs import inputs
from testing.test_anima_rs import Adapters, enable, model
from toolkit.anima_options import AnimaOptions
from toolkit.models.DoRA import DoRAModule
from toolkit.models.lokr import LokrModule


def projection(kind, dtype, *, rank=4, both=False, factor=4):
    net = Adapters(nn.Identity(), kind, "cpu")
    net.torch_multiplier = torch.tensor([-.3, .91])
    layer = nn.Linear(32, 48, bias=False, dtype=dtype).requires_grad_(False)
    cls = DoRAModule if kind == "dora" else LokrModule
    adapter = cls("proj", layer, network=net, factor=factor, lora_dim=rank, alpha=1.75, decompose_both=both)
    adapter.apply_to()
    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(.05 * torch.randn_like(p))
    net.unet_loras.append(adapter)
    return net, layer, adapter


class FactorizedTest(unittest.TestCase):
    def test_compact_reduces_saved_storage_and_preserves_outputs_gradients_and_state(self):
        torch.manual_seed(142)
        for kind, rank, both, factor in (("dora", 4, False, 4), ("lokr", 9999999999, False, 4),
                                         ("lokr", 2, False, 4), ("lokr", 1, True, 4),
                                         ("lokr", 32, False, 1), ("lokr", 4, True, -1)):
            for dtype in (torch.bfloat16, torch.float32):
                with self.subTest(kind=kind, rank=rank, factor=factor, dtype=dtype):
                    net, layer, adapter = projection(kind, dtype, rank=rank, both=both, factor=factor)
                    self.assertTrue(_eligible(adapter))
                    x = torch.randn(2, 59, 32, dtype=dtype, requires_grad=True)
                    dy = torch.randn(2, 59, 48, dtype=dtype)
                    params = (x, *adapter.parameters())
                    keys = tuple(adapter.state_dict())

                    def run():
                        saved = {}
                        def capture(t):
                            storage = t.untyped_storage()
                            saved[storage.data_ptr()] = storage.nbytes()
                            return t
                        with torch.autograd.graph.saved_tensors_hooks(capture, lambda t: t):
                            y = layer(x)
                        return (y, *torch.autograd.grad(y, params, dy)), sum(saved.values())

                    expected, size = run()
                    adapter._anima_rs_factorized = compact_lokr if kind == "lokr" else compact_dora
                    result, reduced_size = run()
                    torch.testing.assert_close(result[0], expected[0], atol=0, rtol=0)
                    torch.testing.assert_close(result[1:], expected[1:], rtol=1e-5, atol=1e-5)
                    self.assertLess(reduced_size, size)
                    self.assertEqual(tuple(adapter.state_dict()), keys)
                    with patch.object(adapter, "_anima_rs_factorized", side_effect=AssertionError("inactive")):
                        with torch.no_grad():
                            torch.testing.assert_close(layer(x), expected[0])
                        adapter.eval()
                        torch.testing.assert_close(layer(x), expected[0])
                        adapter.train()
                        net.is_active = False
                        torch.testing.assert_close(layer(x), adapter.org_forward(x))

    def test_dropped_or_hooked_layers_keep_original_projections(self):
        for kind in ("lokr", "dora"):
            net, layer, adapter = projection(kind, torch.bfloat16)
            for name in ("module_dropout", "dropout", "rank_dropout"):
                with patch.object(adapter, name, .1):
                    self.assertFalse(_eligible(adapter))
            with layer.register_forward_hook(lambda *_: None):
                self.assertFalse(_eligible(adapter))
            self.assertTrue(_eligible(adapter))
            self.assertTrue(rs._supported_adapters(net))

    def test_real_cosmos_dynamic_compilation_gelu_and_packed_projections(self):
        torch.manual_seed(591)
        self.addCleanup(torch._dynamo.reset)
        for kind in ("lokr", "dora"):
            with self.subTest(kind=kind):
                torch._dynamo.reset()
                m = model().to(torch.bfloat16)
                net = Adapters(m, kind, "cpu")
                net.torch_multiplier = torch.tensor([-.35, .85])
                enable(m, net, fuse_qkv=True)
                block = m.transformer_blocks[0]
                def run(fn, args, dy):
                    y = fn(*args)
                    return (y, *torch.autograd.grad(y, (args[0], *net.unet_loras.parameters()), dy))

                cases = [(inputs(length=n), torch.randn(2, n, 32, dtype=torch.bfloat16)) for n in (11, 7)]
                before = factorized_cost(m.transformer_blocks, net.unet_loras)
                eager = [run(block, *case) for case in cases]
                def compile_block():
                    return torch.compile(block, backend="aot_eager", fullgraph=True, dynamic=True)
                compiled = compile_block()
                reference = [run(compiled, *case) for case in cases]
                torch._dynamo.reset()
                self.assertTrue(rs.install_kernels(m, AnimaOptions(rs_lora=True), torch.device("cpu"),
                                                   lambda _: None, network=net))
                compact = factorized_cost(m.transformer_blocks, net.unet_loras)
                self.assertLess(compact.image, before.image)
                self.assertLess(compact.text, before.text)
                self.assertLess(compact.per_block, 1 << 20)
                compiled = compile_block()
                selective = torch.compile(replay._checkpointed, backend="aot_eager", fullgraph=True, dynamic=True)
                for i, case in enumerate(cases):
                    torch.testing.assert_close(run(block, *case), eager[i], rtol=0, atol=0)
                    torch.testing.assert_close(run(compiled, *case), reference[i], rtol=0, atol=0)
                    torch.testing.assert_close(run(lambda *a: selective(block, *a), *case),
                                               reference[i], rtol=0, atol=0)
