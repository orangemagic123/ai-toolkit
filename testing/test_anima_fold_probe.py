"""CPU tests for the isolated Anima pyramid benchmark."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import benchmark_anima_fold as probe


class FoldProbeTest(unittest.TestCase):
    def test_skip_identity_and_gradients(self):
        for b in (1, 2):
            x = torch.randn(b, 32, 5, dtype=torch.float64, requires_grad=True)
            angles = torch.randn(32, 4, dtype=torch.float64)
            low, (c, s) = probe.fold(x, (angles.cos(), angles.sin()), 8, 4)
            torch.testing.assert_close(c.square() + s.square(), torch.ones_like(c))
            torch.testing.assert_close(low[0, 0], x[0, [0, 1, 4, 5]].mean(0))
            recovered = probe.unfold(low, x, low, 4, 2)
            torch.testing.assert_close(x, recovered)
            g = torch.randn_like(x)
            torch.testing.assert_close(torch.autograd.grad(recovered, x, g)[0], g)

    def test_both_pyramids_restore_order_and_gradient(self):
        for mode in ("fold", "route"):
            seen = []

            def make_block():
                def block(x, text, ts, temb, rope, *rest):
                    seen.append(x.shape[1])
                    self.assertEqual(rope[0].shape, (x.shape[1], 4))
                    self.assertEqual(x.shape[0], 2)
                    self.assertEqual(text.shape[1], 7)
                    return x + 1
                return block

            direct = []
            def checkpoint(block, *a):
                direct.append(block)
                return block(*a)

            model = SimpleNamespace(transformer_blocks=[make_block() for _ in range(28)],
                                    gradient_checkpointing=True, _gradient_checkpointing_func=checkpoint)
            with patch.multiple(probe, H=8, W=4, TOKENS=32):
                router = probe.Pyramid(model, mode)
                x = torch.zeros(2, 32, 2048, dtype=torch.bfloat16, requires_grad=True)
                text = torch.zeros(2, 7, 1)
                ts = torch.zeros(2, 3)
                rope = (torch.ones(32, 4), torch.zeros(32, 4))
                y = x
                for blk in model.transformer_blocks:
                    y = router(blk, y, text, ts, ts, rope, None, None, None)
                self.assertEqual(seen, [32]*2 + [8]*2 + [2]*18 + [8]*4 + [32]*2)
                self.assertEqual(router.calls, 1)
                self.assertEqual(router.stack, [])
                self.assertEqual(direct, [])
                if mode == "fold":
                    torch.testing.assert_close(y, torch.full_like(x, 28))
                else:
                    self.assertEqual(sorted(y[0, :, 0].tolist()), [4]*24 + [10]*6 + [28]*2)
                torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.ones_like(x))
                router.mode = "dense"
                for blk in model.transformer_blocks:
                    router(blk, x, text, ts, ts, rope)
                self.assertEqual(direct, model.transformer_blocks)
                self.assertEqual(router.calls, 1)

    def test_rejects_odd_grid(self):
        with self.assertRaises(ValueError):
            probe.fold(torch.zeros(1, 12, 1), (), 3, 4)

    def test_rejects_reusing_output_and_invalid_schedules(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "test.safetensors"
            model.touch()
            base = ["probe", "--model", str(model), "--extras", folder, "--mode", "fold"]
            for extras in (["--output", folder],
                           ["--output", str(Path(folder)/"new"), "--steps", "3", "--warmup", "3"],
                           ["--output", str(Path(folder)/"new"), "--dense-tail", "35"]):
                with patch.object(sys, "argv", base + extras), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        probe.arguments()
                    self.assertEqual(error.exception.code, 2)
            self.assertEqual(list(Path(folder).iterdir()), [model])


if __name__ == "__main__":
    unittest.main()
