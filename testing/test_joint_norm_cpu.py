"""CPU arithmetic checks for the joint RMSNorm kernels. No driver or Triton import."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch


class Pointer:
    """Minimal flat pointer arithmetic for the unmasked, four-row kernel."""
    def __init__(self, tensor, offset=0):
        self.values = tensor.view(-1)
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.values, self.offset + offset)

    def load(self):
        return self.values[self.offset]

    def store(self, values):
        self.values[self.offset] = values.to(self.values.dtype)


def _op(*args, **kwargs):
    def wrap(fn):
        fn.register_fake = lambda fake: fake
        return fn
    return wrap


def cpu_kernel():
    # Keep the kernel code itself as the source of truth. Substitute only
    # primitive lane operations, the launcher and custom operator registration.
    tl = NS(constexpr=int, arange=torch.arange, float32=torch.float32, bfloat16=torch.bfloat16,
            load=Pointer.load, store=Pointer.store, rsqrt=torch.rsqrt,
            sum=lambda x, axis: x.sum(axis))
    triton = NS(jit=lambda fn: fn, language=tl)
    folder = Path(__file__).resolve().parents[1] / "extensions_built_in" / "diffusion_models"
    spec = importlib.util.spec_from_file_location(
        "extensions_built_in.diffusion_models.joint_training._cpu_norm", folder / "joint_training" / "norm.py",
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"triton": triton, "triton.language": tl}), patch.object(torch.library, "custom_op", _op):
        spec.loader.exec_module(module)

    def launch(x, weight, rope, inv, krea, grad=None):
        assert x.device.type == "cpu"
        stride = x.stride(1)
        raw = x.new_full((x.shape[0] * x.shape[1], stride), float("nan"))
        raw[:, :x.size(2)] = x.flatten(0, 1)
        out = x.new_full(x.shape, float("nan"))
        for pid in range(x.numel() // (4 * 128)):
            tl.program_id = lambda axis: pid
            module._heads(Pointer(raw), Pointer(weight), Pointer(rope), Pointer(out), Pointer(inv),
                          Pointer(grad) if grad is not None else None, stride, x.size(2) // 128,
                          krea, grad is not None, 4)
        return out

    module._launch = launch
    return module


class JointKernelArithmetic(unittest.TestCase):
    def test_strided_qkv_gqa_batch_positions_and_gradients(self):
        module = cpu_kernel()
        for krea, dtype in ((True, torch.float32), (True, torch.bfloat16), (False, torch.bfloat16)):
            with self.subTest(krea=krea, dtype=dtype):
                weight = torch.ones(128, dtype=dtype)
                if krea:
                    norm = NS(scale=weight, eps=1e-5)
                    block = NS(attn=NS(heads=48, kvheads=12, qknorm=NS(qnorm=norm, knorm=norm)))
                else:
                    norm = NS(weight=weight)
                    block = NS(heads=24, q_norm=norm, k_norm=norm)
                self.assertTrue(callable(module.preflight(torch.device("cpu"), [block], krea)))
