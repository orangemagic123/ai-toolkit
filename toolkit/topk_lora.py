"""Token-wise TopKLoRA for Anima, Krea 2 and MOSS-Image.

See Masiak et al., arXiv:2610.32866, Eq. 1 and App. B.
Training and hook inference share the hard routing rule. A single namespace covers the
entire hybrid adapter, so plain LoRA readers cannot silently apply only its LoKr half.
"""
from dataclasses import asdict, dataclass
import json
import math
from typing import Optional

import torch


_TARGETS = ("cross_v", "cross_kv", "cross_attention", "attention", "attn_mlp", "all_linear")
_PREFIX = "aitk_topklora."
_HEADER = _PREFIX + "manifest"
_VERSION = 1
TOPK_ARCHES = ("anima", "krea2", "moss_image")


@dataclass(frozen=True)
class TopKConfig:
    target: str = "cross_v"
    rank: int = 128
    alpha: Optional[float] = None
    k_start: int = 64
    k: int = 16
    anneal_fraction: float = 0.1
    activation: str = "relu"
    gradient: str = "ste"
    temperature: float = 1.0

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("network.topk_lora must be an object")
        args = dict(raw)
        rank = args.get("rank", 128)
        if type(rank) is not int or not 1 <= rank <= 8192:
            raise ValueError("network.topk_lora.rank must be an integer in [1, 8192]")
        args.setdefault("k", min(rank, 16))
        args.setdefault("k_start", args["k"] if "k" in raw else min(rank, 64))
        try:
            opt = cls(**args)
        except TypeError as exc:
            raise ValueError(f"Invalid network.topk_lora setting: {exc}") from exc
        if opt.target not in _TARGETS:
            raise ValueError(f"network.topk_lora.target must be one of {_TARGETS}")
        if opt.activation not in ("relu", "linear") or opt.gradient not in ("ste", "hard"):
            raise ValueError("TopKLoRA expects activation relu/linear and gradient ste/hard")
        if (type(opt.k_start) is not int or type(opt.k) is not int
                or not 1 <= opt.k <= opt.k_start <= rank):
            raise ValueError("TopKLoRA requires integers satisfying 1 <= k <= k_start <= rank")
        for name, value, lo, hi in (
            ("alpha", opt.resolved_alpha, 1.e-6, 1.e6),
            ("temperature", opt.temperature, 0.001, 100.),
            ("anneal_fraction", opt.anneal_fraction, 0., 1.),
        ):
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"network.topk_lora.{name} must be in [{lo}, {hi}]")
        return opt

    @property
    def resolved_alpha(self):
        return self.rank if self.alpha is None else self.alpha

    def k_at(self, step, total):
        """Zero-based training iteration, after resolving epochs and on resume."""
        if self.k_start == self.k or self.anneal_fraction == 0 or total <= 1:
            return self.k
        stop = min(total - 1, max(1, math.ceil(total * self.anneal_fraction)))
        if step >= stop:
            return self.k
        return self.k_start - math.floor((self.k_start - self.k) * max(0, step) / stop + .5)

    def selects(self, name, arch="anima"):
        # Match dotted Diffusers paths before the toolkit's PEFT escaping.
        if self.target == "all_linear":
            return True
        if arch in ("krea2", "moss_image"):
            # Retain the original YAML target names. Joint DiTs have no
            # separate cross-attention. Restrict these targets to DiT blocks.
            key = ".blocks." if arch == "krea2" else ".layers."
            _, sep, tail = ("." + name).rpartition(key)
            index, _, projection = tail.partition(".")
            if not sep or not index.isdigit():
                return False
            if arch == "krea2":
                if self.target == "cross_v":
                    return projection == "attn.wv"
                if self.target == "cross_kv":
                    return projection in ("attn.wk", "attn.wv")
                if self.target == "cross_attention":
                    return projection in ("attn.wq", "attn.wk", "attn.wv")
                return projection.startswith("attn.") or (
                    self.target == "attn_mlp" and projection.startswith("mlp."))
            if self.target in ("cross_v", "cross_kv", "cross_attention"):
                return projection == "proj.qkv"
            return projection in ("proj.qkv", "proj.o") or (
                self.target == "attn_mlp" and projection in ("proj.ffn_up_gate", "proj.ffn_down"))
        if ".transformer_blocks." not in name:
            return False
        if self.target == "cross_v":
            return name.endswith(".attn2.to_v")
        if self.target == "cross_kv":
            return name.endswith((".attn2.to_k", ".attn2.to_v"))
        if self.target == "cross_attention":
            return ".attn2." in name
        return (".attn1." in name or ".attn2." in name
                or (self.target == "attn_mlp" and ".ff." in name))

    def frozen_prefix(self, name, arch, width):
        """Unselected rows of MOSS's fused [Q, K, V] projection."""
        if arch != "moss_image" or not name.endswith(".proj.qkv"):
            return 0
        if width % 3:
            raise ValueError("MOSS-Image QKV must contain three equal-sized projections")
        return {"cross_v": 2, "cross_kv": 1}.get(self.target, 0) * (width // 3)


def from_network_config(network_type, kwargs):
    raw = kwargs.get("topk_lora")
    extras = kwargs.get("network_kwargs") or {}
    if isinstance(extras, dict) and "topk_lora" in extras:
        raise ValueError("Put topk_lora directly under network")
    if raw is None and network_type != "topklora":
        return None
    if network_type not in ("lokr", "topklora"):
        raise ValueError("TopKLoRA requires network.type topklora (only) or lokr (hybrid)")
    if not isinstance(extras, dict):
        raise ValueError("TopKLoRA requires network_kwargs to be an object")
    if kwargs.get("all_layers") or extras.get("full_if_contains"):
        raise ValueError("Full-weight overrides cannot be combined with TopKLoRA")
    opt = TopKConfig.parse({} if raw is None else raw)
    if network_type == "lokr" and opt.target == "all_linear":
        raise ValueError("Select standalone TopKLoRA for all_linear, or leave layers for LoKr")
    return opt


def topk_features(z, k, opt, *, training):
    """Keep at most k features on the last axis, independently for each token."""
    if opt.activation == "relu":
        z = z.relu()
    if k == z.shape[-1]:
        return z
    indices = torch.topk(z.detach(), k, dim=-1, sorted=False).indices
    mask = torch.zeros_like(z).scatter_(-1, indices, 1.)
    if training and opt.gradient == "ste" and torch.is_grad_enabled() and z.requires_grad:
        # FP32 stays stable with autocast. Subtract first so the forward pass is
        # exactly hard, including in bf16. The decoder only sees selected latents.
        scores = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
        soft = torch.softmax(scores / opt.temperature, dim=-1) * k
        mask = mask + (soft - soft.detach()).to(z.dtype)
    return z * mask


def validate_training(net, model, train):
    if getattr(net, "topk_lora", None) is None:
        return
    if model.arch not in TOPK_ARCHES:
        raise ValueError("TopKLoRA requires Anima, Krea 2 or MOSS-Image")
    if model.arch in ("krea2", "moss_image"):
        target = net.topk_lora.target
        groups = (getattr(net, "network_kwargs", None) or {}).get("exclude_layer_groups") or ()
        if "self_attn" in groups and (target.startswith("cross_") or target == "attention"
                                     or (target == "attn_mlp" and "mlp" in groups)):
            raise ValueError("Joint Attention exclusions remove all TopKLoRA targets")
        if (net.type == "lokr" and net.transformer_only and
                (target == "attn_mlp" or (target == "attention" and "mlp" in groups))):
            raise ValueError("No LoKr projections left in the DiT blocks. Narrow the TopKLoRA target "
                             "or use standalone TopKLoRA.")
    if not train.train_unet or train.train_text_encoder:
        raise ValueError("TopKLoRA needs train_unet=true and train_text_encoder=false")
    if train.merge_network_on_save:
        raise ValueError("TopKLoRA depends on each token. Disable merge_network_on_save.")


def pack_adapter(network, tensors):
    """Self-contained, versioned safetensors. No pickled extras or sidecar needed."""
    opt = network.topk_lora
    header = dict(version=_VERSION, config=asdict(opt), k=network.topk_k,
                  type=network.network_type.lower(), use_dora=network.use_dora,
                  tensor_count=len(tensors))
    arch = getattr(network, "topk_arch", "anima")
    if arch != "anima":
        header["arch"] = arch
    raw = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    result = {_PREFIX + key: value for key, value in tensors.items()}
    result[_HEADER] = torch.tensor(list(raw), dtype=torch.uint8)
    return result


def manifest_json(tensors):
    data = tensors[_HEADER]
    if data.dtype != torch.uint8 or data.ndim != 1 or data.numel() > 16384:
        raise ValueError("Invalid TopKLoRA manifest")
    return bytes(data.cpu().tolist()).decode("utf-8")


def unpack_adapter(tensors):
    if _HEADER not in tensors:
        if any(key.startswith(_PREFIX) for key in tensors):
            raise ValueError("Missing TopKLoRA manifest")
        return tensors, None
    info = json.loads(manifest_json(tensors))
    if (not isinstance(info, dict) or info.get("version") != _VERSION
            or info.get("type") not in ("topklora", "lokr")
            or info.get("arch", "anima") not in TOPK_ARCHES
            or type(info.get("use_dora")) is not bool
            or (info["type"] == "topklora" and info["use_dora"])):
        raise ValueError("Unsupported TopKLoRA adapter version or mode")
    count = sum(key.startswith(_PREFIX) and key != _HEADER for key in tensors)
    if type(info.get("tensor_count")) is not int or count == 0 or count != info["tensor_count"]:
        raise ValueError("Incomplete TopKLoRA checkpoint: tensor count differs from the manifest")
    opt = TopKConfig.parse(info.get("config"))
    if type(info.get("k")) is not int or not opt.k <= info["k"] <= opt.k_start:
        raise ValueError("Invalid active TopKLoRA K in checkpoint")
    info["config"] = opt
    # External extra tensors may be appended by the training process.
    result = {}
    for key, value in tensors.items():
        if key == _HEADER:
            continue
        name = key.removeprefix(_PREFIX)
        if name in result:
            raise ValueError(f"Duplicate TopKLoRA tensor {name}")
        result[name] = value
    return result, info


def check_adapter(network, info):
    current = getattr(network, "topk_lora", None)
    if info is None and current is None:
        return
    if info is None or current is None:
        raise ValueError("A TopKLoRA checkpoint and matching TopKLoRA network are required together")
    if info.get("arch", "anima") != getattr(network, "topk_arch", "anima"):
        raise ValueError("TopKLoRA checkpoint architecture differs from the training model")
    opt = info["config"]
    if (info["type"] != network.network_type.lower() or info["use_dora"] != network.use_dora
            or current.rank != opt.rank or current.target != opt.target
            or current.activation != opt.activation or current.resolved_alpha != opt.resolved_alpha):
        raise ValueError("TopKLoRA rank, target, activation, alpha or hybrid mode differs from the checkpoint")
    if not current.k <= info["k"] <= current.k_start:
        raise ValueError("Active checkpoint K is outside the configured TopKLoRA range")
