import copy
import json
import math
import weakref
import os
import re
import sys
from typing import List, Optional, Dict, Type, Union
import torch
from diffusers import UNet2DConditionModel, PixArtTransformer2DModel, AuraFlowTransformer2DModel, WanTransformer3DModel
from optimum.quanto import QTensor
from transformers import CLIPTextModel
from toolkit.models.lokr import LokrModule
from toolkit.topk_lora import TOPK_ARCHES, topk_features
from toolkit.util.anima_forward import anima_training_forward
from toolkit.util.layer_filter import LayerFilter

from .config_modules import NetworkConfig
from .lorm import count_parameters
from .nora import NORA_MODES, NoraMode, apply_nora_init_, nora_gain
from .network_mixins import ToolkitNetworkMixin, ToolkitModuleMixin, ExtractableModuleMixin, broadcast_and_multiply

from toolkit.kohya_lora import LoRANetwork, get_block_index
from toolkit.models.DoRA import DoRAModule
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from toolkit.stable_diffusion_model import StableDiffusion

RE_UPDOWN = re.compile(r"(up|down)_blocks_(\d+)_(resnets|upsamplers|downsamplers|attentions)_(\d+)_")


def _block_index(name, root):
    # A U-Net's nested transformer_blocks are indexed by their outer block.
    if name.startswith(("lora_unet.", "unet.")):
        index = get_block_index(name.replace(".", "_"))
        return index if index >= 0 else None
    match = re.search(r"\.(transformer_blocks|single_transformer_blocks|blocks|layers)\.(\d+)\.", name)
    if match:
        index = int(match[2])
        if match[1] == "single_transformer_blocks":
            index += len(getattr(root, "transformer_blocks", ()))
        return index
    return None


# diffusers specific stuff
LINEAR_MODULES = [
    'Linear',
    'LoRACompatibleLinear',
    'QLinear',
    'OstrisLinear',
    # 'GroupNorm',
]
CONV_MODULES = [
    'Conv2d',
    'LoRACompatibleConv',
    'QConv2d',
]

class IdentityModule(torch.nn.Module):
    def forward(self, x):
        return x

class LoRAModule(ToolkitModuleMixin, ExtractableModuleMixin, torch.nn.Module):
    """
    replaces forward method of the original Linear, instead of replacing the original Linear module.
    """

    def __init__(
            self,
            lora_name,
            org_module: torch.nn.Module,
            multiplier=1.0,
            lora_dim=4,
            alpha=1,
            dropout=None,
            rank_dropout=None,
            module_dropout=None,
            network: 'LoRASpecialNetwork' = None,
            use_bias: bool = False,
            is_ara: bool = False,
            nora_mode: NoraMode = "off",
            frozen_prefix: int = 0,
            **kwargs
    ):
        self.can_merge_in = True
        ToolkitModuleMixin.__init__(self, network=network)
        torch.nn.Module.__init__(self)
        self.lora_name = lora_name
        self.orig_module_ref = weakref.ref(org_module)

        # if is ara lora module, mark it on the layer so memory manager can handle it
        if is_ara:
            org_module.ara_lora_ref = weakref.ref(self)
        # check if parent has bias. if not force use_bias to False
        if org_module.bias is None:
            use_bias = False

        if org_module.__class__.__name__ in CONV_MODULES:
            in_dim = org_module.in_channels
            out_dim = org_module.out_channels
        else:
            in_dim = org_module.in_features
            out_dim = org_module.out_features - frozen_prefix

        # if limit_rank:
        #   self.lora_dim = min(lora_dim, in_dim, out_dim)
        #   if self.lora_dim != lora_dim:
        #     print(f"{lora_name} dim (rank) is changed to: {self.lora_dim}")
        # else:
        self.lora_dim = lora_dim
        self.full_rank = network.network_type.lower() == "fullrank"

        if org_module.__class__.__name__ in CONV_MODULES:
            kernel_size = org_module.kernel_size
            stride = org_module.stride
            padding = org_module.padding
            if self.full_rank:
                self.lora_down = torch.nn.Conv2d(in_dim, out_dim, kernel_size, stride, padding, bias=False)
                self.lora_up = IdentityModule()
            else:
                self.lora_down = torch.nn.Conv2d(in_dim, self.lora_dim, kernel_size, stride, padding, bias=False)
                self.lora_up = torch.nn.Conv2d(self.lora_dim, out_dim, (1, 1), (1, 1), bias=use_bias)
        else:
            if self.full_rank:
                self.lora_down = torch.nn.Linear(in_dim, out_dim, bias=False)
                self.lora_up = IdentityModule()
            else:
                self.lora_down = torch.nn.Linear(in_dim, self.lora_dim, bias=False)
                self.lora_up = torch.nn.Linear(self.lora_dim, out_dim, bias=use_bias)

        self._init_lora_alpha(alpha)

        # same as microsoft's
        torch.nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        if not self.full_rank:
            torch.nn.init.zeros_(self.lora_up.weight)

        # continuous NoRA keeps this kaiming A as its raw weight (the paper's setting)
        if nora_mode not in NORA_MODES or (nora_mode != "off" and self.full_rank):
            raise ValueError(f"Unsupported NoRA mode {nora_mode!r} for {lora_name}")
        self.nora_mode: NoraMode = nora_mode
        if nora_mode == "init":
            apply_nora_init_(self.lora_down.weight)

        self.multiplier: Union[float, List[float]] = multiplier
        # wrap the original module so it doesn't get weights updated
        self.org_module = [org_module]
        self.dropout = dropout
        self.rank_dropout = rank_dropout
        self.module_dropout = module_dropout
        self.is_checkpointing = False

    def apply_to(self):
        self.org_forward = self.org_module[0].forward
        self.org_module[0].forward = self.forward
        # del self.org_module

    def forward(self, x, *args, **kwargs):
        network = self.network_ref()
        if (
            network.is_lorm
            or not network.is_active
            or network.is_merged_in
            or network._multiplier == 0
        ):
            return ToolkitModuleMixin.forward(self, x, *args, **kwargs)

        org_forwarded = self.org_forward(x, *args, **kwargs)
        return self.add_to_base(x, org_forwarded)

    def add_to_base(self, x, org_forwarded):
        """Apply this adapter to its slice of a precomputed base projection."""
        if isinstance(x, QTensor):
            x = x.dequantize()

        compute_dtype = org_forwarded.dtype
        use_mixed_precision = (
            (x.device.type == "cuda" and compute_dtype in (torch.float16, torch.bfloat16))
            or (x.device.type == "cpu" and compute_dtype == torch.bfloat16)
        )

        if use_mixed_precision:
            # Keep large activations in the base model's compute dtype while
            # retaining FP32 master parameters and gradients for the adapter.
            lora_input = x if x.dtype == compute_dtype else x.to(compute_dtype)
            with torch.autocast(device_type=x.device.type, dtype=compute_dtype):
                lora_output = self._call_forward(lora_input)
        else:
            lora_input = x.to(self.lora_down.weight.dtype)
            lora_output = self._call_forward(lora_input)

        if not torch.is_tensor(lora_output):  # module dropout
            return org_forwarded
        multiplier = self.network_ref().torch_multiplier.to(
            device=lora_output.device,
            dtype=lora_output.dtype,
        )
        lora_output_batch_size = lora_output.size(0)
        multiplier_batch_size = multiplier.size(0)
        if lora_output_batch_size != multiplier_batch_size:
            num_interleaves = lora_output_batch_size // multiplier_batch_size
            multiplier = multiplier.repeat_interleave(num_interleaves)

        scaled_lora_output = broadcast_and_multiply(lora_output, multiplier)
        scaled_lora_output = scaled_lora_output.to(org_forwarded.dtype)

        try:
            return org_forwarded + scaled_lora_output
        except RuntimeError as e:
            print(e)
            print(org_forwarded.size())
            print(scaled_lora_output.size())
            raise e


class TopKLoRAModule(LoRAModule):
    """Preserve ordinary LoRA's autocast, multiplier handling, and optimizer groups."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.can_merge_in = False
        self.frozen_prefix = kwargs.get("frozen_prefix", 0)

    def _call_forward(self, x):
        out = super()._call_forward(x)
        if self.frozen_prefix and torch.is_tensor(out):
            # MOSS uses one projection. A V (or KV) adapter owns only the
            # selected rows, with no unused Q parameters or optimizer states.
            out = torch.nn.functional.pad(out, (self.frozen_prefix, 0))
        return out

    def _lora_down_forward(self, x):
        network = self.network_ref()
        compact = getattr(self, "_anima_rs_topk", None)
        if compact is not None and self.training and anima_training_forward():
            # Both packed QKV and ordinary Linear calls use this projection.
            return compact(self.lora_down(x), network)
        schedule = getattr(network, "_anima_topk_schedule", None)
        if schedule is not None and anima_training_forward():
            return schedule(self.lora_down(x), network.topk_lora, self.training)
        return topk_features(
            self.lora_down(x), network.topk_k, network.topk_lora, training=self.training,
        )

    def merge_in(self, merge_weight=1.0):
        raise ValueError("TopKLoRA requires dynamic per-token routing and cannot be merged")


def _is_quantized_tensor(t) -> bool:
    # torchao stores quantized weights as tensor subclasses (e.g. AffineQuantizedTensor) under torchao.*
    # that are still nn.Parameter instances and expose .dequantize(). (quanto is intentionally not handled.)
    return 'torchao' in type(t).__module__ and hasattr(t, 'dequantize')


def _dequantize_if_needed(t):
    return t.dequantize() if _is_quantized_tensor(t) else t


class FullModule(ToolkitModuleMixin, torch.nn.Module):
    """
    Full weight "lora" for layers that have no sensible low rank decomposition (norm layers, embeddings,
    stray biases, etc). It does not have an up/down projection. It holds a trainable delta that is added to
    the original weight (and bias) of the wrapped module. On save it emits `<name>.diff` (and `<name>.diff_b`
    for bias) which ComfyUI applies as `weight += strength * diff`, so it merges directly into the model
    weights without any extra adapter.

    If the wrapped module's weight is torchao-quantized, the delta is kept in full precision and the original
    weight is dequantized on the fly in the forward pass (the original quantized tensor is left untouched).
    """

    def __init__(
            self,
            lora_name,
            org_module: torch.nn.Module,
            multiplier=1.0,
            network: 'LoRASpecialNetwork' = None,
            **kwargs
    ):
        self.can_merge_in = True
        ToolkitModuleMixin.__init__(self, network=network)
        torch.nn.Module.__init__(self)
        self.lora_name = lora_name
        # keep the original module out of our state_dict (list hides it from nn.Module registration)
        self.org_module = [org_module]
        self.orig_module_ref = weakref.ref(org_module)
        self.multiplier: Union[float, List[float]] = multiplier
        # these are unused for full modules but the mixin/forward path expects them to exist
        self.dropout = None
        self.rank_dropout = None
        self.module_dropout = None
        self.is_checkpointing = False

        # trainable delta, zero initialized so an untrained layer is a no-op (zero diff)
        # dequantize first so the delta is full precision and shaped like the real (unpacked) weight
        org_weight = org_module.weight  # single access: dequantizes on OstrisLinear
        self.weight_is_quantized = _is_quantized_tensor(org_weight)
        ref_weight = _dequantize_if_needed(org_weight)
        self.diff = torch.nn.Parameter(torch.zeros_like(ref_weight))
        # some modules (e.g. Embedding) have no bias attribute at all
        org_bias = getattr(org_module, 'bias', None)
        if org_bias is not None:
            self.diff_b = torch.nn.Parameter(torch.zeros_like(org_bias))
        else:
            self.diff_b = None

    def apply_to(self):
        self.org_forward = self.org_module[0].forward
        self.org_module[0].forward = self.forward

    def forward(self, x, *args, **kwargs):
        network: 'LoRASpecialNetwork' = self.network_ref()
        skip = (not network.is_active) or network.is_merged_in or network._multiplier == 0 or network.is_lorm
        if skip:
            return self.org_forward(x, *args, **kwargs)

        om = self.org_module[0]
        multiplier = network.torch_multiplier
        # weight space application can't be done per sample, so use the mean (same as the DoRA path)
        mult = multiplier.mean() if isinstance(multiplier, torch.Tensor) else multiplier

        orig_weight = om._parameters['weight']
        # dequantize quantized weights to full precision so the delta can be added (the original
        # quantized tensor is restored in the finally block below)
        base_weight = _dequantize_if_needed(orig_weight)
        eff_weight = base_weight + (self.diff.to(base_weight.device) * mult).to(base_weight.dtype)

        has_bias = self.diff_b is not None and om._parameters.get('bias', None) is not None
        if has_bias:
            orig_bias = om._parameters['bias']
            eff_bias = orig_bias + (self.diff_b.to(orig_bias.device) * mult).to(orig_bias.dtype)

        # temporarily swap in the effective weights so the original forward (norm/linear/etc) uses them.
        # this keeps autograd flowing into our delta while supporting any layer type.
        om._parameters['weight'] = eff_weight
        if has_bias:
            om._parameters['bias'] = eff_bias
        try:
            out = self.org_forward(x, *args, **kwargs)
        finally:
            om._parameters['weight'] = orig_weight
            if has_bias:
                om._parameters['bias'] = orig_bias
        return out

    @torch.no_grad()
    def merge_in(self: 'FullModule', merge_weight=1.0):
        if not self.can_merge_in:
            return
        # a zero diff merges to identity: skip entirely (a quantized base would
        # otherwise still get requantized, which is not lossless)
        if not self.diff.any() and (self.diff_b is None or not self.diff_b.any()):
            return
        om = self.org_module[0]
        if getattr(om, "is_ostris_quantized", False):
            # fp32 dequant straight from the backend; the bf16 weight property
            # would resample the quant scales on every merge cycle
            orig_dtype = om.ostris_orig_dtype
            base_weight = om.ostris_quantizer.dequantize(om)
            weight_device = base_weight.device
        else:
            if 'weight._data' in om.state_dict():
                # quanto quantized weight, can't merge
                return
            org_weight = om.weight
            orig_dtype = org_weight.dtype
            base_weight = _dequantize_if_needed(org_weight).float()
            weight_device = org_weight.device
        # fold the full precision delta in
        merged_weight = base_weight + merge_weight * self.diff.float().to(weight_device)
        if self.weight_is_quantized:
            # re-quantize so the model stays quantized across continuous merge/reset cycles
            from toolkit.util.quantize import get_torchao_config, requantize_module_weight
            requantize_module_weight(om, merged_weight, orig_dtype, get_torchao_config(self._get_base_qtype()))
        else:
            om.weight.data = merged_weight.to(weight_device, orig_dtype)
        # bias is never quantized
        if self.diff_b is not None and getattr(om, 'bias', None) is not None:
            om.bias.data = (om.bias.data.float() + merge_weight * self.diff_b.float().to(om.bias.device)).to(om.bias.dtype)

    def reset_weights(self: 'FullModule'):
        with torch.no_grad():
            self.diff.zero_()
            if self.diff_b is not None:
                self.diff_b.zero_()


class LoRASpecialNetwork(ToolkitNetworkMixin, LoRANetwork):
    NUM_OF_BLOCKS = 12  # フルモデル相当でのup,downの層の数

    # UNET_TARGET_REPLACE_MODULE = ["Transformer2DModel"]
    # UNET_TARGET_REPLACE_MODULE = ["Transformer2DModel", "ResnetBlock2D"]
    UNET_TARGET_REPLACE_MODULE = ["UNet2DConditionModel"]
    # UNET_TARGET_REPLACE_MODULE_CONV2D_3X3 = ["ResnetBlock2D", "Downsample2D", "Upsample2D"]
    UNET_TARGET_REPLACE_MODULE_CONV2D_3X3 = ["UNet2DConditionModel"]
    TEXT_ENCODER_TARGET_REPLACE_MODULE = ["CLIPAttention", "CLIPMLP"]
    LORA_PREFIX_UNET = "lora_unet"
    PEFT_PREFIX_UNET = "unet"
    LORA_PREFIX_TEXT_ENCODER = "lora_te"

    # SDXL: must starts with LORA_PREFIX_TEXT_ENCODER
    LORA_PREFIX_TEXT_ENCODER1 = "lora_te1"
    LORA_PREFIX_TEXT_ENCODER2 = "lora_te2"

    def __init__(
            self,
            text_encoder: Union[List[CLIPTextModel], CLIPTextModel],
            unet,
            multiplier: float = 1.0,
            lora_dim: int = 4,
            alpha: Optional[float] = None,
            dropout: Optional[float] = None,
            rank_dropout: Optional[float] = None,
            module_dropout: Optional[float] = None,
            conv_lora_dim: Optional[int] = None,
            conv_alpha: Optional[float] = None,
            block_dims: Optional[List[int]] = None,
            block_alphas: Optional[List[float]] = None,
            conv_block_dims: Optional[List[int]] = None,
            conv_block_alphas: Optional[List[float]] = None,
            modules_dim: Optional[Dict[str, int]] = None,
            modules_alpha: Optional[Dict[str, int]] = None,
            module_class: Type[object] = LoRAModule,
            varbose: Optional[bool] = False,
            train_text_encoder: Optional[bool] = True,
            use_text_encoder_1: bool = True,
            use_text_encoder_2: bool = True,
            train_unet: Optional[bool] = True,
            is_sdxl=False,
            is_v2=False,
            is_v3=False,
            is_pixart: bool = False,
            is_auraflow: bool = False,
            is_flux: bool = False,
            is_lumina2: bool = False,
            use_bias: bool = False,
            is_lorm: bool = False,
            ignore_if_contains = None,
            only_if_contains = None,
            full_if_contains = None,
            parameter_threshold: float = 0.0,
            attn_only: bool = False,
            target_lin_modules=LoRANetwork.UNET_TARGET_REPLACE_MODULE,
            target_conv_modules=LoRANetwork.UNET_TARGET_REPLACE_MODULE_CONV2D_3X3,
            network_type: str = "lora",
            full_train_in_out: bool = False,
            transformer_only: bool = False,
            peft_format: bool = False,
            is_assistant_adapter: bool = False,
            is_transformer: bool = False,
            base_model: 'StableDiffusion' = None,
            is_ara: bool = False,
            exclude_layer_groups: Optional[List[str]] = None,
            **kwargs
    ) -> None:
        """
        LoRA network: すごく引数が多いが、パターンは以下の通り
        1. lora_dimとalphaを指定
        2. lora_dim、alpha、conv_lora_dim、conv_alphaを指定
        3. block_dimsとblock_alphasを指定 :  Conv2d3x3には適用しない
        4. block_dims、block_alphas、conv_block_dims、conv_block_alphasを指定 : Conv2d3x3にも適用する
        5. modules_dimとmodules_alphaを指定 (推論用)
        """
        # call the parent of the parent we are replacing (LoRANetwork) init
        torch.nn.Module.__init__(self)
        ToolkitNetworkMixin.__init__(
            self,
            train_text_encoder=train_text_encoder,
            train_unet=train_unet,
            is_sdxl=is_sdxl,
            is_v2=is_v2,
            is_lorm=is_lorm,
            **kwargs
        )
        self.network_config: NetworkConfig = kwargs.get("network_config", None)
        requested_network_type = network_type.lower()
        self.use_dora = (
            requested_network_type == "dora"
            or bool(getattr(self.network_config, "use_dora", False))
            or bool(kwargs.get("use_dora", kwargs.get("weight_decompose", kwargs.get("dora_wd", False))))
        )
        # Keep DoRA independent from the adapter factorization. `dora` remains
        # accepted as a legacy alias for LoRA + DoRA.
        self.network_type = "lora" if requested_network_type == "dora" else network_type
        self.topk_lora = getattr(self.network_config, "topk_lora", None)
        if self.network_type.lower() == "topklora" and self.topk_lora is None:
            raise ValueError("TopKLoRA requires a matching NetworkConfig")
        if self.topk_lora is not None:
            if self.network_type.lower() not in ("topklora", "lokr") or self.network_type.lower() != self.network_config.type:
                raise ValueError("TopKLoRA requires type topklora or a matching LoKr network")
            if train_text_encoder or not train_unet or full_train_in_out or is_lorm or is_ara:
                raise ValueError("TopKLoRA targets diffusion model linear layers only")
            self.topk_arch = getattr(base_model, "arch", "anima")
            if not is_transformer or self.topk_arch not in TOPK_ARCHES:
                raise ValueError("TopKLoRA requires an Anima, Krea 2 or MOSS-Image transformer")
            if self.use_dora and self.network_type.lower() != "lokr":
                raise ValueError("DoRA is only applied to the LoKr branch of hybrid TopKLoRA")
            self.topk_k = self.topk_lora.k_start if self.topk_lora.anneal_fraction else self.topk_lora.k
        if self.use_dora or self.topk_lora is not None:
            self.can_merge_in = False
        if ignore_if_contains is None:
            ignore_if_contains = []
        self.ignore_if_contains = ignore_if_contains
        layer_filter = LayerFilter(
            exclude_layer_groups, ignore_if_contains, base_model, sd3=is_v3, lumina2=is_lumina2,
            arch=getattr(self, "topk_arch", None),
        )
        # full_if_contains: any layer (even linear/conv) whose name matches becomes a full weight
        # module instead of a normal lora module
        if full_if_contains is None:
            full_if_contains = []
        elif isinstance(full_if_contains, str):
            full_if_contains = [full_if_contains]
        self.full_if_contains = full_if_contains
        self.transformer_only = transformer_only
        self.base_model_ref = None
        if base_model is not None:
            self.base_model_ref = weakref.ref(base_model)

        self.only_if_contains: Union[List, None] = only_if_contains

        self.lora_dim = lora_dim
        self.conv_lora_dim = conv_lora_dim
        self.dropout = dropout
        self.rank_dropout = rank_dropout
        self.module_dropout = module_dropout
        self.is_checkpointing = False
        self._multiplier: float = 1.0
        self.is_active: bool = False
        self.torch_multiplier = None
        # triggers the state updates
        self.multiplier = multiplier
        self.is_sdxl = is_sdxl
        self.is_v2 = is_v2
        self.is_v3 = is_v3
        self.is_pixart = is_pixart
        self.is_auraflow = is_auraflow
        self.is_flux = is_flux
        self.is_lumina2 = is_lumina2
        self.is_assistant_adapter = is_assistant_adapter
        self.full_rank = self.network_type.lower() == "fullrank"
        self.is_ara = is_ara
        if self.network_type.lower() == "lokr":
            self.module_class = LokrModule
            module_class = LokrModule
        elif self.use_dora:
            self.module_class = DoRAModule
            module_class = DoRAModule

        self.nora_mode: NoraMode = getattr(self.network_config, "nora", "off") if self.network_config is not None else "off"
        if self.nora_mode != "off" and (
            self.network_type.lower() != "lora"
            or self.full_rank
            or is_lorm
            or module_class not in (LoRAModule, DoRAModule)
        ):
            raise ValueError(
                f"network.nora={self.nora_mode} needs LoRA or LoRA+DoRA modules, "
                f"got network type {self.network_type} with {module_class.__name__}"
            )

        self.peft_format = peft_format
        self.is_transformer = is_transformer
        
        # use the old format for older models unless the user has specified otherwise
        self.use_old_lokr_format = False
        if self.network_config is not None and hasattr(self.network_config, 'old_lokr_format'):
            self.use_old_lokr_format = self.network_config.old_lokr_format
        # also allow a false from the model itself
        if base_model is not None and not getattr(base_model, "use_old_lokr_format", True):
            self.use_old_lokr_format = False

        # always do peft for flux only for now
        if self.is_flux or self.is_v3 or self.is_lumina2 or is_transformer:
            # don't do peft format for lokr if using old format
            if self.network_type.lower() != "lokr" or not self.use_old_lokr_format:
                self.peft_format = True

        self._set_lora_defaults(alpha, conv_alpha)

        self.full_train_in_out = full_train_in_out

        if modules_dim is not None:
            print(f"create LoRA network from weights")
        elif block_dims is not None:
            print(f"create LoRA network from block_dims")
            print(
                f"neuron dropout: p={self.dropout}, rank dropout: p={self.rank_dropout}, module dropout: p={self.module_dropout}")
            print(f"block_dims: {block_dims}")
            print(f"block_alphas: {block_alphas}")
            if conv_block_dims is not None:
                print(f"conv_block_dims: {conv_block_dims}")
                print(f"conv_block_alphas: {conv_block_alphas}")
        else:
            print(
                f"neuron dropout: p={self.dropout}, rank dropout: p={self.rank_dropout}, module dropout: p={self.module_dropout}")

        # create module instances
        def create_modules(
                is_unet: bool,
                text_encoder_idx: Optional[int],  # None, 1, 2
                root_module: torch.nn.Module,
                target_replace_modules: List[torch.nn.Module],
        ) -> List[LoRAModule]:
            unet_prefix = self.LORA_PREFIX_UNET
            if self.peft_format:
                unet_prefix = self.PEFT_PREFIX_UNET
            if is_pixart or is_v3 or is_auraflow or is_flux or is_lumina2 or self.is_transformer:
                unet_prefix = f"lora_transformer"
                if self.peft_format:
                    unet_prefix = "transformer"

            prefix = (
                unet_prefix
                if is_unet
                else (
                    self.LORA_PREFIX_TEXT_ENCODER
                    if text_encoder_idx is None
                    else (self.LORA_PREFIX_TEXT_ENCODER1 if text_encoder_idx == 1 else self.LORA_PREFIX_TEXT_ENCODER2)
                )
            )
            loras = []
            skipped = []
            attached_modules = []
            lora_shape_dict = {}
            for name, module in root_module.named_modules():
                if module.__class__.__name__ in target_replace_modules:
                    for child_name, child_module in module.named_modules():
                        is_linear = child_module.__class__.__name__ in LINEAR_MODULES
                        is_conv2d = child_module.__class__.__name__ in CONV_MODULES
                        is_conv2d_1x1 = is_conv2d and child_module.kernel_size == (1, 1)

                        lora_name = [prefix, name, child_name]
                        # filter out blank
                        lora_name = [x for x in lora_name if x and x != ""]
                        lora_name = ".".join(lora_name)
                        # if it doesnt have a name, it wil have two dots
                        lora_name.replace("..", ".")
                        clean_name = lora_name
                        if self.peft_format:
                            # we replace this on saving
                            lora_name = lora_name.replace(".", "$$")
                        else:
                            lora_name = lora_name.replace(".", "_")

                        # decide if this should be a full weight module instead of a normal lora.
                        # - all_layers: every remaining weight bearing leaf that isn't linear/conv
                        #   (norm layers, embeddings, stray biases, etc)
                        # - full_if_contains: any matching layer, INCLUDING linear/conv, overriding the
                        #   normal lora for it
                        all_layers = self.network_config is not None and getattr(self.network_config, 'all_layers', False)
                        is_leaf_with_weight = (
                            len(list(child_module.children())) == 0
                            and isinstance(getattr(child_module, 'weight', None), torch.nn.Parameter)
                        )
                        matches_full_if_contains = len(self.full_if_contains) > 0 and (
                            any([word in clean_name for word in self.full_if_contains])
                            or any([word in lora_name for word in self.full_if_contains])
                        )
                        is_full_layer = is_leaf_with_weight and (
                            matches_full_if_contains
                            or (all_layers and not is_linear and not is_conv2d)
                        )

                        skip = False
                        # The custom LoRA DoRA module currently supports Linear only.
                        # LoKr has its own weight-decomposition path and supports Conv2d.
                        if self.use_dora and self.network_type.lower() == "lora" and is_conv2d:
                            skip = True

                        # see if it is over threshold
                        if count_parameters(child_module) < parameter_threshold:
                            skip = True
                        
                        if self.transformer_only and is_unet:
                            transformer_block_names = None
                            if base_model is not None:
                                transformer_block_names = base_model.get_transformer_block_names()
                            
                            if transformer_block_names is not None:
                                # match against clean_name (dotted) so block names can be
                                # dotted paths (e.g. "model.language_model.layers"); lora_name
                                # has dots replaced with "$$"/"_" and wouldn't match.
                                if (self.topk_lora is not None and self.topk_arch in ("krea2", "moss_image")):
                                    # "blocks" also appears inside txtfusion.refiner_blocks.
                                    if not any(f".{block_name}." in f".{clean_name}." for block_name in transformer_block_names):
                                        skip = True
                                elif not any([block_name in clean_name for block_name in transformer_block_names]):
                                    skip = True
                            else:
                                if self.is_pixart:
                                    if "transformer_blocks" not in lora_name:
                                        skip = True
                                if self.is_flux:
                                    if "transformer_blocks" not in lora_name:
                                        skip = True
                                if self.is_lumina2:
                                    if "layers$$" not in lora_name and "noise_refiner$$" not in lora_name and "context_refiner$$" not in lora_name:
                                        skip = True
                                if  self.is_v3:
                                    if "transformer_blocks" not in lora_name:
                                        skip = True
                                
                                # handle custom models
                                if hasattr(root_module, 'transformer_blocks'):
                                    if "transformer_blocks" not in lora_name:
                                        skip = True
                                        
                                if hasattr(root_module, 'blocks'):
                                    if "blocks" not in lora_name:
                                        skip = True
                                
                                if hasattr(root_module, 'single_blocks'):
                                    if "single_blocks" not in lora_name and "double_blocks" not in lora_name:
                                        skip = True

                        if (is_linear or is_conv2d) and not skip and not is_full_layer:

                            if self.only_if_contains is not None:
                                if not any([word in clean_name for word in self.only_if_contains]) and not any([word in lora_name for word in self.only_if_contains]):
                                    continue

                            linear = is_linear or is_conv2d_1x1
                            if modules_dim is not None:
                                dim = modules_dim.get(lora_name, modules_dim.get(clean_name))
                                alpha = dim
                            else:
                                dim = self.lora_dim if linear else self.conv_lora_dim
                                alpha = self.alpha if linear else self.conv_alpha
                                dims = block_dims if linear else conv_block_dims
                                alphas = block_alphas if linear else conv_block_alphas
                                if is_unet and (dims is not None or alphas is not None):
                                    index = _block_index(clean_name, root_module)
                                    if index is not None:
                                        use_rank = self._linear_alpha_is_rank if linear else self._conv_alpha_is_rank
                                        dim = dims[index] if dims is not None else dim
                                        alpha = dim if use_rank else alpha
                                        if alphas is not None:
                                            alpha = alphas[index]
                            if modules_alpha:
                                alpha = modules_alpha.get(lora_name, modules_alpha.get(clean_name, alpha))

                            if dim is None or dim == 0:
                                # skipした情報を出力
                                if is_linear or is_conv2d_1x1 or (
                                        self.conv_lora_dim is not None or conv_block_dims is not None):
                                    skipped.append(lora_name)
                                continue
                            
                            if layer_filter.excludes(clean_name):
                                continue
                            module_kwargs = {}
                            
                            selected_class = module_class
                            if (self.topk_lora is not None and is_linear
                                    and self.topk_lora.selects(clean_name, self.topk_arch)):
                                selected_class = TopKLoRAModule
                                module_kwargs["frozen_prefix"] = self.topk_lora.frozen_prefix(
                                    clean_name, self.topk_arch, child_module.out_features)
                                # The full-rank LoKr sentinel must never become a LoRA dimension.
                                dim = self.topk_lora.rank
                                alpha = self.topk_lora.resolved_alpha
                            elif self.network_type.lower() == "topklora":
                                continue
                            elif self.network_type.lower() == "lokr":
                                module_kwargs["factor"] = self.network_config.lokr_factor
                                module_kwargs["weight_decompose"] = self.use_dora
                            
                            if self.is_ara:
                                module_kwargs["is_ara"] = True

                            if self.nora_mode != "off":
                                module_kwargs["nora_mode"] = self.nora_mode

                            lora = selected_class(
                                lora_name,
                                child_module,
                                self.multiplier,
                                dim,
                                alpha,
                                dropout=dropout,
                                rank_dropout=rank_dropout,
                                module_dropout=module_dropout,
                                network=self,
                                parent=module,
                                use_bias=use_bias,
                                **module_kwargs
                            )
                            loras.append(lora)
                            if selected_class is LokrModule:
                                try:
                                    lora_shape_dict[lora_name] = [list(lora.lokr_w1.weight.shape), list(lora.lokr_w2.weight.shape)]
                                except:
                                    pass
                            else:
                                if self.full_rank:
                                    lora_shape_dict[lora_name] = [list(lora.lora_down.weight.shape)]
                                else:
                                    lora_shape_dict[lora_name] = [list(lora.lora_down.weight.shape), list(lora.lora_up.weight.shape)]

                        elif is_full_layer and not skip:
                            if self.only_if_contains is not None:
                                if not any([word in clean_name for word in self.only_if_contains]) and not any([word in lora_name for word in self.only_if_contains]):
                                    continue

                            if layer_filter.excludes(clean_name):
                                continue
                            lora = FullModule(
                                lora_name,
                                child_module,
                                self.multiplier,
                                network=self,
                                parent=module,
                            )
                            loras.append(lora)
                            lora_shape_dict[lora_name] = [list(lora.diff.shape)]
            return loras, skipped

        text_encoders = text_encoder if type(text_encoder) == list else [text_encoder]

        # create LoRA for text encoder
        # 毎回すべてのモジュールを作るのは無駄なので要検討
        self.text_encoder_loras = []
        skipped_te = []
        if train_text_encoder:
            for i, text_encoder in enumerate(text_encoders):
                if not use_text_encoder_1 and i == 0:
                    continue
                if not use_text_encoder_2 and i == 1:
                    continue
                if len(text_encoders) > 1:
                    index = i + 1
                    print(f"create LoRA for Text Encoder {index}:")
                else:
                    index = None
                    print(f"create LoRA for Text Encoder:")

                replace_modules = LoRANetwork.TEXT_ENCODER_TARGET_REPLACE_MODULE

                if self.is_pixart:
                    replace_modules = ["T5EncoderModel"]

                text_encoder_loras, skipped = create_modules(False, index, text_encoder, replace_modules)
                self.text_encoder_loras.extend(text_encoder_loras)
                skipped_te += skipped
        print(f"create LoRA for Text Encoder: {len(self.text_encoder_loras)} modules.")

        # extend U-Net target modules if conv2d 3x3 is enabled, or load from weights
        target_modules = list(target_lin_modules)
        if modules_dim is not None or self.conv_lora_dim is not None or conv_block_dims is not None:
            target_modules += target_conv_modules

        if is_v3:
            target_modules = ["SD3Transformer2DModel"]

        if is_pixart:
            target_modules = ["PixArtTransformer2DModel"]

        if is_auraflow:
            target_modules = ["AuraFlowTransformer2DModel"]

        if is_flux:
            target_modules = ["FluxTransformer2DModel"]
        
        if is_lumina2:
            target_modules = ["Lumina2Transformer2DModel"]

        if train_unet:
            self.unet_loras, skipped_un = create_modules(True, None, unet, target_modules)
        else:
            self.unet_loras = []
            skipped_un = []
        print(f"create LoRA for U-Net: {len(self.unet_loras)} modules.")
        self._log_lora_scales("Created")
        layer_filter.report(len(self.unet_loras) + len(self.text_encoder_loras))

        skipped = skipped_te + skipped_un
        if varbose and len(skipped) > 0:
            print(
                f"because block_lr_weight is 0 or dim (rank) is 0, {len(skipped)} LoRA modules are skipped / block_lr_weightまたはdim (rank)が0の為、次の{len(skipped)}個のLoRAモジュールはスキップされます:"
            )
            for name in skipped:
                print(f"\t{name}")

        self.up_lr_weight: List[float] = None
        self.down_lr_weight: List[float] = None
        self.mid_lr_weight: float = None
        self.block_lr = False

        # assertion
        names = set()
        for lora in self.text_encoder_loras + self.unet_loras:
            assert lora.lora_name not in names, f"duplicated lora name: {lora.lora_name}"
            names.add(lora.lora_name)

        if self.topk_lora is not None:
            sparse = sum(isinstance(m, TopKLoRAModule) for m in self.unet_loras)
            if not sparse:
                raise ValueError("No TopKLoRA targets matched. Check target and layer exclusions.")
            if self.network_type.lower() == "lokr" and sparse == len(self.unet_loras):
                raise ValueError("No LoKr layers left in hybrid mode. Select standalone TopKLoRA or check exclusions.")
            opt = self.topk_lora
            print(f"[TopKLoRA] {sparse} projections, {len(self.unet_loras)-sparse} LoKr, "
                  f"target={opt.target}, rank={opt.rank}, alpha={opt.resolved_alpha}, "
                  f"k={self.topk_k}->{opt.k}, activation={opt.activation}, gradient={opt.gradient}")

        if self.nora_mode != "off":
            self._report_nora_modules()

        if self.full_train_in_out:
            print("full train in out")
            # we are going to retrain the main in out layers for VAE change usually
            if self.is_pixart:
                transformer: PixArtTransformer2DModel = unet
                self.transformer_pos_embed = copy.deepcopy(transformer.pos_embed)
                self.transformer_proj_out = copy.deepcopy(transformer.proj_out)

                transformer.pos_embed = self.transformer_pos_embed
                transformer.proj_out = self.transformer_proj_out

            elif self.is_auraflow:
                transformer: AuraFlowTransformer2DModel = unet
                self.transformer_pos_embed = copy.deepcopy(transformer.pos_embed)
                self.transformer_proj_out = copy.deepcopy(transformer.proj_out)

                transformer.pos_embed = self.transformer_pos_embed
                transformer.proj_out = self.transformer_proj_out
            
            elif base_model is not None and base_model.arch == "wan21":
                transformer: WanTransformer3DModel = unet
                self.transformer_pos_embed = copy.deepcopy(transformer.patch_embedding)
                self.transformer_proj_out = copy.deepcopy(transformer.proj_out)

                transformer.patch_embedding = self.transformer_pos_embed
                transformer.proj_out = self.transformer_proj_out

            else:
                unet: UNet2DConditionModel = unet
                unet_conv_in: torch.nn.Conv2d = unet.conv_in
                unet_conv_out: torch.nn.Conv2d = unet.conv_out

                # clone these and replace their forwards with ours
                self.unet_conv_in = copy.deepcopy(unet_conv_in)
                self.unet_conv_out = copy.deepcopy(unet_conv_out)
                unet.conv_in = self.unet_conv_in
                unet.conv_out = self.unet_conv_out

    def set_topk_progress(self, step, total):
        if self.topk_lora is None:
            return
        k = self.topk_lora.k_at(step, total)
        if self.topk_k != k or step == 0:
            print(f"[TopKLoRA] step {step}/{total}, active k={k}/{self.topk_lora.rank}")
            schedule = getattr(self, "_anima_topk_schedule", None)
            if schedule is not None:
                schedule.update(k)
        self.topk_k = k

    def _report_nora_modules(self):
        all_modules = self.get_all_modules()
        nora_modules = [m for m in all_modules if getattr(m, "nora_mode", "off") != "off"]
        if len(nora_modules) == 0:
            raise ValueError(f"network.nora={self.nora_mode} was requested but no LoRA modules were created")
        num_conv = sum(m.lora_down.weight.dim() == 4 for m in nora_modules)
        gains = sorted(nora_gain(m.lora_down.weight) for m in nora_modules)
        print(
            f"NoRA ({self.nora_mode}): {len(nora_modules) - num_conv} Linear + {num_conv} Conv LoRA modules, "
            f"{len(all_modules) - len(nora_modules)} full-weight modules unchanged"
        )
        # With AdamW, a down projection that is c times larger scales the effective
        # up-projection learning rate by about c (and, for init, A's own by 1/c).
        print(
            f"  A column norm vs default LoRA init: x{gains[0]:.1f} min / x{gains[len(gains) // 2]:.1f} median / "
            f"x{gains[-1]:.1f} max. Re-tune the learning rate instead of reusing the LoRA one (try 1x, 1/3, 1/10)."
        )
        if self.nora_mode == "continuous" and self.use_dora:
            print("  DoRA raw A uses kaiming init (paper setting), not the default DoRA randn/sqrt(rank).")
        scales = sorted({round(m.scale, 6) for m in nora_modules})
        if scales != [1.0]:
            print(f"  NoRA expects alpha == rank (scale 1), but module scales are {scales}.")

    def prepare_optimizer_params(self, text_encoder_lr, unet_lr, default_lr):
        # call Lora prepare_optimizer_params
        all_params = super().prepare_optimizer_params(text_encoder_lr, unet_lr, default_lr)

        if self.full_train_in_out:
            base_model = self.base_model_ref() if self.base_model_ref is not None else None
            if self.is_pixart or self.is_auraflow or self.is_flux or (base_model is not None and base_model.arch == "wan21"):
                all_params.append({"lr": unet_lr, "params": list(self.transformer_pos_embed.parameters())})
                all_params.append({"lr": unet_lr, "params": list(self.transformer_proj_out.parameters())})
            else:
                all_params.append({"lr": unet_lr, "params": list(self.unet_conv_in.parameters())})
                all_params.append({"lr": unet_lr, "params": list(self.unet_conv_out.parameters())})

        return all_params

