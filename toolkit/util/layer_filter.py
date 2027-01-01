"""Layer selection on dotted module paths, before adapter names are flattened."""

from typing import Iterable, Optional


LAYER_GROUPS = {"adaln", "self_attn", "cross_attn", "mlp", "io_embedders"}

_EMBEDDERS = {
    "patch_embed", "patch_embedding", "pos_embed", "time_embed", "time_embedding",
    "time_text_embed", "time_caption_embed", "condition_embedder", "context_embedder",
    "time_embedder", "timestep_embedder", "text_embedder", "image_embedder",
    "x_embedder", "t_embedder", "y_embedder", "cap_embedder", "siglip_embedder",
    "all_x_embedder", "txt_in", "img_in", "time_in", "vector_in", "guidance_in",
    "final_layer", "all_final_layer", "norm_out", "conv_in", "conv_out",
    "add_embedding", "class_embedding", "encoder_hid_proj",
}
_MODULATION = {
    "adaln_modulation", "adaln_modulation_self_attn", "adaln_modulation_cross_attn",
    "adaln_modulation_mlp", "modulation", "img_mod", "txt_mod", "adaln_single",
}
_NORM = {"norm", "norm1", "norm2", "norm3", "norm1_context", "norm_out"}
_CONTEXT_PROJECTIONS = {"add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "to_added_kv"}


def layer_groups(name: str, *, sd3=False, lumina2=False, arch=None) -> set[str]:
    # Match entire components. In particular, adaln_modulation_self_attn
    # is a modulation layer, and an embedder's internal MLP is not a block FFN.
    path = name.lower().split(".")
    parts = set(path)
    if arch == "krea2":
        if parts & {"txtfusion", "txtmlp", "tmlp", "first", "last"}:
            return {"io_embedders"}
        if parts & {"mod", "tproj"}:
            return {"adaln"}
    if arch == "moss_image":
        if parts & {"video_embedder", "final_linear_video", "final_norm_video"}:
            return {"io_embedders"}
        if parts & {"shared_block_modulation", "video_head_modulation"}:
            return {"adaln"}
        if "layers" in parts and "proj" in parts:
            if path[-1] in {"qkv", "o"}:
                return {"self_attn"}
            if path[-1] in {"ffn_up_gate", "ffn_down"}:
                return {"mlp"}
    groups = set()
    norm_linear = len(path) >= 2 and path[-2] in _NORM and path[-1] in {"linear", "linear_1", "linear_2"}
    if lumina2 and path[-2:] == ["norm_out", "linear_2"]:
        norm_linear = False  # Lumina puts the final output projection inside norm_out.
    if parts & _MODULATION or norm_linear or path[-2:] == ["condition_embedder", "time_proj"]:
        groups.add("adaln")

    # Flux single blocks have a fused attention + MLP proj_out inside the block.
    if parts & _EMBEDDERS or (
        path[-1] in {"proj_in", "proj_out"}
        and not parts.intersection({"transformer_blocks", "single_transformer_blocks", "blocks", "layers", "attentions"})
    ):
        groups.add("io_embedders")
    if groups:
        return groups

    # Joint attention uses added projections for context. SD3.5's optional
    # second attention operates on the image stream only.
    if parts & _CONTEXT_PROJECTIONS or parts & {"cross_attn", "cross_attention", "txt_attn"}:
        return {"cross_attn"}
    if "attn2" in parts:
        return {"self_attn" if sd3 else "cross_attn"}
    if parts & {"attn1", "attn", "attention", "self_attn", "self_attention", "img_attn"}:
        return {"self_attn"}
    if parts & {"ff", "ffn", "ff_context", "mlp", "img_mlp", "txt_mlp", "feed_forward", "proj_mlp"}:
        return {"mlp"}
    return groups


class LayerFilter:
    def __init__(self, exclude_layer_groups: Optional[Iterable[str]], ignore_if_contains, base_model,
                 *, sd3=False, lumina2=False, arch=None):
        if isinstance(exclude_layer_groups, str):
            raise ValueError("exclude_layer_groups must be a list of layer group names")
        self.groups = set(exclude_layer_groups or ())
        unknown = self.groups - LAYER_GROUPS
        if unknown:
            raise ValueError(f"Unknown exclude_layer_groups: {sorted(unknown)}. Choose from {sorted(LAYER_GROUPS)}")
        if isinstance(ignore_if_contains, str):
            ignore_if_contains = ignore_if_contains.split(",")
        self.substrings = [s.strip() for s in (ignore_if_contains or ()) if s.strip()]
        self.convert = getattr(base_model, "_convert_diffusers_lora_key_to_comfy", None)
        self.comfy_prefix = getattr(base_model, "lora_keys_use_comfy_prefix", False)
        self.sd3 = sd3
        # Existing non-TopK checkpoints must retain their original layer set.
        self.arch = arch
        self.lumina2 = lumina2
        self.excluded = 0

    def excludes(self, name: str) -> bool:
        if self.groups and self.groups & layer_groups(name, sd3=self.sd3, lumina2=self.lumina2, arch=self.arch):
            self.excluded += 1
            return True
        if self.substrings:
            alias = name
            if callable(self.convert):
                alias = self.convert(name)
            elif self.comfy_prefix and name.startswith("transformer."):
                alias = "diffusion_model." + name.removeprefix("transformer.")
            if any(word in name or word in alias for word in self.substrings):
                self.excluded += 1
                return True
        return False

    def report(self, remaining: int):
        if self.groups or self.substrings:
            print(f"Layer exclusions: exclude_layer_groups={sorted(self.groups)}, "
                  f"ignore_if_contains={self.substrings}; excluded {self.excluded} modules, "
                  f"{remaining} modules remaining.")
