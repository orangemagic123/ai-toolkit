"""Opt-in DiT training accelerations. No torch/diffusers imports at config time."""
from dataclasses import dataclass


JOINT_ARCHES = ("krea2", "moss_image")


@dataclass(frozen=True)
class AnimaOptions:
    enabled: bool = False
    attention: str = "auto"
    fuse_qkv: bool = True
    dynamic_sequence: bool = True
    fast_lokr: bool = True
    cache_conditioning: bool = False
    cache_batch_size: int = 8
    caption_variants: int = 4
    rs_memory: bool = False
    rs_replay: bool = False
    rs_reserve_mib: int = 2048
    rs_lora: bool = False
    rs_norm: bool = False
    fold_mode: str = "off"
    fold_dense_tail: int = 0
    fold_direct: bool = False

    @property
    def folding(self):
        return self.enabled and self.fold_mode != "off"

    @classmethod
    def parse(cls, raw, *, arch=None):
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("train.anima_optimizations must be a mapping")
        if arch in JOINT_ARCHES:
            # Krea GQA packing creates a large weight buffer. MOSS is already fused.
            raw = {"fuse_qkv": False, **raw}
        try:
            opt = cls(**raw)
        except TypeError as exc:
            raise ValueError(f"Invalid train.anima_optimizations: {exc}") from exc
        for field in ("enabled", "fuse_qkv", "dynamic_sequence", "fast_lokr", "cache_conditioning",
                      "rs_memory", "rs_replay", "rs_lora", "rs_norm", "fold_direct"):
            if type(getattr(opt, field)) is not bool:
                raise ValueError(f"anima_optimizations.{field} must be true or false")
        if opt.fold_mode not in ("off", "fold", "route"):
            raise ValueError("anima_optimizations.fold_mode must be off, fold or route")
        if type(opt.fold_dense_tail) is not int or not 0 <= opt.fold_dense_tail <= 2_147_483_647:
            raise ValueError("anima_optimizations.fold_dense_tail must be a non-negative 32-bit integer")
        if type(opt.rs_reserve_mib) is not int or not 0 <= opt.rs_reserve_mib <= 1048576:
            raise ValueError("anima_optimizations.rs_reserve_mib must be an integer from 0 to 1048576")
        if opt.attention not in ("auto", "native", "flash", "cudnn"):
            raise ValueError("anima_optimizations.attention must be auto, native, flash or cudnn")
        for field in ("caption_variants", "cache_batch_size"):
            value = getattr(opt, field)
            if type(value) is not int or not 1 <= value <= 32:
                raise ValueError(f"anima_optimizations.{field} must be an integer from 1 to 32")
        return opt

    def check_fold_steps(self, steps):
        if self.folding and (type(steps) is not int or self.fold_dense_tail >= steps):
            raise ValueError(f"fold_dense_tail ({self.fold_dense_tail}) must be smaller than "
                             f"the total number of training steps ({steps})")

    def configure(self, model, train, network, *, arch=None):
        if not self.enabled:
            return
        if model.arch not in ("anima", *JOINT_ARCHES):
            raise ValueError("train.anima_optimizations requires Anima, Krea 2 or MOSS-Image")
        if self.folding:
            if model.arch == "anima" and (arch or model.arch) != "anima":
                raise ValueError("Anima token reduction requires 28-block Anima Base")
            if network is None or not getattr(train, "train_unet", True):
                raise ValueError("Image token reduction requires a transformer adapter training job")
            loop = getattr(train, "anima_loop", None)
            if loop is not None and not isinstance(loop, dict):
                raise ValueError("train.anima_loop must be a mapping")
            if model.compile and not model.block_compile:
                raise ValueError("Image token reduction requires block compilation or Compile Model off")
            if model.layer_offloading and getattr(model, "layer_offloading_transformer_percent", 1) > 0:
                raise ValueError("Disable transformer layer offloading before using image token reduction")
            if getattr(train, "train_duration_unit", "steps") != "epochs":
                self.check_fold_steps(train.steps)
        if self.cache_conditioning:
            if (network is None or train.train_text_encoder or
                    model.model_kwargs.get("train_text_conditioner", False)):
                raise ValueError("Conditioning cache requires adapter training with a frozen text encoder")
            if train.short_and_long_captions or train.short_and_long_captions_encoder_split:
                raise ValueError("The conditioning cache is incompatible with dual captions")
            train.cache_text_embeddings = True

    def prepare_dataset(self, dataset):
        if not (self.enabled and self.cache_conditioning):
            return
        stochastic = (dataset.get("shuffle_caption", dataset.get("shuffle_tokens"))
                      or float(dataset.get("token_dropout_rate", 0)) > 0
                      or dataset.get("random_triggers"))
        dataset["_anima_caption_variants"] = self.caption_variants if stochastic else 1
