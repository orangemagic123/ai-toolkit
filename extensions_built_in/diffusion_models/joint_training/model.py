"""Training-only integration for joint image/text diffusion transformers."""
import torch

from ..anima.conditioning_cache import AnimaConditionWriter


class JointConditionWriter(AnimaConditionWriter):
    """Keep variable-length features. Never precompute a trainable DiT text stem."""
    def __init__(self, model):
        self.label = model.joint_label
        super().__init__(model)

    @staticmethod
    def supports_batch(model):
        # Both encoders already return one unpadded tensor per caption.
        return True

    def _write(self, paths, captions):
        from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
        unique = list(dict.fromkeys(captions))
        encoded = self.model.encode_prompt_for_cache(unique).to("cpu")
        if len(encoded.text_embeds) != len(unique):
            raise ValueError(f"{self.label} returned an unexpected number of text embeddings")
        rows = dict(zip(unique, AdvancedPromptEmbeds.split_prompt_embeds(encoded, len(unique))))
        for path, caption in zip(paths, captions):
            rows[caption].save(path)


class JointTrainingMixin:
    anima_options = None
    training_loop = None
    token_folding = None
    joint_memory = None
    joint_checkpointing = None
    joint_accelerated = False

    @property
    def cache_conditioning(self):
        opt = self.anima_options
        return bool(opt and opt.enabled and opt.cache_conditioning)

    def new_conditioning_cache_writer(self):
        return JointConditionWriter(self)

    @torch.no_grad()
    def encode_prompt_for_cache(self, caption):
        return self.encode_prompt(caption)

    def configure_training_loop(self, config):
        from ..anima.training_loop import AnimaTrainingLoop, LoopSettings
        opt = LoopSettings.parse(config, max_blocks=self.joint_depth)
        cfg = self.model_config
        if opt.enabled and cfg.compile and not cfg.block_compile:
            raise ValueError(f"{self.joint_label} Loop requires block compilation or Compile Model off.")
        if opt.enabled and cfg.layer_offloading and cfg.layer_offloading_transformer_percent > 0:
            raise ValueError(f"Disable transformer layer offloading for {self.joint_label} Loop.")
        self.training_loop = AnimaTrainingLoop(opt, label=self.joint_label) if opt.enabled else None

    def install_training_optimizations(self, train, network, *, checkpointing=None):
        transformer = self.unet_unwrapped
        blocks = transformer.blocks if self.arch == "krea2" else transformer.layers
        log = self.print_and_status_update
        self.joint_checkpointing = checkpointing
        if self.training_loop is not None:
            self.training_loop.opt.check_depth(len(blocks))
            log(self.training_loop.report())
        opt = self.anima_options
        if not opt or not opt.enabled:
            return None
        if opt.folding:
            from .tokens import JointReduction
            self.token_folding = JointReduction(opt, train.steps, log, self.joint_label)
        from .optimizations import install
        self.joint_memory = install(self, transformer, blocks, train, network)
        self.joint_accelerated = getattr(transformer, "_joint_accelerated", False)
        return self.joint_memory

    def joint_prediction_options(self, timestep, rows, supervision=None):
        if not torch.is_grad_enabled():
            return {}
        loop = mask = None
        if self.training_loop is not None:
            loop, mask = self.training_loop.select(timestep, rows)
        reduction = self.token_folding
        if not self.joint_accelerated and loop is None and not (reduction and reduction.active):
            return {}
        from .execution import JointPrediction
        return {"joint_prediction": JointPrediction(
            self.arch, loop, mask, reduction if reduction and reduction.active else None,
            self.joint_memory, self.joint_checkpointing, accelerated=self.joint_accelerated,
            supervision=supervision if loop and loop.auxiliary_passes else None,
        )}
