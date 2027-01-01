"""Bounded batches for Anima's frozen text models, with one file per caption."""
import torch


class AnimaConditionWriter:
    label = "Anima"

    def __init__(self, model):
        self.model = model
        self.pending = {}
        self.blank = None
        self.limit = model.anima_options.cache_batch_size
        if (model.model_config.low_vram or model.model_config.layer_offloading or
                not self.supports_batch(model)):
            self.limit = 1
        model.print_and_status_update(f"[{self.label}] Conditioning precompute batch size={self.limit}")

    @staticmethod
    def supports_batch(model):
        # Cropping is only valid when both tokenizers pad on the right.
        return model.pipeline.tokenizer.padding_side == "right" and model.t5_tokenizer.padding_side == "right"

    def add(self, targets):
        for path, caption in targets:
            # Empty Qwen prompts have no unmasked input tokens. With mixed
            # padding some kernels produce a different first hidden state.
            if not caption:
                if self.blank is None:
                    self.blank = self.model.encode_prompt_for_cache("").to("cpu")
                self.blank.save(path)
                continue
            self.pending[path] = caption
            if len(self.pending) >= self.limit:
                self.flush()

    def flush(self):
        # Do not retain any moving dataset items, only their concrete paths and text.
        while self.pending:
            paths = list(self.pending)[:self.limit]
            captions = [self.pending[p] for p in paths]
            try:
                self._write(paths, captions)
            except torch.cuda.OutOfMemoryError:
                if len(paths) == 1:
                    raise
                self.limit = max(1, len(paths) // 2)
                self.model.print_and_status_update(f"[{self.label}] Retrying text cache with batch size={self.limit}")
                continue
            for path in paths:
                del self.pending[path]

    def _write(self, paths, captions):
        if len(paths) == 1:
            self.model.encode_prompt_for_cache(captions[0]).save(paths[0])
            return
        # Encode identical strings once per group. Move to CPU before
        # slicing so there are no per-row GPU synchronizations.
        unique = list(dict.fromkeys(captions))
        batch = self.model.encode_prompt_for_cache(unique).to("cpu")
        rows = {}
        for i, caption in enumerate(unique):
            q = int(batch.attention_mask[i].sum())
            t = int(batch.t5_attention_mask[i].sum())
            rows[caption] = type(batch)(
                batch.text_embeds[i:i+1, :q], batch.t5_input_ids[i:i+1, :t],
                batch.attention_mask[i:i+1, :q], batch.t5_attention_mask[i:i+1, :t],
                batch.conditioned[i:i+1, :t],
            )
        for path, caption in zip(paths, captions):
            rows[caption].save(path)
