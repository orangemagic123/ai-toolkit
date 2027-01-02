"""Optional latent perceptual loss. Import the decoder only for enabled runs."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DecoderLossConfig:
    weight: float = 0.0
    sigma_max: float = 0.5
    crop_size: int = 512  # pixels, independent of VAE packing
    crops: int = 2

    def workspace_mib(self, arch):
        """Conservative RS planning allowance for one crop, not a VRAM guarantee.

        Three banks of features (target/prediction/VJP), intermediates and
        FP32 error chunks. Decoder parameters are already in the live budget.
        Neither batch size nor crop count multiplies this serial workspace.
        """
        if not self.weight:
            return 0
        width = 128 if arch.split(":")[0] == "moss_image" else 96
        cells = (self.crop_size // 8) ** 2
        elements = cells * width * (4 + 4 + 4 * 4 + 2 * 16 + 64)
        return 256 + math.ceil(20 * elements / 2 ** 20)

    @classmethod
    def from_train(cls, train, arch):
        def number(name):
            key = "decoder_loss_" + name
            value = getattr(train, key, getattr(cls, name))
            try:
                if not isinstance(value, bool) and math.isfinite(float(value)):
                    return float(value)
            except (TypeError, ValueError, OverflowError):
                pass
            raise ValueError(f"train.{key} must be a finite number")

        weight = number("weight")
        if weight == 0:
            return cls()
        if weight < 0:
            raise ValueError("train.decoder_loss_weight must be non-negative")
        if str(arch).split(":")[0] not in ("anima", "krea2", "moss_image"):
            raise ValueError("Decoder LPL requires Anima, Krea2 or MOSS-Image")
        if getattr(train, "loss_type", None) == "mean_flow":
            raise ValueError("Decoder LPL requires a flow velocity prediction, not MeanFlow")
        sigma = number("sigma_max")
        size = number("crop_size")
        crops = number("crops")
        if not 0 < sigma <= 1:
            raise ValueError("train.decoder_loss_sigma_max must be in (0, 1]")
        if size < 128 or size % 16:
            raise ValueError("train.decoder_loss_crop_size must be a multiple of 16, at least 128 px")
        if crops < 1 or not crops.is_integer():
            raise ValueError("train.decoder_loss_crops must be a positive integer")
        return cls(weight, sigma, int(size), int(crops))
