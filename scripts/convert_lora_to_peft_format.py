"""Make a separate inference copy for Diffusers loaders that reject/ignore .alpha."""

import argparse
import re
from pathlib import Path

from safetensors.torch import load_file, save_file


def _legacy_flux_key(key):
    if not key.startswith("lora_transformer_"):
        return key
    key = key.replace("lora_transformer_", "transformer.", 1)
    key = re.sub(r"transformer_blocks_(\d+)_", r"transformer_blocks.\1.", key)
    key = key.replace("lora_down", "lora_A").replace("lora_up", "lora_B")
    key = key.replace("_lora", ".lora").replace("attn_", "attn.").replace("ff_", "ff.")
    key = key.replace("context_net_", "context.net.").replace("0_proj", "0.proj")
    key = key.replace("norm_linear", "norm.linear").replace("norm_out_linear", "norm_out.linear")
    return key.replace("to_out_", "to_out.")


def convert_to_peft(state_dict):
    """Keep the pipeline's key mapping, folding each alpha into B exactly once."""
    converted = {_legacy_flux_key(k): v for k, v in state_dict.items()}
    if not any(k.endswith(".lora_A.weight") for k in converted):
        raise ValueError("Expected LoRA A/B weights or a legacy Flux LoRA")
    for key in list(converted):
        prefix, _, suffix = key.rpartition(".")
        if suffix == "alpha":
            a = converted[f"{prefix}.lora_A.weight"]
            b_key = f"{prefix}.lora_B.weight"
            b = converted[b_key]
            scale = converted.pop(key).item() / a.shape[0]
            converted[b_key] = (b.float() * scale).to(b.dtype)
        elif suffix in ("dora_scale", "magnitude"):
            converted[f"{prefix}.lora_magnitude_vector"] = converted.pop(key).reshape(-1)
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path)
    parser.add_argument("output_path", type=Path)
    args = parser.parse_args()
    if args.input_path.resolve() == args.output_path.resolve():
        parser.error("Use a separate output file to preserve the training checkpoint.")
    save_file(convert_to_peft(load_file(args.input_path)), args.output_path, metadata={"format": "pt"})
    print(f"Saved to {args.output_path}")


if __name__ == "__main__":
    main()
