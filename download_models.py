#!/usr/bin/env python3
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent
FILES = (
    "diffusion_models/minimax_music3_dit_fp16.safetensors",
    "text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors",
    "vae/minimax_music3_dav.safetensors",
)


def main() -> None:
    destination = ROOT / "ComfyUI" / "models"
    snapshot_download(
        repo_id="Comfy-Org/MiniMax-Music-3",
        allow_patterns=list(FILES),
        local_dir=destination,
    )
    print(f"MiniMax Music 3 models ready in {destination}")


if __name__ == "__main__":
    main()

