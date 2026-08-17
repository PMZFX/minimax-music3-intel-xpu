from dataclasses import dataclass


DIT = "minimax_music3_dit_fp16.safetensors"
ENCODER = "minimax_music3_text_encoder_pruned_int8_convrot.safetensors"
DAV = "minimax_music3_dav.safetensors"


@dataclass(frozen=True)
class GenerationRequest:
    caption: str
    lyrics: str
    seconds: float
    seed: int
    output_prefix: str = "minimax_music3"


def build_workflow(request: GenerationRequest) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": DIT, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": ENCODER, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": DAV}},
        "4": {
            "class_type": "MiniMaxMusic3TextEncode",
            "inputs": {
                "clip": ["2", 0],
                "caption": request.caption,
                "lyrics": request.lyrics,
                "seed": request.seed,
                "max_duration": request.seconds,
                "cfg_scale": 1.7,
                "top_k": 50,
            },
        },
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "EmptyMiniMaxMusic3LatentAudio", "inputs": {"seconds": ["4", 1], "batch_size": 1}},
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": request.seed,
                "steps": 30,
                "cfg": 1.7,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "denoise": 1.0,
            },
        },
        "8": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {
            "class_type": "SaveAudio",
            "inputs": {"audio": ["8", 0], "filename_prefix": f"minimax_staging/{request.output_prefix}"},
        },
    }

