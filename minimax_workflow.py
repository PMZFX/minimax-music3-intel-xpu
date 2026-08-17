from dataclasses import dataclass
from typing import Literal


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
    length_guidance: bool = True
    adherence: Literal["relaxed", "balanced", "strong"] = "balanced"
    instrumental: bool = False


def duration_plan(seconds: float, adherence: str = "balanced", instrumental: bool = False) -> dict:
    """Turn a desired ending time into honest model guidance and a render cap."""
    target = max(1.0, min(300.0, float(seconds)))
    headroom = 0.0 if instrumental else {
        "relaxed": max(8.0, target * 0.12),
        "balanced": max(3.0, target * 0.05),
        "strong": 0.0,
    }.get(adherence, max(3.0, target * 0.05))
    cap = min(300.0, target + headroom)

    if target <= 35:
        sections = (("Intro", 0, 15), ("Main idea", 15, 72), ("Final statement", 72, 88), ("Outro", 88, 100))
    elif target <= 95:
        sections = (("Intro", 0, 10), ("Theme A", 10, 34), ("Theme B", 34, 58), ("Development", 58, 78), ("Final return", 78, 91), ("Outro", 91, 100))
    else:
        sections = (("Intro", 0, 8), ("Theme A", 8, 25), ("Theme B", 25, 43), ("Development", 43, 62), ("Bridge or breakdown", 62, 76), ("Final return", 76, 92), ("Outro", 92, 100))

    timeline = [
        {
            "name": name,
            "start": round(target * start / 100),
            "end": round(target * end / 100),
        }
        for name, start, end in sections
    ]
    clock = lambda value: f"{int(value) // 60}:{int(value) % 60:02d}"
    summary = ", ".join(
        f"{item['name']} {clock(item['start'])}-{clock(item['end'])}" for item in timeline
    )
    guidance = (
        f"Length goal: finish naturally near {clock(target)} ({round(target)} seconds). "
        f"Suggested timeline: {summary}. Keep developing the arrangement until the final return; "
        f"do not resolve early. Begin the outro near {clock(timeline[-1]['start'])} and end cleanly "
        f"around {clock(target)}."
    )
    return {"target_seconds": target, "max_duration": cap, "timeline": timeline, "guidance": guidance}


def instrumental_structure(plan: dict) -> str:
    lines = []
    for item in plan["timeline"]:
        lines.extend((f"[{item['name']}]", "(instrumental)", ""))
    return "\n".join(lines).rstrip()


def build_workflow(request: GenerationRequest) -> dict:
    plan = duration_plan(request.seconds, request.adherence, request.instrumental)
    caption = request.caption
    lyrics = request.lyrics
    max_duration = request.seconds
    if request.length_guidance:
        caption = f"{caption.rstrip()}\n\n{plan['guidance']}"
        max_duration = plan["max_duration"]
        if request.instrumental:
            lyrics = instrumental_structure(plan)
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": DIT, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": ENCODER, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": DAV}},
        "4": {
            "class_type": "MiniMaxMusic3TextEncode",
            "inputs": {
                "clip": ["2", 0],
                "caption": caption,
                "lyrics": lyrics,
                "seed": request.seed,
                "max_duration": max_duration,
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
