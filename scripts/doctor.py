#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "ComfyUI/models/diffusion_models/minimax_music3_dit_fp16.safetensors": 4_914_197_682,
    "ComfyUI/models/text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors": 9_196_611_886,
    "ComfyUI/models/vae/minimax_music3_dav.safetensors": 216_696_128,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the MiniMax Music 3 Intel XPU setup")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("SYCL_UR_USE_LEVEL_ZERO_V2", "0")
    try:
        import torch
    except Exception as error:
        print(f"FAIL: cannot import torch: {error}", file=sys.stderr)
        return 1

    failures = []
    if "+xpu" not in torch.__version__:
        failures.append(f"torch is not an XPU build: {torch.__version__}")
    if not torch.xpu.is_available():
        failures.append("torch.xpu.is_available() is false")

    devices = []
    tensor_sums = []
    if torch.xpu.is_available():
        devices = [torch.xpu.get_device_name(index) for index in range(torch.xpu.device_count())]
        if not devices:
            failures.append("no XPU devices were enumerated")
        elif not all("B70" in name for name in devices):
            failures.append(f"unexpected XPU device set: {devices}")
        for index in range(len(devices)):
            value = torch.ones(1024, device=f"xpu:{index}").sum().item()
            tensor_sums.append(value)
            if value != 1024:
                failures.append(f"xpu:{index} tensor smoke returned {value}, expected 1024")

    for relative, expected_size in EXPECTED.items():
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing model: {relative}")
        elif path.stat().st_size != expected_size:
            failures.append(
                f"wrong size for {relative}: {path.stat().st_size} (expected {expected_size})"
            )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"torch={torch.__version__}")
        for index, name in enumerate(devices):
            total = torch.xpu.get_device_properties(index).total_memory / 2**30
            print(f"xpu:{index}={name} ({total:.1f} GiB, tensor_sum={tensor_sums[index]:.0f})")
        print("SYCL_UR_USE_LEVEL_ZERO_V2=0")
        print("models=ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
