# MiniMax Music 3 on Intel Arc Pro B70

This workspace runs MiniMax Music 3 through ComfyUI's native PyTorch XPU path,
behind a purpose-built music interface. It deliberately avoids CUDA emulation:
attention, quantized model operations, offloading, and memory accounting use
ComfyUI's Intel XPU support directly.

![MiniMax Music 3 Battlemage Studio](docs/studio-ui.png)

The selected model bundle is approximately 14.3 GB:

- int8/pruned autoregressive text-and-music encoder (~9.2 GB)
- fp16 diffusion transformer (~4.9 GB)
- DAV audio decoder (~217 MB)

It has been tested end-to-end on dual 31.9 GiB Arc Pro B70 cards. ComfyUI loads
the stages sequentially, so one generation process uses one card while a second
process can run independently on the other.

The project-local virtual environment inherits only the known-good PyTorch XPU
runtime from the existing `imggen` environment. Project-specific ComfyUI
packages are installed in `.venv`, so that shared environment is not modified.

## Run

```bash
.venv/bin/python scripts/doctor.py
./run_ui.sh
```

Open <http://127.0.0.1:7860>. The studio UI provides music direction presets,
lyrics and structure editing, instrumental mode, approximate ending-time goals,
live pipeline progress, playback, and FLAC downloads—without exposing the
underlying ComfyUI graph.

The length goal is intentionally described as approximate. Music 3 can choose
to emit its end token early, so the studio adds an arrangement timeline to the
caption and expands instrumental structure tags. Instrumentals use the target
as an exact generation ceiling. Vocal songs may get modest completion headroom;
**Relaxed**, **Balanced**, and **Strong** tune it, with Strong using the exact
target ceiling. Turn **Guide ending** off to recover the original
maximum-duration behavior. A configurable 1.5–5 second ending safety fade is
also available (3 seconds by default) to prevent an audible hard cut when the
model reaches its ceiling before completing the planned outro. This uses local
`ffmpeg`/`ffprobe` during output materialization.

## Optional writing assistant on GPU 1

The studio can use a controller-owned OpenAI-compatible Qwen endpoint for style
ideas, Music 3 caption enhancement, original lyrics, and song structure. Its
three UI modes are explicit:

- **Off** — no assistant request can run.
- **Fill blanks** — populate an empty field without replacing authored work.
- **Improve existing** — revise the current field when its action is clicked.

On this dual-B70 workstation, the default is the Qwen replica pinned to GPU 1,
leaving Music 3 on GPU 0:

```text
http://127.0.0.1:8012/v1
```

The studio does not start, stop, or repair Qwen; that remains the Qwen
controller's job. Portable installations can point at another compatible
service without changing code:

```bash
MINIMAX_ASSISTANT_URL=http://127.0.0.1:8012/v1 \
MINIMAX_ASSISTANT_MODEL=qwen3.8-27b-code-fast \
./run_ui.sh
```

The output directory is editable under **Settings**. Its initial default is:

```text
/home/kato/Music/MiniMax_Music_3_Outputs
```

For a command-line/API smoke render, leave ComfyUI running and use:

```bash
./generate.py \
  --caption "A warm ambient instrumental with soft piano and analog pads" \
  --lyrics $'[Intro]\n(instrumental)' \
  --seconds 4 \
  --seed 7
```

Outputs are written below `ComfyUI/output/audio/`.

## GPU selection

The launcher defaults to the first B70. Select the second physical card with:

```bash
MINIMAX_XPU=1 ./launch.sh --port 8189
```

One backend process uses one GPU at a time. Two independent launchers can use
both B70s concurrently. The CUDA-oriented SGLang-Omni implementation can split
the AR and acoustic stages across two cards, but currently depends on CUDA
graphs and CUDA-specific SGLang kernels. The native ComfyUI path is the working
baseline for this machine.

## Recreate the setup

ComfyUI is pinned as a Git submodule. Clone recursively, then recreate the
environment and download the same model variants:

```bash
git clone --recurse-submodules https://github.com/PMZFX/minimax-music3-intel-xpu.git
cd minimax-music3-intel-xpu
./setup.sh
.venv/bin/python download_models.py
./run_ui.sh
```

`setup.sh` uses the known-good local `imggen` XPU Python on this workstation.
Elsewhere, activate a Python 3.12 environment containing PyTorch XPU first, or
set `XPU_PYTHON=/path/to/python` explicitly. Approximately 15 GB is required
for the selected checkpoints.

`launch.sh` applies the B70-CUDA project's validated runtime policy
`SYCL_UR_USE_LEVEL_ZERO_V2=0` process-locally. Do not source the system oneAPI
environment; the PyTorch XPU wheels carry their matching SYCL runtime.

## Components

- `web/` — focused local studio UI and API
- `minimax_workflow.py` — the hidden, reproducible inference graph
- `run_ui.sh` — starts the ComfyUI backend and studio frontend together
- `launch.sh` — lower-level XPU backend launcher
- `generate.py` — scriptable generation client
- `scripts/doctor.py` — model, runtime, and dual-B70 verification

Model checkpoints are downloaded separately and are never committed.

## Validated result

The included web path generated a 3.994-second, 44.1 kHz stereo FLAC on
`xpu:0`. The AR composer, 30-step fp16 flow-matching stage, and DAV waveform
decoder all executed successfully on the B70. `scripts/doctor.py` also performs
asserted tensor work on every visible B70 rather than treating enumeration as a
pass.

## Upstream projects and licenses

This repository's original launcher, web UI, workflow adapter, and tests are
MIT licensed. ComfyUI is included as a pinned submodule and remains under its
own GPL-3.0 license. MiniMax Music 3 checkpoints are downloaded separately from
Hugging Face and remain governed by MiniMax's model license; they are not
redistributed here.
