from __future__ import annotations

import json
import os
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from minimax_workflow import GenerationRequest, build_workflow


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "web" / "static"
SETTINGS_PATH = ROOT / "settings.json"
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
DEFAULT_OUTPUT_DIRECTORY = "/home/kato/Music/MiniMax_Music_3_Outputs"
STAGING_DIRECTORY = ROOT / "ComfyUI" / "output" / "minimax_staging"
SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")

app = FastAPI(title="MiniMax Music 3 · Intel XPU", docs_url=None, redoc_url=None)


class Settings(BaseModel):
    output_directory: str = DEFAULT_OUTPUT_DIRECTORY

    @field_validator("output_directory")
    @classmethod
    def validate_output_directory(cls, value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError("output directory must be an absolute path")
        return str(path)


class GenerateBody(BaseModel):
    caption: str = Field(min_length=1, max_length=12_000)
    lyrics: str = Field(min_length=1, max_length=40_000)
    seconds: float = Field(ge=1.0, le=300.0)
    seed: int = Field(ge=0, le=0xFFFFFFFFFFFFFFFF)
    title: str = Field(default="minimax_music3", min_length=1, max_length=100)
    client_id: str = Field(min_length=1, max_length=100)


def load_settings() -> Settings:
    if not SETTINGS_PATH.exists():
        return Settings()
    try:
        return Settings.model_validate_json(SETTINGS_PATH.read_text())
    except (OSError, ValueError):
        return Settings()


def save_settings(settings: Settings) -> None:
    output = Path(settings.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(settings.model_dump_json(indent=2) + "\n")


def comfy_json(path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        f"{COMFY_URL}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError) as error:
        raise HTTPException(status_code=503, detail=f"ComfyUI backend unavailable: {error}") from error


def safe_title(value: str) -> str:
    cleaned = SAFE_FILENAME.sub("_", value.strip()).strip("._")
    return cleaned[:80] or "minimax_music3"


def materialize_outputs(prompt_id: str, record: dict[str, Any]) -> list[dict[str, Any]]:
    destination = Path(load_settings().output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    results = []
    for item in record.get("outputs", {}).get("9", {}).get("audio", []):
        filename = Path(str(item.get("filename", ""))).name
        source = STAGING_DIRECTORY / filename
        if not source.is_file():
            continue
        target = destination / filename
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            shutil.copy2(source, target)
        results.append(
            {
                "filename": filename,
                "path": str(target),
                "url": f"/api/audio/{urllib.parse.quote(filename)}",
                "prompt_id": prompt_id,
            }
        )
    return results


@app.get("/api/status")
def status() -> dict:
    stats = comfy_json("/system_stats")
    devices = stats.get("devices", [])
    return {
        "online": True,
        "device": devices[0].get("name", "Unknown accelerator") if devices else "No accelerator",
        "vram_total": devices[0].get("vram_total", 0) if devices else 0,
        "torch": stats.get("system", {}).get("pytorch_version", "unknown"),
    }


@app.get("/api/settings", response_model=Settings)
def get_settings() -> Settings:
    return load_settings()


@app.put("/api/settings", response_model=Settings)
def put_settings(settings: Settings) -> Settings:
    try:
        save_settings(settings)
    except OSError as error:
        raise HTTPException(status_code=400, detail=f"cannot create output directory: {error}") from error
    return settings


@app.post("/api/generate")
def generate(body: GenerateBody) -> dict:
    request = GenerationRequest(
        caption=body.caption.strip(),
        lyrics=body.lyrics.strip(),
        seconds=body.seconds,
        seed=body.seed,
        output_prefix=safe_title(body.title),
    )
    return comfy_json(
        "/prompt", {"prompt": build_workflow(request), "client_id": body.client_id}
    )


@app.get("/api/history/{prompt_id}")
def history(prompt_id: str) -> dict:
    records = comfy_json(f"/history/{urllib.parse.quote(prompt_id)}")
    record = records.get(prompt_id)
    if record is None:
        return {"state": "pending", "outputs": []}
    status_data = record.get("status", {})
    if status_data.get("status_str") == "error":
        return {"state": "error", "status": status_data, "outputs": []}
    outputs = materialize_outputs(prompt_id, record)
    return {"state": "complete" if outputs else "running", "outputs": outputs}


@app.get("/api/audio/{filename}")
def audio(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = Path(load_settings().output_directory) / safe_name
    if safe_name != filename or not path.is_file():
        raise HTTPException(status_code=404, detail="audio file not found")
    return FileResponse(path, media_type="audio/flac", filename=safe_name)


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")

