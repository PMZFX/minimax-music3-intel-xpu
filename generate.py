#!/usr/bin/env python3
import argparse
import json
import time
import urllib.error
import urllib.request
import uuid

from minimax_workflow import GenerationRequest, build_workflow


def request_json(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a MiniMax Music 3 clip through a running ComfyUI server")
    parser.add_argument("--caption", required=True)
    parser.add_argument("--lyrics", required=True)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-prefix", default="audio/minimax_music3_xpu")
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    args = parser.parse_args()

    client_id = str(uuid.uuid4())
    try:
        request = GenerationRequest(args.caption, args.lyrics, args.seconds, args.seed, args.output_prefix)
        queued = request_json(f"{args.server}/prompt", {"prompt": build_workflow(request), "client_id": client_id})
    except urllib.error.URLError as error:
        parser.error(f"cannot reach ComfyUI at {args.server}: {error}")
    prompt_id = queued["prompt_id"]
    print(f"queued prompt {prompt_id}")

    while True:
        history = request_json(f"{args.server}/history/{prompt_id}")
        if prompt_id in history:
            record = history[prompt_id]
            status = record.get("status", {})
            if status.get("status_str") == "error":
                print(json.dumps(status, indent=2))
                return 1
            outputs = record.get("outputs", {})
            if outputs:
                print(json.dumps(outputs.get("9", outputs), indent=2))
                return 0
        time.sleep(2)


if __name__ == "__main__":
    raise SystemExit(main())
