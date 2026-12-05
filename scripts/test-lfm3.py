#!/usr/bin/env python3
"""Stage 1 verification: LFM3-VL health, tool calling, multimodal grounding, and 2-slot concurrency."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path

import httpx

BASE_URL = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:8081/v1")
MODEL = "LiquidAI/LFM3-VL-2B-GGUF:Q4_0"


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        print("1. Checking /v1/models ...")
        models = (await client.get(f"{BASE_URL}/models")).json()
        print("   models:", [m.get("id") for m in models.get("data", [])])

        print("2. Testing Tool Calling ...")
        tc_resp = await client.post(
            f"{BASE_URL}/chat/completions",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "Check GPU status using the tool."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_gpu_status",
                            "description": "Query NVIDIA GPU memory usage",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                "tool_choice": "auto",
            },
        )
        tc_resp.raise_for_status()
        print("   tool_call choice:", json.dumps(tc_resp.json()["choices"][0]["message"], ensure_ascii=False))

        print("3. Testing Multimodal Desktop Grounding (grim + 0..1000 coords) ...")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            shot_path = Path(tmp.name)
        subprocess.run(["grim", str(shot_path)], check=True)
        b64 = base64.b64encode(shot_path.read_bytes()).decode("ascii")
        shot_path.unlink(missing_ok=True)

        mm_resp = await client.post(
            f"{BASE_URL}/chat/completions",
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": 'Locate the center of the main window or taskbar. Reply ONLY JSON {"x": <0-1000>, "y": <0-1000>}.',
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }
                ],
            },
        )
        mm_resp.raise_for_status()
        print("   grounding reply:", mm_resp.json()["choices"][0]["message"]["content"])

        print("4. Testing 2-slot parallel concurrency ...")
        req = lambda idx: client.post(
            f"{BASE_URL}/chat/completions",
            json={
                "model": MODEL,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"Reply with the number {idx} only."}],
            },
        )
        r1, r2 = await asyncio.gather(req(1), req(2))
        print("   slot 1:", r1.json()["choices"][0]["message"]["content"].strip())
        print("   slot 2:", r2.json()["choices"][0]["message"]["content"].strip())

    print("5. Current GPU VRAM usage:")
    subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        check=False,
    )


if __name__ == "__main__":
    asyncio.run(main())
