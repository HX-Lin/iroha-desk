from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import httpx
from mcp.server.mcpserver import MCPServer
from PIL import Image

from .wayland_virtual_input import is_virtual_pointer_available, virtual_pointer_click

mcp = MCPServer("iroha-desktop-click")

DANGEROUS_PATTERNS = (
    r"\brm\s+-[^\n]*r",
    r"\bsudo\b",
    r"\bpkexec\b",
    r"\bdd\s+if=",
    r"\bmkfs\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bpoweroff\b",
    r"\bkill\s+-9\b",
    r"\bchmod\s+777\b",
)


def _stop_file() -> Path:
    return Path(os.getenv("IROHA_EMERGENCY_STOP_FILE", "/tmp/iroha-computer-use.stop"))


def is_emergency_stopped() -> bool:
    return _stop_file().exists()


def check_safety(text_or_action: str, confirmed: bool = False) -> tuple[bool, str]:
    if is_emergency_stopped():
        return False, f"Emergency stop active ({_stop_file()}). Run scripts/emergency-stop.sh --resume to clear."
    if not confirmed:
        for pat in DANGEROUS_PATTERNS:
            if re.search(pat, text_or_action, re.IGNORECASE):
                return False, f"Blocked high-risk action matching '{pat}'. Re-run with confirmed=True after user approval."
    return True, "ok"


def parse_normalized_coords(raw_text: str) -> tuple[float, float] | None:
    """Parse [x, y] in 0..1000 or 0.0..1.0 from LFM3-VL output into [0.0, 1.0]."""
    x_val: float | None = None
    y_val: float | None = None

    json_match = re.search(r"\{[^{}]*\}", raw_text)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if "x" in obj and "y" in obj:
                def _to_num(v: object) -> float | None:
                    if isinstance(v, (int, float)):
                        return float(v)
                    if isinstance(v, str):
                        return float(v)
                    if isinstance(v, list) and v:
                        nums = [float(item) for item in v if isinstance(item, (int, float, str))]
                        return sum(nums) / len(nums) if nums else None
                    return None

                x_val = _to_num(obj["x"])
                y_val = _to_num(obj["y"])
        except Exception:
            pass

    if x_val is None or y_val is None:
        match = re.search(r"(-?\d+(?:\.\d+)?)\s*[,;:\s]\s*(-?\d+(?:\.\d+)?)", raw_text)
        if not match:
            return None
        x_val = float(match.group(1))
        y_val = float(match.group(2))

    if x_val > 1.0 or y_val > 1.0:
        x_val /= 1000.0
        y_val /= 1000.0
    x_norm = max(0.0, min(1.0, x_val))
    y_norm = max(0.0, min(1.0, y_val))
    return (round(x_norm, 4), round(y_norm, 4))


def detect_input_backend() -> str:
    if shutil.which("dotool"):
        return "dotool"
    if is_virtual_pointer_available():
        return "wayland-virtual-pointer"
    if shutil.which("ydotool"):
        return "ydotool"
    return "none"


def _primary_output_size() -> tuple[int, int]:
    try:
        proc = subprocess.run(["denialctl", "--json", "outputs"], capture_output=True, text=True, timeout=2.0)
        if proc.returncode == 0:
            data = json.loads(proc.stdout)
            primary = data.get("primary_output")
            for out in data.get("outputs", []):
                if out.get("name") == primary or out.get("enabled"):
                    w = int(out.get("logical_width") or out["current_mode"]["width"])
                    h = int(out.get("logical_height") or out["current_mode"]["height"])
                    return (w, h)
    except Exception:
        pass
    return (2560, 1440)


@mcp.tool()
def desktop_guardrail_status() -> str:
    """Report emergency stop state and available Wayland input backend."""
    return json.dumps(
        {
            "emergency_stopped": is_emergency_stopped(),
            "stop_file": str(_stop_file()),
            "input_backend": detect_input_backend(),
            "grim_available": shutil.which("grim") is not None,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def desktop_screenshot(output_path: str = "/tmp/iroha-desktop-latest.png") -> str:
    """Capture the current Wayland desktop screenshot using grim."""
    if not shutil.which("grim"):
        return json.dumps({"ok": False, "error": "grim not installed"}, ensure_ascii=False)
    out = Path(output_path)
    proc = subprocess.run(["grim", str(out)], capture_output=True, text=True)
    if proc.returncode != 0:
        return json.dumps({"ok": False, "error": proc.stderr.strip()}, ensure_ascii=False)
    with Image.open(out) as img:
        w, h = img.size
    return json.dumps({"ok": True, "path": str(out), "width": w, "height": h}, ensure_ascii=False)


@mcp.tool()
def desktop_ground_element(instruction: str) -> str:
    """Capture screen and ask local LFM3-VL for normalized (0..1) target coordinates."""
    shot = json.loads(desktop_screenshot())
    if not shot.get("ok"):
        return json.dumps(shot, ensure_ascii=False)

    img_bytes = Path(shot["path"]).read_bytes()
    b64 = base64.b64encode(img_bytes).decode("ascii")
    base_url = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:8081/v1").rstrip("/")
    model = os.getenv("LLAMA_MODEL", "LiquidAI/LFM3-VL-2B-GGUF:Q4_0")

    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 96,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f'Locate the center of the UI element: "{instruction}". Reply ONLY with a single JSON object containing integer coordinates from 0 to 1000, for example: {{"x": 500, "y": 15}}.',
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(f"{base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"LFM3-VL request failed: {exc}"}, ensure_ascii=False)

    coords = parse_normalized_coords(content)
    if coords is None:
        return json.dumps({"ok": False, "error": "Could not parse coordinates", "raw": content}, ensure_ascii=False)
    return json.dumps({"ok": True, "x_norm": coords[0], "y_norm": coords[1], "raw": content}, ensure_ascii=False)


@mcp.tool()
def desktop_click(
    x_norm: float,
    y_norm: float,
    button: Literal["left", "right", "middle"] = "left",
    double: bool = False,
) -> str:
    """Move pointer to normalized [0.0..1.0] coordinates and click via dotool or ydotool."""
    ok, reason = check_safety("desktop_click", confirmed=True)
    if not ok:
        return json.dumps({"ok": False, "error": reason}, ensure_ascii=False)

    x_clamped = max(0.0, min(1.0, x_norm))
    y_clamped = max(0.0, min(1.0, y_norm))
    backend = detect_input_backend()
    if backend == "dotool":
        cmds = [f"mouseto {x_clamped:.4f} {y_clamped:.4f}", f"click {button}"]
        if double:
            cmds.append(f"click {button}")
        proc = subprocess.run(["dotool"], input="\n".join(cmds) + "\n", text=True, capture_output=True)
        return json.dumps(
            {"ok": proc.returncode == 0, "backend": "dotool", "stderr": proc.stderr.strip()},
            ensure_ascii=False,
        )
    if backend == "wayland-virtual-pointer":
        return json.dumps(
            virtual_pointer_click(x_clamped, y_clamped, button=button, double=double),
            ensure_ascii=False,
        )
    if backend == "ydotool":
        w, h = _primary_output_size()
        px, py = int(x_clamped * w), int(y_clamped * h)
        btn_code = {"left": "0xC0", "right": "0xC1", "middle": "0xC2"}[button]
        subprocess.run(["ydotool", "mousemove", "--absolute", "-x", str(px), "-y", str(py)], check=False)
        proc = subprocess.run(["ydotool", "click", btn_code], capture_output=True, text=True)
        return json.dumps(
            {"ok": proc.returncode == 0, "backend": "ydotool", "px": [px, py], "stderr": proc.stderr.strip()},
            ensure_ascii=False,
        )
    return json.dumps(
        {"ok": False, "error": "Neither dotool nor ydotool is installed. Run ./scripts/install-arch-deps.sh."},
        ensure_ascii=False,
    )


@mcp.tool()
def desktop_type(text: str, confirmed: bool = False) -> str:
    """Type text on the desktop after passing safety guardrails."""
    ok, reason = check_safety(text, confirmed=confirmed)
    if not ok:
        return json.dumps({"ok": False, "error": reason}, ensure_ascii=False)

    backend = detect_input_backend()
    if backend == "dotool":
        proc = subprocess.run(["dotool"], input=f"type {text}\n", text=True, capture_output=True)
        return json.dumps({"ok": proc.returncode == 0, "backend": "dotool"}, ensure_ascii=False)
    if backend == "ydotool":
        proc = subprocess.run(["ydotool", "type", text], capture_output=True, text=True)
        return json.dumps({"ok": proc.returncode == 0, "backend": "ydotool"}, ensure_ascii=False)
    return json.dumps({"ok": False, "error": "No input backend installed"}, ensure_ascii=False)


@mcp.tool()
def desktop_key(combo: str, confirmed: bool = False) -> str:
    """Send a key or key combo (e.g. 'ctrl+c', 'Return') after passing safety guardrails."""
    ok, reason = check_safety(combo, confirmed=confirmed)
    if not ok:
        return json.dumps({"ok": False, "error": reason}, ensure_ascii=False)

    backend = detect_input_backend()
    if backend == "dotool":
        proc = subprocess.run(["dotool"], input=f"key {combo}\n", text=True, capture_output=True)
        return json.dumps({"ok": proc.returncode == 0, "backend": "dotool"}, ensure_ascii=False)
    return json.dumps({"ok": False, "error": "dotool required for named key combos"}, ensure_ascii=False)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
