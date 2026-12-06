from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from PySide6 import QtCore


class AsyncWorker(QtCore.QThread):
    """Background worker thread for non-blocking HTTP/IO calls."""

    finished_ok = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn: Callable[[], Any], parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class AudioPlayer:
    """Non-blocking WAV playback via pw-play -> paplay -> ffplay."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self._proc = None

    def play(self, wav_path: str | Path) -> str:
        self.stop()
        p = str(wav_path)
        for cmd in ("pw-play", "paplay", "ffplay"):
            exe = shutil.which(cmd)
            if not exe:
                continue
            args = [exe, "-nodisp", "-autoexit", "-loglevel", "quiet", p] if cmd == "ffplay" else [exe, p]
            self._proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return cmd
        raise RuntimeError("未找到系统音频播放器 (pw-play / paplay / ffplay)")


class StudioClient:
    """HTTP client for iroha-daemon `/api/studio/*` with local read fallback."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:9090",
        workspace_root: Path | None = None,
        token: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.workspace_root = workspace_root or Path(__file__).resolve().parents[2]
        self.token = token or os.getenv("IROHA_REMOTE_TOKEN", "")
        self._tmp_dir = Path(tempfile.gettempdir()) / "iroha-workbench-audio"
        self._tmp_dir.mkdir(parents=True, exist_ok=True)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 10.0,
    ) -> Any:
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {}
        data: bytes | None = None
        if self.token:
            headers["X-Iroha-Token"] = self.token
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {body}") from exc

    def is_daemon_online(self) -> bool:
        try:
            self._request_json("GET", "/health", timeout=1.5)
            return True
        except Exception:
            return False

    def get_overview(self) -> dict[str, Any]:
        try:
            data = self._request_json("GET", "/api/studio/overview", timeout=4.0)
            data["_online"] = True
            return data
        except Exception:
            return {
                "_online": False,
                "hardware": {"gpu": None, "cpu_cores": os.cpu_count() or 1, "ram_total_gb": 0, "ram_used_gb": 0, "disk_free_gb": 0, "disk_total_gb": 0},
                "active_pack_id": self._read_local_active_pack(),
                "tts_backend": "offline",
                "tts_voice_mode": "daemon_offline",
                "motion_version": "v5_closed_loop",
                "jobs": [],
            }

    def _read_local_active_pack(self) -> str:
        ap = self.workspace_root / "tts" / "character_packs" / "active_pack.json"
        if ap.exists():
            try:
                return str(json.loads(ap.read_text(encoding="utf-8")).get("active_pack_id", "iroha"))
            except Exception:
                pass
        return "iroha"

    def list_packs(self) -> dict[str, Any]:
        try:
            return self._request_json("GET", "/api/studio/tts/packs", timeout=4.0)
        except Exception:
            pdir = self.workspace_root / "tts" / "character_packs"
            active_id = self._read_local_active_pack()
            packs = []
            if pdir.exists():
                for sub in sorted(pdir.iterdir()):
                    pf = sub / "pack.json"
                    if sub.is_dir() and pf.exists():
                        raw = json.loads(pf.read_text(encoding="utf-8"))
                        raw["active"] = raw.get("pack_id") == active_id
                        mp = self.workspace_root / str(raw.get("model_path", ""))
                        raw["model_exists"] = mp.exists()
                        raw["model_size_mb"] = round(mp.stat().st_size / (1024 * 1024), 2) if mp.is_file() else 0.0
                        packs.append(raw)
            return {"packs": packs, "active_pack_id": active_id}

    def create_pack(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/api/studio/tts/packs", payload=payload, timeout=5.0)

    def update_pack(self, pack_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("PUT", f"/api/studio/tts/packs/{urllib.parse.quote(pack_id)}", payload=patch, timeout=5.0)

    def delete_pack(self, pack_id: str) -> dict[str, Any]:
        return self._request_json("DELETE", f"/api/studio/tts/packs/{urllib.parse.quote(pack_id)}", timeout=5.0)

    def activate_pack(self, pack_id: str) -> dict[str, Any]:
        return self._request_json("POST", f"/api/studio/tts/packs/{urllib.parse.quote(pack_id)}/activate", payload={}, timeout=5.0)

    def get_pack_dataset(self, pack_id: str) -> dict[str, Any]:
        return self._request_json("GET", f"/api/studio/tts/packs/{urllib.parse.quote(pack_id)}/dataset", timeout=6.0)

    def preview_pack_wav(
        self,
        pack_id: str,
        text: str,
        emotion: str = "neutral",
        params: dict[str, float] | None = None,
    ) -> Path:
        url = f"{self.base_url}/api/studio/tts/packs/{urllib.parse.quote(pack_id)}/preview"
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["X-Iroha-Token"] = self.token
        body = json.dumps({"text": text, "emotion": emotion, "params": params}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                wav_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"试听合成失败 (HTTP {exc.code}): {err}") from exc
        out_wav = self._tmp_dir / f"preview_{pack_id}.wav"
        out_wav.write_bytes(wav_bytes)
        return out_wav

    def get_jepa_overview(self) -> dict[str, Any]:
        try:
            return self._request_json("GET", "/api/studio/jepa/overview", timeout=5.0)
        except Exception:
            bpath = self.workspace_root / "motion-jepa" / "outputs" / "benchmark_report.json"
            bench = json.loads(bpath.read_text(encoding="utf-8")) if bpath.exists() else []
            return {"versions": [], "benchmark": bench, "v5_data_meta": {}}

    def get_latent_probe(self, version: str = "v5") -> dict[str, Any]:
        try:
            return self._request_json("GET", f"/api/studio/jepa/probe?version={urllib.parse.quote(version)}", timeout=6.0)
        except Exception:
            sub = "v5_closed_loop" if version == "v5" else "v4_multimodal"
            cache = self.workspace_root / "motion-jepa" / "outputs" / sub / "latent_probe_cache.json"
            if cache.exists():
                return json.loads(cache.read_text(encoding="utf-8"))
            raise

    def list_jobs(self) -> dict[str, Any]:
        return self._request_json("GET", "/api/studio/jobs", timeout=4.0)

    def start_job(self, job_type: str, params: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/api/studio/jobs/start", payload={"job_type": job_type, "params": params}, timeout=6.0)

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._request_json("GET", f"/api/studio/jobs/{urllib.parse.quote(job_id)}", timeout=4.0)

    def stop_job(self, job_id: str) -> dict[str, Any]:
        return self._request_json("POST", f"/api/studio/jobs/{urllib.parse.quote(job_id)}/stop", payload={}, timeout=4.0)
