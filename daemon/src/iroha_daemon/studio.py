from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import struct
import subprocess
import time
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .motion import SMPL22_TO_VRM_BONES, _matrix_to_quat_xyzw, _rot6d_to_matrix_np
from .voice_packs import PACK_ID_RE, CharacterPackManager

JEPA_VERSIONS = [
    {
        "id": "v1_fullbody",
        "title": "V1 · Full-Body Rectified Flow",
        "dims": "272D SMPL-X 身体动作 (15 Hz 潜空间 -> 30 FPS)",
        "modalities": ["Motion Ctx", "Text Intent"],
        "notes": "基础 Rectified Flow 生成框架与关节动力学约束。",
    },
    {
        "id": "v2_expressive",
        "title": "V2 · Expressive Face + Gaze",
        "dims": "272D Body + 16D Blendshape + 2D Gaze",
        "modalities": ["Motion Ctx", "Face Blendshape", "Text Intent"],
        "notes": "引入 BEAT2 面部表情与视线头，支持情感标签条件。",
    },
    {
        "id": "v3_graceful",
        "title": "V3 · Graceful Intent + Spatial Goal",
        "dims": "272D Body + 18D Face + 384D MiniLM Text + 3D Goal",
        "modalities": ["Motion Ctx", "Face", "Text Intent", "Emotion", "Spatial Goal"],
        "notes": "融合 17 类舞台意图与目标朝向/位移控制。",
    },
    {
        "id": "v4_multimodal",
        "title": "V4 · Multimodal Audio-Prosody + Face",
        "dims": "272D Body + 18D Face + 16D Audio Prosody + 384D Text",
        "modalities": ["Motion Ctx", "Audio Prosody", "Text Intent", "Emotion", "Spatial Goal"],
        "notes": "引入音频韵律编码器与对比对齐损失，实现语音驱动肢体律动。",
    },
    {
        "id": "v5_closed_loop",
        "title": "V5 · Closed-Loop Dual-View RGB + Tactile",
        "dims": "V4 + Dual 128×128 RGB (8 tok) + 16D Tactile/Strap (2 tok) -> 40 KV tok",
        "modalities": [
            "Motion Ctx",
            "Audio Prosody",
            "Text Intent",
            "Emotion",
            "Spatial Goal",
            "Dual-View RGB",
            "Tactile & Strap",
        ],
        "notes": "无 Depth 闭环控制：双视角 RGB 视觉编码器 + 16D 触觉/背带张力，aux_geo 监督抓握参数 s 与几何净空。",
    },
]


def collect_hardware_stats(workspace_root: Path) -> dict[str, Any]:
    gpu: dict[str, Any] | None = None
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 5:
                    gpu = {
                        "name": parts[0],
                        "util_pct": float(parts[1]),
                        "mem_used_mb": float(parts[2]),
                        "mem_total_mb": float(parts[3]),
                        "temp_c": float(parts[4]),
                    }
        except Exception:
            pass

    ram_total_gb, ram_avail_gb = 0.0, 0.0
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        kv = {}
        for line in meminfo.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = int(v.strip().split()[0])
        ram_total_gb = round(kv.get("MemTotal", 0) / (1024 * 1024), 1)
        ram_avail_gb = round(kv.get("MemAvailable", 0) / (1024 * 1024), 1)
    except Exception:
        pass

    du = shutil.disk_usage(workspace_root)
    return {
        "gpu": gpu,
        "cpu_cores": os.cpu_count() or 1,
        "ram_total_gb": ram_total_gb,
        "ram_used_gb": round(max(0.0, ram_total_gb - ram_avail_gb), 1),
        "disk_free_gb": round(du.free / (1024**3), 1),
        "disk_total_gb": round(du.total / (1024**3), 1),
    }


def _read_jsonl(path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows[-limit:]


def collect_jepa_overview(workspace_root: Path) -> dict[str, Any]:
    jepa_dir = workspace_root / "motion-jepa"
    outputs_dir = jepa_dir / "outputs"
    benchmark_path = outputs_dir / "benchmark_report.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8")) if benchmark_path.exists() else {}

    versions_out: list[dict[str, Any]] = []
    for spec in JEPA_VERSIONS:
        vid = spec["id"]
        vdir = outputs_dir / vid
        ckpt = vdir / "checkpoints" / "best.pt"
        onnx_files = list((vdir / "runtime").glob("*.onnx")) if (vdir / "runtime").exists() else []
        metrics = _read_jsonl(vdir / "train_metrics.jsonl", limit=120)
        probe_cache = vdir / "latent_probe_cache.json"
        probe_meta: dict[str, Any] = {}
        if probe_cache.exists():
            try:
                p = json.loads(probe_cache.read_text(encoding="utf-8"))
                probe_meta = {
                    "epoch": p.get("epoch"),
                    "val_flow_loss": p.get("val_flow_loss"),
                    "gates": p.get("gates"),
                    "num_samples": p.get("num_samples"),
                    "obs_samples": p.get("obs_samples"),
                    "audio_samples": p.get("audio_samples"),
                }
            except Exception:
                pass
        versions_out.append(
            {
                **spec,
                "ckpt_exists": ckpt.exists(),
                "ckpt_size_mb": round(ckpt.stat().st_size / (1024 * 1024), 2) if ckpt.exists() else 0.0,
                "onnx_files": [f.name for f in onnx_files],
                "metrics": metrics,
                "probe_available": probe_cache.exists(),
                "probe_meta": probe_meta,
            }
        )

    v5_meta_path = jepa_dir / "data" / "v5_obs" / "meta.json"
    v5_data_meta = json.loads(v5_meta_path.read_text(encoding="utf-8")) if v5_meta_path.exists() else {}

    return {
        "versions": versions_out,
        "benchmark": benchmark,
        "v5_data_meta": v5_data_meta,
    }


def load_latent_probe(workspace_root: Path, version: str = "v5") -> dict[str, Any]:
    if version not in ("v5", "v4"):
        raise ValueError("version must be 'v5' or 'v4'")
    sub = "v5_closed_loop" if version == "v5" else "v4_multimodal"
    cache_path = workspace_root / "motion-jepa" / "outputs" / sub / "latent_probe_cache.json"
    if not cache_path.exists():
        raise FileNotFoundError(f"Latent probe cache not found: {cache_path}")
    return json.loads(cache_path.read_text(encoding="utf-8"))


@dataclass
class TrainingJob:
    job_id: str
    job_type: str
    title: str
    cmd: list[str]
    cwd: str
    status: str = "running"
    pid: int | None = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    exit_code: int | None = None
    log_path: str = ""
    logs: list[str] = field(default_factory=list)
    _proc: asyncio.subprocess.Process | None = field(default=None, repr=False)

    def to_dict(self, tail: int = 80) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "title": self.title,
            "cmd": " ".join(self.cmd),
            "status": self.status,
            "pid": self.pid,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "exit_code": self.exit_code,
            "log_tail": self.logs[-tail:],
        }


class TrainingJobManager:
    """Single-GPU job runner with explicit command allowlist and streaming logs."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root
        self.log_dir = workspace_root / "run" / "studio_jobs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, TrainingJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def has_running_job(self) -> bool:
        return any(j.status == "running" for j in self.jobs.values())

    def list_jobs(self) -> list[dict[str, Any]]:
        ordered = sorted(self.jobs.values(), key=lambda j: j.started_at, reverse=True)
        return [j.to_dict(tail=40) for j in ordered]

    def get_job(self, job_id: str) -> dict[str, Any]:
        if job_id not in self.jobs:
            raise KeyError(f"Job not found: {job_id}")
        return self.jobs[job_id].to_dict(tail=160)

    def _build_command(self, job_type: str, params: dict[str, Any], pack_mgr: CharacterPackManager) -> tuple[str, list[str], Path]:
        if job_type == "tts_train":
            pack_id = str(params.get("pack_id", "iroha")).strip()
            if not PACK_ID_RE.match(pack_id):
                raise ValueError(f"Invalid pack_id: {pack_id}")
            pack = pack_mgr.get_pack(pack_id)
            epochs = max(1, min(1000, int(params.get("epochs", pack.get("train_defaults", {}).get("epochs", 40)))))
            batch_size = max(1, min(64, int(params.get("batch_size", pack.get("train_defaults", {}).get("batch_size", 16)))))
            base_lr = float(params.get("base_lr", 1e-4))
            lang = str(params.get("language", pack.get("language", "ja")))
            ds_dir = str(params.get("dataset_dir") or pack.get("dataset_dir") or "tts/piper_iroha/dataset")
            ds_abs = Path(ds_dir) if Path(ds_dir).is_absolute() else (self.workspace_root / ds_dir)
            script = self.workspace_root / "tts" / "piper_iroha" / "2_train_and_export.sh"
            cmd = [
                "bash",
                str(script),
                "--pack-id",
                pack_id,
                "--language",
                lang,
                "--dataset-dir",
                str(ds_abs),
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch_size),
                "--base-lr",
                str(base_lr),
            ]
            if pack_id != "iroha":
                pdir = self.workspace_root / "tts" / "character_packs" / pack_id
                mdir = self.workspace_root / "daemon" / "models" / "character_packs" / pack_id
                cmd.extend(
                    [
                        "--work-dir",
                        str(pdir / "work"),
                        "--out-dir",
                        str(pdir / "out"),
                        "--out-name",
                        f"{pack_id}.onnx",
                        "--install-dir",
                        str(mdir),
                    ]
                )
            if bool(params.get("dry_run", False)):
                cmd.append("--dry-run")
            return f"TTS 微调训练 ({pack_id})", cmd, self.workspace_root

        if job_type == "jepa_v5_train":
            jepa_root = self.workspace_root / "motion-jepa"
            py = jepa_root / ".venv" / "bin" / "python"
            epochs = max(1, min(100, int(params.get("epochs", 24))))
            batch_size = max(8, min(128, int(params.get("batch_size", 64))))
            lr = float(params.get("lr", 3.5e-4))
            cmd = [
                str(py),
                str(jepa_root / "scripts" / "train_v5_closed_loop.py"),
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch_size),
                "--lr",
                str(lr),
            ]
            return f"Motion-JEPA V5 闭环训练 ({epochs} ep)", cmd, jepa_root

        if job_type == "jepa_probe":
            jepa_root = self.workspace_root / "motion-jepa"
            py = jepa_root / ".venv" / "bin" / "python"
            version = str(params.get("version", "v5"))
            if version not in ("v5", "v4"):
                raise ValueError("version must be v5 or v4")
            cmd = [
                str(py),
                str(jepa_root / "scripts" / "run_latent_probe.py"),
                "--version",
                version,
            ]
            return f"Motion-JEPA {version.upper()} 潜空间探针采样", cmd, jepa_root

        if job_type == "hymotion_gen":
            jepa_root = self.workspace_root / "motion-jepa"
            py = jepa_root / ".venv" / "bin" / "python"
            prompts_json = str(params.get("prompts_json") or "scripts/hymotion_prompts.json")
            num_seeds = max(1, min(4, int(params.get("num_seeds", 1))))
            cfg_scale = max(1.0, min(10.0, float(params.get("cfg_scale", 5.0))))
            cmd = [
                str(py),
                str(jepa_root / "scripts" / "generate_hymotion_dataset.py"),
                "--prompts-json",
                prompts_json,
                "--num-seeds",
                str(num_seeds),
                "--cfg-scale",
                f"{cfg_scale:.2f}",
                "--resume",
            ]
            max_prompts = int(params.get("max_prompts", 0))
            if max_prompts > 0:
                cmd.extend(["--max-prompts", str(max_prompts)])
            only_ids = str(params.get("only_ids", "")).strip()
            if only_ids:
                cmd.extend(["--only-ids", only_ids])
            if bool(params.get("skip_gen", False)):
                cmd.append("--skip-gen")
            if bool(params.get("merge_into_v4", False)):
                cmd.append("--merge-into-v4")
            label = str(params.get("label") or ("合入 V4/V5 训练集" if params.get("merge_into_v4") and params.get("skip_gen") else "HY-Motion 1.0B 动作生成"))
            return label, cmd, jepa_root

        raise ValueError(f"Unsupported job_type: {job_type}")

    async def start_job(self, job_type: str, params: dict[str, Any], pack_mgr: CharacterPackManager) -> dict[str, Any]:
        if self.has_running_job():
            raise RuntimeError("已有训练或探针任务正在运行，请等待完成或先停止当前任务")
        title, cmd, cwd = self._build_command(job_type, params, pack_mgr)
        job_id = f"{job_type}_{uuid.uuid4().hex[:8]}"
        log_file = self.log_dir / f"{job_id}.log"
        job = TrainingJob(
            job_id=job_id,
            job_type=job_type,
            title=title,
            cmd=cmd,
            cwd=str(cwd),
            log_path=str(log_file),
        )
        self.jobs[job_id] = job
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        job._proc = proc
        job.pid = proc.pid
        self._tasks[job_id] = asyncio.create_task(self._watch_job(job))
        return job.to_dict(tail=40)

    async def _watch_job(self, job: TrainingJob) -> None:
        proc = job._proc
        assert proc is not None
        try:
            with open(job.log_path, "w", encoding="utf-8") as lf:
                assert proc.stdout is not None
                while True:
                    line_b = await proc.stdout.readline()
                    if not line_b:
                        break
                    line = line_b.decode("utf-8", errors="replace").rstrip("\n")
                    job.logs.append(line)
                    if len(job.logs) > 400:
                        job.logs = job.logs[-400:]
                    lf.write(line + "\n")
                    lf.flush()
            rc = await proc.wait()
            job.exit_code = rc
            if job.status == "running":
                job.status = "succeeded" if rc == 0 else "failed"
        except asyncio.CancelledError:
            job.status = "stopped"
        except Exception as exc:
            job.logs.append(f"[studio-error] {exc}")
            job.status = "failed"
        finally:
            job.ended_at = time.time()

    async def stop_job(self, job_id: str) -> dict[str, Any]:
        if job_id not in self.jobs:
            raise KeyError(f"Job not found: {job_id}")
        job = self.jobs[job_id]
        if job.status == "running" and job._proc is not None:
            job.status = "stopped"
            try:
                job._proc.terminate()
            except ProcessLookupError:
                pass
        return job.to_dict(tail=60)


def _encode_rgb_png(width: int, height: int, rgb_rows: list[bytes]) -> bytes:
    """Pure-stdlib RGB PNG encoder (no Pillow/OpenCV dependency)."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + row for row in rgb_rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=4))
        + _chunk(b"IEND", b"")
    )


def _pick_v5_obs_episode(workspace_root: Path) -> tuple[dict[str, Any], Path]:
    v5_dir = workspace_root / "motion-jepa" / "data" / "v5_obs"
    idx_path = v5_dir / "episodes_index.json"
    if not idx_path.exists():
        raise FileNotFoundError(f"V5 obs episodes_index.json not found: {idx_path}")
    eps = json.loads(idx_path.read_text(encoding="utf-8"))
    val_eps = [e for e in eps if e.get("split") == "val"] or eps
    for ep in val_eps:
        obs_p = v5_dir / str(ep.get("obs_file", ""))
        if obs_p.is_file():
            return ep, obs_p
    raise FileNotFoundError("No V5 .obs.bin file found")


def get_v5_obs_episode_info(workspace_root: Path) -> dict[str, Any]:
    ep, obs_p = _pick_v5_obs_episode(workspace_root)
    with open(obs_p, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        tac_raw = f.read(n * 16 * 4)
    tactile = [struct.unpack_from("<16f", tac_raw, i * 64) for i in range(n)]
    return {
        "episode_id": ep.get("episode_id") or obs_p.stem,
        "caption": (ep.get("captions") or ["keytar_hold"])[0],
        "emotion": ep.get("emotion", "neutral"),
        "total_frames": int(n),
        "frames": [
            {
                "s_param": round(float(t[1]), 3),
                "clearance_l": round(float(t[11]), 3),
                "clearance_r": round(float(t[12]), 3),
                "tension": round(float(t[3]), 3),
            }
            for t in tactile
        ],
    }


def render_v5_obs_frame_png(workspace_root: Path, frame_idx: int = 0) -> tuple[bytes, dict[str, Any]]:
    ep, obs_p = _pick_v5_obs_episode(workspace_root)
    img_sz = 128
    frame_bytes = img_sz * img_sz * 3
    with open(obs_p, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        idx = max(0, min(n - 1, int(frame_idx)))
        f.seek(4 + idx * 16 * 4)
        tac = struct.unpack("<16f", f.read(64))
        rgb_base = 4 + n * 16 * 4
        f.seek(rgb_base + idx * frame_bytes)
        front = f.read(frame_bytes)
        f.seek(rgb_base + n * frame_bytes + idx * frame_bytes)
        side = f.read(frame_bytes)

    # Compose 264x128 side-by-side (Front | 8px alabaster divider | Side) upscaled 2x -> 528x256
    divider = bytes([240, 245, 242]) * 8 * 2
    rows: list[bytes] = []
    stride = img_sz * 3
    for y in range(img_sz):
        fr_row = front[y * stride : (y + 1) * stride]
        sd_row = side[y * stride : (y + 1) * stride]
        fr_2x = b"".join(fr_row[x * 3 : (x + 1) * 3] * 2 for x in range(img_sz))
        sd_2x = b"".join(sd_row[x * 3 : (x + 1) * 3] * 2 for x in range(img_sz))
        full_row = fr_2x + divider + sd_2x
        rows.append(full_row)
        rows.append(full_row)

    png_bytes = _encode_rgb_png(img_sz * 4 + 16, img_sz * 2, rows)
    meta = {
        "episode_id": ep.get("episode_id") or obs_p.stem,
        "frame_idx": idx,
        "total_frames": int(n),
        "s_param": round(float(tac[1]), 3),
        "clearance_l": round(float(tac[11]), 3),
    }
    return png_bytes, meta


STUDIO_FRAME_SHM = Path("/dev/shm/iroha_studio_frame.jpg")
STUDIO_STATE_SHM = Path("/dev/shm/iroha_studio_state.json")
OBS_SHM_PATH = Path("/dev/shm/iroha_v5_obs.bin")


class LiveRendererManager:
    """Manages headless Rust wgpu `iroha-avatar --mode studio-stream` for the Studio 3D viewport."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root
        self.bin_path = workspace_root / "avatar-rust" / "target" / "release" / "iroha-avatar"
        self.log_path = Path("/tmp/iroha-desk/studio_renderer.log")
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def get_state(self) -> dict[str, Any]:
        running = self.is_running()
        state: dict[str, Any] = {"running": running, "bin_exists": self.bin_path.is_file()}
        if STUDIO_STATE_SHM.is_file():
            try:
                raw = json.loads(STUDIO_STATE_SHM.read_text(encoding="utf-8"))
                state.update(raw)
                state["running"] = running
            except Exception:
                pass
        return state

    async def start(self) -> dict[str, Any]:
        async with self._lock:
            if self.is_running():
                return self.get_state()
            if not self.bin_path.is_file():
                raise FileNotFoundError(f"Rust renderer binary not found: {self.bin_path}")
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            avatar_dir = self.workspace_root / "avatar-rust"
            models_dir = self.workspace_root / "avatar-godot" / "assets" / "models"
            model_path = models_dir / "iroha_pbr.glb"
            if not model_path.is_file():
                model_path = models_dir / "iroha_softcloth.vrm"
            cmd = [
                str(self.bin_path),
                "--mode",
                "studio-stream",
                "--width",
                "1280",
                "--height",
                "860",
                "--model",
                str(model_path),
                "--keytar",
                str(models_dir / "iroha_keytar_forma.glb"),
                "--accessories",
                str(models_dir / "iroha_accessories_forma.glb"),
                "--ws-url",
                "ws://127.0.0.1:9090/ws",
                "--api-base-url",
                "http://127.0.0.1:9090",
            ]
            t_start_ns = time.time_ns()
            log_f = open(self.log_path, "w", encoding="utf-8")
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(avatar_dir),
                    stdout=log_f,
                    stderr=asyncio.subprocess.STDOUT,
                )
            finally:
                log_f.close()
            # Wait up to 8s for a fresh, complete rendered JPEG frame
            for _ in range(80):
                if not self.is_running():
                    break
                if STUDIO_FRAME_SHM.is_file() and STUDIO_STATE_SHM.is_file():
                    try:
                        fst = STUDIO_FRAME_SHM.stat()
                        if fst.st_size > 1024 and fst.st_mtime_ns >= t_start_ns:
                            break
                    except OSError:
                        pass
                await asyncio.sleep(0.1)
            return self.get_state()

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            if self._proc is not None and self._proc.returncode is None:
                try:
                    self._proc.terminate()
                    await asyncio.wait_for(self._proc.wait(), timeout=2.5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
            return {"running": False}


def render_live_obs_png(workspace_root: Path) -> bytes:
    """Render live /dev/shm/iroha_v5_obs.bin dual-view 128x128 RGB if fresh, else fallback to v5_obs."""
    if OBS_SHM_PATH.is_file():
        try:
            age = time.time() - OBS_SHM_PATH.stat().st_mtime
            raw = OBS_SHM_PATH.read_bytes()
            if age < 15.0 and len(raw) == 98_768 and raw[:8] == b"IROHAOBS":
                off = 48 + 16 * 4 + 88 * 4
                img_sz = 128
                fb = img_sz * img_sz * 3
                front = raw[off : off + fb]
                side = raw[off + fb : off + fb * 2]
                divider = bytes([240, 245, 242]) * 8
                rows: list[bytes] = []
                stride = img_sz * 3
                for y in range(img_sz):
                    rows.append(front[y * stride : (y + 1) * stride] + divider + side[y * stride : (y + 1) * stride])
                return _encode_rgb_png(img_sz * 2 + 8, img_sz, rows)
        except Exception:
            pass
    png_bytes, _ = render_v5_obs_frame_png(workspace_root, frame_idx=0)
    return png_bytes


_CLIP_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{2,80}$")

_ZH_ACTION_PHRASES: list[tuple[str, str]] = [
    ("微笑着", "smiles warmly and"),
    ("微笑", "smiles warmly and"),
    ("开心", "happily"),
    ("高兴", "cheerfully"),
    ("温柔", "gently"),
    ("轻轻地", "gently"),
    ("轻轻", "gently"),
    ("缓慢", "slowly"),
    ("向镜头", "toward the viewer"),
    ("向前走动", "walks forward gracefully"),
    ("向前走", "walks forward gracefully"),
    ("往前走", "walks forward gracefully"),
    ("走动", "walks forward gracefully"),
    ("走路", "walks forward smoothly"),
    ("行走", "walks forward smoothly"),
    ("漫步", "strolls forward gracefully"),
    ("向前", "forward"),
    ("向左侧", "to her left"),
    ("向右侧", "to her right"),
    ("歪头", "tilts her head curiously"),
    ("点头", "nods her head warmly"),
    ("托腮思考", "places one hand near her chin in thought"),
    ("托腮", "rests one hand gently near her chin"),
    ("思考", "ponders thoughtfully"),
    ("挥挥右手", "waves her right hand"),
    ("挥右手", "waves her right hand"),
    ("挥挥左手", "waves her left hand"),
    ("挥双手", "waves both hands"),
    ("挥手", "raises her right hand and waves"),
    ("招手", "waves warmly"),
    ("双手", "with both hands"),
    ("右手", "with her right hand"),
    ("左手", "with her left hand"),
    ("鞠躬", "performs a polite graceful bow forward"),
    ("换重心", "shifts her weight smoothly from one leg to the other"),
    ("重心", "shifts her body weight"),
    ("跳舞", "dances lightly in place"),
    ("律动", "grooves smoothly to a gentle rhythm"),
    ("鼓掌", "claps her hands softly near chest height"),
    ("拍手", "claps her hands softly"),
    ("转身", "performs a graceful turn in place"),
    ("伸懒腰", "stretches both arms gently upward and relaxes"),
    ("吉他", "moves rhythmically as if playing a keytar"),
    ("散步", "takes two calm relaxed steps forward"),
    ("走几步", "walks forward gently"),
    ("倾听", "listens attentively"),
    ("站立", "stands calmly"),
]


def translate_zh_motion_prompt(text: str) -> str:
    """Translate Chinese motion descriptions into concise <25-word English HY-Motion prompts."""
    raw = text.strip()
    if not raw:
        return "A young woman stands calmly with relaxed natural posture."
    if not any("\u4e00" <= ch <= "\u9fff" for ch in raw):
        return raw

    parts: list[str] = []
    rem = raw
    for zh, en in _ZH_ACTION_PHRASES:
        if zh in rem:
            parts.append(en)
            rem = rem.replace(zh, " ")
    if not parts:
        return "A young woman stands gracefully and performs a gentle expressive upper-body gesture."
    joined = " ".join(parts)
    joined = re.sub(r"\s+", " ", joined).strip()
    if not joined.lower().startswith("a young woman"):
        joined = f"A young woman stands gracefully, {joined}"
    if not joined.endswith("."):
        joined += "."
    words = joined.split()
    return " ".join(words[:25])


def collect_hymotion_dataset_status(workspace_root: Path) -> dict[str, Any]:
    """Summarize HY-Motion-1.0 1.0B weights readiness and generated 272-dim samples."""
    jepa_dir = workspace_root / "motion-jepa"
    hy_ckpts = jepa_dir / "third_party" / "HY-Motion-1.0" / "ckpts"
    ready = (
        (hy_ckpts / "tencent" / "HY-Motion-1.0" / "latest.ckpt").is_file()
        and (hy_ckpts / "Qwen3-8B" / "config.json").is_file()
        and (hy_ckpts / "clip-vit-large-patch14" / "model.safetensors").is_file()
    )
    hy_dir = jepa_dir / "data" / "hymotion_1b"
    samples: list[dict[str, Any]] = []
    n_train = 0
    n_val = 0
    for split_name in ("train", "val"):
        mp = hy_dir / f"manifest_{split_name}.json"
        if not mp.is_file():
            continue
        try:
            entries = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if split_name == "train":
            n_train = len(entries)
        else:
            n_val = len(entries)
        for e in entries:
            npy_path = hy_dir / str(e.get("path", ""))
            mtime = npy_path.stat().st_mtime if npy_path.is_file() else 0.0
            frames = int(e.get("frames", 0))
            samples.append(
                {
                    "id": str(e.get("id", "")),
                    "intent": str(e.get("intent", "idle")),
                    "emotion_id": int(e.get("emotion_id", 0)),
                    "frames": frames,
                    "duration_sec": round(frames / 30.0, 2) if frames > 0 else 0.0,
                    "caption": (e.get("captions") or [""])[0],
                    "split": split_name,
                    "mtime": mtime,
                }
            )
    samples.sort(key=lambda s: s["mtime"], reverse=True)

    merged_count = 0
    v4_train = jepa_dir / "data" / "multimodal_v4" / "manifest_train.json"
    if v4_train.is_file():
        try:
            v4_entries = json.loads(v4_train.read_text(encoding="utf-8"))
            merged_count = sum(1 for e in v4_entries if e.get("source") == "hymotion_1b")
        except Exception:
            pass

    return {
        "ready": ready,
        "model_name": "HY-Motion-1.0 (1.0B Standard)",
        "total": len(samples),
        "train_count": n_train,
        "val_count": n_val,
        "merged_v4_count": merged_count,
        "samples": samples,
    }


def _extract_dataset_walk_gait_frames(
    workspace_root: Path,
    preferred_clip_id: str | None = None,
) -> list[dict[str, Any]]:
    """Extract a phase-matched seamless walking stride loop from generated HY-Motion clips."""
    hy_dir = workspace_root / "motion-jepa" / "data" / "hymotion_1b"
    candidates: list[tuple[float, Path]] = []
    for split_name in ("train", "val"):
        mp = hy_dir / f"manifest_{split_name}.json"
        if not mp.is_file():
            continue
        try:
            entries = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for e in entries:
            cid = str(e.get("id", ""))
            cap = " ".join(e.get("captions") or [])
            if cid == preferred_clip_id or re.search(r"walk|stroll|step|走|漫步", cap, re.I):
                np_p = hy_dir / str(e.get("path", ""))
                if np_p.is_file():
                    score = 1e12 if cid == preferred_clip_id else np_p.stat().st_mtime
                    candidates.append((score, np_p))
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0], reverse=True)
    arr = np.load(candidates[0][1]).astype(np.float32)
    t_len = int(arr.shape[0])
    if t_len < 30:
        return []
    body_mats = _rot6d_to_matrix_np(arr[:, 140:272].reshape(t_len, 22, 6))
    body_quats = _matrix_to_quat_xyzw(body_mats)
    body_quats[:, :, 0] = -body_quats[:, :, 0]
    body_quats[:, :, 2] = -body_quats[:, :, 2]

    lo = max(1, int(0.10 * t_len))
    hi = min(t_len - 1, int(0.90 * t_len))
    best_pair = (lo, min(hi, lo + 32))
    best_err = float("inf")
    leg_q = body_quats[:, [1, 2, 4, 5], :]
    for i0 in range(lo, max(lo + 1, hi - 24)):
        for i1 in range(i0 + 24, min(hi + 1, i0 + 65)):
            q0 = leg_q[i0]
            q1 = leg_q[i1]
            d_pos = np.linalg.norm(q0 - q1, axis=-1)
            d_neg = np.linalg.norm(q0 + q1, axis=-1)
            err = float(np.sum(np.minimum(d_pos, d_neg)))
            if err < best_err:
                best_err = err
                best_pair = (i0, i1)
    i0, i1 = best_pair
    return [{"b": [round(float(v), 4) for v in body_quats[f].reshape(-1)]} for f in range(i0, i1)]


def load_hymotion_clip_as_ws_motion(workspace_root: Path, clip_id: str) -> dict[str, Any]:
    """Convert a generated [T, 272] .npy sample into a live MotionClip WS payload."""
    if not _CLIP_ID_RE.match(clip_id):
        raise ValueError("Invalid clip_id")
    npy_path = workspace_root / "motion-jepa" / "data" / "hymotion_1b" / "motions" / f"{clip_id}.npy"
    if not npy_path.is_file():
        raise FileNotFoundError(f"Sample not found: {clip_id}")
    arr = np.load(npy_path).astype(np.float32)
    t_len = int(arr.shape[0])
    body_mats = _rot6d_to_matrix_np(arr[:, 140:272].reshape(t_len, 22, 6))
    body_quats = _matrix_to_quat_xyzw(body_mats)
    body_quats[:, :, 0] = -body_quats[:, :, 0]
    body_quats[:, :, 2] = -body_quats[:, :, 2]
    start_hips_y = float(arr[0, 9]) if t_len > 0 else 0.85
    cum_x, cum_z, cum_yaw = 0.0, 0.0, 0.0
    frames = []
    for f in range(t_len):
        if f > 0:
            vx = float(arr[f, 0])
            vz = float(arr[f, 1])
            c, s = float(np.cos(cum_yaw)), float(np.sin(cum_yaw))
            cum_x += c * vx + s * vz
            cum_z += -s * vx + c * vz
            cum_yaw += float(np.arctan2(arr[f, 4], arr[f, 2]))
        frames.append(
            {
                "p": [round(cum_x, 4), round(float(arr[f, 9]) - start_hips_y, 4), round(cum_z, 4)],
                "y": round(cum_yaw, 4),
                "b": [round(float(v), 4) for v in body_quats[f].reshape(-1)],
            }
        )
    payload: dict[str, Any] = {
        "type": "motion",
        "intent": clip_id,
        "fps": 30.0,
        "bone_names": list(SMPL22_TO_VRM_BONES),
        "face_names": [],
        "frames": frames,
        "closed_loop": False,
        "root_motion": True,
        "layer_mask": "full",
        "transition_sec": 0.45,
        "foot_lock": True,
    }
    if float(np.hypot(cum_x, cum_z)) > 0.25:
        gait = _extract_dataset_walk_gait_frames(workspace_root, preferred_clip_id=clip_id)
        if gait:
            payload["return_walk_frames"] = gait
    return payload


def delete_hymotion_sample(workspace_root: Path, clip_id: str) -> bool:
    """Delete a generated HY-Motion sample and update manifest_{train,val}.json."""
    if not _CLIP_ID_RE.match(clip_id):
        raise ValueError("Invalid clip_id")
    hy_dir = workspace_root / "motion-jepa" / "data" / "hymotion_1b"
    npy_path = hy_dir / "motions" / f"{clip_id}.npy"
    raw_stem = clip_id[5:] if clip_id.startswith("hy1b_") else clip_id
    npz_path = hy_dir / "raw_npz" / f"{raw_stem}.npz"
    removed = False
    if npy_path.is_file():
        npy_path.unlink()
        removed = True
    if npz_path.is_file():
        npz_path.unlink()
        removed = True
    for split_name in ("train", "val"):
        mp = hy_dir / f"manifest_{split_name}.json"
        if mp.is_file():
            entries = json.loads(mp.read_text(encoding="utf-8"))
            new_entries = [e for e in entries if e.get("id") != clip_id]
            if len(new_entries) != len(entries):
                mp.write_text(json.dumps(new_entries, ensure_ascii=False, indent=2), encoding="utf-8")
                removed = True
    return removed
