from __future__ import annotations

import csv
import json
import re
import shutil
import wave
from pathlib import Path
from typing import Any

PACK_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{2,40}$")


def _rel_or_abs(workspace_root: Path, raw: str | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (workspace_root / p)


def _wav_duration_sec(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return float(frames) / float(max(1, rate))
    except Exception:
        return 0.0


class CharacterPackManager:
    """Manages multi-character TTS packs under `<workspace_root>/tts/character_packs`."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root
        self.packs_dir = workspace_root / "tts" / "character_packs"
        self.active_file = self.packs_dir / "active_pack.json"
        self.packs_dir.mkdir(parents=True, exist_ok=True)
        self.ensure_seeded_packs()

    def _seeded_specs(self) -> list[dict[str, Any]]:
        return [
            {
                "pack_id": "iroha",
                "display_name": "Iroha (いろは)",
                "subtitle": "日系虚拟吉他少女 · Piper-Plus 微调声线",
                "backend": "piper_plus",
                "language": "ja",
                "voice_id": "iroha_ja",
                "model_path": "daemon/models/iroha_piper/iroha_ja.onnx",
                "config_path": "daemon/models/iroha_piper/config.json",
                "dataset_dir": "tts/piper_iroha/dataset",
                "sample_text": "今日も練習がんばろうね、先輩！",
                "emotions": ["neutral", "happy", "sad", "angry", "surprised"],
                "tags": ["Japanese", "Piper-Plus", "VITS", "Trained"],
                "params": {
                    "length_scale": 1.0,
                    "noise_scale": 0.22,
                    "noise_w": 0.35,
                    "volume": 0.85,
                },
                "train_defaults": {
                    "epochs": 40,
                    "batch_size": 16,
                    "base_ckpt": "tsukuyomi_6lang",
                },
                "builtin": True,
            },
            {
                "pack_id": "tsukuyomi",
                "display_name": "Tsukuyomi-chan (つくよみちゃん)",
                "subtitle": "6 语种通用基础底模 (FP16)",
                "backend": "piper_plus",
                "language": "ja",
                "voice_id": "tsukuyomi-6lang-fp16",
                "model_path": "daemon/models/piper_plus_fallback/tsukuyomi-chan-6lang-fp16.onnx",
                "config_path": "daemon/models/piper_plus_fallback/config.json",
                "dataset_dir": "tts/piper_iroha/dataset",
                "sample_text": "こんにちは、つくよみちゃんです。よろしくね。",
                "emotions": ["neutral", "happy", "sad"],
                "tags": ["6-Lang", "Piper-Plus", "FP16", "Base"],
                "params": {
                    "length_scale": 1.05,
                    "noise_scale": 0.28,
                    "noise_w": 0.4,
                    "volume": 0.85,
                },
                "train_defaults": {
                    "epochs": 30,
                    "batch_size": 16,
                    "base_ckpt": "tsukuyomi_6lang",
                },
                "builtin": True,
            },
            {
                "pack_id": "feibi",
                "display_name": "Feibi (菲比)",
                "subtitle": "v2ProPlus 参考音频角色包 · 中文 / 情感参考",
                "backend": "gpt_sovits_v2pro",
                "language": "zh",
                "voice_id": "feibi_v2pro",
                "model_path": "tts/CharacterModels/v2ProPlus/feibi/tts_models",
                "config_path": "tts/CharacterModels/v2ProPlus/feibi/prompt_wav.json",
                "dataset_dir": "tts/CharacterModels/v2ProPlus/feibi/prompt_wav",
                "sample_text": "你好呀，今天也要一起加油演奏哦！",
                "emotions": ["neutral", "happy", "sad", "angry"],
                "tags": ["Chinese", "v2ProPlus", "Reference", "Zero-Shot"],
                "params": {
                    "length_scale": 1.0,
                    "noise_scale": 0.3,
                    "noise_w": 0.4,
                    "volume": 0.9,
                },
                "train_defaults": {
                    "epochs": 20,
                    "batch_size": 8,
                    "base_ckpt": "v2ProPlus",
                },
                "builtin": True,
            },
            {
                "pack_id": "kokoro_alpha",
                "display_name": "Kokoro v1.0 (af_heart)",
                "subtitle": "轻量 INT8 多语备选声库 (EN / ZH / JA)",
                "backend": "kokoro",
                "language": "en",
                "voice_id": "af_heart",
                "model_path": "daemon/models/kokoro/kokoro-v1.0.int8.onnx",
                "config_path": "daemon/models/kokoro/voices-v1.0.bin",
                "dataset_dir": "",
                "sample_text": "Hello! Ready for today's keytar rehearsal.",
                "emotions": ["neutral", "happy", "energetic"],
                "tags": ["Multi-Lang", "Kokoro-INT8", "Lightweight"],
                "params": {
                    "length_scale": 1.0,
                    "noise_scale": 0.25,
                    "noise_w": 0.35,
                    "volume": 0.9,
                },
                "train_defaults": {
                    "epochs": 0,
                    "batch_size": 16,
                    "base_ckpt": "kokoro",
                },
                "builtin": True,
            },
        ]

    def ensure_seeded_packs(self) -> None:
        for spec in self._seeded_specs():
            pack_dir = self.packs_dir / spec["pack_id"]
            pack_file = pack_dir / "pack.json"
            if not pack_file.exists():
                pack_dir.mkdir(parents=True, exist_ok=True)
                pack_file.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        if not self.active_file.exists():
            self.active_file.write_text(json.dumps({"active_pack_id": "iroha"}, indent=2), encoding="utf-8")

    def get_active_pack_id(self) -> str:
        if self.active_file.exists():
            try:
                data = json.loads(self.active_file.read_text(encoding="utf-8"))
                pid = str(data.get("active_pack_id") or "iroha")
                if (self.packs_dir / pid / "pack.json").exists():
                    return pid
            except Exception:
                pass
        return "iroha"

    def set_active_pack(self, pack_id: str) -> dict[str, Any]:
        pack = self.get_pack(pack_id)
        self.active_file.write_text(json.dumps({"active_pack_id": pack_id}, indent=2), encoding="utf-8")
        return pack

    def _enrich_pack(self, raw: dict[str, Any], active_id: str) -> dict[str, Any]:
        out = dict(raw)
        pid = str(out.get("pack_id", ""))
        model_p = _rel_or_abs(self.workspace_root, out.get("model_path"))
        cfg_p = _rel_or_abs(self.workspace_root, out.get("config_path"))
        ds_p = _rel_or_abs(self.workspace_root, out.get("dataset_dir"))
        out["active"] = pid == active_id
        out["model_exists"] = bool(model_p and model_p.exists())
        out["config_exists"] = bool(cfg_p and cfg_p.exists())
        out["dataset_exists"] = bool(ds_p and ds_p.exists())
        out["model_size_mb"] = (
            round(model_p.stat().st_size / (1024 * 1024), 2)
            if model_p and model_p.is_file()
            else 0.0
        )
        return out

    def list_packs(self) -> list[dict[str, Any]]:
        active_id = self.get_active_pack_id()
        items: list[dict[str, Any]] = []
        for pdir in sorted(self.packs_dir.iterdir()):
            pfile = pdir / "pack.json"
            if pdir.is_dir() and pfile.exists():
                raw = json.loads(pfile.read_text(encoding="utf-8"))
                items.append(self._enrich_pack(raw, active_id))
        return items

    def get_pack(self, pack_id: str) -> dict[str, Any]:
        if not PACK_ID_RE.match(pack_id):
            raise ValueError(f"Invalid pack_id: {pack_id}")
        pfile = self.packs_dir / pack_id / "pack.json"
        if not pfile.exists():
            raise FileNotFoundError(f"Character pack not found: {pack_id}")
        raw = json.loads(pfile.read_text(encoding="utf-8"))
        return self._enrich_pack(raw, self.get_active_pack_id())

    def create_pack(self, payload: dict[str, Any]) -> dict[str, Any]:
        pack_id = str(payload.get("pack_id", "")).strip()
        if not PACK_ID_RE.match(pack_id):
            raise ValueError("pack_id 必须为 2-40 位字母、数字、下划线或短横线")
        pdir = self.packs_dir / pack_id
        pfile = pdir / "pack.json"
        if pfile.exists():
            raise FileExistsError(f"角色包 {pack_id} 已存在")
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "dataset" / "wavs").mkdir(parents=True, exist_ok=True)
        spec = {
            "pack_id": pack_id,
            "display_name": str(payload.get("display_name") or pack_id),
            "subtitle": str(payload.get("subtitle") or "自定义角色声线包"),
            "backend": str(payload.get("backend") or "piper_plus"),
            "language": str(payload.get("language") or "ja"),
            "voice_id": str(payload.get("voice_id") or pack_id),
            "model_path": str(payload.get("model_path") or f"daemon/models/character_packs/{pack_id}/{pack_id}.onnx"),
            "config_path": str(payload.get("config_path") or f"daemon/models/character_packs/{pack_id}/{pack_id}.onnx.json"),
            "dataset_dir": str(payload.get("dataset_dir") or f"tts/character_packs/{pack_id}/dataset"),
            "sample_text": str(payload.get("sample_text") or "こんにちは、新しいボイスパックのテストです。"),
            "emotions": list(payload.get("emotions") or ["neutral", "happy", "sad"]),
            "tags": list(payload.get("tags") or ["Custom", "Piper-Plus"]),
            "params": {
                "length_scale": float((payload.get("params") or {}).get("length_scale", 1.0)),
                "noise_scale": float((payload.get("params") or {}).get("noise_scale", 0.22)),
                "noise_w": float((payload.get("params") or {}).get("noise_w", 0.35)),
                "volume": float((payload.get("params") or {}).get("volume", 0.85)),
            },
            "train_defaults": {
                "epochs": int((payload.get("train_defaults") or {}).get("epochs", 40)),
                "batch_size": int((payload.get("train_defaults") or {}).get("batch_size", 16)),
                "base_ckpt": str((payload.get("train_defaults") or {}).get("base_ckpt", "tsukuyomi_6lang")),
            },
            "builtin": False,
        }
        pfile.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._enrich_pack(spec, self.get_active_pack_id())

    def update_pack(self, pack_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        if not PACK_ID_RE.match(pack_id):
            raise ValueError(f"Invalid pack_id: {pack_id}")
        pfile = self.packs_dir / pack_id / "pack.json"
        if not pfile.exists():
            raise FileNotFoundError(f"Character pack not found: {pack_id}")
        cur = json.loads(pfile.read_text(encoding="utf-8"))
        for key in ("display_name", "subtitle", "backend", "language", "voice_id", "model_path", "config_path", "dataset_dir", "sample_text", "emotions", "tags"):
            if key in patch and patch[key] is not None:
                cur[key] = patch[key]
        if "params" in patch and isinstance(patch["params"], dict):
            cur.setdefault("params", {}).update(patch["params"])
        if "train_defaults" in patch and isinstance(patch["train_defaults"], dict):
            cur.setdefault("train_defaults", {}).update(patch["train_defaults"])
        pfile.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._enrich_pack(cur, self.get_active_pack_id())

    def delete_pack(self, pack_id: str) -> None:
        pack = self.get_pack(pack_id)
        if pack.get("builtin"):
            raise ValueError("内置默认角色包不可删除")
        if self.get_active_pack_id() == pack_id:
            self.set_active_pack("iroha")
        shutil.rmtree(self.packs_dir / pack_id, ignore_errors=True)

    def inspect_dataset(self, pack_id: str, max_samples: int = 12) -> dict[str, Any]:
        pack = self.get_pack(pack_id)
        ds_dir = _rel_or_abs(self.workspace_root, pack.get("dataset_dir"))
        if not ds_dir or not ds_dir.exists():
            return {"pack_id": pack_id, "exists": False, "num_wavs": 0, "total_duration_sec": 0.0, "samples": []}

        wav_files = sorted(ds_dir.rglob("*.wav"))
        total_dur = 0.0
        for wf in wav_files[:200]:
            total_dur += _wav_duration_sec(wf)
        if len(wav_files) > 200 and total_dur > 0:
            total_dur = total_dur * (len(wav_files) / 200.0)

        samples: list[dict[str, Any]] = []
        meta_csv = ds_dir / "metadata.csv"
        if meta_csv.exists():
            with open(meta_csv, "r", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter="|")
                for idx, row in enumerate(reader):
                    if idx >= max_samples:
                        break
                    utt_id = row[0].strip() if len(row) > 0 else ""
                    text = row[1].strip() if len(row) > 1 else ""
                    fname = utt_id if utt_id.lower().endswith(".wav") else f"{utt_id}.wav"
                    wav_p = ds_dir / "wavs" / fname
                    if not wav_p.exists():
                        wav_p = ds_dir / fname
                    if not wav_p.exists():
                        wav_p = ds_dir / "wavs" / Path(fname).name
                    samples.append(
                        {
                            "id": utt_id,
                            "text": text,
                            "duration_sec": round(_wav_duration_sec(wav_p), 2) if wav_p.exists() else 0.0,
                        }
                    )
        else:
            for wf in wav_files[:max_samples]:
                samples.append(
                    {
                        "id": wf.stem,
                        "text": "(参考音频文件)",
                        "duration_sec": round(_wav_duration_sec(wf), 2),
                    }
                )

        return {
            "pack_id": pack_id,
            "exists": True,
            "dataset_dir": str(ds_dir),
            "num_wavs": len(wav_files),
            "total_duration_sec": round(total_dur, 1),
            "samples": samples,
        }
