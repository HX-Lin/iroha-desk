from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(slots=True)
class RefClip:
    audio_path: str
    audio_text: str
    language: str = "jp"


@dataclass(slots=True)
class VoiceProfile:
    character_name: str = "iroha"
    onnx_model_dir: str = ""
    language: str = "zh"
    refs: dict[str, RefClip] = field(default_factory=dict)


def load_voice_profile(profile_path: Path) -> VoiceProfile | None:
    if not profile_path.exists():
        return None
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    refs: dict[str, RefClip] = {}
    for emo, item in (data.get("refs") or {}).items():
        if isinstance(item, dict) and item.get("audio_path"):
            refs[emo] = RefClip(
                audio_path=str(item["audio_path"]),
                audio_text=str(item.get("audio_text", "")),
                language=str(item.get("language", "jp")),
            )
    return VoiceProfile(
        character_name=str(data.get("character_name", "iroha")),
        onnx_model_dir=str(data.get("onnx_model_dir", "")),
        language=str(data.get("language", "zh")),
        refs=refs,
    )


def save_voice_profile(profile_path: Path, profile: VoiceProfile) -> None:
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "character_name": profile.character_name,
        "onnx_model_dir": profile.onnx_model_dir,
        "language": profile.language,
        "refs": {k: asdict(v) for k, v in profile.refs.items()},
    }
    profile_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pick_reference(profile: VoiceProfile, emotion: str) -> RefClip | None:
    if not profile.refs:
        return None
    emo = emotion.strip().lower()
    if emo in profile.refs and Path(profile.refs[emo].audio_path).exists():
        return profile.refs[emo]
    if "neutral" in profile.refs and Path(profile.refs["neutral"].audio_path).exists():
        return profile.refs["neutral"]
    for clip in profile.refs.values():
        if Path(clip.audio_path).exists():
            return clip
    return None
