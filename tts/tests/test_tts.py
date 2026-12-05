from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from iroha_tts.server import create_app
from iroha_tts.voice_profile import RefClip, VoiceProfile, load_voice_profile, pick_reference, save_voice_profile


def test_voice_profile_roundtrip_and_emotion_fallback(tmp_path: Path) -> None:
    neutral_wav = tmp_path / "neutral.wav"
    happy_wav = tmp_path / "happy.wav"
    neutral_wav.write_bytes(b"RIFF")
    happy_wav.write_bytes(b"RIFF")

    profile = VoiceProfile(
        character_name="iroha",
        onnx_model_dir=str(tmp_path / "iroha_onnx"),
        language="zh",
        refs={
            "neutral": RefClip(str(neutral_wav), "こんにちは。", "jp"),
            "happy": RefClip(str(happy_wav), "やった！", "jp"),
        },
    )
    prof_path = tmp_path / "voice_profile.json"
    save_voice_profile(prof_path, profile)
    loaded = load_voice_profile(prof_path)
    assert loaded is not None
    assert pick_reference(loaded, "happy").audio_path == str(happy_wav)
    assert pick_reference(loaded, "thinking").audio_path == str(neutral_wav)


def test_server_endpoints_with_mock_manager(tmp_path: Path) -> None:
    class FakeManager:
        def status(self) -> dict:
            return {"status": "ok", "ready": True, "mode": "predefined", "character": "feibi"}

        async def synthesize(self, text: str, emotion: str = "neutral", save_path: str | None = None) -> dict:
            return {
                "audio_path": save_path or str(tmp_path / "out.wav"),
                "duration_sec": 1.2,
                "character": "feibi",
                "emotion": emotion,
                "mode": "predefined",
                "backend": "genie-onnx",
            }

        async def reload(self) -> dict:
            return self.status()

        async def unload(self) -> dict:
            return {"status": "ok", "ready": False, "mode": "predefined", "character": "feibi"}

        async def maybe_unload_idle(self) -> bool:
            return False

    with TestClient(create_app(FakeManager())) as client:  # type: ignore[arg-type]
        assert client.get("/health").json()["character"] == "feibi"
        res = client.post("/synthesize", json={"text": "测试", "emotion": "happy"})
        assert res.status_code == 200
        assert res.json()["backend"] == "genie-onnx"
        assert res.json()["emotion"] == "happy"
        unload_res = client.post("/unload")
        assert unload_res.status_code == 200
        assert unload_res.json()["ready"] is False
