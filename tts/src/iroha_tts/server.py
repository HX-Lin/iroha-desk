from __future__ import annotations

import asyncio
import gc
import os
import time
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from .voice_profile import VoiceProfile, load_voice_profile, pick_reference

ROOT_TTS = Path(__file__).resolve().parents[2]
os.environ.setdefault("GENIE_DATA_DIR", str(ROOT_TTS / "data" / "GenieData"))


class SynthesizeRequest(BaseModel):
    text: str
    emotion: str = "neutral"
    save_path: str | None = None


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 3) if rate > 0 else 2.5
    except Exception:
        return 2.5


class GenieTTSManager:
    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = root_dir or ROOT_TTS
        self.data_dir = Path(os.environ["GENIE_DATA_DIR"])
        self.tmp_dir = self.root_dir / "tmp_audio"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.iroha_model_dir = self.root_dir / "models" / "iroha_onnx"
        self.iroha_profile_path = self.root_dir / "voices" / "iroha" / "voice_profile.json"
        self.idle_unload_sec: float = float(os.getenv("IROHA_TTS_IDLE_UNLOAD_SEC", "180"))
        self._lock = asyncio.Lock()
        self._ready = False
        self._mode = "uninitialized"
        self._character = ""
        self._profile: VoiceProfile | None = None
        self._last_emotion: str | None = None
        self._last_used: float = 0.0

    def _ensure_genie_data_sync(self) -> None:
        if self.data_dir.exists() and any(self.data_dir.iterdir()):
            return
        from huggingface_hub import snapshot_download

        self.data_dir.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id="High-Logic/Genie",
            allow_patterns=["GenieData/*"],
            local_dir=str(self.data_dir.parent),
        )

    def _ensure_ready_sync(self) -> None:
        if self._ready:
            return
        self._ensure_genie_data_sync()
        import genie_tts as genie

        profile = load_voice_profile(self.iroha_profile_path)
        has_onnx = self.iroha_model_dir.exists() and any(self.iroha_model_dir.rglob("*.onnx"))
        if has_onnx and profile is not None and pick_reference(profile, "neutral") is not None:
            model_dir = profile.onnx_model_dir or str(self.iroha_model_dir)
            genie.load_character(
                character_name=profile.character_name,
                onnx_model_dir=model_dir,
                language=profile.language,
            )
            self._profile = profile
            self._character = profile.character_name
            self._mode = "custom-iroha"
            self._last_emotion = None
        else:
            predefined = os.getenv("IROHA_TTS_PREDEFINED", "feibi")
            genie.load_predefined_character(predefined)
            self._profile = None
            self._character = predefined
            self._mode = "predefined"
            self._last_emotion = None
        self._ready = True
        self._last_used = time.monotonic()

    def _unload_sync(self) -> None:
        if not self._ready:
            return
        try:
            import genie_tts as genie

            if self._character and hasattr(genie, "unload_character"):
                genie.unload_character(self._character)
            if hasattr(genie, "clear_reference_audio_cache"):
                genie.clear_reference_audio_cache()
        except Exception:
            pass
        self._ready = False
        self._last_emotion = None
        gc.collect()

    def _synthesize_sync(self, text: str, emotion: str, out_path: Path) -> dict:
        self._ensure_ready_sync()
        self._last_used = time.monotonic()
        import genie_tts as genie

        if self._mode == "custom-iroha" and self._profile is not None:
            emo = emotion.strip().lower() or "neutral"
            if emo != self._last_emotion:
                clip = pick_reference(self._profile, emo)
                if clip is not None:
                    genie.set_reference_audio(
                        character_name=self._character,
                        audio_path=clip.audio_path,
                        audio_text=clip.audio_text,
                    )
                    self._last_emotion = emo

        t0 = time.monotonic()
        genie.tts(
            character_name=self._character,
            text=text,
            play=False,
            save_path=str(out_path),
        )
        self._last_used = time.monotonic()
        latency_ms = int((time.monotonic() - t0) * 1000)
        return {
            "audio_path": str(out_path),
            "duration_sec": _wav_duration(out_path),
            "character": self._character,
            "emotion": emotion,
            "mode": self._mode,
            "backend": "genie-onnx",
            "latency_ms": latency_ms,
        }

    async def synthesize(self, text: str, emotion: str = "neutral", save_path: str | None = None) -> dict:
        out_path = Path(save_path) if save_path else (self.tmp_dir / f"genie_{uuid.uuid4().hex[:12]}.wav")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._lock:
            return await asyncio.to_thread(self._synthesize_sync, text, emotion, out_path)

    async def reload(self) -> dict:
        async with self._lock:
            await asyncio.to_thread(self._unload_sync)
            await asyncio.to_thread(self._ensure_ready_sync)
            return self.status()

    async def unload(self) -> dict:
        async with self._lock:
            await asyncio.to_thread(self._unload_sync)
            return self.status()

    async def maybe_unload_idle(self) -> bool:
        if not self._ready or self.idle_unload_sec <= 0:
            return False
        if time.monotonic() - self._last_used < self.idle_unload_sec:
            return False
        async with self._lock:
            if self._ready and (time.monotonic() - self._last_used >= self.idle_unload_sec):
                await asyncio.to_thread(self._unload_sync)
                return True
        return False

    def status(self) -> dict:
        return {
            "status": "ok",
            "ready": self._ready,
            "mode": self._mode,
            "character": self._character,
            "idle_unload_sec": self.idle_unload_sec,
            "iroha_onnx_present": self.iroha_model_dir.exists()
            and any(self.iroha_model_dir.rglob("*.onnx")),
            "iroha_profile_present": self.iroha_profile_path.exists(),
        }


def create_app(manager: GenieTTSManager | None = None) -> FastAPI:
    mgr = manager or GenieTTSManager()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        stop_evt = asyncio.Event()

        async def _idle_loop() -> None:
            while not stop_evt.is_set():
                try:
                    await mgr.maybe_unload_idle()
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(stop_evt.wait(), timeout=15.0)
                except asyncio.TimeoutError:
                    pass

        task = asyncio.create_task(_idle_loop())
        try:
            yield
        finally:
            stop_evt.set()
            await task

    app = FastAPI(title="Iroha ONNX TTS Service", version="0.1.0", lifespan=lifespan)
    app.state.manager = mgr

    @app.get("/health")
    async def health() -> dict:
        return mgr.status()

    @app.post("/synthesize")
    async def synthesize(req: SynthesizeRequest) -> dict:
        return await mgr.synthesize(text=req.text, emotion=req.emotion, save_path=req.save_path)

    @app.post("/reload")
    async def reload() -> dict:
        return await mgr.reload()

    @app.post("/unload")
    async def unload() -> dict:
        return await mgr.unload()

    return app


app = create_app()
