from __future__ import annotations

import asyncio
import gc
import shutil
import signal
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class STTOutput:
    text: str
    language: str
    duration_sec: float


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 3) if rate > 0 else 0.0
    except Exception:
        return 0.0


class STTEngine:
    """Lazy-loaded CPU int8 faster-whisper STT + PipeWire/PulseAudio mic recorder."""

    def __init__(
        self,
        tmp_dir: Path,
        model_size: str = "base",
        idle_unload_sec: float = 180.0,
    ) -> None:
        self.tmp_dir = tmp_dir
        self.model_size = model_size
        self.idle_unload_sec = idle_unload_sec
        self._model = None
        self._lock = asyncio.Lock()
        self._last_used: float = 0.0
        self._rec_proc: asyncio.subprocess.Process | None = None
        self._rec_path: Path | None = None
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_recording(self) -> bool:
        return self._rec_proc is not None and self._rec_proc.returncode is None

    def detect_recorder(self) -> str | None:
        for cmd in ("pw-record", "parecord"):
            if shutil.which(cmd):
                return cmd
        return None

    async def start_recording(self) -> str | None:
        recorder = self.detect_recorder()
        if recorder is None:
            return None

        await self._abort_recording()
        out_path = self.tmp_dir / f"iroha_mic_{uuid.uuid4().hex[:10]}.wav"
        if recorder == "pw-record":
            cmd = [recorder, "--format=s16", "--rate=16000", "--channels=1", str(out_path)]
        else:
            cmd = [
                recorder,
                "--format=s16le",
                "--rate=16000",
                "--channels=1",
                "--file-format=wav",
                str(out_path),
            ]
        self._rec_proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._rec_path = out_path
        return recorder

    async def _abort_recording(self) -> None:
        if self._rec_proc is not None and self._rec_proc.returncode is None:
            try:
                self._rec_proc.terminate()
                await asyncio.wait_for(self._rec_proc.wait(), timeout=1.5)
            except Exception:
                try:
                    self._rec_proc.kill()
                except Exception:
                    pass
        self._rec_proc = None
        if self._rec_path is not None:
            self._rec_path.unlink(missing_ok=True)
            self._rec_path = None

    def _ensure_model_sync(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
        )
        return self._model

    def _transcribe_sync(self, wav_path: Path, language: str | None) -> STTOutput:
        dur = _wav_duration(wav_path)
        if not wav_path.exists() or wav_path.stat().st_size < 1024 or dur < 0.15:
            return STTOutput(text="", language=language or "", duration_sec=dur)

        model = self._ensure_model_sync()
        segments, info = model.transcribe(
            str(wav_path),
            language=language or None,
            beam_size=1,
            vad_filter=True,
        )
        text = "".join(seg.text for seg in segments).strip()
        detected_lang = getattr(info, "language", "") or (language or "")
        self._last_used = time.monotonic()
        return STTOutput(text=text, language=detected_lang, duration_sec=dur)

    async def stop_and_transcribe(self, language: str | None = None) -> STTOutput:
        proc = self._rec_proc
        wav_path = self._rec_path
        self._rec_proc = None
        self._rec_path = None

        if proc is not None and proc.returncode is None:
            try:
                proc.send_signal(signal.SIGINT)
                await asyncio.wait_for(proc.wait(), timeout=2.5)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

        if wav_path is None:
            return STTOutput(text="", language=language or "", duration_sec=0.0)

        try:
            async with self._lock:
                return await asyncio.to_thread(self._transcribe_sync, wav_path, language)
        finally:
            wav_path.unlink(missing_ok=True)

    async def unload(self) -> bool:
        async with self._lock:
            if self._model is None:
                return False
            self._model = None
            gc.collect()
            return True

    async def maybe_unload_idle(self) -> bool:
        if not self.is_loaded or self.idle_unload_sec <= 0:
            return False
        if time.monotonic() - self._last_used < self.idle_unload_sec:
            return False
        return await self.unload()
