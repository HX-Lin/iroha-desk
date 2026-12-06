from __future__ import annotations

import asyncio
import gc
import os
import shutil
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.int8.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin"
)

EMOTION_SPEED = {
    "happy": 1.05,
    "alert": 1.08,
    "thinking": 0.95,
    "neutral": 1.0,
}

EMOTION_LENGTH_SCALE = {
    "happy": 1.15,
    "alert": 1.10,
    "thinking": 1.24,
    "neutral": 1.18,
}


@dataclass(slots=True)
class TTSOutput:
    audio_path: str
    backend: str
    duration_sec: float


def detect_language(text: str, hint: str = "auto") -> str:
    h = hint.strip().lower()
    if h in ("ja", "jp", "japanese"):
        return "ja"
    if h in ("zh", "cmn", "chinese"):
        return "zh"
    if h in ("en", "en-us", "english"):
        return "en"
    if any("\u3040" <= ch <= "\u30ff" for ch in text):
        return "ja"
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    return "en"


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 3) if rate > 0 else 2.5
    except Exception:
        return 2.5


def polish_pcm16_wav(path: Path) -> None:
    """Remove DC/rumble, tame >7.2kHz vocoder hiss via FFT shaping, apply smooth silence gate, and limit peaks."""
    with wave.open(str(path), "rb") as wf:
        params = wf.getparams()
        if params.sampwidth != 2 or params.nchannels != 1:
            return
        raw = wf.readframes(params.nframes)

    if not raw:
        return
    sr = float(params.framerate or 22050)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    x = x - float(np.mean(x))

    # Clean frequency-domain shaping (zero-padded to avoid circular wrap-around):
    # 55-85 Hz smooth high-pass + 7.2-9.8 kHz cosine de-hiss rolloff
    n = len(x)
    n_fft = n + 2048
    spec = np.fft.rfft(x, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mag_gain = np.ones_like(freqs, dtype=np.float32)

    hp_mask = freqs < 85.0
    if np.any(hp_mask):
        t_hp = np.clip((freqs[hp_mask] - 55.0) / 30.0, 0.0, 1.0)
        mag_gain[hp_mask] = 0.5 * (1.0 - np.cos(np.pi * t_hp))

    lp_mask = freqs > 7200.0
    if np.any(lp_mask):
        t_lp = np.clip((freqs[lp_mask] - 7200.0) / 2600.0, 0.0, 1.0)
        mag_gain[lp_mask] = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * t_lp))

    y = np.fft.irfft(spec * mag_gain, n=n_fft)[:n].astype(np.float32)

    # Lightweight STFT spectral-floor Wiener denoiser (suppresses stationary vocoder hiss/grain)
    n_fft_stft = 512
    hop = 128
    if n >= n_fft_stft + hop * 8:
        hann = np.hanning(n_fft_stft).astype(np.float32)
        pad_tail = (hop - (n - n_fft_stft) % hop) % hop
        xp = np.pad(y, (0, pad_tail))
        num_frames = 1 + (len(xp) - n_fft_stft) // hop
        if num_frames >= 8:
            frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft_stft)[::hop]
            stft = np.fft.rfft(frames * hann[None, :], axis=1)
            mag = np.abs(stft)
            noise_mag = np.percentile(mag, 12, axis=0, keepdims=True)
            gain_spec = np.clip(1.0 - 0.85 * (noise_mag / (mag + 1e-7)), 0.15, 1.0).astype(np.float32)
            for t in range(1, num_frames):
                gain_spec[t] = 0.6 * gain_spec[t] + 0.4 * gain_spec[t - 1]
            rec_frames = np.fft.irfft(stft * gain_spec, n=n_fft_stft).astype(np.float32) * hann[None, :]
            out_buf = np.zeros(len(xp), dtype=np.float32)
            win_sum = np.zeros(len(xp), dtype=np.float32)
            hann_sq = hann * hann
            for t in range(num_frames):
                s = t * hop
                out_buf[s : s + n_fft_stft] += rec_frames[t]
                win_sum[s : s + n_fft_stft] += hann_sq
            valid = win_sum > 1e-6
            out_buf[valid] /= win_sum[valid]
            y = out_buf[:n]

    # Smooth frame-enveloped soft silence gate (-36 dB on frames below RMS 0.014)
    win = 256
    n_frames = (len(y) + win - 1) // win
    padded = np.pad(y, (0, n_frames * win - len(y)))
    rms = np.sqrt(np.mean(padded.reshape(n_frames, win) ** 2, axis=1))
    gain = np.where(rms >= 0.014, 1.0, np.maximum(0.015, (rms / 0.014) ** 2))
    for i in range(1, len(gain)):
        alpha = 0.7 if gain[i] > gain[i - 1] else 0.2
        gain[i] = alpha * gain[i] + (1.0 - alpha) * gain[i - 1]
    env = np.interp(np.arange(len(y)), np.arange(n_frames) * win + win * 0.5, gain).astype(np.float32)
    y *= env

    peak = float(np.max(np.abs(y)))
    if peak > 0.88:
        y *= 0.88 / peak

    pcm16 = np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setparams(params)
        wf.writeframes(pcm16.tobytes())


class TTSEngine:
    def __init__(
        self,
        tmp_dir: Path,
        backend: str = "auto",
        piper_model_path: str = "",
        kokoro_model_path: str = "",
        genie_tts_url: str = "",
        kokoro_dir: Path | None = None,
        kokoro_voice_ja: str = "jf_alpha",
        kokoro_voice_zh: str = "jf_alpha",
        kokoro_voice_en: str = "jf_alpha",
        idle_unload_sec: float = 180.0,
        piper_plus_dir: Path | None = None,
        piper_plus_fallback_repo: str = "ayousanz/piper-plus-tsukuyomi-chan",
    ) -> None:
        self.tmp_dir = tmp_dir
        self.backend = backend
        self.piper_model_path = piper_model_path
        self.kokoro_model_path = kokoro_model_path
        self.genie_tts_url = genie_tts_url.rstrip("/")
        self.kokoro_dir = kokoro_dir or (tmp_dir.parent / "models" / "kokoro")
        self.kokoro_voice_ja = kokoro_voice_ja
        self.kokoro_voice_zh = kokoro_voice_zh
        self.kokoro_voice_en = kokoro_voice_en
        self.idle_unload_sec = idle_unload_sec
        self.piper_plus_dir = piper_plus_dir or (tmp_dir.parent / "models" / "iroha_piper")
        self.piper_plus_fallback_dir = self.piper_plus_dir.parent / "piper_plus_fallback"
        self.piper_plus_fallback_repo = piper_plus_fallback_repo
        self._kokoro = None
        self._piper_voice = None
        self._zh_g2p = None
        self._lock = asyncio.Lock()
        self._last_used: float = 0.0
        self.active_voice_mode: str = "uninitialized"
        self.active_pack_id: str | None = None
        self.active_pack_backend: str | None = None
        self.active_pack_params: dict[str, float] = {}
        self.active_piper_override: tuple[Path, Path, str] | None = None
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_loaded(self) -> bool:
        return self._piper_voice is not None or self._kokoro is not None

    def detect_backend(self) -> str:
        if self.backend != "auto":
            return self.backend
        if self.genie_tts_url:
            return "genie-onnx+piper-plus"
        return "piper-plus+kokoro-int8"

    def resolve_piper_plus_paths(self) -> tuple[Path, Path, str] | None:
        if self.active_piper_override is not None:
            o_onnx, o_cfg, o_mode = self.active_piper_override
            if o_onnx.exists() and o_cfg.exists():
                return o_onnx, o_cfg, o_mode

        custom_onnx = self.piper_plus_dir / "iroha_ja.onnx"
        custom_cfg = self.piper_plus_dir / "config.json"
        if not custom_cfg.exists():
            custom_cfg = self.piper_plus_dir / "iroha_ja.onnx.json"
        if custom_onnx.exists() and custom_cfg.exists():
            return custom_onnx, custom_cfg, "iroha-piper-onnx"

        fb_onnx = self.piper_plus_fallback_dir / "tsukuyomi-chan-6lang-fp16.onnx"
        fb_cfg = self.piper_plus_fallback_dir / "config.json"
        return fb_onnx, fb_cfg, "tsukuyomi-piper-onnx"

    def cleanup_old_files(self, max_age_sec: int = 600) -> int:
        now = time.time()
        removed = 0
        for p in self.tmp_dir.glob("iroha_*.wav"):
            try:
                if now - p.stat().st_mtime > max_age_sec:
                    p.unlink()
                    removed += 1
            except OSError:
                pass
        return removed

    def _download_file(self, url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with httpx.Client(follow_redirects=True, timeout=180.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        f.write(chunk)
        tmp.replace(dest)

    def _ensure_piper_plus_sync(self):
        if self._piper_voice is not None:
            return self._piper_voice
        from piper_plus import PiperVoice

        resolved = self.resolve_piper_plus_paths()
        assert resolved is not None
        model_path, cfg_path, mode = resolved
        if mode == "tsukuyomi-piper-onnx":
            base_url = f"https://huggingface.co/{self.piper_plus_fallback_repo}/resolve/main"
            if not model_path.exists():
                self._download_file(f"{base_url}/tsukuyomi-chan-6lang-fp16.onnx", model_path)
            if not cfg_path.exists():
                self._download_file(f"{base_url}/config.json", cfg_path)

        cache_path = model_path.resolve().with_suffix(".cpu.opt.onnx")
        sentinel_path = Path(f"{cache_path}.ok")
        if cache_path.exists() and model_path.exists():
            try:
                if cache_path.stat().st_mtime < model_path.stat().st_mtime:
                    cache_path.unlink(missing_ok=True)
                    sentinel_path.unlink(missing_ok=True)
            except OSError:
                pass

        self._piper_voice = PiperVoice.load(model_path, config_path=cfg_path, use_cuda=False)
        self.active_voice_mode = mode
        return self._piper_voice

    def _synthesize_piper_plus_sync(
        self,
        text: str,
        lang: str,
        emotion: str,
        out_path: Path,
        params_override: dict[str, float] | None = None,
        override_paths: tuple[Path, Path, str] | None = None,
    ) -> TTSOutput:
        if override_paths is not None:
            from piper_plus import PiperVoice

            o_onnx, o_cfg, o_mode = override_paths
            voice = PiperVoice.load(o_onnx, config_path=o_cfg, use_cuda=False)
            used_mode = o_mode
        else:
            voice = self._ensure_piper_plus_sync()
            used_mode = self.active_voice_mode

        p = {**self.active_pack_params, **(params_override or {})}
        base_ls = EMOTION_LENGTH_SCALE.get(emotion.strip().lower(), 1.18)
        length_scale = base_ls * float(p.get("length_scale", os.getenv("PIPER_LENGTH_SCALE", "1.0")))
        noise_scale = float(p.get("noise_scale", os.getenv("PIPER_NOISE_SCALE", "0.22")))
        noise_w = float(p.get("noise_w", os.getenv("PIPER_NOISE_W", "0.35")))
        volume = float(p.get("volume", os.getenv("PIPER_VOLUME", "0.85")))
        lang_id_map = getattr(voice.config, "language_id_map", None) or {}
        language_id = lang_id_map.get(lang, lang_id_map.get("ja"))
        with wave.open(str(out_path), "wb") as wav_file:
            voice.synthesize(
                text,
                wav_file,
                length_scale=length_scale,
                noise_scale=noise_scale,
                noise_w=noise_w,
                volume=volume,
                language_id=language_id,
            )
        polish_pcm16_wav(out_path)
        self._last_used = time.monotonic()
        return TTSOutput(str(out_path), used_mode, _wav_duration(out_path))

    def apply_character_pack(self, pack: dict[str, Any], workspace_root: Path) -> None:
        self.active_pack_id = str(pack.get("pack_id") or "")
        self.active_pack_backend = str(pack.get("backend") or "piper_plus")
        self.active_pack_params = {
            k: float(v) for k, v in (pack.get("params") or {}).items() if isinstance(v, (int, float))
        }
        if self.active_pack_backend == "piper_plus":
            mp = Path(str(pack.get("model_path", "")))
            cp = Path(str(pack.get("config_path", "")))
            model_p = mp if mp.is_absolute() else (workspace_root / mp)
            cfg_p = cp if cp.is_absolute() else (workspace_root / cp)
            if not cfg_p.exists() and (model_p.parent / "config.json").exists():
                cfg_p = model_p.parent / "config.json"
            new_override = (model_p, cfg_p, f"{self.active_pack_id}-piper-onnx")
            if new_override != self.active_piper_override:
                self.active_piper_override = new_override
                self._piper_voice = None
        elif self.active_pack_backend == "kokoro":
            vid = str(pack.get("voice_id") or "").strip()
            if vid:
                self.kokoro_voice_en = vid

    async def preview_character_pack(
        self,
        pack: dict[str, Any],
        workspace_root: Path,
        text: str,
        emotion: str = "neutral",
        params_override: dict[str, float] | None = None,
    ) -> TTSOutput:
        async with self._lock:
            self.cleanup_old_files()
            out_path = self.tmp_dir / f"preview_{uuid.uuid4().hex[:10]}.wav"
            backend = str(pack.get("backend") or "piper_plus")
            lang = str(pack.get("language") or "ja")
            if backend == "piper_plus":
                mp = Path(str(pack.get("model_path", "")))
                cp = Path(str(pack.get("config_path", "")))
                model_p = mp if mp.is_absolute() else (workspace_root / mp)
                cfg_p = cp if cp.is_absolute() else (workspace_root / cp)
                if not cfg_p.exists() and (model_p.parent / "config.json").exists():
                    cfg_p = model_p.parent / "config.json"
                if not (model_p.exists() and cfg_p.exists()):
                    raise FileNotFoundError(f"角色包模型文件不存在: {model_p}")
                cur_resolved = self.resolve_piper_plus_paths()
                override = None if (cur_resolved and cur_resolved[0].resolve() == model_p.resolve()) else (model_p, cfg_p, f"{pack['pack_id']}-preview")
                return await asyncio.to_thread(
                    self._synthesize_piper_plus_sync,
                    text,
                    lang,
                    emotion,
                    out_path,
                    params_override,
                    override,
                )
            if backend == "kokoro":
                speed = EMOTION_SPEED.get(emotion.strip().lower(), 1.0)
                return await asyncio.to_thread(self._synthesize_kokoro_sync, text, lang, speed, out_path)
            if self.genie_tts_url:
                return await asyncio.to_thread(self._synthesize_genie_sync, text, lang, emotion, out_path)
            raise RuntimeError("当前角色包为 v2ProPlus 参考包，需配置 GENIE_TTS_URL 后方可在线试听")

    def _ensure_kokoro_sync(self):
        if self._kokoro is not None:
            return self._kokoro
        from kokoro_onnx import Kokoro

        model_file = self.kokoro_dir / "kokoro-v1.0.int8.onnx"
        voices_file = self.kokoro_dir / "voices-v1.0.bin"
        if not model_file.exists():
            self._download_file(KOKORO_MODEL_URL, model_file)
        if not voices_file.exists():
            self._download_file(KOKORO_VOICES_URL, voices_file)
        self._kokoro = Kokoro(str(model_file), str(voices_file))
        self.active_voice_mode = "kokoro-int8"
        return self._kokoro

    def _chinese_to_phonemes(self, text: str) -> str:
        from kokoro_onnx.config import DEFAULT_VOCAB
        from misaki import zh

        if self._zh_g2p is None:
            self._zh_g2p = zh.ZHG2P(version=None)
        phonemes, _ = self._zh_g2p(text)
        return "".join(ch for ch in phonemes if ch in DEFAULT_VOCAB).strip()

    def _synthesize_kokoro_sync(self, text: str, lang: str, emotion: str, out_path: Path) -> TTSOutput:
        import soundfile as sf

        kokoro = self._ensure_kokoro_sync()
        speed = EMOTION_SPEED.get(emotion.strip().lower(), 1.0)
        if lang == "ja":
            from .ja_phonemes import japanese_to_kokoro_phonemes

            phonemes = japanese_to_kokoro_phonemes(text)
            samples, sample_rate = kokoro.create(
                phonemes,
                voice=self.kokoro_voice_ja,
                speed=speed,
                is_phonemes=True,
            )
        elif lang == "zh":
            phonemes = self._chinese_to_phonemes(text)
            samples, sample_rate = kokoro.create(
                phonemes,
                voice=self.kokoro_voice_zh,
                speed=speed,
                is_phonemes=True,
            )
        else:
            samples, sample_rate = kokoro.create(
                text,
                voice=self.kokoro_voice_en,
                speed=speed,
                lang="en-us",
            )
        sf.write(str(out_path), samples, sample_rate, subtype="PCM_16")
        self._last_used = time.monotonic()
        return TTSOutput(str(out_path), "kokoro-int8", _wav_duration(out_path))

    async def unload(self) -> bool:
        async with self._lock:
            if self._piper_voice is None and self._kokoro is None:
                return False
            self._piper_voice = None
            self._kokoro = None
            self.active_voice_mode = "unloaded"
            gc.collect()
            return True

    async def maybe_unload_idle(self) -> bool:
        if not self.is_loaded or self.idle_unload_sec <= 0:
            return False
        if time.monotonic() - self._last_used < self.idle_unload_sec:
            return False
        return await self.unload()

    async def synthesize(
        self,
        text: str,
        emotion: str = "neutral",
        language: str = "auto",
    ) -> TTSOutput | None:
        self.cleanup_old_files()
        if not text.strip():
            return None

        lang = detect_language(text, language)
        out_path = self.tmp_dir / f"iroha_{uuid.uuid4().hex[:12]}.wav"

        if self.backend in ("auto", "genie", "genie-onnx") and self.genie_tts_url:
            try:
                async with httpx.AsyncClient(timeout=25.0) as client:
                    resp = await client.post(
                        f"{self.genie_tts_url}/synthesize",
                        json={"text": text, "emotion": emotion, "save_path": str(out_path)},
                    )
                    if resp.status_code == 200 and out_path.exists():
                        data = resp.json()
                        dur = float(data.get("duration_sec") or _wav_duration(out_path))
                        return TTSOutput(str(out_path), "genie-onnx", dur)
            except Exception:
                pass

        if self.backend == "piper-plus" or (self.backend == "auto" and lang == "ja"):
            try:
                async with self._lock:
                    return await asyncio.to_thread(
                        self._synthesize_piper_plus_sync, text, lang, emotion, out_path
                    )
            except Exception:
                pass

        if self.backend in ("auto", "kokoro", "kokoro-int8"):
            try:
                async with self._lock:
                    return await asyncio.to_thread(
                        self._synthesize_kokoro_sync, text, lang, emotion, out_path
                    )
            except Exception:
                pass

        chosen = (
            self.backend
            if self.backend not in ("auto", "genie", "genie-onnx", "kokoro", "kokoro-int8", "piper-plus")
            else "auto"
        )
        if chosen == "auto":
            piper_bin = shutil.which("piper") or shutil.which("piper-tts")
            if piper_bin and self.piper_model_path and Path(self.piper_model_path).exists():
                chosen = "piper"
            elif shutil.which("espeak-ng"):
                chosen = "espeak-ng"
            else:
                return None

        if chosen == "piper":
            piper_bin = shutil.which("piper") or shutil.which("piper-tts")
            if piper_bin:
                proc = await asyncio.create_subprocess_exec(
                    piper_bin,
                    "--model",
                    self.piper_model_path,
                    "--output_file",
                    str(out_path),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await proc.communicate(text.encode("utf-8"))
                if proc.returncode == 0 and out_path.exists():
                    return TTSOutput(str(out_path), "piper", _wav_duration(out_path))

        if chosen == "espeak-ng" or shutil.which("espeak-ng"):
            voice = {"ja": "ja", "zh": "cmn", "en": "en-us"}.get(lang, "en-us")
            proc = await asyncio.create_subprocess_exec(
                "espeak-ng",
                "-v",
                voice,
                "-s",
                "165",
                "-w",
                str(out_path),
                text,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.communicate()
            if proc.returncode == 0 and out_path.exists():
                return TTSOutput(str(out_path), "espeak-ng", _wav_duration(out_path))

        return None
