from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DAEMON = Path(__file__).resolve().parents[2]


def _default_motion_runtime_dir() -> Path:
    v5_dir = ROOT_DAEMON.parent / "motion-jepa" / "outputs" / "v5_closed_loop" / "runtime"
    if (v5_dir / "motion_jepa_v5.onnx").exists():
        return v5_dir
    v4_dir = ROOT_DAEMON.parent / "motion-jepa" / "outputs" / "v4_multimodal" / "runtime"
    if (v4_dir / "motion_jepa_v4.onnx").exists():
        return v4_dir
    return ROOT_DAEMON.parent / "motion-jepa" / "outputs" / "v3_graceful" / "runtime"


@dataclass(slots=True)
class Settings:
    host: str = os.getenv("DAEMON_HOST", "127.0.0.1")
    port: int = int(os.getenv("DAEMON_PORT", "9090"))
    llama_base_url: str = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:8081/v1")
    llama_model: str = os.getenv("LLAMA_MODEL", "LiquidAI/LFM3-VL-2B-GGUF:Q4_0")
    llama_timeout_sec: float = float(os.getenv("LLAMA_TIMEOUT_SEC", "8.0"))
    chat_enable_thinking: bool = (
        os.getenv("IROHA_CHAT_THINKING", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    chat_max_tokens: int = int(os.getenv("IROHA_CHAT_MAX_TOKENS", "2048"))
    chat_timeout_sec: float = float(os.getenv("IROHA_CHAT_TIMEOUT_SEC", "90.0"))
    chat_temperature: float = float(os.getenv("IROHA_CHAT_TEMP", "0.15"))
    chat_enable_tools: bool = (
        os.getenv("IROHA_CHAT_TOOLS", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    chat_max_tool_steps: int = int(os.getenv("IROHA_CHAT_MAX_TOOL_STEPS", "8"))
    computer_use_enabled: bool = (
        os.getenv("IROHA_COMPUTER_USE", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    computer_use_max_gui_actions: int = int(os.getenv("IROHA_CU_MAX_GUI_ACTIONS", "6"))
    cu_helper_bin: Path = Path(
        os.getenv(
            "IROHA_CU_BIN",
            str(ROOT_DAEMON.parent / "avatar-rust" / "target" / "release" / "iroha-cu"),
        )
    )
    memory_db_path: Path = Path(
        os.getenv("IROHA_MEMORY_DB", str(ROOT_DAEMON / "data" / "iroha_memory.db"))
    )
    workspace_root: Path = Path(os.getenv("IROHA_WORKSPACE_ROOT", str(ROOT_DAEMON.parent)))
    default_language: str = os.getenv("IROHA_LANG", "ja")
    tts_backend: str = os.getenv("TTS_BACKEND", "auto")
    genie_tts_url: str = os.getenv("GENIE_TTS_URL", "")
    kokoro_dir: Path = Path(os.getenv("KOKORO_MODEL_DIR", str(ROOT_DAEMON / "models" / "kokoro")))
    kokoro_voice_ja: str = os.getenv("KOKORO_VOICE_JA", "jf_alpha")
    kokoro_voice_zh: str = os.getenv("KOKORO_VOICE_ZH", "jf_alpha")
    kokoro_voice_en: str = os.getenv("KOKORO_VOICE_EN", "jf_alpha")
    tts_idle_unload_sec: float = float(os.getenv("IROHA_TTS_IDLE_UNLOAD_SEC", "180"))
    piper_plus_dir: Path = Path(
        os.getenv("PIPER_PLUS_MODEL_DIR", str(ROOT_DAEMON / "models" / "iroha_piper"))
    )
    piper_plus_fallback_repo: str = os.getenv(
        "PIPER_PLUS_FALLBACK_REPO", "ayousanz/piper-plus-tsukuyomi-chan"
    )
    piper_model_path: str = os.getenv("PIPER_MODEL_PATH", "")
    kokoro_model_path: str = os.getenv("KOKORO_MODEL_PATH", "")
    audio_tmp_dir: Path = Path(os.getenv("AUDIO_TMP_DIR", str(ROOT_DAEMON / "tmp_audio")))
    workspace_poll_sec: float = float(os.getenv("WORKSPACE_POLL_SEC", "0.5"))
    avatar_app_ids: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            s.strip().lower()
            for s in os.getenv("AVATAR_APP_IDS", "irohadesk,iroha-avatar,iroha-pet,godot,godot4").split(",")
            if s.strip()
        )
    )
    llama_pid_file: Path = Path(os.getenv("LLAMA_PID_FILE", "/tmp/iroha-llama.pid"))
    motion_runtime_dir: Path = Path(
        os.getenv(
            "IROHA_MOTION_RUNTIME_DIR",
            str(_default_motion_runtime_dir()),
        )
    )
    motion_obs_shm_path: str = os.getenv("IROHA_MOTION_OBS_SHM", "/dev/shm/iroha_v5_obs.bin")
    autonomous_mode: str = os.getenv("IROHA_AUTONOMOUS_MODE", "dialogue_only")
    remote_api_token: str = os.getenv("IROHA_REMOTE_TOKEN", "").strip()
    chat_max_history_images: int = int(os.getenv("IROHA_CHAT_MAX_IMAGES", "2"))
    keenable_api_key: str = os.getenv("KEENABLE_API_KEY", "").strip()
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "").strip()
    exa_api_key: str = os.getenv("EXA_API_KEY", "").strip()
    crawl4ai_api_key: str = os.getenv("CRAWL4AI_API_KEY", "").strip()
