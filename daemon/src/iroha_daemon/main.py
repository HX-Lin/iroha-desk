from __future__ import annotations

import asyncio
import hmac
import json
import os
import random
import re
import shutil
import signal
import time
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings
from .memory import MemoryStore
from .mobile_ui import MOBILE_CONSOLE_HTML
from .motion import MotionEngine
from .motion_planner import PRESET_SEQUENCES, TEMPLATES, MotionPlannerManager
from .rewriter import PersonaRewriter
from .studio import (
    STUDIO_FRAME_SHM,
    LiveRendererManager,
    TrainingJobManager,
    collect_hardware_stats,
    collect_hymotion_dataset_status,
    collect_jepa_overview,
    delete_hymotion_sample,
    get_v5_obs_episode_info,
    load_hymotion_clip_as_ws_motion,
    load_latent_probe,
    render_live_obs_png,
    render_v5_obs_frame_png,
    translate_zh_motion_prompt,
)
from .studio_ui import STUDIO_HTML
from .stt import STTEngine
from .tools import ToolExecutor, build_dynamic_system_prompt
from .tts import TTSEngine
from .voice_packs import CharacterPackManager
from .workspace_watcher import WorkspaceWatcher


def prune_old_screen_images(messages: list[dict], keep_latest: int = 2) -> None:
    """Fold older multimodal image_url blocks in-place to protect 2B model context."""
    keep = max(1, keep_latest)
    kept = 0
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        has_img = any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)
        if not has_img:
            continue
        if kept < keep:
            kept += 1
            continue
        new_parts = []
        folded = False
        for p in content:
            if isinstance(p, dict) and p.get("type") == "image_url":
                folded = True
            else:
                new_parts.append(p)
        if folded:
            new_parts.append({"type": "text", "text": "[已折叠较早历史截图以节省上下文]"})
            msg["content"] = new_parts


class NotifyRequest(BaseModel):
    title: str = "系统通知"
    message: str
    source: str = "agent"
    emotion: str = "neutral"
    language: str | None = None
    rewrite: bool = True
    speak: bool = True
    desktop_notify: bool = True


class StateRequest(BaseModel):
    state: Literal["FULL", "DOCKED", "SLEEP"]


class WorkspaceRequest(BaseModel):
    busy: bool | None = None


class HibernateRequest(BaseModel):
    stop_llama: bool = False


class ChatRequest(BaseModel):
    message: str
    system_prompt: str | None = None
    speak: bool = True
    language: str | None = None
    desktop_notify: bool = False
    clear_history: bool = False
    enable_thinking: bool | None = None
    max_tokens: int | None = None
    enable_tools: bool | None = None


class MemoryRuleRequest(BaseModel):
    rule: str
    category: str = "preference"


class FeedbackRequest(BaseModel):
    correction: str
    lesson: str = ""
    episode_id: int | None = None


class VoiceStopRequest(BaseModel):
    auto_chat: bool = True
    language: str | None = None
    speak: bool = True


class MotionModeRequest(BaseModel):
    mode: Literal["dialogue_only", "idle_gentle", "active"]


class MotionPlayRequest(BaseModel):
    intent: str = "wave"
    frames: int = 64


class KeytarRequest(BaseModel):
    mode: Literal["stand", "front", "back", "hidden"]


class StudioPreviewRequest(BaseModel):
    text: str
    emotion: str = "neutral"
    params: dict[str, float] | None = None


class StudioJobStartRequest(BaseModel):
    job_type: str
    params: dict = Field(default_factory=dict)


class StudioInferRequest(BaseModel):
    intent: str = "wave"
    frames: int = 64
    keytar_mode: Literal["stand", "front", "back", "hidden"] | None = None


class StudioCameraRequest(BaseModel):
    yaw: float = 0.0
    pitch: float = 0.14
    dist: float = 2.75


class StudioPhysicsRequest(BaseModel):
    enabled: bool = True
    kp: float = 240.0
    kd: float = 11.0
    torque_limit: float = 95.0
    gravity: float = 9.81
    body_mass: float = 52.0
    keytar_mass: float = 3.4
    floor_friction: float = 0.85
    solref_tc: float = 0.020
    show_floor: bool = True
    show_com: bool = True
    show_forces: bool = True
    show_skeleton: bool = False
    show_colliders: bool = False


class StudioImpulseRequest(BaseModel):
    kind: Literal["drop", "push_x", "push_z", "reset"] = "drop"
    magnitude: float = 1.0


class PlannerPreviewRequest(BaseModel):
    source: Literal["template", "jepa"] = "template"
    id: str = "gentle_greet"
    layer_mask: Literal["full", "upper", "lower", "head"] = "full"
    upper_weight: float = 1.0
    lower_weight: float = 1.0
    transition_sec: float = 0.48
    speed: float = 1.0
    foot_lock: bool = True


class PlannerStepSpec(BaseModel):
    source: Literal["template", "jepa"] = "template"
    id: str = "gentle_greet"
    layer_mask: Literal["full", "upper", "lower", "head"] = "full"
    upper_weight: float = 1.0
    lower_weight: float = 1.0
    transition_sec: float = 0.48
    speed: float = 1.0
    foot_lock: bool = True
    frames: int = 64


class PlannerSequenceRequest(BaseModel):
    steps: list[PlannerStepSpec] = Field(default_factory=list)
    loop: bool = False


class DatasetGenerateRequest(BaseModel):
    prompt: str
    intent: str = "custom"
    emotion_id: int = 0
    duration_sec: float = 3.2
    num_seeds: int = 1
    cfg_scale: float = 5.0
    auto_translate: bool = True


class DatasetBatchRequest(BaseModel):
    max_prompts: int = 36
    num_seeds: int = 1
    cfg_scale: float = 5.0


class DatasetPreviewRequest(BaseModel):
    clip_id: str


class WebSocketHub:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        for client in list(self._clients):
            try:
                await client.send_json(payload)
            except Exception:
                dead.append(client)
        for client in dead:
            self._clients.discard(client)

    @property
    def client_count(self) -> int:
        return len(self._clients)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    hub = WebSocketHub()
    rewriter = PersonaRewriter(cfg.llama_base_url, cfg.llama_model, cfg.llama_timeout_sec)
    tts = TTSEngine(
        tmp_dir=cfg.audio_tmp_dir,
        backend=cfg.tts_backend,
        piper_model_path=cfg.piper_model_path,
        kokoro_model_path=cfg.kokoro_model_path,
        genie_tts_url=cfg.genie_tts_url,
        kokoro_dir=cfg.kokoro_dir,
        kokoro_voice_ja=cfg.kokoro_voice_ja,
        kokoro_voice_zh=cfg.kokoro_voice_zh,
        kokoro_voice_en=cfg.kokoro_voice_en,
        idle_unload_sec=cfg.tts_idle_unload_sec,
        piper_plus_dir=cfg.piper_plus_dir,
        piper_plus_fallback_repo=cfg.piper_plus_fallback_repo,
    )
    stt = STTEngine(
        tmp_dir=cfg.audio_tmp_dir,
        model_size=os.getenv("IROHA_STT_MODEL", "base"),
        idle_unload_sec=cfg.tts_idle_unload_sec,
    )
    motion = MotionEngine(
        runtime_dir=cfg.motion_runtime_dir,
        idle_unload_sec=cfg.tts_idle_unload_sec,
        obs_shm_path=cfg.motion_obs_shm_path,
    )
    memory = MemoryStore(cfg.memory_db_path)
    tool_executor = ToolExecutor(
        cfg.workspace_root,
        memory,
        cu_helper_bin=cfg.cu_helper_bin,
        computer_use_enabled=cfg.computer_use_enabled,
        max_gui_actions=cfg.computer_use_max_gui_actions,
        keenable_api_key=cfg.keenable_api_key,
        tavily_api_key=cfg.tavily_api_key,
        exa_api_key=cfg.exa_api_key,
        crawl4ai_api_key=cfg.crawl4ai_api_key,
    )
    chat_history: list[dict[str, str]] = []
    autonomous_mode = (
        cfg.autonomous_mode
        if cfg.autonomous_mode in ("dialogue_only", "idle_gentle", "active")
        else "dialogue_only"
    )
    current_avatar_state = "FULL"
    current_keytar_mode = "stand"
    keytar_return_task: asyncio.Task[None] | None = None
    last_interaction_ts = 0.0
    dance_intents = frozenset({"dance_groove", "dance_salsa", "dance_music", "dance_swing", "twirl", "clap_sway"})

    async def _run_closed_loop_sling(
        intent: str,
        target_back: bool,
        source: str,
    ) -> dict | None:
        nonlocal current_keytar_mode
        live_obs = motion.read_live_obs()
        if motion.model_version == "v5_closed_loop" and live_obs is not None:
            last_payload: dict | None = None
            for step in range(9):
                live_obs = motion.read_live_obs()
                if live_obs is not None:
                    if (target_back and live_obs.s >= 0.96) or ((not target_back) and live_obs.s <= 0.04):
                        current_keytar_mode = "back" if target_back else "front"
                        break
                payload, _meta = await motion.generate_closed_loop_step(
                    intent,
                    live_obs,
                    step_idx=step,
                    chunk_frames=16,
                )
                if payload is None:
                    break
                last_payload = payload
                await hub.broadcast({"source": source, **payload})
                await asyncio.sleep(1.30)
            current_keytar_mode = "back" if target_back else "front"
            return last_payload

        payload = await motion.generate(intent, n_frames=44, continuous=True)
        current_keytar_mode = "back" if target_back else "front"
        if payload is not None:
            await hub.broadcast({"source": source, **payload})
        await asyncio.sleep(3.8)
        return payload

    async def _broadcast_motion_with_keytar(
        intent: str,
        n_frames: int,
        source: str,
        continuous: bool = True,
    ) -> dict | None:
        nonlocal current_keytar_mode, keytar_return_task
        if keytar_return_task is not None and not keytar_return_task.done():
            keytar_return_task.cancel()
            keytar_return_task = None

        is_dance = intent in dance_intents
        avail = motion.available_intents
        if is_dance and current_keytar_mode == "front" and "sling_keytar_back" in avail:
            await _run_closed_loop_sling("sling_keytar_back", target_back=True, source=source)

        m_payload = await motion.generate(intent, n_frames=n_frames, continuous=continuous)
        if m_payload is None:
            return None
        await hub.broadcast({"source": source, **m_payload})

        if is_dance and current_keytar_mode == "back" and "sling_keytar_front" in avail:
            fps = float(m_payload.get("fps") or 24.0)
            dur = len(m_payload.get("frames") or []) / max(fps, 1.0)
            wait_sec = max(2.5, dur + 1.5)

            async def _auto_return_front() -> None:
                nonlocal current_keytar_mode
                try:
                    await asyncio.sleep(wait_sec)
                    if current_avatar_state in ("SLEEP", "SPEAKING") or current_keytar_mode != "back":
                        return
                    await _run_closed_loop_sling("sling_keytar_front", target_back=False, source="idle_auto")
                except asyncio.CancelledError:
                    pass

            keytar_return_task = asyncio.create_task(_auto_return_front())

        return m_payload

    async def _on_workspace_change(busy: bool) -> None:
        await hub.broadcast({"type": "workspace_busy", "busy": busy})

    watcher = WorkspaceWatcher(cfg.avatar_app_ids, cfg.workspace_poll_sec, _on_workspace_change)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        watcher.start()
        stop_idle = asyncio.Event()

        async def _idle_tts_loop() -> None:
            while not stop_idle.is_set():
                try:
                    await tts.maybe_unload_idle()
                    await stt.maybe_unload_idle()
                    await motion.maybe_unload_idle()
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(stop_idle.wait(), timeout=15.0)
                except asyncio.TimeoutError:
                    pass

        async def _autonomous_idle_loop() -> None:
            idle_intents = [
                "dance_groove",
                "dance_salsa",
                "dance_music",
                "clap_sway",
                "dance_swing",
                "twirl",
                "stretch_wave",
                "happy",
            ]
            idle_weights = [0.20, 0.16, 0.18, 0.14, 0.10, 0.10, 0.06, 0.06]
            first_tick = True
            last_idle_intent = ""
            while not stop_idle.is_set():
                interval = 6.0 if first_tick else (8.0 if autonomous_mode == "active" else 14.0)
                first_tick = False
                try:
                    await asyncio.wait_for(stop_idle.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    pass
                if (
                    autonomous_mode == "dialogue_only"
                    or not motion.is_available
                    or hub.client_count <= 0
                    or current_avatar_state in ("SLEEP", "SPEAKING")
                    or (time.monotonic() - last_interaction_ts) <= 10.0
                ):
                    continue
                try:
                    pairs = [(i, w) for i, w in zip(idle_intents, idle_weights) if i != last_idle_intent]
                    intent = random.choices([i for i, _ in pairs], weights=[w for _, w in pairs], k=1)[0]
                    last_idle_intent = intent
                    m_payload = await _broadcast_motion_with_keytar(intent, n_frames=80, source="idle_auto")
                    if m_payload is not None:
                        print(f"[iroha-daemon] idle_auto -> {intent} ({len(m_payload['frames'])}f)", flush=True)
                except Exception:
                    pass

        idle_task = asyncio.create_task(_idle_tts_loop())
        auto_task = asyncio.create_task(_autonomous_idle_loop())
        try:
            yield
        finally:
            stop_idle.set()
            await idle_task
            await auto_task
            await watcher.stop()
            await live_renderer.stop()

    app = FastAPI(title="Iroha Desk Steward Daemon", version="0.2.0", lifespan=lifespan)
    pack_mgr = CharacterPackManager(cfg.workspace_root)
    job_mgr = TrainingJobManager(cfg.workspace_root)
    live_renderer = LiveRendererManager(cfg.workspace_root)

    async def _set_keytar_from_planner(mode: str) -> None:
        nonlocal current_keytar_mode
        current_keytar_mode = mode
        await hub.broadcast({"type": "keytar_mode", "mode": mode})

    planner = MotionPlannerManager(
        hub=hub,
        motion_engine=motion,
        live_renderer=live_renderer,
        set_keytar_cb=_set_keytar_from_planner,
    )
    try:
        tts.apply_character_pack(pack_mgr.get_pack(pack_mgr.get_active_pack_id()), cfg.workspace_root)
    except Exception:
        pass

    app.state.hub = hub
    app.state.watcher = watcher
    app.state.settings = cfg
    app.state.tts = tts
    app.state.stt = stt
    app.state.motion = motion
    app.state.memory = memory
    app.state.tools = tool_executor
    app.state.pack_mgr = pack_mgr
    app.state.job_mgr = job_mgr
    app.state.live_renderer = live_renderer

    @app.middleware("http")
    async def remote_token_guard(request: Request, call_next):
        token = cfg.remote_api_token
        if token and request.url.path not in ("/", "/mobile", "/studio", "/health"):
            client_host = request.client.host if request.client else ""
            is_forwarded = bool(
                request.headers.get("x-forwarded-for") or request.headers.get("tailscale-user-login")
            )
            is_direct_loopback = client_host in ("127.0.0.1", "::1", "testclient") and not is_forwarded
            if not is_direct_loopback:
                auth_hdr = request.headers.get("authorization", "")
                bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
                supplied = (request.headers.get("x-iroha-token") or bearer or "").strip()
                if not supplied or not hmac.compare_digest(supplied, token):
                    return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    @app.get("/mobile", response_class=HTMLResponse)
    async def mobile_console() -> HTMLResponse:
        return HTMLResponse(MOBILE_CONSOLE_HTML)

    @app.get("/screen")
    async def get_screen(grid: bool = True) -> dict:
        res = await tool_executor.execute_step("look_at_screen", json.dumps({"grid": grid}))
        try:
            meta = json.loads(res.content)
        except Exception:
            meta = {"ok": res.ok, "raw": res.content}
        return {"ok": res.ok, "image_data_url": res.image_data_url, "meta": meta}

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "ws_clients": hub.client_count,
            "tts_backend": tts.detect_backend(),
            "tts_voice_mode": tts.active_voice_mode,
            "tts_loaded": tts.is_loaded,
            "stt_loaded": stt.is_loaded,
            "motion_available": motion.is_available,
            "motion_loaded": motion.is_loaded,
            "motion_version": motion.model_version,
            "motion_closed_loop": motion.model_version == "v5_closed_loop",
            "obs_stream_live": motion.read_live_obs() is not None,
            "autonomous_mode": autonomous_mode,
            "voice_recording": stt.is_recording,
            "default_language": cfg.default_language,
            "genie_tts_url": cfg.genie_tts_url,
            "workspace_busy": watcher.last_busy,
            "watcher_backend": watcher.backend,
            "other_window_count": watcher.other_window_count,
            "lswt_available": shutil.which("lswt") is not None,
            "chat_enable_thinking": cfg.chat_enable_thinking,
            "chat_max_tokens": cfg.chat_max_tokens,
            "chat_temperature": cfg.chat_temperature,
            "chat_enable_tools": cfg.chat_enable_tools,
            "computer_use_enabled": cfg.computer_use_enabled,
            "cu_helper_available": tool_executor.cu_helper_available,
            "tool_catalog_count": len(tool_executor.catalog_summary()),
            "search_providers": tool_executor.configured_search_providers(),
            "remote_auth_enabled": bool(cfg.remote_api_token),
            **{f"memory_{k}": v for k, v in memory.stats().items()},
        }

    @app.get("/windows")
    async def windows() -> dict:
        await watcher.probe_once()
        return {
            "backend": watcher.backend,
            "busy": watcher.last_busy,
            "other_window_count": watcher.other_window_count,
            "windows": watcher.last_windows,
        }

    @app.get("/resources")
    async def resources() -> dict:
        rss_mb = 0.0
        try:
            for line in open("/proc/self/status", encoding="utf-8"):
                if line.startswith("VmRSS:"):
                    rss_mb = round(int(line.split()[1]) / 1024.0, 1)
                    break
        except Exception:
            pass

        gpu_info = ""
        if shutil.which("nvidia-smi"):
            try:
                proc = await asyncio.create_subprocess_exec(
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
                if proc.returncode == 0:
                    gpu_info = out.decode("utf-8", errors="replace").strip()
            except Exception:
                pass

        return {
            "daemon_rss_mb": rss_mb,
            "tts_loaded": tts.is_loaded,
            "tts_voice_mode": tts.active_voice_mode,
            "tts_idle_unload_sec": cfg.tts_idle_unload_sec,
            "stt_loaded": stt.is_loaded,
            "motion_available": motion.is_available,
            "motion_loaded": motion.is_loaded,
            "motion_version": motion.model_version,
            "motion_closed_loop": motion.model_version == "v5_closed_loop",
            "obs_stream_live": motion.read_live_obs() is not None,
            "autonomous_mode": autonomous_mode,
            "voice_recording": stt.is_recording,
            "ws_clients": hub.client_count,
            "workspace_busy": watcher.last_busy,
            "gpu": gpu_info,
        }

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await hub.connect(ws)
        await ws.send_json({"type": "workspace_busy", "busy": watcher.last_busy})
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            hub.disconnect(ws)

    async def _dispatch_notification(
        title: str,
        message: str,
        source: str = "agent",
        emotion: str = "neutral",
        language: str | None = None,
        rewrite: bool = True,
        speak: bool = True,
        desktop_notify: bool = True,
        preserve_display: bool = False,
    ) -> dict:
        nonlocal last_interaction_ts
        last_interaction_ts = time.monotonic()
        lang = (language or cfg.default_language).strip().lower()
        rw = await rewriter.rewrite(
            title=title,
            message=message,
            requested_emotion=emotion,
            enable_llm=rewrite,
            language=lang,
        )
        final_display_text = message.strip() if preserve_display and message.strip() else rw.display_text

        tts_out = (
            await tts.synthesize(rw.spoken_text, emotion=rw.emotion, language=lang)
            if speak
            else None
        )
        duration_hint = (
            tts_out.duration_sec if tts_out else max(2.0, min(len(rw.spoken_text) * 0.14, 8.0))
        )

        if motion.is_available and (rw.motion != "idle" or (tts_out and tts_out.audio_path)):
            try:
                m_intent = rw.motion if rw.motion != "idle" else "nod"
                m_payload = await motion.generate(
                    m_intent,
                    n_frames=64,
                    emotion=rw.emotion,
                    audio_path=tts_out.audio_path if tts_out else None,
                )
                if m_payload is not None:
                    await hub.broadcast({"source": source, **m_payload})
            except Exception:
                pass

        ws_payload = {
            "type": "speak",
            "text": rw.spoken_text,
            "display_text": final_display_text,
            "emotion": rw.emotion,
            "motion": rw.motion,
            "language": lang,
            "source": source,
            "audio_path": tts_out.audio_path if tts_out else "",
            "duration_hint": duration_hint,
        }
        await hub.broadcast(ws_payload)

        if desktop_notify and shutil.which("notify-send"):
            try:
                proc = await asyncio.create_subprocess_exec(
                    "notify-send",
                    title,
                    final_display_text[:200],
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                pass

        return {
            "status": "dispatched",
            "spoken_text": rw.spoken_text,
            "display_text": final_display_text,
            "emotion": rw.emotion,
            "language": lang,
            "rewritten_by_llm": rw.rewritten_by_llm,
            "audio_path": tts_out.audio_path if tts_out else "",
            "tts_backend": tts_out.backend if tts_out else "none",
            "ws_clients": hub.client_count,
        }

    @app.post("/notify")
    async def notify(req: NotifyRequest) -> dict:
        return await _dispatch_notification(
            title=req.title,
            message=req.message,
            source=req.source,
            emotion=req.emotion,
            language=req.language,
            rewrite=req.rewrite,
            speak=req.speak,
            desktop_notify=req.desktop_notify,
        )

    def _extract_reply_and_reasoning(msg: dict) -> tuple[str, str]:
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "").strip()
        think_blocks = re.findall(r"<think>(.*?)</think>", content, flags=re.DOTALL)
        if think_blocks:
            if not reasoning:
                reasoning = "\n".join(b.strip() for b in think_blocks if b.strip()).strip()
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
        reply = content.strip()
        if not reply and reasoning:
            lines = [ln.strip() for ln in reasoning.splitlines() if ln.strip()]
            reply = lines[-1] if lines else reasoning
        return reply, reasoning

    async def _run_chat(
        message: str,
        system_prompt: str | None = None,
        speak: bool = True,
        language: str | None = None,
        desktop_notify: bool = False,
        clear_history: bool = False,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
        enable_tools: bool | None = None,
    ) -> dict:
        if clear_history:
            chat_history.clear()
        if memory.is_natural_correction(message):
            memory.record_correction(correction=message, lesson=message)

        use_thinking = cfg.chat_enable_thinking if enable_thinking is None else enable_thinking
        use_tools = cfg.chat_enable_tools if enable_tools is None else enable_tools
        max_tok = max_tokens or cfg.chat_max_tokens
        base_prompt = system_prompt or "你是桌面数字人酒寄彩叶，请用简洁自然的中文回复用户。"
        dyn_sys_prompt = build_dynamic_system_prompt(
            base_prompt=base_prompt,
            memory=memory,
            user_msg=message,
            workspace_busy=watcher.last_busy,
            enable_tools=use_tools,
        )
        messages: list[dict] = [
            {"role": "system", "content": dyn_sys_prompt},
            *chat_history[-24:],
            {"role": "user", "content": message},
        ]

        tools_used: list[str] = []
        active_tool_names: list[str] = ["search_tools"]
        gui_actions_used = 0
        had_tool_error = False
        first_failed_reasoning = ""
        first_failed_reply = ""
        reply_text = ""
        reasoning_text = ""
        max_steps = cfg.chat_max_tool_steps if use_tools else 1
        tool_executor.clear_abort()

        try:
            async with httpx.AsyncClient(timeout=cfg.chat_timeout_sec) as client:
                for _step in range(max_steps):
                    prune_old_screen_images(messages, keep_latest=cfg.chat_max_history_images)
                    payload: dict = {
                        "model": cfg.llama_model,
                        "temperature": cfg.chat_temperature,
                        "top_k": 50,
                        "repeat_penalty": 1.1,
                        "max_tokens": max_tok,
                        "chat_template_kwargs": {"enable_thinking": use_thinking},
                        "messages": messages,
                    }
                    if use_tools and _step < max_steps - 1:
                        payload["tools"] = tool_executor.schemas_for_names(active_tool_names)

                    resp = await client.post(
                        f"{cfg.llama_base_url.rstrip('/')}/chat/completions",
                        json=payload,
                    )
                    resp.raise_for_status()
                    msg_obj = resp.json()["choices"][0]["message"]
                    step_reply, step_reasoning = _extract_reply_and_reasoning(msg_obj)
                    if step_reasoning:
                        reasoning_text = (reasoning_text + "\n" + step_reasoning).strip()

                    tool_calls = msg_obj.get("tool_calls") or []
                    if not tool_calls or not use_tools or _step == max_steps - 1:
                        reply_text = step_reply
                        break

                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg_obj.get("content") or "",
                            "tool_calls": tool_calls,
                        }
                    )
                    pending_images: list[str] = []
                    aborted_loop = False
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        t_args = str(fn.get("arguments") or "{}")
                        tools_used.append(t_name)
                        step_res = await tool_executor.execute_step(
                            t_name, t_args, gui_actions_used=gui_actions_used
                        )
                        if step_res.is_gui_action:
                            gui_actions_used += 1
                        for act_name in step_res.activated_tools:
                            if act_name not in active_tool_names:
                                active_tool_names.append(act_name)
                        if not step_res.ok and not had_tool_error:
                            had_tool_error = True
                            first_failed_reasoning = step_reasoning
                            first_failed_reply = f"{t_name}({t_args}) -> {step_res.content}"
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tc.get("id") or f"call_{_step}"),
                                "name": t_name,
                                "content": step_res.content,
                            }
                        )
                        if step_res.image_data_url:
                            pending_images.append(step_res.image_data_url)
                        if step_res.aborted:
                            aborted_loop = True
                            reply_text = "已安全中止桌面操作（触发操作上限或急停开关）。"
                            break
                    if aborted_loop:
                        break
                    if pending_images:
                        img_parts: list[dict] = [{"type": "text", "text": "这是刚截取的当前桌面屏幕画面，请结合画面回答我的问题。"}]
                        for u in pending_images:
                            img_parts.append({"type": "image_url", "image_url": {"url": u}})
                        messages.append({"role": "user", "content": img_parts})
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"LFM3 request failed: {exc}") from exc

        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": reply_text})
        if len(chat_history) > 24:
            del chat_history[:-24]

        episode_id = memory.record_episode(
            user_msg=message,
            assistant_reply=reply_text,
            reasoning=reasoning_text,
            tools_used=tools_used,
            outcome="ok",
        )
        if had_tool_error and reply_text:
            memory.record_self_heal(
                prompt=message,
                chosen_reasoning=reasoning_text,
                chosen_reply=reply_text,
                rejected_reasoning=first_failed_reasoning,
                rejected_reply=first_failed_reply,
            )

        speech = None
        if speak and reply_text:
            speech = await _dispatch_notification(
                title="彩叶回复",
                message=reply_text,
                source="chat",
                emotion="neutral",
                language=language,
                rewrite=True,
                speak=True,
                desktop_notify=desktop_notify,
                preserve_display=True,
            )
        return {
            "reply": reply_text,
            "reasoning": reasoning_text,
            "thinking_enabled": use_thinking,
            "tools_used": tools_used,
            "activated_tools": active_tool_names,
            "episode_id": episode_id,
            "speech": speech,
        }

    @app.post("/chat")
    async def chat(req: ChatRequest) -> dict:
        return await _run_chat(
            message=req.message,
            system_prompt=req.system_prompt,
            speak=req.speak,
            language=req.language,
            desktop_notify=req.desktop_notify,
            clear_history=req.clear_history,
            enable_thinking=req.enable_thinking,
            max_tokens=req.max_tokens,
            enable_tools=req.enable_tools,
        )

    @app.get("/tools")
    async def list_tools() -> dict:
        tools = tool_executor.catalog_summary()
        return {
            "initial_tools": ["search_tools"],
            "catalog_count": len(tools),
            "computer_use_enabled": cfg.computer_use_enabled,
            "cu_helper_available": tool_executor.cu_helper_available,
            "search_providers": tool_executor.configured_search_providers(),
            "tools": tools,
        }

    @app.post("/computer-use/abort")
    async def abort_computer_use() -> dict:
        tool_executor.request_abort()
        return {"ok": True, "aborted": True}

    @app.get("/memory")
    async def get_memory(limit: int = 20) -> dict:
        return {
            "stats": memory.stats(),
            "rules": memory.list_rules(limit=20),
            "episodes": memory.recent_episodes(limit=max(1, min(limit, 50))),
        }

    @app.post("/memory/rule")
    async def add_memory_rule(req: MemoryRuleRequest) -> dict:
        rid = memory.add_rule(req.rule, req.category)
        return {"ok": rid > 0, "rule_id": rid, "stats": memory.stats()}

    @app.post("/feedback")
    async def submit_feedback(req: FeedbackRequest) -> dict:
        res = memory.record_correction(
            correction=req.correction,
            lesson=req.lesson,
            episode_id=req.episode_id,
        )
        if res is None:
            raise HTTPException(status_code=404, detail="Target episode not found")
        return {"ok": True, **res, "stats": memory.stats()}

    @app.get("/voice/status")
    async def voice_status() -> dict:
        return {
            "recording": stt.is_recording,
            "stt_loaded": stt.is_loaded,
            "stt_model": stt.model_size,
            "recorder": stt.detect_recorder(),
        }

    @app.post("/voice/start")
    async def voice_start() -> dict:
        recorder = await stt.start_recording()
        if recorder is None:
            raise HTTPException(status_code=503, detail="No PipeWire/PulseAudio recorder (pw-record/parecord) found.")
        await hub.broadcast({"type": "listening", "active": True})
        return {"status": "recording", "recorder": recorder}

    @app.post("/voice/stop")
    async def voice_stop(req: VoiceStopRequest | None = None) -> dict:
        opts = req or VoiceStopRequest()
        out = await stt.stop_and_transcribe(language=opts.language)
        await hub.broadcast({"type": "listening", "active": False})
        if not out.text:
            return {"ok": False, "text": "", "language": out.language, "duration_sec": out.duration_sec, "error": "no_speech"}
        if not opts.auto_chat:
            return {"ok": True, "text": out.text, "language": out.language, "duration_sec": out.duration_sec}
        chat_res = await _run_chat(
            message=out.text,
            speak=opts.speak,
            language=opts.language,
            desktop_notify=False,
        )
        return {
            "ok": True,
            "text": out.text,
            "language": out.language,
            "duration_sec": out.duration_sec,
            "reply": chat_res["reply"],
            "speech": chat_res["speech"],
        }

    @app.post("/v1/chat/completions")
    async def openai_chat_proxy(request: Request) -> dict:
        body = await request.json()
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{cfg.llama_base_url.rstrip('/')}/chat/completions",
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"LFM3 proxy failed: {exc}") from exc

        if request.headers.get("x-iroha-speak", "1") != "0":
            try:
                content = str(data["choices"][0]["message"].get("content") or "").strip()
                if content:
                    asyncio.create_task(
                        _dispatch_notification(
                            title="AI 回复",
                            message=content,
                            source="v1-proxy",
                            emotion="neutral",
                            rewrite=True,
                            speak=True,
                            desktop_notify=False,
                        )
                    )
            except Exception:
                pass
        return data

    @app.get("/motion/status")
    async def motion_status() -> dict:
        return {
            "available": motion.is_available,
            "loaded": motion.is_loaded,
            "model_version": motion.model_version,
            "motion_closed_loop": motion.model_version == "v5_closed_loop",
            "obs_stream_live": motion.read_live_obs() is not None,
            "autonomous_mode": autonomous_mode,
            "intents": motion.available_intents,
            "runtime_dir": str(cfg.motion_runtime_dir),
        }

    @app.post("/motion/mode")
    async def set_motion_mode(req: MotionModeRequest) -> dict:
        nonlocal autonomous_mode
        autonomous_mode = req.mode
        return {"status": "ok", "autonomous_mode": autonomous_mode}

    @app.post("/motion/play")
    async def play_motion(req: MotionPlayRequest) -> dict:
        if not motion.is_available:
            raise HTTPException(status_code=503, detail="Motion ONNX runtime bundle not found.")
        n_frames = max(16, min(req.frames, 128))
        m_payload = await _broadcast_motion_with_keytar(req.intent, n_frames=n_frames, source="manual")
        if m_payload is None:
            raise HTTPException(status_code=500, detail="Motion generation failed.")
        return {
            "status": "ok",
            "intent": m_payload["intent"],
            "frames": len(m_payload["frames"]),
            "ws_clients": hub.client_count,
        }

    @app.post("/state")
    async def set_state(req: StateRequest) -> dict:
        nonlocal current_avatar_state
        current_avatar_state = req.state
        await hub.broadcast({"type": "set_state", "state": req.state})
        return {"status": "ok", "state": req.state, "ws_clients": hub.client_count}

    @app.post("/keytar")
    async def set_keytar_mode(req: KeytarRequest) -> dict:
        nonlocal current_keytar_mode, keytar_return_task
        if keytar_return_task is not None and not keytar_return_task.done():
            keytar_return_task.cancel()
            keytar_return_task = None
        current_keytar_mode = req.mode
        await hub.broadcast({"type": "keytar_mode", "mode": req.mode})
        return {"status": "ok", "mode": req.mode, "ws_clients": hub.client_count}

    @app.post("/workspace")
    async def set_workspace(req: WorkspaceRequest) -> dict:
        busy = await watcher.set_manual_override(req.busy)
        return {"status": "ok", "busy": busy, "manual_override": watcher.manual_override}

    @app.post("/tts/unload")
    async def unload_tts() -> dict:
        unloaded = await tts.unload()
        return {"status": "ok", "unloaded": unloaded, "tts_loaded": tts.is_loaded}

    @app.post("/tts/reload")
    async def reload_tts() -> dict:
        unloaded = await tts.unload()
        return {
            "status": "ok",
            "reloaded": True,
            "previous_unloaded": unloaded,
            "tts_voice_mode": tts.active_voice_mode,
        }

    @app.post("/hibernate")
    async def hibernate(req: HibernateRequest) -> dict:
        nonlocal current_avatar_state
        current_avatar_state = "SLEEP"
        await hub.broadcast({"type": "set_state", "state": "SLEEP"})
        tts_unloaded = await tts.unload()
        await stt.unload()
        await motion.unload()
        if not tts_unloaded and cfg.genie_tts_url:
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.post(f"{cfg.genie_tts_url.rstrip('/')}/unload")
                    tts_unloaded = resp.status_code == 200
            except Exception:
                pass
        llama_stopped = False
        if req.stop_llama and cfg.llama_pid_file.exists():
            try:
                pid = int(cfg.llama_pid_file.read_text().strip())
                os.kill(pid, signal.SIGTERM)
                cfg.llama_pid_file.unlink(missing_ok=True)
                llama_stopped = True
            except Exception:
                pass
        return {"status": "hibernated", "tts_unloaded": tts_unloaded, "llama_stopped": llama_stopped}

    @app.get("/studio", response_class=HTMLResponse)
    async def studio_console() -> HTMLResponse:
        return HTMLResponse(STUDIO_HTML)

    @app.get("/api/studio/overview")
    async def studio_overview() -> dict:
        return {
            "hardware": collect_hardware_stats(cfg.workspace_root),
            "active_pack_id": pack_mgr.get_active_pack_id(),
            "tts_backend": tts.detect_backend(),
            "tts_voice_mode": tts.active_voice_mode,
            "motion_version": motion.model_version,
            "jobs": job_mgr.list_jobs(),
        }

    @app.get("/api/studio/tts/packs")
    async def studio_list_packs() -> dict:
        return {
            "packs": pack_mgr.list_packs(),
            "active_pack_id": pack_mgr.get_active_pack_id(),
        }

    @app.post("/api/studio/tts/packs")
    async def studio_create_pack(payload: dict) -> dict:
        try:
            pack = pack_mgr.create_pack(payload)
            return {"pack": pack}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.put("/api/studio/tts/packs/{pack_id}")
    async def studio_update_pack(pack_id: str, payload: dict) -> dict:
        try:
            pack = pack_mgr.update_pack(pack_id, payload)
            if pack.get("active"):
                tts.apply_character_pack(pack, cfg.workspace_root)
            return {"pack": pack}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/studio/tts/packs/{pack_id}")
    async def studio_delete_pack(pack_id: str) -> dict:
        try:
            pack_mgr.delete_pack(pack_id)
            return {"deleted": pack_id}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/studio/tts/packs/{pack_id}/activate")
    async def studio_activate_pack(pack_id: str) -> dict:
        try:
            pack = pack_mgr.set_active_pack(pack_id)
            tts.apply_character_pack(pack, cfg.workspace_root)
            return {"pack": pack, "active_pack_id": pack_id}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/studio/tts/packs/{pack_id}/dataset")
    async def studio_pack_dataset(pack_id: str) -> dict:
        try:
            return pack_mgr.inspect_dataset(pack_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/studio/tts/packs/{pack_id}/dataset/wav/{filename}")
    async def studio_pack_dataset_wav(pack_id: str, filename: str):
        try:
            pack = pack_mgr.get_pack(pack_id)
            ds_raw = str(pack.get("dataset_dir") or "")
            if not ds_raw:
                raise FileNotFoundError("Dataset dir not configured")
            ds_dir = Path(ds_raw) if Path(ds_raw).is_absolute() else (cfg.workspace_root / ds_raw)
            safe_name = Path(filename).name
            if not safe_name.lower().endswith(".wav"):
                safe_name = f"{safe_name}.wav"
            wav_p = (ds_dir / "wavs" / safe_name).resolve()
            if not wav_p.is_file():
                wav_p = (ds_dir / safe_name).resolve()
            if not wav_p.is_file() or ds_dir.resolve() not in wav_p.parents:
                raise FileNotFoundError(f"WAV not found: {safe_name}")
            return FileResponse(wav_p, media_type="audio/wav", filename=safe_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/studio/tts/packs/{pack_id}/preview")
    async def studio_preview_pack(pack_id: str, req: StudioPreviewRequest):
        try:
            pack = pack_mgr.get_pack(pack_id)
            out = await tts.preview_character_pack(
                pack=pack,
                workspace_root=cfg.workspace_root,
                text=req.text,
                emotion=req.emotion,
                params_override=req.params,
            )
            return FileResponse(out.audio_path, media_type="audio/wav", filename=f"{pack_id}_preview.wav")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/studio/jepa/overview")
    async def studio_jepa_overview() -> dict:
        return collect_jepa_overview(cfg.workspace_root)

    @app.get("/api/studio/jepa/obs-meta")
    async def studio_jepa_obs_meta() -> dict:
        try:
            return get_v5_obs_episode_info(cfg.workspace_root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/studio/jepa/obs-frame")
    async def studio_jepa_obs_frame(frame: int = 0):
        try:
            png_bytes, _ = render_v5_obs_frame_png(cfg.workspace_root, frame_idx=frame)
            return Response(content=png_bytes, media_type="image/png")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/studio/jepa/live-state")
    async def studio_jepa_live_state() -> dict:
        st = live_renderer.get_state()
        st.update(
            {
                "ws_clients": hub.client_count,
                "obs_stream_live": motion.read_live_obs() is not None,
                "model_version": motion.model_version,
                "motion_available": motion.is_available,
                "autonomous_mode": autonomous_mode,
            }
        )
        return st

    @app.post("/api/studio/jepa/live/start")
    async def studio_jepa_live_start() -> dict:
        try:
            return await live_renderer.start()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/studio/jepa/live/stop")
    async def studio_jepa_live_stop() -> dict:
        return await live_renderer.stop()

    @app.get("/api/studio/jepa/live-obs-img")
    async def studio_jepa_live_obs_img():
        try:
            return Response(content=render_live_obs_png(cfg.workspace_root), media_type="image/png")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/studio/jepa/live-frame")
    async def studio_jepa_live_frame():
        if not live_renderer.is_running():
            try:
                await live_renderer.start()
            except Exception:
                pass
        if STUDIO_FRAME_SHM.is_file():
            try:
                data = STUDIO_FRAME_SHM.read_bytes()
                if len(data) > 100 and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9":
                    return Response(
                        content=data,
                        media_type="image/jpeg",
                        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
                    )
            except Exception:
                pass
        raise HTTPException(status_code=503, detail="Live frame not ready")

    @app.get("/api/studio/jepa/live-stream")
    async def studio_jepa_live_stream(request: Request):
        if not live_renderer.is_running():
            try:
                await live_renderer.start()
            except Exception:
                pass

        async def _gen():
            last_ns = -1
            while not await request.is_disconnected():
                if STUDIO_FRAME_SHM.is_file():
                    try:
                        st = STUDIO_FRAME_SHM.stat()
                        if st.st_mtime_ns != last_ns:
                            data = STUDIO_FRAME_SHM.read_bytes()
                            if len(data) > 100 and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9":
                                last_ns = st.st_mtime_ns
                                yield (
                                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                    + str(len(data)).encode()
                                    + b"\r\n\r\n"
                                    + data
                                    + b"\r\n"
                                )
                                continue
                    except Exception:
                        pass
                await asyncio.sleep(0.04)

        return StreamingResponse(
            _gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/studio/jepa/live/infer")
    async def studio_jepa_live_infer(req: StudioInferRequest) -> dict:
        if not motion.is_available:
            raise HTTPException(status_code=503, detail="Motion ONNX runtime bundle not found.")
        if not live_renderer.is_running():
            try:
                await live_renderer.start()
            except Exception:
                pass
        if req.keytar_mode is not None:
            current_keytar_mode = req.keytar_mode
            await hub.broadcast({"type": "keytar_mode", "mode": req.keytar_mode})
            await asyncio.sleep(0.05)

        t0 = time.monotonic()
        n_frames = max(16, min(req.frames, 128))
        m_payload = await _broadcast_motion_with_keytar(req.intent, n_frames=n_frames, source="studio_live")
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if m_payload is None:
            raise HTTPException(status_code=500, detail="Motion generation failed.")
        return {
            "status": "ok",
            "intent": m_payload["intent"],
            "frames": len(m_payload["frames"]),
            "latency_ms": latency_ms,
            "obs_stream_live": motion.read_live_obs() is not None,
            "model_version": motion.model_version,
            "ws_clients": hub.client_count,
        }

    @app.post("/api/studio/jepa/live/camera")
    async def studio_jepa_live_camera(req: StudioCameraRequest) -> dict:
        await hub.broadcast({"type": "studio_camera", "yaw": req.yaw, "pitch": req.pitch, "dist": req.dist})
        return {"status": "ok", "yaw": req.yaw, "pitch": req.pitch, "dist": req.dist}

    @app.post("/api/studio/jepa/live/physics")
    async def studio_jepa_live_physics(req: StudioPhysicsRequest) -> dict:
        payload = {
            "enabled": bool(req.enabled),
            "kp": max(10.0, min(400.0, float(req.kp))),
            "kd": max(1.0, min(80.0, float(req.kd))),
            "torque_limit": max(5.0, min(200.0, float(req.torque_limit))),
            "gravity": max(0.0, min(25.0, float(req.gravity))),
            "body_mass": max(25.0, min(110.0, float(req.body_mass))),
            "keytar_mass": max(0.2, min(15.0, float(req.keytar_mass))),
            "floor_friction": max(0.05, min(2.0, float(req.floor_friction))),
            "solref_tc": max(0.006, min(0.10, float(req.solref_tc))),
            "show_floor": bool(req.show_floor),
            "show_com": bool(req.show_com),
            "show_forces": bool(req.show_forces),
            "show_skeleton": bool(req.show_skeleton),
            "show_colliders": bool(req.show_colliders),
        }
        await hub.broadcast({"type": "studio_physics", **payload})
        return {"ok": True, "physics": payload}

    @app.post("/api/studio/jepa/live/physics/impulse")
    async def studio_jepa_live_physics_impulse(req: StudioImpulseRequest) -> dict:
        mag = max(-2.0, min(2.0, float(req.magnitude)))
        await hub.broadcast({"type": "studio_impulse", "kind": req.kind, "magnitude": mag})
        return {"ok": True, "kind": req.kind, "magnitude": mag}

    @app.get("/api/studio/planner/templates")
    async def studio_planner_templates() -> dict:
        return {
            "templates": TEMPLATES,
            "presets": PRESET_SEQUENCES,
            "jepa_intents": motion.available_intents,
        }

    @app.get("/api/studio/planner/status")
    async def studio_planner_status() -> dict:
        return planner.get_status()

    @app.post("/api/studio/planner/preview")
    async def studio_planner_preview(req: PlannerPreviewRequest) -> dict:
        try:
            return await planner.preview(
                source=req.source,
                item_id=req.id,
                layer_mask=req.layer_mask,
                upper_weight=req.upper_weight,
                lower_weight=req.lower_weight,
                transition_sec=req.transition_sec,
                speed=req.speed,
                foot_lock=req.foot_lock,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/studio/planner/sequence/play")
    async def studio_planner_sequence_play(req: PlannerSequenceRequest) -> dict:
        if not req.steps:
            raise HTTPException(status_code=400, detail="Sequence steps cannot be empty.")
        try:
            steps = [s.model_dump() for s in req.steps]
            return await planner.play_sequence(steps, loop=req.loop)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/studio/planner/stop")
    async def studio_planner_stop() -> dict:
        return await planner.stop(return_idle=True)

    @app.get("/api/studio/jepa/dataset/status")
    async def studio_jepa_dataset_status() -> dict:
        return collect_hymotion_dataset_status(cfg.workspace_root)

    @app.post("/api/studio/jepa/dataset/generate")
    async def studio_jepa_dataset_generate(req: DatasetGenerateRequest) -> dict:
        raw_prompt = req.prompt.strip()
        if not raw_prompt:
            raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

        en_prompt = raw_prompt
        if req.auto_translate and any("\u4e00" <= ch <= "\u9fff" for ch in raw_prompt):
            en_prompt = translate_zh_motion_prompt(raw_prompt)
            try:
                async with httpx.AsyncClient(timeout=2.5) as hc:
                    r_llm = await hc.post(
                        f"{cfg.llama_base_url.rstrip('/')}/chat/completions",
                        json={
                            "model": cfg.llama_model,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Translate the Chinese human action description into one concise <25-word English sentence starting with 'A young woman'. Output ONLY the sentence.",
                                },
                                {"role": "user", "content": raw_prompt},
                            ],
                            "temperature": 0.2,
                            "max_tokens": 64,
                        },
                    )
                    if r_llm.status_code == 200:
                        cand = r_llm.json()["choices"][0]["message"]["content"].strip().strip('"')
                        if cand and all(ord(c) < 128 for c in cand) and len(cand.split()) <= 30:
                            en_prompt = cand
            except Exception:
                pass

        jepa_dir = cfg.workspace_root / "motion-jepa"
        hy_dir = jepa_dir / "data" / "hymotion_1b"
        hy_dir.mkdir(parents=True, exist_ok=True)
        all_prompts_path = hy_dir / "all_prompts.json"
        if all_prompts_path.is_file():
            existing = json.loads(all_prompts_path.read_text(encoding="utf-8"))
        else:
            default_p = jepa_dir / "scripts" / "hymotion_prompts.json"
            existing = json.loads(default_p.read_text(encoding="utf-8")) if default_p.is_file() else []

        prompt_id = f"custom_{int(time.time())}"
        existing.append(
            {
                "id": prompt_id,
                "intent": req.intent.strip() or "custom",
                "emotion_id": max(0, min(3, int(req.emotion_id))),
                "duration_sec": max(1.8, min(5.0, float(req.duration_sec))),
                "prompt": en_prompt,
                "zh_prompt": raw_prompt,
            }
        )
        all_prompts_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

        try:
            job = await job_mgr.start_job(
                "hymotion_gen",
                {
                    "prompts_json": str(all_prompts_path),
                    "only_ids": prompt_id,
                    "num_seeds": max(1, min(4, int(req.num_seeds))),
                    "cfg_scale": max(1.0, min(10.0, float(req.cfg_scale))),
                    "label": f"文本生成 3D 动作 ({prompt_id})",
                },
                pack_mgr,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "ok": True,
            "job": job,
            "prompt_id": prompt_id,
            "original_prompt": raw_prompt,
            "en_prompt": en_prompt,
        }

    @app.post("/api/studio/jepa/dataset/batch")
    async def studio_jepa_dataset_batch(req: DatasetBatchRequest) -> dict:
        try:
            job = await job_mgr.start_job(
                "hymotion_gen",
                {
                    "prompts_json": "scripts/hymotion_prompts.json",
                    "max_prompts": max(1, min(36, int(req.max_prompts))),
                    "num_seeds": max(1, min(4, int(req.num_seeds))),
                    "cfg_scale": max(1.0, min(10.0, float(req.cfg_scale))),
                    "label": f"批量生成预设动作 ({req.max_prompts}×{req.num_seeds})",
                },
                pack_mgr,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True, "job": job}

    @app.post("/api/studio/jepa/dataset/merge")
    async def studio_jepa_dataset_merge() -> dict:
        all_p = cfg.workspace_root / "motion-jepa" / "data" / "hymotion_1b" / "all_prompts.json"
        p_arg = str(all_p) if all_p.is_file() else "scripts/hymotion_prompts.json"
        try:
            job = await job_mgr.start_job(
                "hymotion_gen",
                {
                    "prompts_json": p_arg,
                    "skip_gen": True,
                    "merge_into_v4": True,
                    "label": "合入 Motion-JEPA V4/V5 训练集",
                },
                pack_mgr,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True, "job": job}

    @app.post("/api/studio/jepa/dataset/preview")
    async def studio_jepa_dataset_preview(req: DatasetPreviewRequest) -> dict:
        if not live_renderer.is_running():
            try:
                await live_renderer.start()
            except Exception:
                pass
        try:
            payload = load_hymotion_clip_as_ws_motion(cfg.workspace_root, req.clip_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        await hub.broadcast(payload)
        return {"ok": True, "clip_id": req.clip_id, "frames": len(payload["frames"]), "ws_clients": hub.client_count}

    @app.delete("/api/studio/jepa/dataset/sample/{clip_id}")
    async def studio_jepa_dataset_delete(clip_id: str) -> dict:
        try:
            removed = delete_hymotion_sample(cfg.workspace_root, clip_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not removed:
            raise HTTPException(status_code=404, detail="Sample not found")
        return {"ok": True, "clip_id": clip_id}

    @app.get("/api/studio/jepa/probe")
    async def studio_jepa_probe(version: str = "v5") -> dict:
        try:
            return load_latent_probe(cfg.workspace_root, version=version)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/studio/jobs")
    async def studio_list_jobs() -> dict:
        return {"jobs": job_mgr.list_jobs()}

    @app.post("/api/studio/jobs/start")
    async def studio_start_job(req: StudioJobStartRequest) -> dict:
        try:
            job = await job_mgr.start_job(req.job_type, req.params, pack_mgr)
            return {"job": job}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/studio/jobs/{job_id}")
    async def studio_get_job(job_id: str) -> dict:
        try:
            return job_mgr.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/studio/jobs/{job_id}/stop")
    async def studio_stop_job(job_id: str) -> dict:
        try:
            return await job_mgr.stop_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
