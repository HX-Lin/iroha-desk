from __future__ import annotations

import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from iroha_daemon.config import Settings
from iroha_daemon.main import create_app
from iroha_daemon.rewriter import PersonaRewriter
from iroha_daemon.wayland_toplevel import count_other_windows, parse_wayland_messages, wl_msg
from iroha_daemon.workspace_watcher import parse_lswt_output


def test_health_and_state_and_workspace_ws(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    app = create_app(Settings(audio_tmp_dir=tmp_path, llama_base_url="http://127.0.0.1:59999/v1"))
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

        with client.websocket_connect("/ws") as ws:
            initial = ws.receive_json()
            assert initial == {"type": "workspace_busy", "busy": False}

            ws_resp = client.post("/workspace", json={"busy": True})
            assert ws_resp.status_code == 200
            assert ws.receive_json() == {"type": "workspace_busy", "busy": True}

            st_resp = client.post("/state", json={"state": "DOCKED"})
            assert st_resp.status_code == 200
            assert ws.receive_json() == {"type": "set_state", "state": "DOCKED"}


def test_notify_synthesizes_wav_and_pushes_speak(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    app = create_app(
        Settings(
            audio_tmp_dir=tmp_path,
            llama_base_url="http://127.0.0.1:59999/v1",
            tts_backend="espeak-ng",
        )
    )
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            _ = ws.receive_json()
            resp = client.post(
                "/notify",
                json={
                    "title": "测试通知",
                    "message": "单元测试全部通过",
                    "rewrite": False,
                    "speak": True,
                    "desktop_notify": False,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["emotion"] == "happy"
            assert body["tts_backend"] == "espeak-ng"
            audio_path = Path(body["audio_path"])
            assert audio_path.exists()
            with wave.open(str(audio_path), "rb") as wf:
                assert wf.getnframes() > 0

            evt = ws.receive_json()
            if evt["type"] == "motion":
                assert len(evt["frames"]) == 64
                evt = ws.receive_json()
            assert evt["type"] == "speak"
            assert evt["display_text"] == "单元测试全部通过"
            assert evt["audio_path"] == str(audio_path)


async def test_rewriter_fallback_when_llama_offline() -> None:
    rewriter = PersonaRewriter("http://127.0.0.1:59999/v1", "dummy", timeout_sec=0.3)
    res = await rewriter.rewrite("构建失败", "pytest 出现 2 个 error", enable_llm=True)
    assert res.rewritten_by_llm is False
    assert res.emotion == "alert"
    assert "pytest" in res.spoken_text
    assert "pytest" in res.display_text


def test_parse_lswt_output() -> None:
    sample = '[{"app_id": "IrohaDesk", "title": "Iroha"}, {"app_id": "foot", "title": "term"}]'
    assert parse_lswt_output(sample, ("irohadesk", "godot")) == 1


def test_wayland_toplevel_helpers_and_windows_endpoint(tmp_path: Path, monkeypatch) -> None:
    buf = wl_msg(2, 0, struct.pack("<II", 32, 4)) + wl_msg(3, 0, b"")
    msgs = list(parse_wayland_messages(buf))
    assert len(msgs) == 2
    assert msgs[0][0] == 2 and msgs[0][1] == 0
    assert msgs[1][0] == 3

    wins = [
        {"app_id": "IrohaDesk", "title": "IrohaDesk (DEBUG)"},
        {"app_id": "kitty", "title": "term"},
    ]
    assert count_other_windows(wins, ("irohadesk", "godot")) == 1

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    app = create_app(Settings(audio_tmp_dir=tmp_path, llama_base_url="http://127.0.0.1:59999/v1"))
    with TestClient(app) as client:
        resp = client.get("/windows")
        assert resp.status_code == 200
        assert resp.json()["backend"] == "none"


async def test_tts_genie_fallback_when_offline(tmp_path: Path) -> None:
    from iroha_daemon.tts import TTSEngine, detect_language

    assert detect_language("こんにちは、テスト完了です！", "auto") == "ja"
    assert detect_language("单元测试全部通过", "auto") == "zh"
    assert detect_language("Build succeeded", "auto") == "en"

    engine = TTSEngine(tmp_path, backend="espeak-ng", genie_tts_url="http://127.0.0.1:59998")
    out = await engine.synthesize("テスト完了です", emotion="happy", language="ja")
    assert out is not None
    assert out.backend == "espeak-ng"
    assert Path(out.audio_path).exists()


def test_japanese_to_kokoro_phonemes_vocab() -> None:
    from kokoro_onnx.config import DEFAULT_VOCAB
    from iroha_daemon.ja_phonemes import japanese_to_kokoro_phonemes

    ph = japanese_to_kokoro_phonemes("テスト完了！酒寄彩葉です。")
    assert len(ph) > 5
    for ch in ph:
        assert ch in DEFAULT_VOCAB, f"Unexpected phoneme char {ch!r} in {ph!r}"


def test_chinese_to_kokoro_phonemes_vocab(tmp_path: Path) -> None:
    from kokoro_onnx.config import DEFAULT_VOCAB
    from iroha_daemon.tts import TTSEngine

    engine = TTSEngine(tmp_path)
    ph = engine._chinese_to_phonemes("测试完成，酒寄彩叶的中文语音正常啦！")
    assert len(ph) > 5
    assert any(t in ph for t in ("→", "↗", "↓", "↘"))
    assert "s." not in ph
    for ch in ph:
        assert ch in DEFAULT_VOCAB, f"Unexpected ZH phoneme char {ch!r} in {ph!r}"


def test_piper_plus_path_resolution_and_reload(tmp_path: Path, monkeypatch) -> None:
    from iroha_daemon.tts import TTSEngine

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    piper_dir = tmp_path / "iroha_piper"
    piper_dir.mkdir()
    engine = TTSEngine(tmp_path, piper_plus_dir=piper_dir)
    _, _, mode_fb = engine.resolve_piper_plus_paths()  # type: ignore[misc]
    assert mode_fb == "tsukuyomi-piper-onnx"

    (piper_dir / "iroha_ja.onnx").write_bytes(b"ONNX")
    (piper_dir / "config.json").write_text("{}", encoding="utf-8")
    _, _, mode_custom = engine.resolve_piper_plus_paths()  # type: ignore[misc]
    assert mode_custom == "iroha-piper-onnx"

    app = create_app(Settings(audio_tmp_dir=tmp_path, llama_base_url="http://127.0.0.1:59999/v1"))
    with TestClient(app) as client:
        res = client.post("/tts/reload")
        assert res.status_code == 200
        assert res.json()["reloaded"] is True


def test_polish_pcm16_wav_and_chat_offline(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    from iroha_daemon.tts import polish_pcm16_wav

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    wav_path = tmp_path / "noisy.wav"
    sr = 22050
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    tone = 0.6 * np.sin(2 * np.pi * 440 * t)
    silence_hiss = 0.005 * np.random.default_rng(0).standard_normal(int(sr * 0.5))
    sig = np.concatenate([tone, silence_hiss])
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    polish_pcm16_wav(wav_path)
    with wave.open(str(wav_path), "rb") as wf:
        out = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    assert float(np.max(np.abs(out))) <= 0.89
    assert float(np.sqrt(np.mean(out[int(sr * 0.6) :] ** 2))) < 0.001

    app = create_app(Settings(audio_tmp_dir=tmp_path, llama_base_url="http://127.0.0.1:59999/v1"))
    with TestClient(app) as client:
        chat_res = client.post("/chat", json={"message": "hello"})
        assert chat_res.status_code == 502


def test_voice_endpoints_and_chat_history(tmp_path: Path, monkeypatch) -> None:
    import httpx
    from iroha_daemon.stt import STTOutput

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    app = create_app(Settings(audio_tmp_dir=tmp_path, tts_backend="espeak-ng", llama_base_url="http://127.0.0.1:59999/v1"))

    async def _fake_start() -> str:
        return "pw-record"

    async def _fake_stop(language: str | None = None) -> STTOutput:
        return STTOutput(text="你好彩叶", language=language or "zh", duration_sec=1.2)

    captured_messages: list[list[dict]] = []

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": self._content}}]}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, json: dict):
            captured_messages.append(json["messages"])
            return _FakeResp("你好呀，今天也要加油！")

    monkeypatch.setattr(app.state.stt, "start_recording", _fake_start)
    monkeypatch.setattr(app.state.stt, "stop_and_transcribe", _fake_stop)
    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    with TestClient(app) as client:
        st = client.get("/voice/status")
        assert st.status_code == 200
        assert st.json()["stt_loaded"] is False

        start_res = client.post("/voice/start")
        assert start_res.status_code == 200
        assert start_res.json()["status"] == "recording"

        stop_res = client.post("/voice/stop", json={"auto_chat": True, "speak": False})
        assert stop_res.status_code == 200
        body = stop_res.json()
        assert body["ok"] is True
        assert body["text"] == "你好彩叶"
        assert "你好呀" in body["reply"]

        # Second turn should include previous turn in chat history
        res2 = client.post("/chat", json={"message": "刚才我说了什么？", "speak": False})
        assert res2.status_code == 200
        assert len(captured_messages[-1]) == 4
        assert captured_messages[-1][1]["content"] == "你好彩叶"


async def test_motion_endpoints_and_rewriter_motion_field(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    rewriter = PersonaRewriter("http://127.0.0.1:59999/v1", "dummy", timeout_sec=0.3)
    res = await rewriter.rewrite("问候", "你好，今天天气真好", enable_llm=False)
    assert res.motion == "wave"

    app = create_app(
        Settings(
            audio_tmp_dir=tmp_path,
            motion_runtime_dir=tmp_path / "missing_runtime",
            llama_base_url="http://127.0.0.1:59999/v1",
        )
    )
    with TestClient(app) as client:
        st = client.get("/motion/status")
        assert st.status_code == 200
        assert st.json()["available"] is False
        assert st.json()["autonomous_mode"] == "idle_gentle"

        m_res = client.post("/motion/mode", json={"mode": "dialogue_only"})
        assert m_res.status_code == 200
        assert m_res.json()["autonomous_mode"] == "dialogue_only"

        p_res = client.post("/motion/play", json={"intent": "wave", "frames": 64})
        assert p_res.status_code == 503


async def test_compact_motion_payload_under_64k() -> None:
    import json
    from iroha_daemon.motion import MotionEngine

    runtime_dir = Path(__file__).resolve().parents[2] / "motion-jepa" / "outputs" / "v2_expressive" / "runtime"
    eng = MotionEngine(runtime_dir)
    if not eng.is_available:
        return
    out = await eng.generate("wave", n_frames=64, seed=42)
    assert out is not None
    assert len(out["bone_names"]) == 22
    assert len(out["face_names"]) == 16
    assert len(out["frames"]) == 64
    assert len(out["frames"][0]["b"]) == 88
    assert len(out["frames"][0]["f"]) == 16
    raw_bytes = len(json.dumps(out, separators=(",", ":")))
    assert raw_bytes < 50_000
    await eng.unload()


def test_keytar_mode_endpoint(tmp_path: Path) -> None:
    settings = Settings(
        llama_base_url="http://127.0.0.1:65531",
        audio_tmp_dir=tmp_path / "audio",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        for mode in ("front", "back", "hidden"):
            res = client.post("/keytar", json={"mode": mode})
            assert res.status_code == 200
            assert res.json()["mode"] == mode
        bad = client.post("/keytar", json={"mode": "invalid"})
        assert bad.status_code == 422


def test_chat_full_thinking_mode_and_reasoning_separation(tmp_path: Path, monkeypatch) -> None:
    import httpx

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    captured: list[dict] = []

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>内部推导</think>答案是7.5度！",
                            "reasoning_content": "先算时针每分钟0.5度，15分就是97.5度。",
                        }
                    }
                ]
            }

    async def fake_post(self, url: str, json: dict | None = None, **kwargs):  # type: ignore[no-untyped-def]
        captured.append({"url": url, "json": json})
        return FakeResp()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    app = create_app(Settings(audio_tmp_dir=tmp_path, tts_backend="espeak-ng"))
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["chat_enable_thinking"] is True
        assert h["chat_max_tokens"] == 2048

        res = client.post("/chat", json={"message": "3点15分夹角多少", "speak": False})
        assert res.status_code == 200
        body = res.json()
        assert body["thinking_enabled"] is True
        assert body["reply"] == "答案是7.5度！"
        assert "<think>" not in body["reply"]
        assert "97.5度" in body["reasoning"]

        assert len(captured) == 1
        sent = captured[0]["json"]
        assert sent["chat_template_kwargs"] == {"enable_thinking": True}
        assert sent["max_tokens"] == 2048


def test_memory_store_episodic_mistake_book_and_dpo_capture(tmp_path: Path) -> None:
    from iroha_daemon.memory import MemoryStore

    store = MemoryStore(tmp_path / "mem.db")
    store.add_rule("回答尽量简洁，重点标粗", category="preference")
    ep_id = store.record_episode(
        user_msg="帮我导出视频到桌面",
        assistant_reply="已导出到 /tmp/out.mp4",
        reasoning="默认选了 /tmp",
        tools_used=[],
    )
    corr = store.record_correction(
        correction="不对，以后导出路径固定放到 ~/Videos/exports/",
        lesson="导出视频时固定放到 ~/Videos/exports/，不要放 /tmp",
        episode_id=ep_id,
    )
    assert corr is not None and corr["episode_id"] == ep_id

    # Relevant query retrieves the mistake-book lesson; unrelated query stays clean (no noise)
    lessons_hit = store.retrieve_lessons("帮我导出视频", min_score=0.22)
    assert len(lessons_hit) == 1
    assert "~/Videos/exports/" in lessons_hit[0]["lesson"]

    lessons_miss = store.retrieve_lessons("今天东京天气怎么样", min_score=0.22)
    assert lessons_miss == []

    dpo_out = tmp_path / "exported_dpo.jsonl"
    assert store.export_dpo_jsonl(dpo_out) == 1
    assert "~/Videos/exports/" in dpo_out.read_text(encoding="utf-8")
    assert store.stats()["dpo_pairs"] == 1
    store.close()


async def test_tools_python_eval_and_workspace_sandbox(tmp_path: Path) -> None:
    from iroha_daemon.memory import MemoryStore
    from iroha_daemon.tools import ToolExecutor

    (tmp_path / "hello.txt").write_text("line1\nline2\n", encoding="utf-8")
    store = MemoryStore(tmp_path / "mem.db")
    ex = ToolExecutor(tmp_path, store)

    res_ok, ok, _ = await ex.execute("python_eval", '{"expression": "123456 * 789123"}')
    assert ok is True
    assert "97421969088" in res_ok

    res_bad, ok_bad, _ = await ex.execute("python_eval", '{"expression": "__import__(\\"os\\").listdir(\\".\\")"}')
    assert ok_bad is False
    assert "Forbidden" in res_bad

    res_f, ok_f, _ = await ex.execute("read_workspace_file", '{"path": "hello.txt"}')
    assert ok_f is True and "line2" in res_f

    res_esc, ok_esc, _ = await ex.execute("read_workspace_file", '{"path": "../../etc/passwd"}')
    assert ok_esc is False
    store.close()


def test_chat_tool_calling_loop_and_dynamic_time_prompt(tmp_path: Path, monkeypatch) -> None:
    import datetime as dt
    import httpx

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    calls: list[dict] = []

    class FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    async def fake_post(self, url: str, json: dict | None = None, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(json or {})
        if len(calls) == 1:
            return FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "需要精确乘法，调用 python_eval。",
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "python_eval",
                                            "arguments": '{"expression": "123456 * 789123"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            )
        return FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "精确结果是 97421969088！",
                            "reasoning_content": "工具返回了 97421969088。",
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    app = create_app(
        Settings(
            audio_tmp_dir=tmp_path / "audio",
            memory_db_path=tmp_path / "mem.db",
            tts_backend="espeak-ng",
        )
    )
    with TestClient(app) as client:
        res = client.post("/chat", json={"message": "帮我算 123456 * 789123", "speak": False})
        assert res.status_code == 200
        body = res.json()
        assert body["tools_used"] == ["python_eval"]
        assert "97421969088" in body["reply"]
        assert body["episode_id"] >= 1

        # Verify dynamic local date injected in system prompt
        today_str = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
        assert today_str in calls[0]["messages"][0]["content"]
        # Verify tool output was passed back in step 2
        assert calls[1]["messages"][-1]["role"] == "tool"
        assert "97421969088" in calls[1]["messages"][-1]["content"]

        # Verify /memory and /feedback endpoints
        mem = client.get("/memory").json()
        assert mem["stats"]["episodes"] == 1
        fb = client.post("/feedback", json={"correction": "以后用千分位逗号", "episode_id": body["episode_id"]})
        assert fb.status_code == 200
        assert fb.json()["stats"]["dpo_pairs"] == 1
