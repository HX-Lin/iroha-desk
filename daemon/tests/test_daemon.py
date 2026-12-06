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
        assert st.json()["autonomous_mode"] == "dialogue_only"

        m_res = client.post("/motion/mode", json={"mode": "idle_gentle"})
        assert m_res.status_code == 200
        assert m_res.json()["autonomous_mode"] == "idle_gentle"

        m_res2 = client.post("/motion/mode", json={"mode": "dialogue_only"})
        assert m_res2.status_code == 200
        assert m_res2.json()["autonomous_mode"] == "dialogue_only"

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


def test_dynamic_tool_search_and_lazy_schema_injection(tmp_path: Path, monkeypatch) -> None:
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
                                "tool_calls": [
                                    {
                                        "id": "tc_search",
                                        "type": "function",
                                        "function": {
                                            "name": "search_tools",
                                            "arguments": '{"query": "计算 乘法"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            )
        if len(calls) == 2:
            return FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "tc_eval",
                                        "type": "function",
                                        "function": {
                                            "name": "python_eval",
                                            "arguments": '{"expression": "256 * 512"}',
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
                            "content": "256 * 512 = 131072。",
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
        res = client.post("/chat", json={"message": "算一下 256 * 512", "speak": False})
        assert res.status_code == 200
        body = res.json()
        assert body["tools_used"] == ["search_tools", "python_eval"]
        assert "python_eval" in body["activated_tools"]
        assert "131072" in body["reply"]

        # Step 0 must send ONLY search_tools in payload["tools"]
        step0_tools = [t["function"]["name"] for t in calls[0]["tools"]]
        assert step0_tools == ["search_tools"]

        # Step 1 must dynamically include python_eval
        step1_tools = [t["function"]["name"] for t in calls[1]["tools"]]
        assert "search_tools" in step1_tools
        assert "python_eval" in step1_tools


async def test_computer_use_catalog_safety_and_abort(tmp_path: Path, monkeypatch) -> None:
    import json as json_mod
    from iroha_daemon.memory import MemoryStore
    from iroha_daemon.tools import ToolExecutor

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    app = create_app(
        Settings(
            audio_tmp_dir=tmp_path / "audio",
            memory_db_path=tmp_path / "mem.db",
            tts_backend="espeak-ng",
        )
    )
    with TestClient(app) as client:
        tools_resp = client.get("/tools")
        assert tools_resp.status_code == 200
        t_body = tools_resp.json()
        assert t_body["initial_tools"] == ["search_tools"]
        assert t_body["catalog_count"] >= 16

        abort_resp = client.post("/computer-use/abort")
        assert abort_resp.status_code == 200
        assert abort_resp.json()["aborted"] is True

    store = MemoryStore(tmp_path / "mem2.db")
    ex = ToolExecutor(tmp_path, store, max_gui_actions=2)

    # Read-only allowlist works
    r_pwd = await ex.execute_step("run_shell", '{"cmd": "pwd"}')
    assert r_pwd.ok is True

    # Destructive / non-allowlisted command blocked with requires_confirmation
    r_rm = await ex.execute_step("run_shell", '{"cmd": "rm -rf /"}')
    assert r_rm.ok is False
    assert json_mod.loads(r_rm.content)["requires_confirmation"] is True

    r_pipe = await ex.execute_step("run_shell", '{"cmd": "ls | grep foo"}')
    assert r_pipe.ok is False
    assert json_mod.loads(r_pipe.content)["requires_confirmation"] is True

    # Unsafe URL scheme rejected
    r_url = await ex.execute_step("open_app_or_url", '{"target": "file:///etc/passwd"}')
    assert r_url.ok is False

    # GUI action cap enforced
    r_cap = await ex.execute_step("mouse_click", '{"x": 500, "y": 500}', gui_actions_used=2)
    assert r_cap.ok is False and r_cap.aborted is True

    # Kill-switch enforced
    ex.request_abort()
    r_kill = await ex.execute_step("mouse_click", '{"x": 100, "y": 100}', gui_actions_used=0)
    assert r_kill.ok is False and r_kill.aborted is True
    store.close()


def test_chat_preserves_full_display_text_while_tts_stays_short(tmp_path: Path, monkeypatch) -> None:
    import httpx

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    full_reply = "目前打开的 5 个窗口如下：\n1. Chrome\n2. Kitty\n3. VSCode\n4. Obsidian\n5. IrohaDesk"

    class FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    async def fake_post(self, url: str, json: dict | None = None, **kwargs):  # type: ignore[no-untyped-def]
        msgs = (json or {}).get("messages") or []
        sys_text = msgs[0].get("content", "") if msgs else ""
        if "spoken_ja" in sys_text or "spoken_text" in sys_text:
            return FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"spoken_ja": "5つのウィンドウを開いてるよ！画面を見てね。", "display_zh": "开了5个窗口哦！", "emotion": "happy", "motion": "nod"}',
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
                            "content": full_reply,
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
        with client.websocket_connect("/ws") as ws:
            _ = ws.receive_json()
            res = client.post("/chat", json={"message": "有哪几个窗口", "speak": True})
            assert res.status_code == 200
            body = res.json()
            assert body["reply"] == full_reply
            assert body["speech"]["display_text"] == full_reply
            assert body["speech"]["spoken_text"] == "5つのウィンドウを開いてるよ！画面を見てね。"

            evt = ws.receive_json()
            if evt["type"] == "motion":
                evt = ws.receive_json()
            assert evt["type"] == "speak"
            assert evt["display_text"] == full_reply
            assert evt["text"] == "5つのウィンドウを開いてるよ！画面を見てね。"


def test_mobile_console_remote_auth_and_image_pruning(tmp_path: Path, monkeypatch) -> None:
    from iroha_daemon.main import prune_old_screen_images

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "s1"}, {"type": "image_url", "image_url": {"url": "data:1"}}]},
        {"role": "user", "content": [{"type": "text", "text": "s2"}, {"type": "image_url", "image_url": {"url": "data:2"}}]},
        {"role": "user", "content": [{"type": "text", "text": "s3"}, {"type": "image_url", "image_url": {"url": "data:3"}}]},
    ]
    prune_old_screen_images(msgs, keep_latest=2)
    assert all(p.get("type") != "image_url" for p in msgs[0]["content"])
    assert any(p.get("type") == "image_url" for p in msgs[1]["content"])
    assert any(p.get("type") == "image_url" for p in msgs[2]["content"])

    app = create_app(
        Settings(
            audio_tmp_dir=tmp_path / "audio",
            memory_db_path=tmp_path / "mem.db",
            tts_backend="espeak-ng",
            remote_api_token="secret123",
        )
    )
    with TestClient(app) as client:
        page = client.get("/mobile")
        assert page.status_code == 200
        assert "彩叶远程台" in page.text

        # Direct loopback (no forwarding headers) remains allowed
        assert client.get("/tools").status_code == 200

        # Proxied request (Tailscale / X-Forwarded-For) requires token
        denied = client.get("/tools", headers={"X-Forwarded-For": "100.64.0.2"})
        assert denied.status_code == 401

        allowed = client.get(
            "/tools",
            headers={"X-Forwarded-For": "100.64.0.2", "X-Iroha-Token": "secret123"},
        )
        assert allowed.status_code == 200


async def test_motion_v4_audio_prosody_and_engine(tmp_path: Path) -> None:
    import numpy as np
    from iroha_daemon.motion import MotionEngine, extract_audio_prosody_30fps

    wav_path = tmp_path / "tts_sample.wav"
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    pcm = np.clip(0.35 * np.sin(2.0 * np.pi * 240.0 * t) * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    feats = extract_audio_prosody_30fps(wav_path, target_frames=30, fps=30.0)
    assert feats.shape == (30, 16)
    assert np.isfinite(feats).all()

    v4_dir = Path("/home/lin/data/workspace/Monorepo/motion-jepa/outputs/v4_multimodal/runtime")
    if (v4_dir / "motion_jepa_v4.onnx").exists():
        eng = MotionEngine(v4_dir)
        assert eng.model_version in ("v4_multimodal", "v5_closed_loop")
        payload = await eng.generate("nod", n_frames=48, emotion="happy", audio_path=str(wav_path))
        assert payload is not None
        assert payload["model_version"] in ("v4_multimodal", "v5_closed_loop")
        assert payload["audio_driven"] is True
        assert len(payload["frames"]) >= 24


async def test_web_search_multi_provider_fallback_and_fetch_webpage(tmp_path: Path, monkeypatch) -> None:
    import json as json_mod
    import httpx
    from iroha_daemon.memory import MemoryStore
    from iroha_daemon.tools import ToolExecutor

    class FakeResp:
        def __init__(self, status: int, payload: dict | None = None, text: str = "") -> None:
            self.status_code = status
            self._payload = payload or {}
            self.text = text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=httpx.Request("POST", "https://example.com"), response=httpx.Response(self.status_code))

        def json(self) -> dict:
            return self._payload

    async def fake_post(self, url: str, json: dict | None = None, headers: dict | None = None, **kwargs):  # type: ignore[no-untyped-def]
        if "keenable.ai" in url:
            return FakeResp(429)
        if "tavily.com" in url:
            return FakeResp(
                200,
                {
                    "answer": "Tavily 摘要答案",
                    "results": [{"title": "Doc", "url": "https://example.org/doc", "content": "Clean snippet"}],
                },
            )
        if "exa.ai" in url:
            return FakeResp(
                200,
                {"results": [{"title": "Exa Paper", "url": "https://arxiv.org/abs/1", "highlights": ["Key highlight"]}]},
            )
        return FakeResp(404)

    async def fake_get(self, url: str, **kwargs):  # type: ignore[no-untyped-def]
        return FakeResp(200, text="<html><script>bad()</script><body><p>Hello   World</p></body></html>")

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    store = MemoryStore(tmp_path / "mem_search.db")
    ex = ToolExecutor(tmp_path, store, keenable_api_key="k_key", tavily_api_key="t_key")
    assert ex.configured_search_providers() == ["keenable", "tavily", "keenable_public", "duckduckgo"]

    # Keenable 429 -> auto-fallback to Tavily
    r1 = await ex.execute_step("web_search", '{"query": "LFM3"}')
    assert r1.ok is True
    b1 = json_mod.loads(r1.content)
    assert b1["provider"] == "tavily"
    assert b1["answer"] == "Tavily 摘要答案"
    assert b1["results"][0]["snippet"] == "Clean snippet"

    # Exa parsing highlights
    ex_exa = ToolExecutor(tmp_path, store, exa_api_key="e_key")
    r2 = await ex_exa.execute_step("web_search", '{"query": "JEPA"}')
    assert r2.ok is True
    b2 = json_mod.loads(r2.content)
    assert b2["provider"] == "exa"
    assert "Key highlight" in b2["results"][0]["snippet"]

    # SSRF protection blocks loopback
    r_ssrf = await ex.execute_step("fetch_webpage", '{"url": "http://127.0.0.1:9090/health"}')
    assert r_ssrf.ok is False

    # Valid public URL strips <script> tags
    r_ok = await ex.execute_step("fetch_webpage", '{"url": "https://example.org/page"}')
    assert r_ok.ok is True
    b_ok = json_mod.loads(r_ok.content)
    assert "Hello World" in b_ok["content"]
    assert "bad()" not in b_ok["content"]
    store.close()


def test_dance_triggers_keytar_sling_back(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    from iroha_daemon.main import create_app
    from iroha_daemon.config import Settings
    import httpx
    import iroha_daemon.main as main_mod

    cfg = Settings(audio_tmp_dir=tmp_path, memory_db_path=tmp_path / "mem.db")
    events: list[dict] = []

    class FakeMotion:
        is_available = True
        is_loaded = True
        model_version = "v4_multimodal"
        available_intents = ["dance_groove", "sling_keytar_back", "sling_keytar_front"]

        def read_live_obs(self, max_age_sec: float = 1.5):
            return None

        async def generate(self, intent: str, n_frames: int = 48, **_kw) -> dict:
            return {"type": "motion_clip", "intent": intent, "fps": 24.0, "frames": [{"b": []} for _ in range(n_frames)]}

        async def maybe_unload_idle(self) -> None:
            return None

    real_sleep = asyncio.sleep

    async def fast_sleep(_sec: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr(main_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(main_mod, "MotionEngine", lambda **_kw: FakeMotion())
    app2 = create_app(cfg)

    orig_broadcast = main_mod.WebSocketHub.broadcast

    async def cap_broadcast(self, payload: dict) -> None:
        events.append(payload)
        await orig_broadcast(self, payload)

    monkeypatch.setattr(main_mod.WebSocketHub, "broadcast", cap_broadcast)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://test") as client:
            await client.post("/keytar", json={"mode": "front"})
            events.clear()
            resp = await client.post("/motion/play", json={"intent": "dance_groove", "frames": 48})
            assert resp.status_code == 200
            assert resp.json()["intent"] == "dance_groove"

    asyncio.run(_run())
    assert not any(e.get("type") == "keytar_mode" for e in events)
    intents_sent = [e.get("intent") for e in events if e.get("type") == "motion_clip"]
    assert intents_sent[:2] == ["sling_keytar_back", "dance_groove"]


def test_read_live_obs_binary_packet_and_closed_loop_zref(tmp_path: Path) -> None:
    import asyncio
    import struct
    import time
    import numpy as np
    from iroha_daemon.config import Settings
    from iroha_daemon.motion import MotionEngine, OBS_MAGIC, OBS_PACKET_BYTES, read_live_obs

    shm_file = tmp_path / "iroha_v5_obs.bin"
    ts_ms = int(time.time() * 1000)
    tactile = np.zeros(16, dtype="<f4")
    tactile[0] = 0.62
    tactile[3] = 0.91
    bone_quats = np.zeros(88, dtype="<f4")
    bone_quats[3::4] = 1.0
    front_rgb = np.full(128 * 128 * 3, 200, dtype=np.uint8)
    side_rgb = np.full(128 * 128 * 3, 100, dtype=np.uint8)

    header = b"".join(
        [
            OBS_MAGIC,
            struct.pack("<IQQIIIII", 1, 77, ts_ms, 128, 128, 16, 88, 1),
        ]
    )
    pkt = header + tactile.tobytes() + bone_quats.tobytes() + front_rgb.tobytes() + side_rgb.tobytes()
    assert len(pkt) == OBS_PACKET_BYTES
    shm_file.write_bytes(pkt)

    obs = read_live_obs(shm_file, max_age_sec=5.0)
    assert obs is not None
    assert obs.seq == 77
    assert obs.keytar_mode == 1
    assert abs(obs.s - 0.62) < 1e-5
    assert obs.front_rgb.shape == (1, 3, 128, 128)
    assert abs(float(obs.front_rgb.mean()) - (200.0 / 255.0)) < 1e-3

    # Verify V5 MotionEngine closed-loop step with real V5 ONNX + live obs
    cfg = Settings()
    eng = MotionEngine(cfg.motion_runtime_dir, obs_shm_path=str(shm_file))
    if eng.model_version == "v5_closed_loop":
        obs.tactile[0] = 0.0
        assert eng._select_closed_loop_z_ref_idx("sling_keytar_back", obs, 0, 3) == 0
        eng._last_cl_zref = 0
        obs.tactile[0] = 0.35
        assert eng._select_closed_loop_z_ref_idx("sling_keytar_back", obs, 1, 3) == 1
        obs.tactile[0] = 0.62
        assert eng._select_closed_loop_z_ref_idx("sling_keytar_back", obs, 2, 3) == 2
        obs.tactile[0] = 0.95
        assert eng._select_closed_loop_z_ref_idx("sling_keytar_back", obs, 3, 3) == 3
        obs.tactile[0] = 0.62
        payload, meta = asyncio.run(eng.generate_closed_loop_step("sling_keytar_back", obs, step_idx=0, chunk_frames=16))
        assert payload is not None
        assert payload["closed_loop"] is True
        assert payload["model_version"] == "v5_closed_loop"
        assert len(payload["frames"]) == 16
        assert abs(float(meta["obs_s"]) - 0.62) < 1e-5
        assert meta["aux_geo_s"] is not None


def test_motion_planner_templates_and_sequence_endpoints(tmp_path: Path, monkeypatch) -> None:
    import math
    from iroha_daemon.motion_planner import TEMPLATES, build_template_clip

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    for tpl in TEMPLATES:
        clip = build_template_clip(tpl["id"], layer_mask="upper", transition_sec=0.42, speed=1.1, foot_lock=True)
        assert clip["intent"] == tpl["id"]
        assert clip["layer_mask"] == "upper"
        assert len(clip["frames"]) >= 16
        for fr in clip["frames"]:
            for q in fr["bones"].values():
                norm = math.sqrt(sum(c * c for c in q))
                assert abs(norm - 1.0) < 1e-4

    app = create_app(
        Settings(
            audio_tmp_dir=tmp_path / "audio",
            memory_db_path=tmp_path / "mem_planner.db",
            tts_backend="espeak-ng",
        )
    )
    with TestClient(app) as client:
        r_tpl = client.get("/api/studio/planner/templates")
        assert r_tpl.status_code == 200
        body = r_tpl.json()
        assert len(body["templates"]) == 8
        assert len(body["presets"]) == 3

        r_prev = client.post(
            "/api/studio/planner/preview",
            json={"source": "template", "id": "gentle_greet", "layer_mask": "upper", "transition_sec": 0.45},
        )
        assert r_prev.status_code == 200
        assert r_prev.json()["ok"] is True

        r_seq = client.post(
            "/api/studio/planner/sequence/play",
            json={
                "steps": [
                    {"source": "template", "id": "curious_tilt", "layer_mask": "upper"},
                    {"source": "template", "id": "warm_nod", "layer_mask": "head"},
                ],
                "loop": False,
            },
        )
        assert r_seq.status_code == 200
        assert r_seq.json()["playing"] is True

        r_stop = client.post("/api/studio/planner/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["playing"] is False


def test_hymotion_dataset_panel_helpers_and_endpoints(tmp_path: Path, monkeypatch) -> None:
    from iroha_daemon.studio import TrainingJobManager, translate_zh_motion_prompt

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    en_wave = translate_zh_motion_prompt("微笑着轻轻向镜头挥挥右手，微微歪头")
    assert "young woman" in en_wave.lower() and "wave" in en_wave.lower()
    assert translate_zh_motion_prompt("A young woman nods warmly.") == "A young woman nods warmly."

    jm = TrainingJobManager(Path("/home/lin/data/workspace/Monorepo"))
    title, cmd, cwd = jm._build_command(
        "hymotion_gen",
        {"prompts_json": "scripts/hymotion_prompts.json", "only_ids": "custom_1", "num_seeds": 2, "cfg_scale": 5.0},
        pack_mgr=None,  # type: ignore[arg-type]
    )
    assert "HY-Motion" in title
    assert "--only-ids" in cmd and "custom_1" in cmd
    assert cwd.name == "motion-jepa"

    app = create_app(
        Settings(
            audio_tmp_dir=tmp_path / "audio",
            memory_db_path=tmp_path / "mem_ds.db",
            tts_backend="espeak-ng",
        )
    )
    with TestClient(app) as client:
        st_r = client.get("/api/studio/jepa/dataset/status")
        assert st_r.status_code == 200
        st_body = st_r.json()
        assert st_body["ready"] is True
        assert st_body["total"] >= 6

        first_id = st_body["samples"][0]["id"]
        prev_r = client.post("/api/studio/jepa/dataset/preview", json={"clip_id": first_id})
        assert prev_r.status_code == 200
        assert prev_r.json()["ok"] is True








