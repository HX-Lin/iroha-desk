# Iroha Desk — Arch Linux Local LFM3 & 3D Desktop Avatar

Monorepo implementing the engineering plan in [Arch Linux 本地 LFM3 与彩叶 3D 桌面数字人实施任务文档.md](docs/Arch%20Linux%20本地%20LFM3%20与彩叶%203D%20桌面数字人实施任务文档.md).

## Structure
- `avatar-godot/`: Godot 4.7 Mobile Vulkan transparent Wayland window + `AzPepoze/godot-vrm` (`vrm` + `mtoon`) + 3-state machine (`FULL` / `DOCKED` / `SPEAKING` + `SLEEP`) + spectrum lip-sync + mouse passthrough.
- `daemon/`: Unified Python FastAPI steward (`127.0.0.1:9090` HTTP + `/ws`) with LFM3 bilingual (`ja`/`zh`) persona rewriter, built-in CPU INT8 Kokoro ONNX TTS (auto-unloads when idle), and native Wayland `ext_foreign_toplevel_list_v1` window watcher.
- `mcp-servers/`: Custom stdio MCP servers (`agent_state_mcp`, `avatar_notify_mcp`, `tmux_runner_mcp`, `desktop_click_mcp` with native Wayland virtual pointer + safety guardrails).
- `tts/`: Optional standalone GPT-SoVITS ONNX voice cloning studio (`prepare_iroha_refs.py` + `convert_to_onnx.py`).
- `scripts/`: Single-command orchestrator (`iroha.sh`), user-space CUDA `llama.cpp` installer, and emergency-stop/hibernate utilities.
- `configs/`: Ready-to-use MCP, Pi provider, and Denial compositor setup templates.

## Quickstart (One Command, Only 2 Ports: `8081` & `9090`)
1. **Install user-space `llama-server` (no `sudo`)**:
   ```bash
   ./scripts/install-arch-deps.sh
   ```
2. **Start everything (`llama-server :8081` + `daemon+Kokoro TTS :9090` + `Godot 4`)**:
   ```bash
   ./scripts/iroha.sh start          # default Japanese speech (--lang zh for Chinese)
   ./scripts/iroha.sh test ja        # test Japanese speech + lip-sync
   ./scripts/iroha.sh test zh        # test Chinese speech + lip-sync
   ./scripts/iroha.sh status         # view RAM & health
   ./scripts/iroha.sh stop           # stop all
   ```
