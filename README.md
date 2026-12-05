# Iroha Desk — Arch Linux Local LFM3 & 3D Desktop Avatar

Monorepo orchestrating **Sakayori Iroha (酒寄彩叶)** — a lightweight local 3D VRM desktop companion with LFM3-VL-2B persona chat, CPU-only Graceful Motion-JEPA V3 + BEAT2 facial expressions, real-time XPBD soft-cloth sleeves, and CPU Piper/Kokoro TTS + Faster-Whisper STT.

## Modular Repositories (Split Public Mirrors)
- **[HX-Lin/iroha-desk](https://github.com/HX-Lin/iroha-desk)**: Main orchestrator (`daemon/`, `mcp-servers/`, `scripts/`, `configs/`).
- **[HX-Lin/iroha-motion-jepa](https://github.com/HX-Lin/iroha-motion-jepa)**: Graceful Motion-JEPA V3 + BEAT2 Facial Expression Head (training, ONNX export, pure-CPU runtime engine).
- **[HX-Lin/iroha-avatar-godot](https://github.com/HX-Lin/iroha-avatar-godot)**: Godot 4.7 transparent Wayland VRM companion, `ClothXPBD` soft-cloth sleeves, keytar OBB/IK avoidance + `front`/`back`/`hidden` mount toggle (`G` key / `POST /keytar`), and `optimize_vrm_cloth.py`.
- **[HX-Lin/iroha-voice](https://github.com/HX-Lin/iroha-voice)**: Standalone CPU TTS (Piper Plus / Kokoro ONNX + Japanese G2P) and Faster-Whisper STT library.

## Quickstart (One Command, Only 2 Ports: `8081` & `9090`)
1. **Install user-space `llama-server` (no `sudo`)**:
   ```bash
   ./scripts/install-arch-deps.sh
   ```
2. **Optimize VRM soft-cloth (`iroha.vrm` -> `iroha_softcloth.vrm`, optional)**:
   ```bash
   python3 avatar-godot/tools/optimize_vrm_cloth.py
   ```
3. **Start everything (`llama-server :8081` + `daemon :9090` + `Godot 4`)**:
   ```bash
   ./scripts/iroha.sh start          # default Japanese speech (--lang zh for Chinese)
   ./scripts/iroha.sh test ja        # test Japanese speech + lip-sync
   ./scripts/iroha.sh status         # view RAM & health
   ./scripts/iroha.sh stop           # stop all
   ```
4. **Keytar mount mode**: Press `G` in the avatar window or call:
   ```bash
   curl -X POST http://127.0.0.1:9090/keytar -H 'Content-Type: application/json' -d '{"mode":"back"}'
   ```
