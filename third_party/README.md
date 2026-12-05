# Third-Party Dependencies & Layering

This directory holds optional source-level reference repositories.

- **Godot Addons (`avatar-godot/addons/`)**:
  - `AzPepoze/godot-vrm` (VRM Importer & MToon Shader, prebuilt GDExtension `.so`).
- **Reference Repositories (`third_party/`, git-ignored)**:
  - `cookbook` (`Liquid4All/cookbook`): LFM3-VL 2D grounding prompt templates and coordinate parsing references.
- **System Packages (`pacman` / `yay`, NOT in `third_party/`)**:
  - `llama-cpp` + `ggml-cuda` (or `llama.cpp-cuda-bin`), `godot` (`godot4`), `grim`, `lswt`, `dotool` / `ydotool`, `tmux`.
- **Managed Runtimes (`uv` / `npx`)**:
  - `@modelcontextprotocol/server-filesystem` via `npx`, Python `mcp` SDK & FastAPI daemon via `uv`.
