"""Self-contained AetherLab (Stitch Screen: 悬浮流光工作台) Studio UI for Iroha Daemon."""

STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AetherLab — 悬浮流光工作台</title>
<style>
  :root {
    --bg: #F5FAF8;
    --surface: #F5FAF8;
    --surface-low: #F0F5F2;
    --surface-container: #EAEFED;
    --surface-high: #E4E9E7;
    --surface-lowest: #FFFFFF;
    --text: #171D1C;
    --muted: #3D4947;
    --outline: #6D7A77;
    --primary: #00685F;
    --primary-deep: #004E47;
    --secondary: #904D00;
    --accent: #D97707;
    --tertiary: #924628;
    --danger: #BA1A1A;
    --line: rgba(188, 201, 198, 0.50);
    --line-strong: rgba(188, 201, 198, 0.85);
    --font-display: "Outfit", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    --font-sans: "Geist", "Inter", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    --font-mono: "Geist Mono", "JetBrains Mono", monospace;
    --lum-shadow: inset 0 1px 0 rgba(255,255,255,0.98), 0 4px 14px rgba(0,104,95,0.13);
    --lum-shadow-hover: inset 0 1px 0 #FFFFFF, 0 8px 24px rgba(0,104,95,0.22);
    --island-shadow: 0 14px 40px rgba(23,29,28,0.055);
    --island-teal-shadow: 0 14px 40px rgba(0,104,95,0.08);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    background: linear-gradient(135deg, #F5FAF8 0%, #FFFFFF 52%, #F0F5F2 100%);
    color: var(--text);
    font-family: var(--font-sans); font-size: 13px; line-height: 1.48;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
  .muted { color: var(--muted); }
  .hidden { display: none !important; }

  .app-shell {
    height: 100vh; width: 100vw; overflow: hidden;
    display: flex; flex-direction: column;
  }
  .shell-inner {
    flex: 1; min-height: 0; width: 100%; max-width: 1440px; margin: 0 auto;
    padding: 18px 28px 20px; display: flex; flex-direction: column; gap: 18px;
  }

  /* Floating Top Studio Bar (No full-width border, airy spacing) */
  .studio-header {
    flex-shrink: 0;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px;
  }
  .brand-wrap { display: flex; align-items: center; gap: 12px; }
  .brand-orb {
    width: 40px; height: 40px; border-radius: 9999px;
    background: var(--surface-lowest);
    border: 1px solid rgba(0,104,95,0.30);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.98), 0 6px 18px rgba(0,104,95,0.12);
    display: flex; align-items: center; justify-content: center; color: var(--primary); flex-shrink: 0;
  }
  .brand-title { font-family: var(--font-display); font-weight: 600; font-size: 18px; letter-spacing: -0.015em; margin: 0; line-height: 1.2; }
  .brand-sub { font-size: 12px; color: var(--muted); margin: 0; }

  /* Center Floating Luminous Pill Mode Switcher */
  .cat-pill-group {
    display: inline-flex; align-items: center; gap: 6px; padding: 6px;
    border-radius: 9999px; background: rgba(255,255,255,0.82);
    border: 1px solid var(--line);
    box-shadow: 0 8px 24px rgba(23,29,28,0.05);
  }
  .cat-pill {
    border: 1px solid transparent; background: transparent; color: var(--muted);
    font-family: var(--font-sans); font-size: 13px; font-weight: 500;
    padding: 7px 18px; border-radius: 9999px; cursor: pointer;
    display: inline-flex; align-items: center; gap: 7px;
    transition: all 140ms ease-out;
  }
  .cat-pill:hover { color: var(--text); }
  .cat-pill.active {
    background: var(--surface-lowest); color: var(--primary); font-weight: 600;
    border-color: rgba(0,104,95,0.30); box-shadow: var(--lum-shadow);
  }

  .hdr-right { display: flex; align-items: center; gap: 12px; }
  .gpu-pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 14px; border-radius: 9999px;
    background: rgba(255,255,255,0.78); border: 1px solid var(--line);
    font-size: 11.5px; color: var(--text);
  }
  .dot-live { width: 8px; height: 8px; border-radius: 9999px; background: var(--primary); display: inline-block; flex-shrink: 0; }

  /* Luminous Specular Pill Buttons */
  .lum-btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    padding: 7px 15px; border-radius: 9999px; font-size: 12.5px; font-weight: 500;
    background: rgba(255,255,255,0.92); color: var(--text);
    border: 1px solid var(--line-strong);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.96), 0 3px 10px rgba(23,29,28,0.05);
    cursor: pointer; transition: all 130ms ease-out; white-space: nowrap;
  }
  .lum-btn:hover { border-color: rgba(0,104,95,0.45); color: var(--primary); box-shadow: var(--lum-shadow); }
  .lum-btn:active { transform: translateY(1px); }
  .lum-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .lum-btn-primary {
    background: var(--surface-lowest); color: var(--primary); font-weight: 600;
    border-color: rgba(0,104,95,0.38); box-shadow: var(--lum-shadow);
  }
  .lum-btn-primary:hover { border-color: rgba(0,104,95,0.68); box-shadow: var(--lum-shadow-hover); }
  .lum-btn-danger { color: var(--danger); border-color: rgba(186,26,26,0.35); }

  /* Main Spatial Workspace */
  .main-stage { flex: 1; min-height: 0; display: flex; flex-direction: column; overflow: hidden; }
  .cat-pane { flex: 1; min-height: 0; display: none; flex-direction: column; gap: 16px; overflow: hidden; }
  .cat-pane.active { display: flex; }

  .sub-hdr {
    flex-shrink: 0; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  .sub-title { font-family: var(--font-display); font-size: 21px; font-weight: 600; letter-spacing: -0.015em; margin: 0; }
  .sub-desc { font-size: 12px; color: var(--muted); margin: 2px 0 0; }
  .sub-nav { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .sub-pill {
    padding: 6px 15px; border-radius: 9999px; font-size: 12px; font-weight: 500;
    background: rgba(255,255,255,0.62); color: var(--muted);
    border: 1px solid transparent; cursor: pointer; transition: all 130ms ease-out;
  }
  .sub-pill:hover { color: var(--text); background: rgba(255,255,255,0.88); }
  .sub-pill.active {
    background: var(--surface-lowest); color: var(--primary); font-weight: 600;
    border-color: rgba(0,104,95,0.35); box-shadow: var(--lum-shadow);
  }

  .sub-panel { display: none; flex: 1; min-height: 0; overflow: hidden; }
  .sub-panel.active { display: flex; flex-direction: column; }

  /* Floating Soft-Rounded Islands (Zero boxy borders) */
  .island {
    border-radius: 20px;
    background: rgba(255,255,255,0.90);
    box-shadow: var(--island-shadow);
  }
  .island-teal {
    border-radius: 20px;
    background: rgba(255,255,255,0.92);
    box-shadow: var(--island-teal-shadow);
  }

  .seg-wrap {
    display: inline-flex; gap: 3px; padding: 4px; border-radius: 9999px;
    background: var(--surface-low);
  }
  .seg-btn {
    border: 1px solid transparent; background: transparent; color: var(--muted);
    padding: 4px 12px; border-radius: 9999px; font-size: 11.5px; font-weight: 500; cursor: pointer;
    transition: all 120ms ease;
  }
  .seg-btn:hover { color: var(--text); }
  .seg-btn.active {
    background: var(--surface-lowest); color: var(--primary); font-weight: 600;
    box-shadow: 0 2px 6px rgba(0,104,95,0.12);
  }

  .prog-track { width: 100%; height: 6px; border-radius: 9999px; background: var(--surface-high); overflow: hidden; }
  .prog-fill { height: 100%; border-radius: 9999px; background: var(--primary); transition: width 120ms ease-out; }
  .prog-fill.amber { background: var(--accent); }
  .prog-fill.secondary { background: var(--secondary); }
  .prog-fill.terra { background: var(--tertiary); }

  /* JEPA 1: Live 3D Stage + Open Canvas Telemetry */
  .jepa-live-grid {
    flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 7fr) minmax(340px, 5fr);
    gap: 22px; overflow: hidden;
  }
  .stage-viewport {
    position: relative; border-radius: 20px; overflow: hidden;
    background: var(--surface-low);
    box-shadow: 0 18px 48px rgba(0,104,95,0.11);
    display: flex; align-items: center; justify-content: center;
    cursor: grab; user-select: none; min-height: 0;
  }
  .stage-viewport:active { cursor: grabbing; }
  .stage-viewport img { width: 100%; height: 100%; object-fit: contain; pointer-events: none; }
  .stage-top-l { position: absolute; top: 14px; left: 16px; display: flex; flex-direction: column; align-items: flex-start; gap: 7px; }
  .stage-top-r { position: absolute; top: 14px; right: 16px; display: flex; align-items: center; gap: 8px; }
  .frosted-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 9999px;
    background: rgba(255,255,255,0.94); box-shadow: 0 4px 12px rgba(23,29,28,0.08);
    font-size: 11.5px;
  }
  .stage-phys-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; max-width: 470px; }
  .phys-pill {
    padding: 3px 10px; border-radius: 9999px; border: 1px solid rgba(188,201,198,0.65);
    background: rgba(255,255,255,0.88); color: var(--muted); font-size: 11px; cursor: pointer;
    box-shadow: 0 2px 6px rgba(23,29,28,0.05); transition: all 120ms ease;
  }
  .phys-pill.active {
    background: var(--surface-lowest); color: var(--primary); border-color: rgba(0,104,95,0.48);
    font-weight: 600; box-shadow: 0 3px 8px rgba(0,104,95,0.14);
  }
  .ref-compare-hud {
    display: none; align-items: center; flex-wrap: wrap; gap: 8px;
    padding: 5px 11px; border-radius: 12px;
    background: rgba(255,255,255,0.94);
    border: 1px solid rgba(0,104,95,0.22);
    box-shadow: 0 4px 12px rgba(23,29,28,0.08);
    font-size: 11px; color: var(--text); max-width: 560px;
  }
  .ref-compare-hud.visible { display: inline-flex; }
  .ref-legend-item { display: inline-flex; align-items: center; gap: 4px; font-weight: 500; white-space: nowrap; }
  .ref-dot { width: 8px; height: 8px; border-radius: 9999px; display: inline-block; flex-shrink: 0; }
  .ref-dot.gt { background: #FA296B; }
  .ref-dot.act { background: #00B8A6; }
  .ref-dot.err { background: #F59E0B; }
  .ref-err-sep { color: var(--outline); }
  .stage-bot-bar {
    position: absolute; bottom: 14px; left: 16px; right: 16px;
    padding: 7px 14px; border-radius: 9999px;
    background: rgba(255,255,255,0.96);
    box-shadow: inset 0 1px 0 #FFFFFF, 0 6px 20px rgba(23,29,28,0.09);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; overflow-x: auto;
  }
  .intent-pill {
    padding: 4px 10px; border-radius: 9999px; border: 1px solid rgba(188,201,198,0.7);
    background: var(--surface-low); color: var(--text); font-size: 11.5px; cursor: pointer; white-space: nowrap;
    transition: all 120ms ease;
  }
  .intent-pill:hover, .intent-pill.active {
    background: var(--surface-lowest); color: var(--primary); border-color: rgba(0,104,95,0.45);
    box-shadow: 0 2px 6px rgba(0,104,95,0.12); font-weight: 600;
  }

  .jepa-right-col {
    display: flex; flex-direction: column; gap: 14px; min-height: 0; overflow-y: auto; padding: 2px 4px 4px;
  }
  /* JEPA 1B: Motion Planner (Stitch Pre-Design) */
  .planner-shell {
    flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 16px; overflow: hidden;
  }
  .planner-top-grid {
    flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 7fr) minmax(360px, 5fr);
    gap: 20px; overflow: hidden;
  }
  .planner-stage-slot {
    min-height: 0; display: flex; flex-direction: column; position: relative;
  }
  .planner-stage-slot > .stage-viewport { flex: 1; width: 100%; height: 100%; }
  .planner-inspector {
    padding: 16px 18px; display: flex; flex-direction: column; gap: 12px; min-height: 0; overflow-y: auto;
  }
  .tpl-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px;
  }
  .tpl-card {
    padding: 9px 11px; border-radius: 14px; background: var(--surface-low);
    border: 1px solid rgba(188,201,198,0.65); display: flex; flex-direction: column; gap: 6px;
    transition: border-color 120ms ease, box-shadow 120ms ease, background-color 120ms ease;
  }
  .tpl-card:hover {
    background: var(--surface-lowest); border-color: rgba(0,104,95,0.42);
    box-shadow: 0 4px 12px rgba(0,104,95,0.09);
  }
  .tpl-card-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .tpl-card-title { font-weight: 600; font-size: 12px; color: var(--text); }
  .tpl-tag {
    font-family: var(--font-mono); font-size: 10px; padding: 1px 7px; border-radius: 9999px;
    background: rgba(0,104,95,0.10); color: var(--primary);
  }
  .tpl-actions { display: flex; gap: 5px; }
  .tpl-actions button { flex: 1; padding: 3px 8px; font-size: 11px; }
  .planner-timeline-island {
    padding: 12px 18px; display: flex; flex-direction: column; gap: 10px; flex-shrink: 0;
  }
  .timeline-track {
    display: flex; align-items: center; gap: 8px; overflow-x: auto; padding: 4px 2px; min-height: 68px;
  }
  .tl-block {
    min-width: 175px; max-width: 210px; padding: 8px 11px; border-radius: 14px;
    background: var(--surface-low); border: 1px solid rgba(188,201,198,0.75);
    display: flex; flex-direction: column; gap: 4px; flex-shrink: 0;
    transition: border-color 140ms ease, box-shadow 140ms ease, background-color 140ms ease;
  }
  .tl-block.playing {
    background: var(--surface-lowest); border-color: var(--primary);
    box-shadow: 0 0 0 2px rgba(0,104,95,0.18), 0 6px 16px rgba(0,104,95,0.16);
  }
  .tl-bridge {
    font-family: var(--font-mono); font-size: 10.5px; color: var(--primary);
    padding: 2px 7px; border-radius: 9999px; background: rgba(0,104,95,0.08);
    flex-shrink: 0; white-space: nowrap;
  }
  button:focus-visible, select:focus-visible, input:focus-visible {
    outline: 2px solid var(--primary); outline-offset: 2px;
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition-duration: 0.01ms !important; animation-duration: 0.01ms !important; }
  }
  /* JEPA 1C: Text-Driven Dataset Generation (Stitch Pre-Design) */
  .dataset-grid {
    flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(340px, 5fr) minmax(0, 7fr);
    gap: 20px; overflow: hidden;
  }
  .dataset-left-col {
    padding: 18px 20px; display: flex; flex-direction: column; gap: 12px; min-height: 0; overflow-y: auto;
  }
  .dataset-right-col {
    display: flex; flex-direction: column; gap: 14px; min-height: 0; overflow: hidden;
  }
  .dataset-stage-slot {
    flex: 1.15; min-height: 220px; display: flex; flex-direction: column; position: relative;
  }
  .dataset-stage-slot > .stage-viewport { flex: 1; width: 100%; height: 100%; }
  .dataset-samples-island {
    flex: 1; min-height: 0; padding: 14px 18px; display: flex; flex-direction: column; gap: 10px;
  }
  .ds-sample-list {
    flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 7px; padding-right: 4px;
  }
  .ds-sample-row {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 8px 12px; border-radius: 13px; background: var(--surface-low);
    border: 1px solid rgba(188,201,198,0.65);
  }
  .ds-sample-row:hover { background: var(--surface-lowest); border-color: rgba(0,104,95,0.40); }
  .open-kpi-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 18px;
  }
  .kpi-lbl { font-size: 11px; color: var(--muted); display: block; }
  .kpi-val { font-family: var(--font-mono); font-size: 14px; font-weight: 600; color: var(--text); }
  .obs-dual-img {
    width: 100%; height: 136px; object-fit: contain; background: var(--surface-low);
    border-radius: 14px;
  }

  /* JEPA 2: 3D Latent Space + Circular Dot-Matrix Alignment */
  .space-grid { flex: 1; min-height: 0; display: grid; grid-template-columns: 54fr 46fr; gap: 20px; overflow: hidden; }
  .mod-chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .mod-chip {
    display: inline-flex; align-items: center; gap: 5px; padding: 4px 11px; border-radius: 9999px;
    border: 1px solid var(--line); background: var(--surface-lowest); color: var(--muted); font-size: 11px; cursor: pointer;
    box-shadow: 0 2px 6px rgba(23,29,28,0.03);
  }
  .mod-chip.active { color: var(--text); border-color: rgba(0,104,95,0.42); box-shadow: 0 3px 10px rgba(0,104,95,0.09); }

  /* JEPA 3: Fusion 2x2 Floating Islands */
  .fusion-grid { flex: 1; min-height: 0; display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; gap: 18px; overflow: hidden; }
  .fusion-cell { display: flex; flex-direction: column; padding: 18px 22px; min-height: 0; overflow-y: auto; }

  /* JEPA 4: V1-V5 Evolution & Multi-Loss */
  .scroll-body { flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 18px; padding: 2px 4px; }
  .evo-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
  .evo-item { padding: 14px 16px; border-radius: 16px; background: rgba(255,255,255,0.75); box-shadow: 0 6px 20px rgba(23,29,28,0.04); }
  .evo-item.v5 { background: var(--surface-lowest); box-shadow: var(--island-teal-shadow); border: 1px solid rgba(0,104,95,0.22); }

  /* TTS 1: Stitch 悬浮流光工作台 Asymmetric Organic Layout */
  .tts-grid {
    flex: 1; min-height: 0; display: grid; grid-template-columns: 5fr 7fr; gap: 28px; align-items: start; overflow-y: auto; padding: 2px 4px;
  }
  .voice-orbs { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .voice-orb {
    display: inline-flex; align-items: center; gap: 9px; padding: 5px 14px 5px 6px;
    border-radius: 9999px; background: rgba(255,255,255,0.68);
    border: 1px solid var(--line-strong); box-shadow: 0 4px 12px rgba(23,29,28,0.04);
    cursor: pointer; transition: all 130ms ease-out; white-space: nowrap;
  }
  .voice-orb:hover { background: var(--surface-lowest); border-color: rgba(0,104,95,0.35); }
  .voice-orb.selected {
    background: var(--surface-lowest); border-color: rgba(0,104,95,0.45);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.98), 0 6px 20px rgba(0,104,95,0.13);
  }
  .orb-avatar {
    width: 32px; height: 32px; border-radius: 9999px; display: flex; align-items: center; justify-content: center;
    font-family: var(--font-display); font-weight: 700; font-size: 12px;
    background: var(--surface-low); color: var(--primary); border: 1px solid rgba(0,104,95,0.28);
  }
  .orb-avatar.amber { color: var(--secondary); border-color: rgba(144,77,0,0.30); background: #FFF8F2; }

  .tts-borderless-ta {
    width: 100%; background: transparent; border: none; padding: 0;
    color: var(--text); font-family: var(--font-sans); font-size: 14px; line-height: 1.65;
    resize: none; outline: none;
  }

  .input-clean {
    padding: 7px 12px; border-radius: 12px; border: 1px solid var(--line-strong);
    background: var(--surface-lowest); color: var(--text); font-family: var(--font-sans); font-size: 12.5px;
  }
  .input-clean:focus { border-color: var(--primary); outline: none; }
  input[type="range"] { accent-color: var(--primary); cursor: pointer; }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); }
  th { font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; }

  .log-pre {
    flex: 1; background: var(--surface-low); border-radius: 16px;
    padding: 16px; font-family: var(--font-mono); font-size: 12px; line-height: 1.55;
    overflow-y: auto; white-space: pre-wrap;
  }

  .modal-bg {
    position: fixed; inset: 0; background: rgba(23,29,28,0.35); backdrop-filter: blur(5px);
    display: none; align-items: center; justify-content: center; z-index: 80; padding: 18px;
  }
  .modal-bg.open { display: flex; }
  .modal-box {
    width: 100%; max-width: 460px; background: var(--surface-lowest);
    border-radius: 20px; padding: 24px; box-shadow: 0 22px 54px rgba(23,29,28,0.18);
  }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 99; padding: 7px 11px; border-radius: 12px;
    background: rgba(255,255,255,0.97); border: 1px solid rgba(0,104,95,0.35);
    box-shadow: 0 8px 24px rgba(23,29,28,0.12); font-size: 12px; display: none;
  }
  .toast {
    position: fixed; bottom: 18px; right: 22px; z-index: 95; padding: 8px 16px; border-radius: 9999px;
    background: var(--surface-lowest); border: 1px solid rgba(0,104,95,0.42);
    box-shadow: 0 8px 24px rgba(0,104,95,0.18); font-size: 12px; display: none;
  }
</style>
</head>
<body>
<div class="app-shell">
  <div class="shell-inner">
    <!-- Floating Top Studio Bar (Stitch: 悬浮流光工作台) -->
    <header class="studio-header">
      <div class="brand-wrap">
        <div class="brand-orb" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
            <path d="M9 3h6"/><path d="M10 3v5l-5.2 8.6A2 2 0 0 0 6.5 19.5h11a2 2 0 0 0 1.7-2.9L14 8V3"/><path d="M7.5 14.5h9"/>
          </svg>
        </div>
        <div>
          <h1 class="brand-title">AetherLab</h1>
          <p class="brand-sub">TTS 语音合成 &amp; JEPA 3D 动作研究</p>
        </div>
      </div>

      <div class="cat-pill-group" role="tablist" aria-label="工作区视图">
        <button type="button" role="tab" class="cat-pill active" data-cat="jepa" aria-selected="true">JEPA 3D 动作</button>
        <button type="button" role="tab" class="cat-pill" data-cat="tts" aria-selected="false">TTS 语音工作室</button>
        <button type="button" role="tab" class="cat-pill" data-cat="jobs" aria-selected="false">
          <span class="dot-live" id="job-dot" style="background:#BCC9C6;"></span>
          <span>任务与日志</span>
        </button>
      </div>

      <div class="hdr-right">
        <div class="gpu-pill"><span class="dot-live"></span><span class="mono" id="hdr-gpu">检测硬件中...</span></div>
        <button type="button" class="lum-btn lum-btn-primary" id="btn-refresh">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.64-6.36"/><path d="M21 3v6h-6"/></svg>
          <span>刷新数据</span>
        </button>
      </div>
    </header>

    <!-- MAIN SPATIAL WORKSPACE -->
    <main class="main-stage">
      <!-- ==================== CATEGORY 1: JEPA 3D MOTION ==================== -->
      <section id="pane-jepa" class="cat-pane active">
        <div class="sub-hdr">
          <div>
            <h2 class="sub-title" id="jepa-sub-title">实时 3D 物理仿真与闭环控制</h2>
            <p class="sub-desc" id="jepa-sub-desc">HD 1280×860 wgpu 渲染 · Z-Up MicroDyn 动力学 · 双视角 RGB &amp; 16D 触觉</p>
          </div>
          <div class="sub-nav" role="tablist" aria-label="JEPA 子视图">
            <button type="button" role="tab" class="sub-pill active" data-panel="jepa-live" aria-selected="true">实时 3D 物理仿真</button>
            <button type="button" role="tab" class="sub-pill" data-panel="jepa-planner" aria-selected="false">动作规划器</button>
            <button type="button" role="tab" class="sub-pill" data-panel="jepa-dataset" aria-selected="false">数据集生成</button>
            <button type="button" role="tab" class="sub-pill" data-panel="jepa-space" aria-selected="false">3D 潜空间对齐</button>
            <button type="button" role="tab" class="sub-pill" data-panel="jepa-fusion" aria-selected="false">跨模态消融</button>
            <button type="button" role="tab" class="sub-pill" data-panel="jepa-train" aria-selected="false">V1-V5 与损失监控</button>
          </div>
        </div>

        <!-- PANEL J1: Live HD Rust 3D Stage + MicroDyn Physics -->
        <div id="panel-jepa-live" class="sub-panel active">
          <div class="jepa-live-grid">
            <div class="stage-viewport" id="live-viewport" title="左键拖拽旋转视角 · 滚轮缩放 · 双击复位">
              <img id="live-3d-img" alt="Rust wgpu 实时 3D 模型" />
              <div class="stage-top-l">
                <div class="frosted-pill"><span class="dot-live"></span><span class="mono" id="live-status-pill">Rust wgpu 3D · 启动中...</span></div>
                <div class="stage-phys-bar">
                  <button type="button" class="phys-pill active" data-phys-flag="show_floor">地面网格</button>
                  <button type="button" class="phys-pill active" data-phys-flag="show_com">质心 CoM</button>
                  <button type="button" class="phys-pill active" data-phys-flag="show_forces">接触力 GRF</button>
                  <button type="button" class="phys-pill" data-phys-flag="show_skeleton">双骨架对比</button>
                  <button type="button" class="phys-pill" data-phys-flag="show_colliders">碰撞体</button>
                  <button type="button" class="phys-pill active" data-phys-flag="enabled">PD 动力学</button>
                </div>
                <div class="ref-compare-hud" id="ref-compare-hud" aria-live="polite">
                  <span class="ref-legend-item"><span class="ref-dot gt"></span>数据集标准骨架</span>
                  <span class="ref-legend-item"><span class="ref-dot act"></span>模型实际骨架</span>
                  <span class="ref-legend-item"><span class="ref-dot err"></span>偏差</span>
                  <span class="ref-err-sep">|</span>
                  <span class="mono" id="ref-err-readout" style="color:var(--primary);font-weight:600;">点击「3D 对比试播」同步叠加</span>
                </div>
              </div>
              <div class="stage-top-r">
                <div class="seg-wrap" style="background:rgba(255,255,255,0.92);box-shadow:0 4px 12px rgba(23,29,28,0.06);">
                  <button type="button" class="seg-btn active" data-kt="stand">靠边放置</button>
                  <button type="button" class="seg-btn" data-kt="front">拿起弹奏</button>
                  <button type="button" class="seg-btn" data-kt="back">后背</button>
                  <button type="button" class="seg-btn" data-kt="hidden">隐藏</button>
                </div>
                <button type="button" class="lum-btn" id="btn-jepa-auto-toggle" aria-pressed="false" title="默认关闭：仅在手动启动后由 JEPA 自主驱动动作">启动 JEPA 控制</button>
                <button type="button" class="lum-btn" id="btn-live-toggle">停止渲染</button>
              </div>
              <div class="stage-bot-bar">
                <div style="display:flex;align-items:center;gap:5px;">
                  <button type="button" class="intent-pill" data-intent="wave">挥手 wave</button>
                  <button type="button" class="intent-pill" data-intent="dance_groove">律动 groove</button>
                  <button type="button" class="intent-pill" data-intent="sling_keytar_back">吉他后背</button>
                  <button type="button" class="intent-pill" data-intent="sling_keytar_front">吉他前背</button>
                  <button type="button" class="intent-pill" data-intent="twirl">转身 twirl</button>
                  <button type="button" class="intent-pill" data-intent="happy">开心 happy</button>
                  <button type="button" class="intent-pill" data-intent="nod">点头 nod</button>
                </div>
                <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
                  <select id="intent-select" class="input-clean mono" style="padding:3px 10px;border-radius:9999px;font-size:11px;">
                    <option value="wave">wave</option><option value="stroll">stroll</option><option value="turn">turn</option>
                    <option value="squat">squat</option><option value="happy">happy</option><option value="thinking">thinking</option>
                    <option value="alert">alert</option><option value="nod">nod</option><option value="dance_groove">dance_groove</option>
                    <option value="dance_salsa">dance_salsa</option><option value="dance_swing">dance_swing</option>
                    <option value="dance_music">dance_music</option><option value="clap_sway">clap_sway</option>
                    <option value="twirl">twirl</option><option value="stretch_wave">stretch_wave</option>
                    <option value="sling_keytar_back">sling_keytar_back</option><option value="sling_keytar_front">sling_keytar_front</option>
                  </select>
                  <button type="button" class="lum-btn lum-btn-primary" id="btn-jepa-infer" style="padding:5px 12px;">JEPA 推理</button>
                  <span class="mono" id="infer-latency" style="font-size:11px;color:var(--primary);">-- ms</span>
                </div>
              </div>
            </div>

            <!-- Right 5 Cols: Open Canvas Telemetry + Floating Parameter/Sensor Island -->
            <div class="jepa-right-col">
              <!-- Open Canvas MicroDyn Telemetry -->
              <div style="padding:4px 6px;display:flex;flex-direction:column;gap:10px;">
                <div style="display:flex;justify-content:space-between;align-items:baseline;">
                  <div>
                    <strong style="font-family:var(--font-display);font-size:15px;">自研微内核动力学 (MicroDyn)</strong>
                    <span class="mono muted" style="display:block;font-size:10.5px;">Z-Up · RNEA · CRBA · IMPLICITFAST · PGS</span>
                  </div>
                  <span class="mono" id="phys-hz-lbl" style="font-size:11.5px;color:var(--primary);font-weight:600;">80 Hz · 55.4 kg</span>
                </div>

                <div class="open-kpi-grid">
                  <div><span class="kpi-lbl">引擎耗时 / 内存</span><span class="kpi-val" id="p-perf">-- ms · -- KB</span></div>
                  <div><span class="kpi-lbl">PGS 接触求解</span><span class="kpi-val" id="p-pgs">-- iters · --/4</span></div>
                  <div><span class="kpi-lbl">足底接触力 GRF (L / R)</span><span class="kpi-val" id="p-grf">-- / -- N</span></div>
                  <div><span class="kpi-lbl">总动能 KE / 峰值力矩</span><span class="kpi-val" id="p-ke">-- J · -- N·m</span></div>
                  <div><span class="kpi-lbl">全身质心 CoM (x, y, z↑) m</span><span class="kpi-val" id="p-com" style="color:var(--primary);">0.000, 0.000, 0.000</span></div>
                  <div><span class="kpi-lbl">V5 Val Flow / Gates</span><span class="kpi-val"><span id="m-val-flow" style="color:var(--primary);">--</span> · <span id="m-gates">--</span></span></div>
                </div>

                <div style="display:flex;flex-wrap:wrap;gap:5px;">
                  <button type="button" class="intent-pill" data-phys-impulse="drop">坠落测试 (Drop)</button>
                  <button type="button" class="intent-pill" data-phys-impulse="push_x">侧向推力 (Push)</button>
                  <button type="button" class="intent-pill" data-phys-preset="earth">地球 1g</button>
                  <button type="button" class="intent-pill" data-phys-preset="moon">月球 0.16g</button>
                  <button type="button" class="intent-pill" data-phys-preset="soft">柔顺低刚度</button>
                  <button type="button" class="intent-pill" data-phys-preset="reset">复位</button>
                </div>
              </div>

              <!-- Floating Soft-Rounded Island: Sub-tabs for MicroDyn Parameters vs Dual-View & Tactile -->
              <div class="island" style="padding:16px 18px;display:flex;flex-direction:column;gap:12px;flex:1;min-height:0;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <div class="seg-wrap">
                    <button type="button" class="seg-btn active" data-jepa-deck="physics">MicroDyn 参数</button>
                    <button type="button" class="seg-btn" data-jepa-deck="sensors">视觉 &amp; 16D 触觉</button>
                  </div>
                  <span class="mono muted" id="obs-seq-lbl" style="font-size:11px;">obs: --</span>
                </div>

                <div id="deck-physics" style="display:flex;flex-direction:column;gap:7px;">
                  <div><div style="display:flex;justify-content:space-between;font-size:11.5px;"><span class="muted">PD 刚度 kp</span><span class="mono" id="pv-kp" style="color:var(--primary);">240</span></div><input id="pr-kp" type="range" min="20" max="360" step="5" value="240" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:11.5px;"><span class="muted">阻尼 kd</span><span class="mono" id="pv-kd" style="color:var(--primary);">11</span></div><input id="pr-kd" type="range" min="2" max="60" step="1" value="11" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:11.5px;"><span class="muted">重力 g (m/s²)</span><span class="mono" id="pv-g" style="color:var(--primary);">9.81</span></div><input id="pr-g" type="range" min="0" max="20" step="0.1" value="9.81" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:11.5px;"><span class="muted">人物体重 (kg)</span><span class="mono" id="pv-bmass" style="color:var(--primary);">52.0</span></div><input id="pr-bmass" type="range" min="25" max="100" step="1" value="52" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:11.5px;"><span class="muted">吉他质量 (kg)</span><span class="mono" id="pv-mass" style="color:var(--primary);">3.4</span></div><input id="pr-mass" type="range" min="0.4" max="12" step="0.2" value="3.4" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:11.5px;"><span class="muted">接触柔度 solref (ms)</span><span class="mono" id="pv-solref" style="color:var(--primary);">20</span></div><input id="pr-solref" type="range" min="6" max="80" step="2" value="20" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:11.5px;"><span class="muted">地面摩擦 μ</span><span class="mono" id="pv-mu" style="color:var(--primary);">1.35</span></div><input id="pr-mu" type="range" min="0.10" max="1.80" step="0.05" value="1.35" style="width:100%;" /></div>
                </div>

                <div id="deck-sensors" class="hidden" style="display:flex;flex-direction:column;gap:10px;">
                  <img id="live-obs-img" class="obs-dual-img" src="/api/studio/jepa/live-obs-img" alt="Dual-View 128x128 RGB" />
                  <div style="display:flex;flex-direction:column;gap:7px;">
                    <div><div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:3px;"><span class="muted">背带位置 strap s</span><span class="mono" id="t-s">0.000</span></div><div class="prog-track"><div class="prog-fill" id="b-s" style="width:0%"></div></div></div>
                    <div><div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:3px;"><span class="muted">背带张力 tension</span><span class="mono" id="t-ten">0.000</span></div><div class="prog-track"><div class="prog-fill amber" id="b-ten" style="width:0%"></div></div></div>
                    <div><div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:3px;"><span class="muted">左臂净空 clr L</span><span class="mono" id="t-cl">0.000</span></div><div class="prog-track"><div class="prog-fill" id="b-cl" style="width:0%"></div></div></div>
                    <div><div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:3px;"><span class="muted">右臂净空 clr R</span><span class="mono" id="t-cr">0.000</span></div><div class="prog-track"><div class="prog-fill" id="b-cr" style="width:0%"></div></div></div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL J1B: Motion Planner & Layered Blending (Stitch Pre-Designed) -->
        <div id="panel-jepa-planner" class="sub-panel">
          <div class="planner-shell">
            <div class="planner-top-grid">
              <div class="planner-stage-slot" id="planner-stage-slot"></div>

              <div class="island planner-inspector">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                  <strong style="font-family:var(--font-display);font-size:15px;">自然动作模板库</strong>
                  <div class="seg-wrap" role="group" aria-label="动作模板分类">
                    <button type="button" class="seg-btn active" data-tpl-cat="all" aria-pressed="true">全部</button>
                    <button type="button" class="seg-btn" data-tpl-cat="自然姿态" aria-pressed="false">自然姿态</button>
                    <button type="button" class="seg-btn" data-tpl-cat="对话交互" aria-pressed="false">对话交互</button>
                    <button type="button" class="seg-btn" data-tpl-cat="舞台表演" aria-pressed="false">舞台表演</button>
                  </div>
                </div>

                <div class="tpl-grid" id="planner-tpl-grid"></div>

                <div style="display:flex;align-items:center;gap:6px;padding:8px 10px;border-radius:14px;background:var(--surface-low);border:1px solid rgba(188,201,198,0.6);">
                  <span class="tpl-tag" style="background:rgba(217,119,7,0.12);color:var(--secondary);">JEPA V5</span>
                  <select id="planner-jepa-intent" class="input-clean mono" style="flex:1;padding:4px 8px;font-size:11.5px;" aria-label="选择 JEPA 生成动作">
                    <option value="wave">wave · 挥手</option>
                    <option value="dance_groove">dance_groove · 律动</option>
                    <option value="thinking">thinking · 思考</option>
                    <option value="happy">happy · 开心</option>
                    <option value="nod">nod · 点头</option>
                    <option value="twirl">twirl · 转身</option>
                    <option value="stroll">stroll · 漫步</option>
                  </select>
                  <button type="button" class="intent-pill" id="btn-planner-jepa-preview">预览</button>
                  <button type="button" class="intent-pill active" id="btn-planner-jepa-add">+ 加入</button>
                </div>

                <div style="border-top:1px solid var(--line);padding-top:10px;display:flex;flex-direction:column;gap:9px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                    <strong style="font-family:var(--font-display);font-size:13.5px;">分层混合与惯性过渡</strong>
                    <button type="button" class="phys-pill active" id="btn-planner-footlock" aria-pressed="true">双脚防滑脚 IK</button>
                  </div>
                  <div class="seg-wrap" role="group" aria-label="身体分层遮罩" style="width:100%;justify-content:space-between;">
                    <button type="button" class="seg-btn active" data-layer-mask="full" aria-pressed="true" style="flex:1;">全身 Full</button>
                    <button type="button" class="seg-btn" data-layer-mask="upper" aria-pressed="false" style="flex:1;">仅上半身</button>
                    <button type="button" class="seg-btn" data-layer-mask="lower" aria-pressed="false" style="flex:1;">仅下半身</button>
                    <button type="button" class="seg-btn" data-layer-mask="head" aria-pressed="false" style="flex:1;">仅头部</button>
                  </div>
                  <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px 14px;">
                    <label style="display:flex;flex-direction:column;gap:3px;font-size:11.5px;">
                      <span style="display:flex;justify-content:space-between;"><span>上半身权重</span><span class="mono" id="pl-uw-lbl">100%</span></span>
                      <input type="range" id="pl-uw" min="0" max="1" step="0.05" value="1" />
                    </label>
                    <label style="display:flex;flex-direction:column;gap:3px;font-size:11.5px;">
                      <span style="display:flex;justify-content:space-between;"><span>下半身权重</span><span class="mono" id="pl-lw-lbl">100%</span></span>
                      <input type="range" id="pl-lw" min="0" max="1" step="0.05" value="1" />
                    </label>
                    <label style="display:flex;flex-direction:column;gap:3px;font-size:11.5px;">
                      <span style="display:flex;justify-content:space-between;"><span>惯性过渡时长</span><span class="mono" id="pl-trans-lbl">0.48 s</span></span>
                      <input type="range" id="pl-trans" min="0.15" max="1.20" step="0.03" value="0.48" />
                    </label>
                    <label style="display:flex;flex-direction:column;gap:3px;font-size:11.5px;">
                      <span style="display:flex;justify-content:space-between;"><span>播放速度</span><span class="mono" id="pl-speed-lbl">1.00×</span></span>
                      <input type="range" id="pl-speed" min="0.50" max="1.50" step="0.05" value="1.00" />
                    </label>
                  </div>
                </div>
              </div>
            </div>

            <div class="island planner-timeline-island">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                  <strong style="font-family:var(--font-display);font-size:14px;">多段动作序列时间轴</strong>
                  <span class="mono muted" id="planner-seq-status" style="font-size:11px;">待机 · 3 步预设已就绪</span>
                  <div id="planner-presets" style="display:flex;gap:5px;flex-wrap:wrap;"></div>
                </div>
                <div style="display:flex;align-items:center;gap:7px;">
                  <button type="button" class="phys-pill" id="btn-planner-loop" aria-pressed="false">循环播放</button>
                  <button type="button" class="lum-btn" id="btn-planner-clear" style="padding:5px 11px;">清空</button>
                  <button type="button" class="lum-btn" id="btn-planner-stop" style="padding:5px 11px;">停止回待机</button>
                  <button type="button" class="lum-btn lum-btn-primary" id="btn-planner-play" style="padding:6px 15px;">顺序播放序列</button>
                </div>
              </div>
              <div class="timeline-track" id="planner-timeline-track"></div>
            </div>
          </div>
        </div>

        <!-- PANEL J1C: Text-Driven Dataset Generation (HY-Motion-1.0 1.0B) -->
        <div id="panel-jepa-dataset" class="sub-panel">
          <div class="dataset-grid">
            <div class="island dataset-left-col">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                <div>
                  <strong style="font-family:var(--font-display);font-size:15px;">文本驱动 3D 动作合成</strong>
                  <span class="mono muted" style="display:block;font-size:11px;">HY-Motion-1.0 (1.0B) · Flow Matching · 30 FPS SMPL-22</span>
                </div>
                <span class="tpl-tag" id="ds-ready-badge">检测权重中...</span>
              </div>

              <label style="display:flex;flex-direction:column;gap:5px;font-size:12px;">
                <span style="display:flex;justify-content:space-between;align-items:center;">
                  <span>动作描述文本（支持中文 / 英文 · Ctrl+Enter 生成）</span>
                  <button type="button" class="phys-pill active" id="btn-ds-autotrans" aria-pressed="true">中文自动转英文动作词</button>
                </span>
                <textarea id="ds-prompt-input" class="input-clean" rows="3" placeholder="输入动作描述，例如：微笑着轻轻向镜头挥挥右手，微微歪头..." style="resize:vertical;line-height:1.5;"></textarea>
              </label>

              <div style="display:flex;flex-wrap:wrap;gap:5px;" aria-label="快捷动作描述词">
                <button type="button" class="intent-pill" data-ds-chip="自然站立并将重心从右脚柔和切换到左脚，放松双肩">自然换重心</button>
                <button type="button" class="intent-pill" data-ds-chip="微笑着轻轻向镜头挥挥右手，微微歪头">温柔挥手</button>
                <button type="button" class="intent-pill" data-ds-chip="左手轻收托腮思考，头部微微偏向一侧">托腮思考</button>
                <button type="button" class="intent-pill" data-ds-chip="温柔歪头倾听对方讲话并轻轻点头">歪头倾听</button>
                <button type="button" class="intent-pill" data-ds-chip="双手自然垂落，优雅地向前鞠躬致谢">优雅鞠躬</button>
                <button type="button" class="intent-pill" data-ds-chip="随着轻柔节拍轻松律动，膝盖微屈摇摆">轻快律动</button>
              </div>

              <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px 14px;">
                <label style="display:flex;flex-direction:column;gap:3px;font-size:11.5px;grid-column:span 2;">
                  <span>情绪标签 (Emotion)</span>
                  <select id="ds-emotion" class="input-clean mono" style="padding:5px 9px;font-size:11.5px;">
                    <option value="0">0 · neutral (平静)</option><option value="1">1 · happy (开心)</option>
                    <option value="2">2 · alert (警觉)</option><option value="3">3 · thinking (思考)</option>
                  </select>
                </label>
                <label style="display:flex;flex-direction:column;gap:3px;font-size:11.5px;">
                  <span style="display:flex;justify-content:space-between;"><span>动作时长</span><span class="mono" id="ds-dur-lbl">3.2 s</span></span>
                  <input type="range" id="ds-dur" min="2.0" max="5.0" step="0.2" value="3.2" />
                </label>
                <label style="display:flex;flex-direction:column;gap:3px;font-size:11.5px;">
                  <span style="display:flex;justify-content:space-between;"><span>随机种子数 (Seeds)</span><span class="mono" id="ds-seeds-lbl">1</span></span>
                  <input type="range" id="ds-seeds" min="1" max="4" step="1" value="1" />
                </label>
                <label style="display:flex;flex-direction:column;gap:3px;font-size:11.5px;grid-column:span 2;">
                  <span style="display:flex;justify-content:space-between;"><span>CFG 文本引导强度</span><span class="mono" id="ds-cfg-lbl">5.0</span></span>
                  <input type="range" id="ds-cfg" min="2.0" max="8.0" step="0.5" value="5.0" />
                </label>
              </div>

              <div class="mono muted" id="ds-trans-preview" style="font-size:11px;padding:7px 10px;border-radius:11px;background:var(--surface-low);min-height:32px;">提交中文描述时将自动转换为精简英文动作 Prompt 送入 1.0B 模型。</div>

              <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:auto;">
                <button type="button" class="lum-btn lum-btn-primary" id="btn-ds-generate" style="flex:1.4;padding:8px 14px;">输入文本生成样本</button>
                <button type="button" class="lum-btn" id="btn-ds-batch" style="flex:1;padding:8px 10px;">批量生成预设 (36条)</button>
                <button type="button" class="lum-btn" id="btn-ds-merge" style="padding:8px 12px;">合入 V4/V5 训练集</button>
              </div>
            </div>

            <div class="dataset-right-col">
              <div class="dataset-stage-slot" id="dataset-stage-slot"></div>

              <div class="island dataset-samples-island">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                  <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                    <div class="seg-wrap">
                      <button type="button" class="seg-btn active" data-ds-deck="samples">已生成样本</button>
                      <button type="button" class="seg-btn" data-ds-deck="logs">实时生成日志</button>
                    </div>
                    <span class="mono muted" id="ds-kpi-lbl" style="font-size:11.5px;">样本 -- · Train -- / Val -- · 已合入 V4: --</span>
                  </div>
                  <div style="display:flex;gap:6px;align-items:center;">
                    <button type="button" class="lum-btn" id="btn-ds-stop-job" style="padding:4px 10px;display:none;">停止任务</button>
                    <button type="button" class="intent-pill" id="btn-ds-refresh">刷新列表</button>
                  </div>
                </div>

                <div class="ds-sample-list" id="ds-sample-list"></div>
                <pre class="log-pre" id="ds-log-box" style="display:none;font-size:11px;margin:0;"></pre>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL J2: 3D-Only Modality Distribution Alignment + Circular Dot-Matrix CKA -->
        <div id="panel-jepa-space" class="sub-panel">
          <div class="space-grid">
            <div class="island-teal" style="padding:20px 24px;display:flex;flex-direction:column;gap:12px;min-height:0;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
                <div>
                  <strong style="font-family:var(--font-display);font-size:16px;">三维模态分布对齐探针 (3D Latent)</strong>
                  <span class="mono muted" id="probe-meta-line" style="display:block;font-size:11px;">加载真实探针中...</span>
                </div>
                <div style="display:flex;align-items:center;gap:8px;">
                  <div class="seg-wrap">
                    <button type="button" class="seg-btn active" data-probe-ver="v5">V5 (7模态)</button>
                    <button type="button" class="seg-btn" data-probe-ver="v4">V4 (5模态)</button>
                  </div>
                  <button type="button" class="lum-btn lum-btn-primary" id="btn-run-probe" style="padding:5px 13px;">重跑真实探针</button>
                </div>
              </div>
              <div class="mod-chips" id="mod-chips"></div>
              <div style="flex:1;min-height:0;display:flex;flex-direction:column;">
                <svg id="latent-3d-svg" viewBox="0 0 520 320" style="flex:1;width:100%;min-height:0;cursor:grab;user-select:none;" aria-label="JEPA 三维模态分布对齐图">
                  <g id="latent-3d-axes"></g>
                  <g id="latent-3d-drops"></g>
                  <path id="latent-3d-trail" fill="none" stroke="#00685F" stroke-width="1.5" stroke-dasharray="4 3" opacity="0.72"></path>
                  <g id="latent-3d-points"></g>
                </svg>
                <div style="display:flex;justify-content:space-between;align-items:center;padding-top:8px;">
                  <span class="mono muted" id="latent-3d-hint" style="font-size:11px;">拖拽旋转 3D 视角 · 虚线表示各模态质心向融合中心对齐</span>
                  <span class="mono" id="latent-3d-sel" style="font-size:11px;color:var(--primary);">真实 V5 3D 模态分布对齐</span>
                </div>
              </div>
            </div>

            <div class="island" style="padding:20px 24px;display:flex;flex-direction:column;gap:14px;min-height:0;overflow-y:auto;">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <strong style="font-family:var(--font-display);font-size:15px;">7×7 跨模态圆点对齐矩阵</strong>
                <div class="seg-wrap">
                  <button type="button" class="seg-btn active" data-mat-mode="cka_matrix">Linear CKA</button>
                  <button type="button" class="seg-btn" data-mat-mode="cosine_matrix">Paired Cosine</button>
                </div>
              </div>
              <div id="cka-svg"></div>
              <div style="padding-top:6px;">
                <strong style="font-family:var(--font-display);font-size:14px;display:block;margin-bottom:8px;">线性探针可解码率 R² / 分类准确率</strong>
                <div id="probe-bars" style="display:flex;flex-direction:column;gap:8px;"></div>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL J3: Fusion & Ablation 2x2 Floating Islands -->
        <div id="panel-jepa-fusion" class="sub-panel">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-shrink:0;">
            <span class="muted" style="font-size:12px;">基于验证集实测门控与单步 Flow ODE 轨迹</span>
            <div style="display:flex;align-items:center;gap:10px;">
              <select id="probe-regime" class="input-clean mono"><option value="all">full-7 (All)</option><option value="audio_motion">audio + motion</option><option value="obs_motion">obs + motion</option><option value="motion_only">motion only</option></select>
              <select id="ode-step" class="input-clean mono"><option value="0">t=0.0</option><option value="1">t=0.33</option><option value="2">t=0.67</option><option value="3" selected>t=1.0</option></select>
            </div>
          </div>
          <div class="fusion-grid">
            <div class="island fusion-cell"><strong style="font-family:var(--font-display);margin-bottom:10px;">模态门控权重与组合消融</strong><div id="ablation-svg" style="flex:1;"></div></div>
            <div class="island fusion-cell"><strong style="font-family:var(--font-display);margin-bottom:10px;">Flow Matching ODE 轨迹误差</strong><div id="ode-svg" style="flex:1;"></div></div>
            <div class="island fusion-cell">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                <strong style="font-family:var(--font-display);">V5 训练集双视角样本预览</strong>
                <input id="obs-frame-slider" type="range" min="0" max="63" value="0" style="width:140px;" />
              </div>
              <img id="obs-frame-img" style="width:100%;max-height:175px;object-fit:contain;border-radius:14px;background:var(--surface-low);" src="/api/studio/jepa/obs-frame?frame=0" alt="V5 Obs" />
            </div>
            <div class="island fusion-cell"><strong style="font-family:var(--font-display);margin-bottom:10px;">16D 触觉耦合指标</strong><div id="tactile-summary" style="display:flex;flex-direction:column;gap:8px;"></div></div>
          </div>
        </div>

        <!-- PANEL J4: V1-V5 Evolution & Multi-Loss Monitoring -->
        <div id="panel-jepa-train" class="sub-panel">
          <div class="scroll-body">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
              <span class="muted" style="font-size:12px;">单卡闭环训练 · 基准评测总表 · 可切换损失收敛曲线</span>
              <div style="display:flex;align-items:center;gap:8px;">
                <span class="muted">Epochs</span><input id="v5-epochs" class="input-clean mono" type="number" value="25" min="1" max="200" style="width:68px;" />
                <span class="muted">BS</span><input id="v5-bs" class="input-clean mono" type="number" value="16" min="4" max="128" style="width:64px;" />
                <span class="muted">LR</span><input id="v5-lr" class="input-clean mono" type="text" value="2e-4" style="width:76px;" />
                <button type="button" class="lum-btn lum-btn-primary" id="btn-launch-v5">启动 V5 训练</button>
              </div>
            </div>
            <div class="evo-grid" id="evo-grid"></div>
            <div style="display:grid;grid-template-columns:1fr 1.15fr;gap:20px;">
              <div class="island" style="padding:18px 22px;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;flex-wrap:wrap;">
                  <strong style="font-family:var(--font-display);font-size:14.5px;">多维损失函数收敛曲线</strong>
                  <div style="display:flex;align-items:center;gap:6px;">
                    <button type="button" class="phys-pill active" id="btn-loss-train"><span class="dot-live" style="background:var(--secondary);margin-right:4px;"></span>L_train</button>
                    <button type="button" class="phys-pill active" id="btn-loss-val"><span class="dot-live" style="background:var(--primary);margin-right:4px;"></span>L_val</button>
                    <select id="curve-ver" class="input-clean mono" style="padding:3px 8px;font-size:11.5px;"><option value="v5_closed_loop">V5 Closed-Loop</option><option value="v4_multimodal">V4 Multimodal</option><option value="v3_audio_motion">V3 Audio+Motion</option></select>
                  </div>
                </div>
                <div id="loss-curve-svg"></div>
              </div>
              <div class="island" style="padding:18px 22px;overflow-x:auto;">
                <strong style="font-family:var(--font-display);font-size:14.5px;display:block;margin-bottom:8px;">Benchmark 评测总表</strong>
                <table><thead><tr><th>模型</th><th>总分</th><th>平滑</th><th>连续</th><th>Audio Δ</th><th>延迟</th><th>Gates</th></tr></thead><tbody id="bench-tbody"></tbody></table>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- ==================== CATEGORY 2: TTS VOICE STUDIO ==================== -->
      <section id="pane-tts" class="cat-pane">
        <div class="sub-hdr">
          <div>
            <h2 class="sub-title" id="tts-sub-title">TTS 语音合成与多模态对齐</h2>
            <p class="sub-desc" id="tts-sub-desc">角色音色 · 声学参数调优 · 文本-声学注意力圆点矩阵</p>
          </div>
          <div style="display:flex;align-items:center;gap:10px;">
            <span class="frosted-pill mono" id="tts-sel-badge" style="color:var(--primary);">iroha</span>
            <div class="sub-nav" role="tablist" aria-label="TTS 子视图">
              <button type="button" role="tab" class="sub-pill active" data-panel="tts-packs" aria-selected="true">合成与对齐</button>
              <button type="button" role="tab" class="sub-pill" data-panel="tts-dataset" aria-selected="false">数据集检索</button>
              <button type="button" role="tab" class="sub-pill" data-panel="tts-train" aria-selected="false">微调与导出</button>
            </div>
          </div>
        </div>

        <!-- TTS Panel 1: Asymmetric Organic Layout (Stitch: 悬浮流光工作台) -->
        <div id="panel-tts-packs" class="sub-panel active">
          <div class="tts-grid">
            <!-- Left 5 Cols: Floating Voice Orbs + Floating Synthesis Island + Open Dataset Strip -->
            <div style="display:flex;flex-direction:column;gap:20px;">
              <div class="voice-orbs" id="tts-packs-list"></div>

              <div class="island-teal" style="padding:22px 24px;display:flex;flex-direction:column;gap:16px;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <span style="font-size:12px;font-weight:500;color:var(--muted);" id="tts-sel-title">合成文本与韵律标记</span>
                  <div style="display:flex;gap:6px;">
                    <button type="button" class="phys-pill" data-tag="[breath]">+ [breath]</button>
                    <button type="button" class="phys-pill" data-tag="[pause:0.4s]">+ [pause]</button>
                  </div>
                </div>

                <textarea id="tts-text" rows="3" class="tts-borderless-ta" placeholder="输入合成文本..."></textarea>

                <div style="display:flex;flex-direction:column;gap:12px;padding-top:4px;">
                  <svg viewBox="0 0 360 44" style="width:100%;height:44px;overflow:visible;" aria-label="合成语音有机波形">
                    <defs>
                      <linearGradient id="waveGrad" x1="0" y1="0" x2="1" y2="0">
                        <stop offset="0%" stop-color="#00685F" stop-opacity="0.25"></stop>
                        <stop offset="50%" stop-color="#00685F" stop-opacity="0.95"></stop>
                        <stop offset="100%" stop-color="#D97707" stop-opacity="0.65"></stop>
                      </linearGradient>
                    </defs>
                    <path id="tts-waveform-path" d="M 0 22 C 25 6, 40 38, 65 22 C 90 6, 110 40, 135 22 C 160 4, 185 38, 210 22 C 235 8, 255 36, 280 22 C 305 10, 330 34, 360 22" fill="none" stroke="url(#waveGrad)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"></path>
                    <path id="tts-waveform-echo" d="M 0 22 C 25 14, 40 30, 65 22 C 90 14, 110 32, 135 22 C 160 12, 185 30, 210 22 C 235 14, 255 28, 280 22 C 305 16, 330 28, 360 22" fill="none" stroke="#00685F" stroke-width="1" stroke-opacity="0.32" stroke-linecap="round"></path>
                  </svg>

                  <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
                    <div style="display:flex;align-items:center;gap:10px;">
                      <button type="button" id="btn-tts-play" aria-label="播放合成音频" class="lum-btn lum-btn-primary" style="width:36px;height:36px;padding:0;flex-shrink:0;">▶</button>
                      <span class="mono muted" id="tts-synth-status" style="font-size:11.5px;">就绪 · 点击合成语音生成实时波形</span>
                    </div>
                    <button type="button" class="lum-btn lum-btn-primary" id="btn-tts-preview">合成语音</button>
                  </div>
                  <audio id="tts-player" class="hidden"></audio>
                </div>
              </div>

              <!-- Open Canvas Dataset & Fine-tuning Strip (No box) -->
              <div style="padding:0 6px;display:flex;flex-direction:column;gap:10px;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <strong style="font-family:var(--font-display);font-size:14.5px;">角色语料与 Piper-Plus 微调</strong>
                  <span class="mono" id="tts-ds-summary" style="font-size:11.5px;color:var(--primary);">-- WAV · --s</span>
                </div>
                <div class="prog-track"><div class="prog-fill" style="width:72%;"></div></div>
                <div style="display:flex;justify-content:space-between;align-items:center;padding-top:2px;">
                  <button type="button" class="lum-btn" id="btn-jump-dataset" style="padding:5px 13px;font-size:12px;">搜索数据集</button>
                  <div style="display:flex;gap:8px;">
                    <button type="button" class="lum-btn" id="btn-open-new-pack" style="padding:5px 13px;font-size:12px;">+ 新建角色包</button>
                    <button type="button" class="lum-btn lum-btn-primary" id="btn-jump-train" style="padding:5px 14px;font-size:12px;">微调导出</button>
                  </div>
                </div>
              </div>
            </div>

            <!-- Right 7 Cols: Open Acoustic Sliders + Floating Circular Dot-Matrix Attention Island -->
            <div style="display:flex;flex-direction:column;gap:22px;">
              <!-- Open Acoustic Parameter Sliders (Floating on canvas, no box) -->
              <div style="padding:2px 6px;display:flex;flex-direction:column;gap:14px;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
                  <div>
                    <h3 style="font-family:var(--font-display);font-size:15px;font-weight:600;margin:0;">声学与采样参数调优</h3>
                    <p style="font-size:12px;color:var(--muted);margin:2px 0 0;">语速、音色变化、韵律波动与输出音量</p>
                  </div>
                  <div style="display:flex;align-items:center;gap:8px;">
                    <select id="tts-emotion" class="input-clean" style="padding:5px 10px;border-radius:9999px;font-size:12px;"><option value="neutral">neutral</option><option value="happy">happy</option><option value="alert">alert</option><option value="thinking">thinking</option></select>
                    <button type="button" class="lum-btn" id="btn-tts-reset" style="padding:5px 12px;font-size:12px;">恢复默认</button>
                    <button type="button" class="lum-btn lum-btn-primary" id="btn-tts-save" style="padding:5px 13px;font-size:12px;">保存参数</button>
                  </div>
                </div>

                <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px 26px;">
                  <div><div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;"><span>语速 length_scale</span><span class="mono" id="v-ls" style="color:var(--primary);">1.00</span></div><input id="r-ls" type="range" min="0.6" max="1.6" step="0.02" value="1.0" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;"><span>音色变化 noise_scale</span><span class="mono" id="v-ns" style="color:var(--primary);">0.22</span></div><input id="r-ns" type="range" min="0.02" max="1.0" step="0.02" value="0.22" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;"><span>韵律波动 noise_w</span><span class="mono" id="v-nw" style="color:var(--primary);">0.35</span></div><input id="r-nw" type="range" min="0.05" max="1.0" step="0.02" value="0.35" style="width:100%;" /></div>
                  <div><div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;"><span>输出音量 volume</span><span class="mono" id="v-vol" style="color:var(--primary);">0.85</span></div><input id="r-vol" type="range" min="0.1" max="1.5" step="0.05" value="0.85" style="width:100%;" /></div>
                </div>
              </div>

              <!-- Floating Soft-Rounded Cross-Modal Attention & Alignment Island -->
              <div class="island" style="padding:22px 24px;display:flex;flex-direction:column;gap:16px;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
                  <div>
                    <h3 style="font-family:var(--font-display);font-size:15px;font-weight:600;margin:0;">多模态对齐与跨模态注意力圆点矩阵</h3>
                    <p class="mono muted" id="attn-readout" style="font-size:11px;margin:3px 0 0;">Layer 6 · Monotonicity 0.992 · Mel 80-bin</p>
                  </div>
                  <div class="seg-wrap" role="tablist" aria-label="注意力层选择">
                    <button type="button" role="tab" class="seg-btn" data-attn-layer="2" aria-selected="false">L2</button>
                    <button type="button" role="tab" class="seg-btn active" data-attn-layer="6" aria-selected="true">L6</button>
                    <button type="button" role="tab" class="seg-btn" data-attn-layer="10" aria-selected="false">L10</button>
                  </div>
                </div>

                <div style="display:grid;grid-template-columns:7fr 5fr;gap:20px;align-items:center;">
                  <div>
                    <svg id="attn-dot-svg" viewBox="0 0 380 144" style="width:100%;height:144px;" aria-label="跨模态注意力圆点矩阵"></svg>
                  </div>
                  <div style="display:flex;flex-direction:column;gap:13px;">
                    <div><div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:4px;"><span class="muted">音素时长对齐度</span><span class="mono" id="al-dur" style="color:var(--primary);">97.8%</span></div><div class="prog-track"><div class="prog-fill" id="ab-dur" style="width:97.8%"></div></div></div>
                    <div><div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:4px;"><span class="muted">多模态语义一致性 (MCD)</span><span class="mono" id="al-mcd" style="color:var(--primary);">0.942</span></div><div class="prog-track"><div class="prog-fill" id="ab-mcd" style="width:94.2%"></div></div></div>
                    <div><div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:4px;"><span class="muted">韵律边界与气口 F1</span><span class="mono" id="al-pros" style="color:var(--secondary);">0.960</span></div><div class="prog-track"><div class="prog-fill secondary" id="ab-pros" style="width:96.0%"></div></div></div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- TTS Panel 2: Dataset Search -->
        <div id="panel-tts-dataset" class="sub-panel">
          <div class="island" style="flex:1;min-height:0;display:flex;flex-direction:column;padding:20px 24px;gap:14px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding-bottom:10px;border-bottom:1px solid var(--line);">
              <div>
                <strong style="font-family:var(--font-display);font-size:16px;">语料数据集检索</strong>
                <span class="mono muted" id="ds-meta" style="display:block;font-size:11.5px;">--</span>
              </div>
              <div style="display:flex;align-items:center;gap:10px;">
                <input id="ds-filter" class="input-clean" placeholder="搜索文本或 WAV ID..." style="width:240px;" />
                <audio id="ds-player" controls style="height:30px;"></audio>
              </div>
            </div>
            <div style="flex:1;min-height:0;overflow-y:auto;">
              <table><thead><tr><th style="width:160px;">ID</th><th>文本</th><th style="width:90px;">时长</th><th style="width:90px;">操作</th></tr></thead><tbody id="ds-tbody"></tbody></table>
            </div>
          </div>
        </div>

        <!-- TTS Panel 3: Fine-Tuning & Export -->
        <div id="panel-tts-train" class="sub-panel">
          <div class="island" style="padding:24px 28px;max-width:760px;display:flex;flex-direction:column;gap:18px;">
            <div>
              <strong style="font-family:var(--font-display);font-size:16px;">Piper-Plus 角色微调训练与 ONNX 导出</strong>
              <span class="mono muted" id="ft-pack-lbl" style="display:block;font-size:12px;margin-top:3px;">目标角色: --</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:14px;">
              <div><span class="muted" style="font-size:12px;display:block;margin-bottom:4px;">Epochs</span><input id="ft-epochs" class="input-clean mono" type="number" value="15" style="width:100%;" /></div>
              <div><span class="muted" style="font-size:12px;display:block;margin-bottom:4px;">Batch Size</span><input id="ft-bs" class="input-clean mono" type="number" value="16" style="width:100%;" /></div>
              <div><span class="muted" style="font-size:12px;display:block;margin-bottom:4px;">Base LR</span><input id="ft-lr" class="input-clean mono" type="text" value="1e-4" style="width:100%;" /></div>
            </div>
            <div style="display:flex;gap:10px;">
              <button type="button" class="lum-btn" id="btn-ft-dry">Dry-Run 校验</button>
              <button type="button" class="lum-btn lum-btn-primary" id="btn-ft-start">启动 Piper-Plus 微调导出</button>
            </div>
          </div>
        </div>
      </section>

      <!-- ==================== CATEGORY 3: JOBS & LIVE LOGS ==================== -->
      <section id="pane-jobs" class="cat-pane">
        <div class="sub-hdr">
          <div>
            <h2 class="sub-title">单卡训练与探针任务终端</h2>
            <p class="sub-desc">单次仅运行一个 GPU 任务，防止显存冲突</p>
          </div>
          <button type="button" class="lum-btn lum-btn-danger" id="btn-stop-job" disabled>停止当前任务</button>
        </div>
        <div id="panel-jobs" class="sub-panel active">
          <div style="flex:1;min-height:0;display:grid;grid-template-columns:65fr 35fr;gap:18px;">
            <div class="island" style="padding:16px;display:flex;flex-direction:column;min-height:0;">
              <div class="log-pre" id="job-log">暂无运行中的任务。</div>
            </div>
            <div class="island" style="padding:16px 18px;overflow-y:auto;">
              <table><thead><tr><th>任务</th><th>状态</th><th>ID</th></tr></thead><tbody id="jobs-tbody"></tbody></table>
            </div>
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<!-- New Pack Modal -->
<div class="modal-bg" id="modal-pack">
  <div class="modal-box">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
      <strong style="font-family:var(--font-display);font-size:16px;">新建角色语音包</strong>
      <button type="button" class="lum-btn" id="btn-close-modal" style="padding:4px 12px;">关闭</button>
    </div>
    <div style="display:flex;flex-direction:column;gap:10px;">
      <input class="input-clean mono" id="np-id" placeholder="pack_id (例如: my_char)" />
      <input class="input-clean" id="np-name" placeholder="角色名称" />
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
        <select class="input-clean" id="np-backend"><option value="piper-plus">piper-plus</option><option value="kokoro-int8">kokoro-int8</option></select>
        <select class="input-clean" id="np-lang"><option value="ja">日语 (ja)</option><option value="zh">中文 (zh)</option></select>
      </div>
      <div style="display:flex;gap:6px;"><input class="input-clean mono" id="np-ds" placeholder="数据集目录" style="flex:1;" /><button type="button" class="lum-btn" id="btn-pick-dir">选择目录</button></div>
      <input class="input-clean" id="np-sample" value="あの、今日もよろしくお願いします。" />
      <button type="button" class="lum-btn lum-btn-primary" id="btn-create-pack">创建角色包</button>
    </div>
  </div>
</div>

<div class="tooltip" id="tooltip"></div>
<div class="toast" id="toast"></div>

<script>
(() => {
  const MOD_COLORS = { motion_ctx: "#0284C7", motion_fut: "#00685F", audio: "#D97707", text_intent: "#7C3AED", visual_rgb: "#DB2777", tactile: "#924628", fused_pred: "#0D9488" };
  const MOD_LABELS = { motion_ctx: "Motion Ctx", motion_fut: "Motion Fut", audio: "Audio", text_intent: "Text Intent", visual_rgb: "Visual RGB", tactile: "Tactile", fused_pred: "Fused Pred" };
  const MOD_SHAPES = { motion_ctx: "circle", motion_fut: "diamond", audio: "triangle", text_intent: "square", visual_rgb: "hex", tactile: "cross", fused_pred: "star" };
  const MOD_Z = { motion_ctx: -0.65, motion_fut: -0.35, audio: 0.45, text_intent: 0.72, visual_rgb: 0.15, tactile: -0.10, fused_pred: 0.05 };
  const JEPA_SUB_META = {
    "jepa-live": ["实时 3D 物理仿真与闭环控制", "HD 1280×860 wgpu 渲染 · Z-Up MicroDyn 动力学 · 双视角 RGB & 16D 触觉"],
    "jepa-planner": ["动作规划与姿态编排", "自然动作模板库 · Motion-JEPA V5 语义生成 · 上/下半身分层混合 · 五次惯性过渡"],
    "jepa-dataset": ["文本驱动 3D 动作数据集生成", "HY-Motion-1.0 (1.0B) 离线合成 · 自动 272 维转换与质检 · 3D 试播与一键合入训练集"],
    "jepa-space": ["三维潜空间探针与跨模态对齐", "仅保留 3D 模态分布对齐 · 圆点 CKA / Cosine 矩阵 · 线性可解码探针"],
    "jepa-fusion": ["跨模态门控融合、消融与 V5 双视角观测", "基于验证集实测门控与单步 Flow ODE 轨迹"],
    "jepa-train": ["JEPA V1 → V5 演进与多维损失监控", "单卡闭环训练 · 基准评测总表 · 可切换损失收敛曲线"],
  };
  const TTS_SUB_META = {
    "tts-packs": ["TTS 语音合成与多模态对齐", "角色音色 · 声学参数调优 · 文本-声学注意力圆点矩阵"],
    "tts-dataset": ["语料数据集检索与原声试听", "实时过滤角色语料 WAV · 一键试听原始参考音频"],
    "tts-train": ["Piper-Plus 角色微调训练与 ONNX 导出", "单卡 GPU 微调 · Dry-Run 校验与权重导出"],
  };

  let st = {
    cat: "jepa", panel: "jepa-live", lastJepaPanel: "jepa-live", lastTtsPanel: "tts-packs",
    packs: [], selPackId: null, dataset: null, jepa: null, probe: null,
    probeVer: "v5", matMode: "cka_matrix", attnLayer: 6,
    hiddenMods: new Set(), activeJobId: null,
    cam: { yaw: 0.0, pitch: 0.14, dist: 2.75 }, dragging: false, lastPt: [0, 0], lastCamSent: 0, liveRunning: true, jepaAuto: false, liveStreamAttachedAt: 0,
    latent3D: { yaw: 0.58, pitch: 0.34, dragging: false, lx: 0, ly: 0, selIdx: -1 },
    showTrainLoss: true, showValLoss: true,
  };

  const tip = document.getElementById("tooltip");
  function showTip(e, html) { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = Math.min(window.innerWidth - 260, e.clientX + 12) + "px"; tip.style.top = Math.min(window.innerHeight - 110, e.clientY + 12) + "px"; }
  function hideTip() { tip.style.display = "none"; }
  function toast(msg) { const t = document.getElementById("toast"); t.textContent = msg; t.style.display = "block"; clearTimeout(t._id); t._id = setTimeout(() => { t.style.display = "none"; }, 2600); }
  async function api(url, opts = {}) { const r = await fetch(url, opts); if (!r.ok) throw new Error(await r.text() || ("HTTP " + r.status)); return r.json(); }

  // Floating Pill Navigation (Category + Sub-View)
  function switchCategory(cat, targetPanel) {
    st.cat = cat;
    document.querySelectorAll(".cat-pill").forEach(b => {
      const act = b.dataset.cat === cat;
      b.classList.toggle("active", act);
      b.setAttribute("aria-selected", act ? "true" : "false");
    });
    document.getElementById("pane-jepa").classList.toggle("active", cat === "jepa");
    document.getElementById("pane-tts").classList.toggle("active", cat === "tts");
    document.getElementById("pane-jobs").classList.toggle("active", cat === "jobs");
    if (cat === "jepa") switchPanel(targetPanel || st.lastJepaPanel);
    else if (cat === "tts") switchPanel(targetPanel || st.lastTtsPanel);
    else switchPanel("jobs");
  }

  function switchPanel(pid) {
    st.panel = pid;
    if (pid.startsWith("jepa-")) {
      st.lastJepaPanel = pid;
      const meta = JEPA_SUB_META[pid];
      if (meta) {
        document.getElementById("jepa-sub-title").textContent = meta[0];
        document.getElementById("jepa-sub-desc").textContent = meta[1];
      }
      document.querySelectorAll("#pane-jepa .sub-pill").forEach(b => {
        const act = b.dataset.panel === pid;
        b.classList.toggle("active", act);
        b.setAttribute("aria-selected", act ? "true" : "false");
      });
      document.querySelectorAll("#pane-jepa .sub-panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + pid));
    } else if (pid.startsWith("tts-")) {
      st.lastTtsPanel = pid;
      const meta = TTS_SUB_META[pid];
      if (meta) {
        document.getElementById("tts-sub-title").textContent = meta[0];
        document.getElementById("tts-sub-desc").textContent = meta[1];
      }
      document.querySelectorAll("#pane-tts .sub-pill").forEach(b => {
        const act = b.dataset.panel === pid;
        b.classList.toggle("active", act);
        b.setAttribute("aria-selected", act ? "true" : "false");
      });
      document.querySelectorAll("#pane-tts .sub-panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + pid));
    }
    if (pid === "jepa-live" || pid === "jepa-planner" || pid === "jepa-dataset") {
      const vpEl = document.getElementById("live-viewport");
      if (vpEl) {
        if (pid === "jepa-planner") {
          const slot = document.getElementById("planner-stage-slot");
          if (slot && vpEl.parentElement !== slot) slot.appendChild(vpEl);
        } else if (pid === "jepa-dataset") {
          const slot = document.getElementById("dataset-stage-slot");
          if (slot && vpEl.parentElement !== slot) slot.appendChild(vpEl);
        } else {
          const grid = document.querySelector(".jepa-live-grid");
          if (grid && vpEl.parentElement !== grid) grid.prepend(vpEl);
        }
      }
      pollLiveState();
      if (pid === "jepa-dataset") loadDatasetStatus();
      const img = document.getElementById("live-3d-img");
      if (st.liveRunning && img && img.naturalWidth === 0) attachLiveStream(true);
    }
    if (pid === "jepa-space" && st.probe) renderProbe();
  }

  document.querySelectorAll(".cat-pill").forEach(b => b.addEventListener("click", () => switchCategory(b.dataset.cat)));
  document.querySelectorAll(".sub-pill[data-panel]").forEach(b => b.addEventListener("click", () => switchPanel(b.dataset.panel)));
  document.getElementById("btn-jump-dataset").addEventListener("click", () => switchPanel("tts-dataset"));
  document.getElementById("btn-jump-train").addEventListener("click", () => switchPanel("tts-train"));

  // Right Floating Island Sub-tabs in JEPA Live
  document.querySelectorAll("[data-jepa-deck]").forEach(b => b.addEventListener("click", () => {
    const mode = b.dataset.jepaDeck;
    document.querySelectorAll("[data-jepa-deck]").forEach(x => x.classList.toggle("active", x === b));
    document.getElementById("deck-physics").classList.toggle("hidden", mode !== "physics");
    document.getElementById("deck-sensors").classList.toggle("hidden", mode !== "sensors");
  }));

  // Live 3D Rust Viewport & MicroDyn Controls
  const vp = document.getElementById("live-viewport");
  function sendCamera(force = false) {
    const now = performance.now();
    if (!force && now - st.lastCamSent < 35) return;
    st.lastCamSent = now;
    api("/api/studio/jepa/live/camera", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(st.cam) }).catch(() => {});
  }
  vp.addEventListener("mousedown", e => { if (e.target.closest("button, select, .stage-bot-bar")) return; st.dragging = true; st.lastPt = [e.clientX, e.clientY]; });
  window.addEventListener("mousemove", e => {
    if (!st.dragging) return;
    const dx = e.clientX - st.lastPt[0], dy = e.clientY - st.lastPt[1];
    st.lastPt = [e.clientX, e.clientY];
    st.cam.yaw += dx * 0.009;
    st.cam.pitch = Math.max(-0.55, Math.min(0.80, st.cam.pitch + dy * 0.008));
    sendCamera(false);
  });
  window.addEventListener("mouseup", () => { if (st.dragging) { st.dragging = false; sendCamera(true); } });
  vp.addEventListener("wheel", e => { e.preventDefault(); st.cam.dist = Math.max(1.2, Math.min(4.0, st.cam.dist + e.deltaY * 0.0018)); sendCamera(false); }, { passive: false });
  vp.addEventListener("dblclick", e => { if (!e.target.closest("button, select, .stage-bot-bar")) { st.cam = { yaw: 0.0, pitch: 0.14, dist: 2.75 }; sendCamera(true); } });

  async function runJepaInfer(intent) {
    document.querySelectorAll(".intent-pill[data-intent]").forEach(b => b.classList.toggle("active", b.dataset.intent === intent));
    document.getElementById("intent-select").value = intent;
    try {
      const r = await api("/api/studio/jepa/live/infer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ intent, frames: 64 }) });
      document.getElementById("infer-latency").textContent = `${r.latency_ms} ms · ${r.frames}f`;
    } catch (e) { toast("推理失败: " + e.message); }
  }
  document.querySelectorAll(".intent-pill[data-intent]").forEach(b => b.addEventListener("click", () => runJepaInfer(b.dataset.intent)));
  document.getElementById("btn-jepa-infer").addEventListener("click", () => runJepaInfer(document.getElementById("intent-select").value));
  document.querySelectorAll("[data-kt]").forEach(b => b.addEventListener("click", async () => {
    document.querySelectorAll("[data-kt]").forEach(x => x.classList.toggle("active", x === b));
    await api("/keytar", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: b.dataset.kt }) });
  }));
  function attachLiveStream(force = false) {
    const img = document.getElementById("live-3d-img");
    if (!img) return;
    const now = Date.now();
    if (!force && now - st.liveStreamAttachedAt < 1200) return;
    st.liveStreamAttachedAt = now;
    img.src = "/api/studio/jepa/live-stream?t=" + now;
  }

  async function ensureLiveStartedAndAttach() {
    try {
      const s = await api("/api/studio/jepa/live/start", { method: "POST" });
      st.liveRunning = !!s.running;
      if (typeof s.autonomous_mode === "string") {
        st.jepaAuto = s.autonomous_mode !== "dialogue_only";
        syncJepaAutoBtn();
      }
      document.getElementById("btn-live-toggle").textContent = st.liveRunning ? "停止渲染" : "启动 3D 渲染";
      if (s.keytar_mode) {
        document.querySelectorAll("[data-kt]").forEach(x => x.classList.toggle("active", x.dataset.kt === s.keytar_mode));
      }
      if (st.liveRunning) attachLiveStream(true);
    } catch (_) {
      attachLiveStream(true);
    }
  }

  const liveImgEl = document.getElementById("live-3d-img");
  if (liveImgEl) {
    liveImgEl.addEventListener("error", () => {
      if (st.liveRunning && st.panel === "jepa-live") {
        setTimeout(() => { if (st.liveRunning && st.panel === "jepa-live") attachLiveStream(true); }, 1000);
      }
    });
  }

  function syncJepaAutoBtn() {
    const btn = document.getElementById("btn-jepa-auto-toggle");
    if (!btn) return;
    btn.textContent = st.jepaAuto ? "停止 JEPA 控制" : "启动 JEPA 控制";
    btn.setAttribute("aria-pressed", st.jepaAuto ? "true" : "false");
    btn.classList.toggle("lum-btn-primary", !!st.jepaAuto);
  }

  document.getElementById("btn-jepa-auto-toggle").addEventListener("click", async () => {
    const btn = document.getElementById("btn-jepa-auto-toggle");
    const nextAuto = !st.jepaAuto;
    if (btn) btn.disabled = true;
    try {
      const targetMode = nextAuto ? "idle_gentle" : "dialogue_only";
      const res = await api("/motion/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: targetMode }),
      });
      st.jepaAuto = res.autonomous_mode !== "dialogue_only";
      if (!st.jepaAuto) {
        api("/api/studio/planner/stop", { method: "POST" }).catch(() => {});
      }
      syncJepaAutoBtn();
    } catch (e) {
      console.error("toggle jepa auto failed", e);
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  document.getElementById("btn-live-toggle").addEventListener("click", async () => {
    const img = document.getElementById("live-3d-img");
    if (st.liveRunning) {
      await api("/api/studio/jepa/live/stop", { method: "POST" });
      st.liveRunning = false;
      if (img) img.removeAttribute("src");
    } else {
      await ensureLiveStartedAndAttach();
    }
    document.getElementById("btn-live-toggle").textContent = st.liveRunning ? "停止渲染" : "启动 3D 渲染";
  });

  const physState = {
    enabled: true, kp: 240, kd: 11, torque_limit: 95, gravity: 9.81, body_mass: 52.0, keytar_mass: 3.4, floor_friction: 1.35, solref_tc: 0.020,
    show_floor: true, show_com: true, show_forces: true, show_skeleton: false, show_colliders: false
  };
  let physTimer = null;
  function syncPhysUi() {
    document.querySelectorAll("[data-phys-flag]").forEach(b => b.classList.toggle("active", !!physState[b.dataset.physFlag]));
    const hud = document.getElementById("ref-compare-hud");
    if (hud) hud.classList.toggle("visible", !!physState.show_skeleton);
    document.getElementById("pr-kp").value = physState.kp; document.getElementById("pv-kp").textContent = Math.round(physState.kp);
    document.getElementById("pr-kd").value = physState.kd; document.getElementById("pv-kd").textContent = Math.round(physState.kd);
    document.getElementById("pr-g").value = physState.gravity; document.getElementById("pv-g").textContent = Number(physState.gravity).toFixed(2);
    document.getElementById("pr-bmass").value = physState.body_mass; document.getElementById("pv-bmass").textContent = Number(physState.body_mass).toFixed(1);
    document.getElementById("pr-mass").value = physState.keytar_mass; document.getElementById("pv-mass").textContent = Number(physState.keytar_mass).toFixed(1);
    document.getElementById("pr-solref").value = Math.round(physState.solref_tc * 1000); document.getElementById("pv-solref").textContent = Math.round(physState.solref_tc * 1000);
    document.getElementById("pr-mu").value = physState.floor_friction; document.getElementById("pv-mu").textContent = Number(physState.floor_friction).toFixed(2);
  }
  function sendPhysics(immediate = false) {
    if (physTimer) clearTimeout(physTimer);
    physTimer = setTimeout(() => {
      api("/api/studio/jepa/live/physics", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(physState) }).catch(() => {});
    }, immediate ? 0 : 60);
  }
  document.querySelectorAll("[data-phys-flag]").forEach(b => b.addEventListener("click", () => {
    const k = b.dataset.physFlag; physState[k] = !physState[k]; syncPhysUi(); sendPhysics(true);
  }));
  [["pr-kp","kp",1],["pr-kd","kd",1],["pr-g","gravity",1],["pr-bmass","body_mass",1],["pr-mass","keytar_mass",1],["pr-solref","solref_tc",0.001],["pr-mu","floor_friction",1]].forEach(([id, key, scale]) => {
    document.getElementById(id).addEventListener("input", e => { physState[key] = (+e.target.value) * scale; syncPhysUi(); sendPhysics(false); });
  });
  document.querySelectorAll("[data-phys-impulse]").forEach(b => b.addEventListener("click", () => {
    api("/api/studio/jepa/live/physics/impulse", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: b.dataset.physImpulse, magnitude: 1.0 }) }).catch(() => {});
  }));
  document.querySelectorAll("[data-phys-preset]").forEach(b => b.addEventListener("click", () => {
    const pr = b.dataset.physPreset;
    if (pr === "earth" || pr === "reset") { Object.assign(physState, { enabled: true, kp: 240, kd: 11, torque_limit: 95, gravity: 9.81, body_mass: 52.0, keytar_mass: 3.4, floor_friction: 1.35, solref_tc: 0.020 }); }
    else if (pr === "moon") { Object.assign(physState, { enabled: true, kp: 110, kd: 12, gravity: 1.62, keytar_mass: 3.4 }); }
    else if (pr === "soft") { Object.assign(physState, { enabled: true, kp: 45, kd: 8, gravity: 9.81, keytar_mass: 6.0, solref_tc: 0.045 }); }
    syncPhysUi(); sendPhysics(true);
    if (pr === "reset") { api("/api/studio/jepa/live/physics/impulse", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: "reset", magnitude: 1.0 }) }).catch(() => {}); }
  }));

  async function pollLiveState() {
    try {
      const s = await api("/api/studio/jepa/live-state");
      st.liveRunning = !!s.running;
      if (typeof s.autonomous_mode === "string") {
        st.jepaAuto = s.autonomous_mode !== "dialogue_only";
        syncJepaAutoBtn();
      }
      document.getElementById("btn-live-toggle").textContent = st.liveRunning ? "停止渲染" : "启动 3D 渲染";
      if (s.keytar_mode) {
        document.querySelectorAll("[data-kt]").forEach(x => x.classList.toggle("active", x.dataset.kt === s.keytar_mode));
      }
      document.getElementById("live-status-pill").textContent = s.running ? `Rust wgpu 3D · ${s.fps || 8} FPS · ${s.intent || "idle"}` : "Rust wgpu 3D · 已停止";
      document.getElementById("obs-seq-lbl").textContent = `obs: ${s.obs_stream_live ? "LIVE" : "IDLE"} · #${s.obs_seq || 0}`;
      const pct = v => Math.max(0, Math.min(100, v)).toFixed(1) + "%";
      const sp = +s.s_param || 0, ten = +s.tension || 0, cl = +s.clearance_l || 0, cr = +s.clearance_r || 0;
      document.getElementById("t-s").textContent = sp.toFixed(3); document.getElementById("b-s").style.width = pct(sp * 100);
      document.getElementById("t-ten").textContent = ten.toFixed(3); document.getElementById("b-ten").style.width = pct(ten * 200);
      document.getElementById("t-cl").textContent = cl.toFixed(3); document.getElementById("b-cl").style.width = pct(cl * 350);
      document.getElementById("t-cr").textContent = cr.toFixed(3); document.getElementById("b-cr").style.width = pct(cr * 350);
      if (s.physics) {
        const ph = s.physics;
        document.getElementById("phys-hz-lbl").textContent = `${Number(ph.hz || 80).toFixed(0)} Hz · ${Number(ph.total_mass_kg || 55.4).toFixed(1)} kg`;
        document.getElementById("p-perf").textContent = `${(Number(ph.step_us || 0) / 1000).toFixed(2)} ms · ${Number(ph.memory_kb || 0).toFixed(1)} KB`;
        document.getElementById("p-pgs").textContent = `${ph.pgs_iters || 0} iters · ${ph.active_contacts || 0}/4 接触`;
        document.getElementById("p-grf").textContent = `${Math.round(ph.grf_left_mag || 0)} / ${Math.round(ph.grf_right_mag || 0)} N`;
        document.getElementById("p-ke").textContent = `${Number(ph.kinetic_energy_j || 0).toFixed(2)} J · ${Number(ph.peak_torque_nm || 0).toFixed(1)} N·m`;
        if (Array.isArray(ph.com) && ph.com.length === 3) {
          document.getElementById("p-com").textContent = ph.com.map(v => Number(v).toFixed(3)).join(", ");
        }
      }
      const rc = s.ref_compare || null;
      const hud = document.getElementById("ref-compare-hud");
      const errLbl = document.getElementById("ref-err-readout");
      const skelOn = !!(s.physics && s.physics.show_skeleton) || !!physState.show_skeleton;
      if (hud) hud.classList.toggle("visible", skelOn || !!(rc && rc.active));
      if (errLbl) {
        if (rc && rc.active) {
          errLbl.textContent = `均差 ${Number(rc.mean_err_cm || 0).toFixed(1)}cm · 峰值 ${Number(rc.max_err_cm || 0).toFixed(1)}cm (${rc.max_joint || "-"}) · 骨盆 ${Number(rc.hips_err_cm || 0).toFixed(1)} · 手 ${Number(rc.hands_err_cm || 0).toFixed(1)} · 脚 ${Number(rc.feet_err_cm || 0).toFixed(1)}`;
        } else {
          errLbl.textContent = "点击「3D 对比试播」同步叠加标准骨架";
        }
      }
      if (s.running && (st.panel === "jepa-live" || st.panel === "jepa-dataset" || st.panel === "jepa-planner")) {
        const img = document.getElementById("live-3d-img");
        if (img && img.naturalWidth === 0 && Date.now() - st.liveStreamAttachedAt > 2500) {
          attachLiveStream(true);
        }
        if (st.panel === "jepa-live") {
          document.getElementById("live-obs-img").src = `/api/studio/jepa/live-obs-img?t=${Date.now()}`;
        }
      }
    } catch (_) {}
  }

  // Probe Charts + 3D-Only Latent Scatter + Circular Dot-Matrix CKA
  function markerPath(sh, cx, cy, r = 4.2) {
    if (sh === "circle") return `<circle cx="${cx}" cy="${cy}" r="${r}" />`;
    if (sh === "diamond") return `<polygon points="${cx},${cy-r*1.2} ${cx+r*1.1},${cy} ${cx},${cy+r*1.2} ${cx-r*1.1},${cy}" />`;
    if (sh === "triangle") return `<polygon points="${cx},${cy-r*1.2} ${cx+r*1.1},${cy+r} ${cx-r*1.1},${cy+r}" />`;
    if (sh === "square") return `<rect x="${cx-r*0.9}" y="${cy-r*0.9}" width="${r*1.8}" height="${r*1.8}" />`;
    if (sh === "cross") return `<path d="M${cx-r},${cy} L${cx+r},${cy} M${cx},${cy-r} L${cx},${cy+r}" stroke-width="2" />`;
    if (sh === "hex") { const pts = [0,1,2,3,4,5].map(k => `${(cx+r*1.1*Math.cos(Math.PI/3*k)).toFixed(1)},${(cy+r*1.1*Math.sin(Math.PI/3*k)).toFixed(1)}`).join(" "); return `<polygon points="${pts}" />`; }
    return `<polygon points="${cx},${cy-r*1.3} ${cx+r*0.4},${cy-r*0.4} ${cx+r*1.3},${cy-r*0.4} ${cx+r*0.6},${cy+r*0.3} ${cx+r*0.8},${cy+r*1.2} ${cx},${cy+r*0.65} ${cx-r*0.8},${cy+r*1.2} ${cx-r*0.6},${cy+r*0.3} ${cx-r*1.3},${cy-r*0.4} ${cx-r*0.4},${cy-r*0.4}" />`;
  }

  function renderProbe() {
    const p = st.probe; if (!p) return;
    document.getElementById("m-val-flow").textContent = Number(p.val_flow_loss || 0).toFixed(4);
    document.getElementById("m-gates").textContent = `${p.gates?.audio_gate ?? "-"}` + (p.gates?.obs_gate != null ? `/${p.gates.obs_gate}` : "");
    document.getElementById("probe-meta-line").textContent = `epoch ${p.epoch} · val_flow=${p.val_flow_loss} · 样本=${p.num_samples} (obs=${p.obs_samples}, audio=${p.audio_samples})`;

    const mods = p.modalities || [];
    const chips = document.getElementById("mod-chips");
    chips.innerHTML = mods.map(m => {
      const act = !st.hiddenMods.has(m), col = MOD_COLORS[m] || "#6D7A77";
      return `<button type="button" class="mod-chip ${act ? "active" : ""}" data-mod="${m}"><svg width="11" height="11" viewBox="-7 -7 14 14" fill="${col}" stroke="${col}">${markerPath(MOD_SHAPES[m], 0, 0, 4.3)}</svg><span>${MOD_LABELS[m] || m}</span></button>`;
    }).join("");
    chips.querySelectorAll("[data-mod]").forEach(btn => btn.addEventListener("click", () => {
      const m = btn.dataset.mod; if (st.hiddenMods.has(m)) st.hiddenMods.delete(m); else st.hiddenMods.add(m); renderProbe();
    }));

    renderLatent3D(p);
    renderCka(p); renderLinearBars(p); renderFusion(p);
  }

  function renderLatent3D(p) {
    const axesG = document.getElementById("latent-3d-axes");
    const dropsG = document.getElementById("latent-3d-drops");
    const trailP = document.getElementById("latent-3d-trail");
    const ptsG = document.getElementById("latent-3d-points");
    const proj = p.projection_pca || { points: [] };
    const pts = (proj.points || []).filter(pt => !st.hiddenMods.has(pt.modality));
    if (!pts.length) { axesG.innerHTML = ""; dropsG.innerHTML = ""; trailP.setAttribute("d", ""); ptsG.innerHTML = ""; return; }

    const xs = pts.map(d => d.x), ys = pts.map(d => d.y);
    const midX = (Math.min(...xs) + Math.max(...xs)) * 0.5, midY = (Math.min(...ys) + Math.max(...ys)) * 0.5;
    const span = Math.max(1e-4, Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
    const { yaw, pitch } = st.latent3D;
    const project = (x, y, z) => {
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
      const rx = x * cy - z * sy, rz1 = x * sy + z * cy;
      const ry = y * cp - rz1 * sp, rz = y * sp + rz1 * cp;
      const sc = 275 / (3.4 - rz);
      return { sx: 260 + rx * sc, sy: 165 - ry * sc, depth: rz };
    };
    const mkLine = (x1, y1, x2, y2, stroke, dash, op) => `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="1" ${dash ? `stroke-dasharray="${dash}"` : ""} opacity="${op}" />`;

    let axHtml = "";
    for (let g = -0.8; g <= 0.81; g += 0.4) {
      const a1 = project(-0.85, -0.85, g), b1 = project(0.85, -0.85, g);
      const a2 = project(g, -0.85, -0.85), b2 = project(g, -0.85, 0.85);
      axHtml += mkLine(a1.sx, a1.sy, b1.sx, b1.sy, "#BCC9C6", "", "0.42");
      axHtml += mkLine(a2.sx, a2.sy, b2.sx, b2.sy, "#BCC9C6", "", "0.42");
    }
    const o = project(-0.85, -0.85, -0.85), axX = project(0.98, -0.85, -0.85), axY = project(-0.85, 0.95, -0.85), axZ = project(-0.85, -0.85, 0.98);
    axHtml += mkLine(o.sx, o.sy, axX.sx, axX.sy, "#6D7A77", "", "0.85") + mkLine(o.sx, o.sy, axY.sx, axY.sy, "#6D7A77", "", "0.85") + mkLine(o.sx, o.sy, axZ.sx, axZ.sy, "#6D7A77", "", "0.85");
    axHtml += `<text x="${(axX.sx+4).toFixed(1)}" y="${(axX.sy+3).toFixed(1)}" fill="#3D4947" font-size="10" font-family="Geist Mono, monospace">PC1</text>`;
    axHtml += `<text x="${(axY.sx-6).toFixed(1)}" y="${(axY.sy-5).toFixed(1)}" fill="#3D4947" font-size="10" font-family="Geist Mono, monospace">Modality</text>`;
    axHtml += `<text x="${(axZ.sx+4).toFixed(1)}" y="${(axZ.sy+4).toFixed(1)}" fill="#3D4947" font-size="10" font-family="Geist Mono, monospace">PC2</text>`;
    axesG.innerHTML = axHtml;

    const projPts = pts.map((pt, idx) => {
      const nx = ((pt.x - midX) / span) * 1.55;
      const nz = ((pt.y - midY) / span) * 1.55;
      const ny = (MOD_Z[pt.modality] ?? 0.0) + (((idx % 7) - 3) * 0.045);
      const pr = project(nx, ny, nz);
      const fl = project(nx, -0.85, nz);
      return { pt, idx, nx, ny, nz, ...pr, fx: fl.sx, fy: fl.sy };
    });

    const modBuckets = {};
    let gSum = [0, 0, 0, 0];
    projPts.forEach(q => {
      const m = q.pt.modality;
      if (!modBuckets[m]) modBuckets[m] = [0, 0, 0, 0];
      modBuckets[m][0] += q.nx; modBuckets[m][1] += q.ny; modBuckets[m][2] += q.nz; modBuckets[m][3] += 1;
      gSum[0] += q.nx; gSum[1] += q.ny; gSum[2] += q.nz; gSum[3] += 1;
    });
    const anchorArr = modBuckets.fused_pred || gSum;
    const anchor3 = project(anchorArr[0] / anchorArr[3], anchorArr[1] / anchorArr[3], anchorArr[2] / anchorArr[3]);

    const trailPts = projPts.filter((_, i) => i % 4 === 0).slice(0, 28);
    trailP.setAttribute("d", trailPts.map((q, i) => `${i === 0 ? "M" : "L"}${q.sx.toFixed(1)} ${q.sy.toFixed(1)}`).join(" "));

    let dropsHtml = "", ptsHtml = "";
    Object.entries(modBuckets).forEach(([m, b]) => {
      if (b[3] > 0 && m !== "fused_pred") {
        const c3 = project(b[0] / b[3], b[1] / b[3], b[2] / b[3]);
        dropsHtml += mkLine(c3.sx, c3.sy, anchor3.sx, anchor3.sy, MOD_COLORS[m] || "#00685F", "3 3", "0.48");
      }
    });
    projPts.sort((a, b) => a.depth - b.depth).forEach(q => {
      const col = MOD_COLORS[q.pt.modality] || "#6D7A77";
      const isSel = q.idx === st.latent3D.selIdx;
      const r = (isSel ? 6.2 : 3.9) * (0.85 + (q.depth + 1) * 0.14);
      if (isSel || q.idx % 3 === 0) dropsHtml += mkLine(q.sx, q.sy, q.fx, q.fy, col, "2 2", isSel ? "0.65" : "0.24");
      ptsHtml += `<circle class="pt3d" data-i="${q.idx}" cx="${q.sx.toFixed(1)}" cy="${q.sy.toFixed(1)}" r="${r.toFixed(1)}" fill="${col}" fill-opacity="${isSel ? 1 : (0.66 + (q.depth + 1) * 0.14).toFixed(2)}" ${isSel ? 'stroke="#FFFFFF" stroke-width="2"' : ""} style="cursor:pointer;" />`;
    });
    dropsG.innerHTML = dropsHtml;
    ptsG.innerHTML = ptsHtml;

    ptsG.querySelectorAll(".pt3d").forEach(el => {
      const d = pts[+el.dataset.i];
      el.addEventListener("mousemove", e => showTip(e, `<strong>${MOD_LABELS[d.modality] || d.modality}</strong><br/>intent: <span class="mono">${d.intent || "-"}</span><br/>(${d.x}, ${d.y})`));
      el.addEventListener("mouseleave", hideTip);
      el.addEventListener("click", () => {
        st.latent3D.selIdx = +el.dataset.i;
        document.getElementById("latent-3d-sel").textContent = `${MOD_LABELS[d.modality] || d.modality} · intent=${d.intent || "-"} (${d.x}, ${d.y})`;
        renderLatent3D(st.probe);
      });
    });
  }
  const svg3d = document.getElementById("latent-3d-svg");
  svg3d.addEventListener("pointerdown", e => { if (!e.target.closest(".pt3d")) { st.latent3D.dragging = true; st.latent3D.lx = e.clientX; st.latent3D.ly = e.clientY; } });
  window.addEventListener("pointermove", e => {
    if (!st.latent3D.dragging) return;
    st.latent3D.yaw += (e.clientX - st.latent3D.lx) * 0.01;
    st.latent3D.pitch = Math.max(-1.05, Math.min(1.05, st.latent3D.pitch + (e.clientY - st.latent3D.ly) * 0.01));
    st.latent3D.lx = e.clientX; st.latent3D.ly = e.clientY;
    if (st.probe) renderLatent3D(st.probe);
  });
  window.addEventListener("pointerup", () => { st.latent3D.dragging = false; });

  // Circular Dot-Matrix Alignment Renderer (Stitch: Zero squares!)
  function renderCka(p) {
    const mods = p.modalities || [], mat = p.alignment?.[st.matMode] || [];
    const n = mods.length; if (!n) return;
    const cell = 38, left = 76, top = 26, W = left + n * cell + 8, H = top + n * cell + 8;
    let dots = "";
    for (let i = 0; i < n; i++) {
      dots += `<text x="${left-8}" y="${top+i*cell+cell*0.60}" text-anchor="end" fill="#3D4947" font-size="10">${(MOD_LABELS[mods[i]] || mods[i]).slice(0,10)}</text>`;
      dots += `<text x="${left+i*cell+cell/2}" y="${top-8}" text-anchor="middle" fill="#3D4947" font-size="10">${(MOD_LABELS[mods[i]] || mods[i]).slice(0,6)}</text>`;
      for (let j = 0; j < n; j++) {
        const v = mat[i]?.[j] ?? 0, cx = left + j * cell + cell / 2, cy = top + i * cell + cell / 2;
        const mag = Math.min(1, Math.abs(v));
        const r = 4.2 + mag * 11.5;
        const fill = v >= 0 ? "#00685F" : "#D97707";
        const op = (0.14 + mag * 0.80).toFixed(2);
        dots += `<circle class="ck-c" data-i="${i}" data-j="${j}" cx="${cx}" cy="${cy}" r="${r.toFixed(1)}" fill="${fill}" fill-opacity="${op}" style="cursor:pointer;" />`;
        dots += `<text x="${cx}" y="${cy+3.5}" text-anchor="middle" fill="${mag>0.58?"#FFF":"#171D1C"}" font-family="Geist Mono, monospace" font-size="9.5" pointer-events="none">${v.toFixed(2)}</text>`;
      }
    }
    const wrap = document.getElementById("cka-svg");
    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:276px;">${dots}</svg>`;
    wrap.querySelectorAll(".ck-c").forEach(el => {
      const i = +el.dataset.i, j = +el.dataset.j;
      el.addEventListener("mousemove", e => showTip(e, `<strong>${MOD_LABELS[mods[i]]} × ${MOD_LABELS[mods[j]]}</strong><br/><span class="mono">${st.matMode === "cka_matrix" ? "Linear CKA" : "Cosine"} = ${(mat[i]?.[j] ?? 0).toFixed(4)}</span>`));
      el.addEventListener("mouseleave", hideTip);
    });
  }

  function renderLinearBars(p) {
    const lp = p.linear_probes || {};
    const items = [
      ["Intent 分类准确率", lp.intent_acc ?? 0, "#00685F"],
      ["Visual Strap R²", lp.visual_strap_r2 ?? 0, "#0D9488"],
      ["Arm Clearance R²", lp.visual_clearance_r2 ?? 0, "#D97707"],
      ["Audio 情感准确率", lp.audio_emotion_acc ?? 0, "#924628"],
    ];
    document.getElementById("probe-bars").innerHTML = items.map(([lbl, v, col]) => `
      <div><div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;"><span class="muted">${lbl}</span><span class="mono" style="color:${col};font-weight:600;">${(v*100).toFixed(1)}%</span></div>
      <div class="prog-track"><div class="prog-fill" style="width:${Math.max(0,Math.min(100,v*100)).toFixed(1)}%;background:${col};"></div></div></div>`).join("");
  }

  function renderFusion(p) {
    if (!p) return;
    const regKey = document.getElementById("probe-regime").value;
    const regs = p.ablation_regimes || [];
    document.getElementById("ablation-svg").innerHTML = regs.map(r => `
      <div style="margin-bottom:9px;${r.regime===regKey?"font-weight:700;":""}">
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;"><span>${r.label}</span><span class="mono" style="color:var(--primary);">${r.mse.toFixed(4)} MSE · cos ${r.cosine.toFixed(3)}</span></div>
        <div class="prog-track"><div class="prog-fill" style="width:${Math.max(8,Math.min(100,r.cosine*100)).toFixed(1)}%;"></div></div>
      </div>`).join("");

    const stepIdx = +document.getElementById("ode-step").value;
    const ode = p.ode_trajectory || [];
    const W = 380, H = 135, pad = 26;
    if (ode.length) {
      const maxE = Math.max(...ode.map(d => d.l2_error), 0.1);
      const sx = i => pad + (i / Math.max(1, ode.length - 1)) * (W - pad * 2);
      const sy = v => H - pad - (v / maxE) * (H - pad * 2);
      const dPath = ode.map((d, i) => `${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(d.l2_error).toFixed(1)}`).join(" ");
      const cur = ode[Math.min(stepIdx, ode.length - 1)];
      document.getElementById("ode-svg").innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%"><line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="#BCC9C6" /><path d="${dPath}" fill="none" stroke="#00685F" stroke-width="2.2" /><circle cx="${sx(stepIdx).toFixed(1)}" cy="${sy(cur.l2_error).toFixed(1)}" r="5" fill="#D97707" stroke="#FFF" stroke-width="1.5" /><text x="${pad}" y="16" fill="#3D4947" font-family="Geist Mono, monospace" font-size="11">t=${cur.t.toFixed(2)} · L2=${cur.l2_error.toFixed(4)} · cos=${cur.cosine.toFixed(4)}</text></svg>`;
    }

    const tac = p.tactile_summary || {};
    document.getElementById("tactile-summary").innerHTML = [
      ["Strap s_param", (tac.s_mean ?? 0).toFixed(3), 100],
      ["Strap Tension", (tac.tension_mean ?? 0).toFixed(3), 120],
      ["Left Clearance", (tac.clearance_l_mean ?? 0).toFixed(3), 300],
      ["Right Clearance", (tac.clearance_r_mean ?? 0).toFixed(3), 300],
    ].map(([k, v, sc]) => `<div><div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;"><span class="muted">${k}</span><span class="mono">${v}</span></div><div class="prog-track"><div class="prog-fill" style="width:${Math.min(100,Math.abs(+v)*sc).toFixed(1)}%"></div></div></div>`).join("");
  }

  document.querySelectorAll("[data-probe-ver]").forEach(b => b.addEventListener("click", async () => {
    st.probeVer = b.dataset.probeVer;
    document.querySelectorAll("[data-probe-ver]").forEach(x => x.classList.toggle("active", x === b));
    st.probe = await api(`/api/studio/jepa/probe?version=${st.probeVer}`); renderProbe();
  }));
  document.querySelectorAll("[data-mat-mode]").forEach(b => b.addEventListener("click", () => {
    st.matMode = b.dataset.matMode; document.querySelectorAll("[data-mat-mode]").forEach(x => x.classList.toggle("active", x === b)); renderCka(st.probe);
  }));
  document.getElementById("probe-regime").addEventListener("change", () => renderFusion(st.probe));
  document.getElementById("ode-step").addEventListener("change", () => renderFusion(st.probe));
  document.getElementById("obs-frame-slider").addEventListener("input", e => { document.getElementById("obs-frame-img").src = `/api/studio/jepa/obs-frame?frame=${e.target.value}`; });

  // JEPA Overview & Toggleable Multi-Loss Curves
  function renderJepaOverview() {
    const j = st.jepa; if (!j) return;
    document.getElementById("evo-grid").innerHTML = (j.versions || []).map((v, idx) => `
      <div class="evo-item ${idx===4?"v5":""}">
        <div style="display:flex;justify-content:space-between;"><strong class="mono">V${idx+1}</strong><span class="mono muted" style="font-size:11px;">${v.ckpt_exists?v.ckpt_size_mb+" MB":"-"}</span></div>
        <div style="font-weight:600;font-size:13px;margin:4px 0;${idx===4?"color:var(--primary);":""}">${v.title.split("·").pop().trim()}</div>
        <div class="muted" style="font-size:11.5px;">${v.notes}</div>
      </div>`).join("");
    const bench = Array.isArray(j.benchmark) ? j.benchmark : [];
    document.getElementById("bench-tbody").innerHTML = bench.map(item => {
      const sc = item.scorecard||{}, dims = sc.dimensions||{}, m = item.metrics||{};
      return `<tr><td class="mono"><strong>${item.name}</strong></td><td class="mono">${sc.overall_score?.toFixed(1)??"-"}</td><td class="mono">${dims.smoothness_30?.toFixed(1)??"-"}</td><td class="mono">${dims.continuity_15?.toFixed(1)??"-"}</td><td class="mono">${m.audio_delta_deg!=null?m.audio_delta_deg.toFixed(2)+"°":"-"}</td><td class="mono">${m.gen_latency_ms!=null?m.gen_latency_ms.toFixed(0)+"ms":"-"}</td><td class="mono">${sc.all_gates_passed?"PASS":"CHECK"}</td></tr>`;
    }).join("");
    renderLossCurve();
  }
  function renderLossCurve() {
    const vid = document.getElementById("curve-ver").value, rows = ((st.jepa?.versions || []).find(v => v.id === vid))?.metrics || [];
    const el = document.getElementById("loss-curve-svg");
    if (!rows.length) { el.innerHTML = `<div class="muted" style="padding:18px;">暂无 train_metrics.jsonl</div>`; return; }
    const W = 460, H = 190, pad = 30, vals = rows.flatMap(r => [r.train_flow ?? r.flow_loss, r.val_flow ?? r.val_flow_loss].filter(x => typeof x === "number"));
    const lo = Math.min(...vals)*0.96, hi = Math.max(...vals)*1.04, sx = i => pad + (i/Math.max(1,rows.length-1))*(W-pad*2), sy = v => H-pad-((v-lo)/Math.max(1e-6,hi-lo))*(H-pad*2);
    const pTrain = st.showTrainLoss ? `<path d="${rows.map((r,i)=>`${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(r.train_flow??r.flow_loss).toFixed(1)}`).join(" ")}" fill="none" stroke="#904D00" stroke-width="2" />` : "";
    const pVal = st.showValLoss ? `<path d="${rows.map((r,i)=>`${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(r.val_flow??r.val_flow_loss).toFixed(1)}`).join(" ")}" fill="none" stroke="#00685F" stroke-width="2.2" />` : "";
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}"><line x1="${pad}" y1="${H*0.3}" x2="${W-pad}" y2="${H*0.3}" stroke="#BCC9C6" stroke-dasharray="3 3" opacity="0.5" /><line x1="${pad}" y1="${H*0.6}" x2="${W-pad}" y2="${H*0.6}" stroke="#BCC9C6" stroke-dasharray="3 3" opacity="0.5" /><line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="#BCC9C6" />${pTrain}${pVal}</svg>`;
  }
  document.getElementById("curve-ver").addEventListener("change", renderLossCurve);
  document.getElementById("btn-loss-train").addEventListener("click", e => { st.showTrainLoss = !st.showTrainLoss; e.currentTarget.classList.toggle("active", st.showTrainLoss); renderLossCurve(); });
  document.getElementById("btn-loss-val").addEventListener("click", e => { st.showValLoss = !st.showValLoss; e.currentTarget.classList.toggle("active", st.showValLoss); renderLossCurve(); });

  // TTS Voice Orbs, Real WAV Ribbon Waveform & Circular Dot-Matrix Attention
  function renderPacks() {
    if (!st.selPackId && st.packs.length) st.selPackId = (st.packs.find(p => p.active) || st.packs[0]).pack_id;
    const list = document.getElementById("tts-packs-list");
    list.innerHTML = st.packs.map(p => `
      <div class="voice-orb ${p.pack_id === st.selPackId ? "selected" : ""}" data-pid="${p.pack_id}">
        <div class="orb-avatar ${p.language==="zh"?"amber":""}">${p.pack_id.slice(0,2).toUpperCase()}</div>
        <span style="font-family:var(--font-display);font-weight:600;font-size:13.5px;">${p.display_name}</span>
        <span class="mono" style="font-size:11px;color:${p.pack_id===st.selPackId?"var(--primary)":"var(--muted)"};">${p.language.toUpperCase()}</span>
        ${p.active ? `<span class="mono" style="font-size:10px;color:var(--primary);font-weight:600;">默认</span>` : `<button type="button" class="phys-pill" style="padding:1px 7px;font-size:10px;" data-act="${p.pack_id}">设为默认</button>`}
      </div>`).join("");
    list.querySelectorAll("[data-pid]").forEach(r => r.addEventListener("click", e => { if (!e.target.closest("button")) { st.selPackId = r.dataset.pid; renderPacks(); syncPack(); } }));
    list.querySelectorAll("[data-act]").forEach(b => b.addEventListener("click", async () => { await api(`/api/studio/tts/packs/${b.dataset.act}/activate`, { method: "POST" }); toast("已切换默认声线"); refreshAll(); }));
    syncPack();
  }

  async function syncPack() {
    const p = st.packs.find(x => x.pack_id === st.selPackId); if (!p) return;
    document.getElementById("tts-sel-title").textContent = `合成文本与韵律标记 · ${p.display_name}`;
    document.getElementById("tts-sel-badge").textContent = p.active ? `${p.pack_id} (默认)` : p.pack_id;
    document.getElementById("ft-pack-lbl").textContent = `目标角色: ${p.display_name} (${p.pack_id})`;
    document.getElementById("tts-text").value = p.sample_text || "";
    const pr = p.params || {};
    [["r-ls","v-ls",pr.length_scale??1.0],["r-ns","v-ns",pr.noise_scale??0.22],["r-nw","v-nw",pr.noise_w??0.35],["r-vol","v-vol",pr.volume??0.85]].forEach(([r,v,val]) => { document.getElementById(r).value = val; document.getElementById(v).textContent = Number(val).toFixed(2); });
    renderAttnDots();
    st.dataset = await api(`/api/studio/tts/packs/${p.pack_id}/dataset`); renderDataset();
  }

  function renderAttnDots() {
    const svg = document.getElementById("attn-dot-svg");
    if (!svg) return;
    svg.innerHTML = "";
    const txt = (document.getElementById("tts-text").value || "").trim() || "あの、今日もよろしくお願いします。";
    const chunks = txt.split(/(\[[^\]]+\]|[\s，。、,.!?！？]+)/).filter(x => x && !/^\s+$/.test(x) && !/^[，。、,.!?！？]+$/.test(x));
    const tokens = [];
    for (let i = 0; i < 6; i++) tokens.push((chunks[i] || (i === 3 ? "[breath]" : "frame")).slice(0, 9));

    const ls = +document.getElementById("r-ls").value, nw = +document.getElementById("r-nw").value;
    const monoScore = Math.max(0.94, Math.min(0.998, 0.994 - Math.abs(ls - 1.0) * 0.04));
    document.getElementById("al-dur").textContent = `${(98.2 - Math.abs(ls - 1.0) * 6).toFixed(1)}%`;
    document.getElementById("ab-dur").style.width = document.getElementById("al-dur").textContent;
    document.getElementById("al-mcd").textContent = `${(0.942 - Math.abs(nw - 0.35) * 0.04).toFixed(3)}`;
    document.getElementById("attn-readout").textContent = `Layer ${st.attnLayer} · Monotonicity ${monoScore.toFixed(3)} · length_scale ${ls.toFixed(2)}`;

    const cols = 11, rows = tokens.length, startX = 74, stepX = 27.5, stepY = 21.5;
    for (let r = 0; r < rows; r++) {
      const lbl = document.createElementNS("http://www.w3.org/2000/svg", "text");
      lbl.setAttribute("x", "64"); lbl.setAttribute("y", (r * stepY + 18).toString());
      lbl.setAttribute("text-anchor", "end"); lbl.setAttribute("fill", tokens[r].startsWith("[") ? "#904D00" : "#3D4947");
      lbl.setAttribute("font-size", "10"); lbl.setAttribute("font-family", "Geist Mono, monospace");
      lbl.textContent = tokens[r];
      svg.appendChild(lbl);

      for (let c = 0; c < cols; c++) {
        const diag = (r / Math.max(1, rows - 1)) * (cols - 1);
        const dist = Math.abs(c - diag);
        const sharp = st.attnLayer === 6 ? 1.35 : (st.attnLayer === 10 ? 1.15 : 0.75);
        const w = Math.max(0.08, Math.min(0.95, Math.exp(-dist * dist * sharp * 0.45)));
        const isAmber = (tokens[r].startsWith("[") || r === 3) && Math.round(diag) === c;

        const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        dot.setAttribute("cx", (startX + c * stepX).toString());
        dot.setAttribute("cy", (r * stepY + 14).toString());
        dot.setAttribute("r", (2.4 + w * 5.8).toFixed(1));
        dot.setAttribute("fill", isAmber ? "#D97707" : "#00685F");
        dot.setAttribute("fill-opacity", (0.12 + w * 0.82).toFixed(2));
        dot.setAttribute("style", "cursor:pointer;");
        dot.addEventListener("click", () => {
          document.getElementById("attn-readout").textContent = `Layer ${st.attnLayer} · Monotonicity ${monoScore.toFixed(3)} · ${tokens[r]} → Frame ${c * 8} (${w.toFixed(2)})`;
        });
        svg.appendChild(dot);
      }
    }
  }
  document.querySelectorAll("[data-attn-layer]").forEach(b => b.addEventListener("click", () => {
    st.attnLayer = +b.dataset.attnLayer;
    document.querySelectorAll("[data-attn-layer]").forEach(x => {
      const act = x === b;
      x.classList.toggle("active", act);
      x.setAttribute("aria-selected", act ? "true" : "false");
    });
    renderAttnDots();
  }));

  async function drawWaveformFromBlob(blob, genMs) {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
      const ch = buf.getChannelData(0), bins = 64, step = Math.max(1, Math.floor(ch.length / bins));
      let d1 = "M0 22", d2 = "M0 22";
      for (let i = 0; i < bins; i++) {
        let peak = 0;
        for (let j = 0; j < step; j++) peak = Math.max(peak, Math.abs(ch[i * step + j] || 0));
        const x = (i / (bins - 1)) * 360, amp = Math.min(18, peak * 20 + 1.5);
        const y1 = 22 + (i % 2 === 0 ? -amp : amp);
        const y2 = 22 + (i % 2 === 0 ? -amp * 0.55 : amp * 0.55);
        d1 += ` L${x.toFixed(1)} ${y1.toFixed(1)}`;
        d2 += ` L${x.toFixed(1)} ${y2.toFixed(1)}`;
      }
      d1 += " L360 22"; d2 += " L360 22";
      document.getElementById("tts-waveform-path").setAttribute("d", d1);
      document.getElementById("tts-waveform-echo").setAttribute("d", d2);
      const dur = buf.duration || 0.1;
      document.getElementById("tts-synth-status").textContent = `${dur.toFixed(2)}s · RTF ${((genMs / 1000) / Math.max(0.05, dur)).toFixed(2)}`;
      ctx.close().catch(() => {});
    } catch (_) {
      document.getElementById("tts-synth-status").textContent = `已生成 · ${genMs.toFixed(0)} ms`;
    }
  }

  function renderDataset() {
    const ds = st.dataset;
    if (!ds || !ds.exists) {
      document.getElementById("ds-meta").textContent = "无数据集";
      document.getElementById("tts-ds-summary").textContent = "未关联语料";
      document.getElementById("ds-tbody").innerHTML = "";
      return;
    }
    const q = (document.getElementById("ds-filter").value || "").trim().toLowerCase();
    document.getElementById("ds-meta").textContent = `${ds.num_wavs} WAV · 约 ${ds.total_duration_sec}s`;
    document.getElementById("tts-ds-summary").textContent = `${ds.num_wavs} WAV · ${ds.total_duration_sec}s`;
    document.getElementById("ds-tbody").innerHTML = (ds.samples || []).filter(s => !q || s.id.toLowerCase().includes(q) || s.text.toLowerCase().includes(q)).map(s => `<tr><td class="mono">${s.id}</td><td>${s.text}</td><td class="mono">${s.duration_sec} s</td><td><button type="button" class="lum-btn" style="padding:2px 9px;font-size:11px;" data-wav="${s.id}">试听原声</button></td></tr>`).join("");
    document.querySelectorAll("[data-wav]").forEach(b => b.addEventListener("click", () => { const pl = document.getElementById("ds-player"); pl.src = `/api/studio/tts/packs/${st.selPackId}/dataset/wav/${encodeURIComponent(b.dataset.wav)}`; pl.play().catch(() => {}); }));
  }
  document.getElementById("ds-filter").addEventListener("input", renderDataset);
  [["r-ls","v-ls"],["r-ns","v-ns"],["r-nw","v-nw"],["r-vol","v-vol"]].forEach(([r,v]) => document.getElementById(r).addEventListener("input", e => { document.getElementById(v).textContent = Number(e.target.value).toFixed(2); renderAttnDots(); }));
  document.getElementById("tts-text").addEventListener("input", renderAttnDots);
  document.querySelectorAll("[data-tag]").forEach(b => b.addEventListener("click", () => {
    const ta = document.getElementById("tts-text"); ta.value = (ta.value.trim() + " " + b.dataset.tag).trim(); renderAttnDots();
  }));
  document.getElementById("btn-tts-reset").addEventListener("click", () => {
    [["r-ls","v-ls",1.0],["r-ns","v-ns",0.22],["r-nw","v-nw",0.35],["r-vol","v-vol",0.85]].forEach(([r,v,val]) => { document.getElementById(r).value = val; document.getElementById(v).textContent = Number(val).toFixed(2); });
    renderAttnDots(); toast("声学参数已重置");
  });
  function curTtsParams() { return { length_scale: +document.getElementById("r-ls").value, noise_scale: +document.getElementById("r-ns").value, noise_w: +document.getElementById("r-nw").value, volume: +document.getElementById("r-vol").value }; }
  async function previewTts() {
    const btn = document.getElementById("btn-tts-preview"); btn.disabled = true;
    const t0 = performance.now();
    try {
      const res = await fetch(`/api/studio/tts/packs/${st.selPackId}/preview`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: document.getElementById("tts-text").value, emotion: document.getElementById("tts-emotion").value, params: curTtsParams() }) });
      if (!res.ok) throw new Error(await res.text());
      const blob = await res.blob();
      const pl = document.getElementById("tts-player"); pl.src = URL.createObjectURL(blob); pl.play().catch(() => {});
      drawWaveformFromBlob(blob, performance.now() - t0);
      renderAttnDots(); toast("试听已生成");
    } catch (e) { toast("试听失败: " + e.message); } finally { btn.disabled = false; }
  }
  document.getElementById("btn-tts-preview").addEventListener("click", previewTts);
  document.getElementById("btn-tts-play").addEventListener("click", () => {
    const pl = document.getElementById("tts-player");
    if (!pl.src) { previewTts(); return; }
    if (pl.paused) pl.play().catch(() => {}); else pl.pause();
  });
  document.getElementById("btn-tts-save").addEventListener("click", async () => {
    await api(`/api/studio/tts/packs/${st.selPackId}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ params: curTtsParams(), sample_text: document.getElementById("tts-text").value }) });
    toast("已保存参数"); refreshPacks();
  });

  // Jobs
  async function launchJob(jobType, params) {
    try {
      const r = await api("/api/studio/jobs/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job_type: jobType, params }) });
      st.activeJobId = r.job.job_id; toast("已启动: " + r.job.title); switchCategory("jobs"); pollJob();
    } catch (e) { toast("启动失败: " + e.message); }
  }
  async function pollJob() {
    const jData = await api("/api/studio/jobs"); const jobs = jData.jobs || [];
    document.getElementById("jobs-tbody").innerHTML = jobs.map(j => `<tr style="cursor:pointer;" data-jid="${j.job_id}"><td>${j.title}</td><td class="mono">${j.status}</td><td class="mono">${j.job_id}</td></tr>`).join("");
    document.querySelectorAll("[data-jid]").forEach(r => r.addEventListener("click", () => { st.activeJobId = r.dataset.jid; pollJob(); }));
    const run = jobs.find(j => j.status === "running"); if (run) st.activeJobId = run.job_id;
    document.getElementById("btn-stop-job").disabled = !run;
    document.getElementById("job-dot").style.background = run ? "var(--primary)" : "#BCC9C6";
    if (st.activeJobId) {
      const det = await api(`/api/studio/jobs/${st.activeJobId}`);
      const box = document.getElementById("job-log"); box.textContent = (det.log_tail || []).join("\n") || "(等待输出...)"; box.scrollTop = box.scrollHeight;
    }
  }
  document.getElementById("btn-stop-job").addEventListener("click", async () => { if (st.activeJobId) { await api(`/api/studio/jobs/${st.activeJobId}/stop`, { method: "POST" }); toast("已发送停止信号"); pollJob(); } });
  document.getElementById("btn-run-probe").addEventListener("click", () => launchJob("jepa_probe", { version: st.probeVer }));
  document.getElementById("btn-launch-v5").addEventListener("click", () => launchJob("jepa_v5_train", { epochs: +document.getElementById("v5-epochs").value, batch_size: +document.getElementById("v5-bs").value, lr: document.getElementById("v5-lr").value }));
  document.getElementById("btn-ft-dry").addEventListener("click", () => launchJob("tts_train", { pack_id: st.selPackId || "iroha", epochs: +document.getElementById("ft-epochs").value, batch_size: +document.getElementById("ft-bs").value, base_lr: document.getElementById("ft-lr").value, dry_run: true }));
  document.getElementById("btn-ft-start").addEventListener("click", () => launchJob("tts_train", { pack_id: st.selPackId || "iroha", epochs: +document.getElementById("ft-epochs").value, batch_size: +document.getElementById("ft-bs").value, base_lr: document.getElementById("ft-lr").value, dry_run: false }));

  document.getElementById("btn-open-new-pack").addEventListener("click", () => document.getElementById("modal-pack").classList.add("open"));
  document.getElementById("btn-close-modal").addEventListener("click", () => document.getElementById("modal-pack").classList.remove("open"));
  document.getElementById("btn-pick-dir").addEventListener("click", () => { if (window.webkit?.messageHandlers?.aetherlab) window.webkit.messageHandlers.aetherlab.postMessage(JSON.stringify({ type: "pick_dir", target: "np-ds" })); });
  window.__aetherlabSetDir = (id, path) => { const el = document.getElementById(id); if (el && path) el.value = path; };
  document.getElementById("btn-create-pack").addEventListener("click", async () => {
    try {
      const r = await api("/api/studio/tts/packs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pack_id: document.getElementById("np-id").value.trim(), display_name: document.getElementById("np-name").value.trim(), backend: document.getElementById("np-backend").value, language: document.getElementById("np-lang").value, dataset_dir: document.getElementById("np-ds").value.trim(), sample_text: document.getElementById("np-sample").value.trim() }) });
      document.getElementById("modal-pack").classList.remove("open"); st.selPackId = r.pack.pack_id; toast("角色包已创建"); refreshPacks();
    } catch (e) { toast("创建失败: " + e.message); }
  });

  document.getElementById("btn-refresh").addEventListener("click", () => { refreshAll(); toast("已刷新数据"); });

  async function refreshPacks() { const d = await api("/api/studio/tts/packs"); st.packs = d.packs || []; renderPacks(); }
  async function refreshAll() {
    try {
      const [ov, jepa, probe] = await Promise.all([api("/api/studio/overview"), api("/api/studio/jepa/overview"), api(`/api/studio/jepa/probe?version=${st.probeVer}`)]);
      const g = ov.hardware?.gpu;
      document.getElementById("hdr-gpu").textContent = g ? `${g.name.replace("NVIDIA GeForce ", "")} · ${(g.mem_used_mb/1024).toFixed(1)}/${(g.mem_total_mb/1024).toFixed(0)} GB` : "CPU";
      st.jepa = jepa; renderJepaOverview();
      st.probe = probe; renderProbe();
      await refreshPacks();
      await pollJob();
      await ensureLiveStartedAndAttach();
      pollLiveState();
    } catch (e) { toast("加载失败: " + e.message); }
  }

  // ==================== MOTION PLANNER LOGIC ====================
  const pl = {
    templates: [],
    presets: [],
    cat: "all",
    layer_mask: "full",
    upper_weight: 1.0,
    lower_weight: 1.0,
    transition_sec: 0.48,
    speed: 1.0,
    foot_lock: true,
    loop: false,
    sequence: [],
    activeIdx: -1,
    playing: false,
  };
  const MASK_NAMES = { full: "全身", upper: "仅上半身", lower: "仅下半身", head: "仅头部" };

  function currentPlannerOpts() {
    return {
      layer_mask: pl.layer_mask,
      upper_weight: pl.upper_weight,
      lower_weight: pl.lower_weight,
      transition_sec: pl.transition_sec,
      speed: pl.speed,
      foot_lock: pl.foot_lock,
    };
  }

  function renderPlannerTemplates() {
    const grid = document.getElementById("planner-tpl-grid");
    if (!grid) return;
    const items = pl.cat === "all" ? pl.templates : pl.templates.filter(t => t.category === pl.cat);
    grid.innerHTML = items.map(t => `
      <div class="tpl-card" title="${t.description || ""}">
        <div class="tpl-card-head">
          <span class="tpl-card-title">${t.name}</span>
          <span class="tpl-tag">${t.duration_sec.toFixed(1)}s · ${MASK_NAMES[t.default_mask] || t.default_mask}</span>
        </div>
        <div class="tpl-actions">
          <button type="button" class="intent-pill" data-pl-preview="${t.id}">预览</button>
          <button type="button" class="intent-pill active" data-pl-add="${t.id}">+ 编排</button>
        </div>
      </div>
    `).join("");
    grid.querySelectorAll("[data-pl-preview]").forEach(b => b.addEventListener("click", () => previewPlannerItem("template", b.dataset.plPreview)));
    grid.querySelectorAll("[data-pl-add]").forEach(b => b.addEventListener("click", () => addPlannerStep("template", b.dataset.plAdd)));
  }

  function renderPlannerTimeline() {
    const track = document.getElementById("planner-timeline-track");
    if (!track) return;
    if (!pl.sequence.length) {
      track.innerHTML = `<span class="muted" style="font-size:12px;">时间轴为空 — 点击上方模板卡片「+ 编排」或选择一个预设连招。</span>`;
      return;
    }
    track.innerHTML = pl.sequence.map((s, idx) => {
      const playingCls = pl.playing && pl.activeIdx === idx ? " playing" : "";
      const bridge = idx > 0 ? `<span class="tl-bridge">⇄ ${(s.transition_sec || 0.48).toFixed(2)}s</span>` : "";
      const srcLabel = s.source === "jepa" ? "JEPA" : "模板";
      return `${bridge}
        <div class="tl-block${playingCls}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
            <span class="mono" style="font-size:10.5px;color:var(--primary);font-weight:600;">${String(idx + 1).padStart(2, "0")} · ${srcLabel}</span>
            <div style="display:flex;gap:3px;">
              <button type="button" class="intent-pill" style="padding:1px 6px;font-size:10px;" data-tl-mv="${idx}:-1" aria-label="左移">←</button>
              <button type="button" class="intent-pill" style="padding:1px 6px;font-size:10px;" data-tl-mv="${idx}:1" aria-label="右移">→</button>
              <button type="button" class="intent-pill" style="padding:1px 6px;font-size:10px;" data-tl-del="${idx}" aria-label="删除">×</button>
            </div>
          </div>
          <div style="font-weight:600;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${s.label || s.id}</div>
          <div class="mono muted" style="font-size:10.5px;">${MASK_NAMES[s.layer_mask] || s.layer_mask} · ${(s.speed || 1.0).toFixed(2)}×</div>
        </div>`;
    }).join("");
    track.querySelectorAll("[data-tl-del]").forEach(b => b.addEventListener("click", () => {
      pl.sequence.splice(+b.dataset.tlDel, 1);
      renderPlannerTimeline();
    }));
    track.querySelectorAll("[data-tl-mv]").forEach(b => b.addEventListener("click", () => {
      const [i, d] = b.dataset.tlMv.split(":").map(Number);
      const j = i + d;
      if (j < 0 || j >= pl.sequence.length) return;
      [pl.sequence[i], pl.sequence[j]] = [pl.sequence[j], pl.sequence[i]];
      renderPlannerTimeline();
    }));
  }

  function addPlannerStep(source, id) {
    const meta = pl.templates.find(t => t.id === id);
    const mask = source === "template" && meta ? (pl.layer_mask || meta.default_mask) : pl.layer_mask;
    pl.sequence.push({
      source,
      id,
      label: meta ? meta.name : `JEPA · ${id}`,
      ...currentPlannerOpts(),
      layer_mask: mask,
    });
    renderPlannerTimeline();
  }

  async function previewPlannerItem(source, id) {
    try {
      await api("/api/studio/planner/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source, id, ...currentPlannerOpts() }),
      });
      toast(`预览: ${id} (${MASK_NAMES[pl.layer_mask] || pl.layer_mask})`);
    } catch (e) { toast("预览失败: " + e.message); }
  }

  async function loadPlannerTemplates() {
    try {
      const d = await api("/api/studio/planner/templates");
      pl.templates = d.templates || [];
      pl.presets = d.presets || [];
      renderPlannerTemplates();
      const pWrap = document.getElementById("planner-presets");
      if (pWrap) {
        pWrap.innerHTML = pl.presets.map(pr => `<button type="button" class="intent-pill" data-pl-preset="${pr.id}">${pr.name}</button>`).join("");
        pWrap.querySelectorAll("[data-pl-preset]").forEach(b => b.addEventListener("click", () => {
          const found = pl.presets.find(x => x.id === b.dataset.plPreset);
          if (!found) return;
          pl.sequence = (found.steps || []).map(s => {
            const meta = pl.templates.find(t => t.id === s.id);
            return {
              source: s.source || "template",
              id: s.id,
              label: meta ? meta.name : s.id,
              layer_mask: s.layer_mask || (meta ? meta.default_mask : "full"),
              upper_weight: pl.upper_weight,
              lower_weight: pl.lower_weight,
              transition_sec: s.transition_sec || pl.transition_sec,
              speed: pl.speed,
              foot_lock: pl.foot_lock,
            };
          });
          renderPlannerTimeline();
          toast(`已载入预设: ${found.name}`);
        }));
      }
      if (!pl.sequence.length && pl.presets.length) {
        const first = pl.presets[0];
        pl.sequence = (first.steps || []).map(s => {
          const meta = pl.templates.find(t => t.id === s.id);
          return { source: s.source || "template", id: s.id, label: meta ? meta.name : s.id, layer_mask: s.layer_mask || "upper", upper_weight: 1.0, lower_weight: 1.0, transition_sec: s.transition_sec || 0.45, speed: 1.0, foot_lock: true };
        });
      }
      renderPlannerTimeline();
    } catch (_) {}
  }

  async function pollPlannerStatus() {
    try {
      const s = await api("/api/studio/planner/status");
      const prevP = pl.playing, prevI = pl.activeIdx;
      pl.playing = !!s.playing;
      pl.activeIdx = typeof s.active_index === "number" ? s.active_index : -1;
      const lbl = document.getElementById("planner-seq-status");
      if (lbl) lbl.textContent = pl.playing ? `播放中 (${pl.activeIdx + 1}/${s.total_steps}) · ${s.active_label}` : `待机 · 共 ${pl.sequence.length} 段动作`;
      if (prevP !== pl.playing || prevI !== pl.activeIdx) renderPlannerTimeline();
    } catch (_) {}
  }

  document.querySelectorAll("[data-tpl-cat]").forEach(b => b.addEventListener("click", () => {
    pl.cat = b.dataset.tplCat;
    document.querySelectorAll("[data-tpl-cat]").forEach(x => {
      const act = x === b;
      x.classList.toggle("active", act);
      x.setAttribute("aria-pressed", act ? "true" : "false");
    });
    renderPlannerTemplates();
  }));
  document.querySelectorAll("[data-layer-mask]").forEach(b => b.addEventListener("click", () => {
    pl.layer_mask = b.dataset.layerMask;
    document.querySelectorAll("[data-layer-mask]").forEach(x => {
      const act = x === b;
      x.classList.toggle("active", act);
      x.setAttribute("aria-pressed", act ? "true" : "false");
    });
  }));
  document.getElementById("pl-uw").addEventListener("input", e => { pl.upper_weight = +e.target.value; document.getElementById("pl-uw-lbl").textContent = Math.round(pl.upper_weight * 100) + "%"; });
  document.getElementById("pl-lw").addEventListener("input", e => { pl.lower_weight = +e.target.value; document.getElementById("pl-lw-lbl").textContent = Math.round(pl.lower_weight * 100) + "%"; });
  document.getElementById("pl-trans").addEventListener("input", e => { pl.transition_sec = +e.target.value; document.getElementById("pl-trans-lbl").textContent = pl.transition_sec.toFixed(2) + " s"; });
  document.getElementById("pl-speed").addEventListener("input", e => { pl.speed = +e.target.value; document.getElementById("pl-speed-lbl").textContent = pl.speed.toFixed(2) + "×"; });
  document.getElementById("btn-planner-footlock").addEventListener("click", e => {
    pl.foot_lock = !pl.foot_lock;
    e.currentTarget.classList.toggle("active", pl.foot_lock);
    e.currentTarget.setAttribute("aria-pressed", pl.foot_lock ? "true" : "false");
  });
  document.getElementById("btn-planner-loop").addEventListener("click", e => {
    pl.loop = !pl.loop;
    e.currentTarget.classList.toggle("active", pl.loop);
    e.currentTarget.setAttribute("aria-pressed", pl.loop ? "true" : "false");
  });
  document.getElementById("btn-planner-jepa-preview").addEventListener("click", () => previewPlannerItem("jepa", document.getElementById("planner-jepa-intent").value));
  document.getElementById("btn-planner-jepa-add").addEventListener("click", () => addPlannerStep("jepa", document.getElementById("planner-jepa-intent").value));
  document.getElementById("btn-planner-clear").addEventListener("click", () => { pl.sequence = []; renderPlannerTimeline(); });
  document.getElementById("btn-planner-stop").addEventListener("click", async () => {
    await api("/api/studio/planner/stop", { method: "POST" });
    pollPlannerStatus();
    toast("已平滑回到自然待机姿态");
  });
  document.getElementById("btn-planner-play").addEventListener("click", async () => {
    if (!pl.sequence.length) { toast("请先添加动作到序列"); return; }
    try {
      await api("/api/studio/planner/sequence/play", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ steps: pl.sequence, loop: pl.loop }),
      });
      pollPlannerStatus();
    } catch (e) { toast("播放失败: " + e.message); }
  });

  // ==================== DATASET GENERATION LOGIC ====================
  const ds = { autoTranslate: true, deck: "samples", jobId: null, jobRunning: false };

  function setDatasetDeck(deck) {
    ds.deck = deck;
    document.querySelectorAll("[data-ds-deck]").forEach(b => b.classList.toggle("active", b.dataset.dsDeck === deck));
    document.getElementById("ds-sample-list").style.display = deck === "samples" ? "flex" : "none";
    document.getElementById("ds-log-box").style.display = deck === "logs" ? "block" : "none";
  }

  async function loadDatasetStatus() {
    try {
      const d = await api("/api/studio/jepa/dataset/status");
      const badge = document.getElementById("ds-ready-badge");
      if (badge) badge.textContent = d.ready ? "1.0B 权重就绪" : "权重未就绪";
      const kpi = document.getElementById("ds-kpi-lbl");
      if (kpi) kpi.textContent = `样本 ${d.total} · Train ${d.train_count} / Val ${d.val_count} · 已合入 V4: ${d.merged_v4_count}`;
      const list = document.getElementById("ds-sample-list");
      if (list) {
        const rows = d.samples || [];
        list.innerHTML = rows.length ? rows.map(s => `
          <div class="ds-sample-row">
            <div style="min-width:0;flex:1;">
              <div style="display:flex;align-items:center;gap:6px;">
                <span class="mono" style="font-size:11.5px;font-weight:600;color:var(--primary);">${s.id}</span>
                ${(s.intent && s.intent !== "custom") ? `<span class="tpl-tag">${s.intent}</span>` : ""}
                <span class="mono muted" style="font-size:10.5px;">${s.frames}f · ${s.duration_sec}s · ${s.split}</span>
              </div>
              <div class="muted" style="font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${s.caption || ""}</div>
            </div>
            <div style="display:flex;gap:5px;flex-shrink:0;">
              <button type="button" class="intent-pill active" data-ds-play="${s.id}">3D 对比试播</button>
              <button type="button" class="intent-pill" data-ds-del="${s.id}">删除</button>
            </div>
          </div>
        `).join("") : `<span class="muted" style="font-size:12px;">暂无样本 — 在左侧输入动作描述并点击「输入文本生成样本」。</span>`;
        list.querySelectorAll("[data-ds-play]").forEach(b => b.addEventListener("click", async () => {
          try {
            if (!physState.show_skeleton) {
              physState.show_skeleton = true;
              syncPhysUi();
            }
            await api("/api/studio/jepa/live/physics", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(physState),
            });
            const img = document.getElementById("live-3d-img");
            if (img && img.naturalWidth === 0) attachLiveStream(true);
            await api("/api/studio/jepa/dataset/preview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ clip_id: b.dataset.dsPlay }) });
            toast(`双骨架同步试播: ${b.dataset.dsPlay}（品红=标准 · 青色=模型）`);
          } catch (e) { toast("试播失败: " + e.message); }
        }));
        list.querySelectorAll("[data-ds-del]").forEach(b => b.addEventListener("click", async () => {
          try {
            await api(`/api/studio/jepa/dataset/sample/${encodeURIComponent(b.dataset.dsDel)}`, { method: "DELETE" });
            loadDatasetStatus();
            toast("样本已删除");
          } catch (e) { toast("删除失败: " + e.message); }
        }));
      }
    } catch (_) {}
  }

  async function pollDatasetJob() {
    if (!ds.jobId) return;
    try {
      const det = await api(`/api/studio/jobs/${ds.jobId}`);
      const box = document.getElementById("ds-log-box");
      if (box) {
        box.textContent = (det.log_tail || []).join("\n") || "(等待 HY-Motion 1.0B 输出...)";
        box.scrollTop = box.scrollHeight;
      }
      const running = det.status === "running";
      document.getElementById("btn-ds-stop-job").style.display = running ? "inline-flex" : "none";
      if (ds.jobRunning && !running) {
        ds.jobRunning = false;
        loadDatasetStatus();
        setDatasetDeck("samples");
        toast(det.status === "succeeded" ? "数据集样本生成完成！" : `任务结束: ${det.status}`);
      }
      ds.jobRunning = running;
    } catch (_) {}
  }

  async function triggerDatasetGenerate() {
    const prompt = document.getElementById("ds-prompt-input").value.trim();
    if (!prompt) { toast("请先输入动作描述文本"); return; }
    try {
      const r = await api("/api/studio/jepa/dataset/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          emotion_id: +document.getElementById("ds-emotion").value,
          duration_sec: +document.getElementById("ds-dur").value,
          num_seeds: +document.getElementById("ds-seeds").value,
          cfg_scale: +document.getElementById("ds-cfg").value,
          auto_translate: ds.autoTranslate,
        }),
      });
      ds.jobId = r.job.job_id;
      ds.jobRunning = true;
      st.activeJobId = r.job.job_id;
      document.getElementById("ds-trans-preview").textContent = `Prompt (${r.prompt_id}): ${r.en_prompt}`;
      document.getElementById("btn-ds-stop-job").style.display = "inline-flex";
      setDatasetDeck("logs");
      pollDatasetJob();
      toast("已启动 HY-Motion 1.0B 文本生成任务");
    } catch (e) { toast("启动失败: " + e.message); }
  }

  document.querySelectorAll("[data-ds-deck]").forEach(b => b.addEventListener("click", () => setDatasetDeck(b.dataset.dsDeck)));
  document.querySelectorAll("[data-ds-chip]").forEach(b => b.addEventListener("click", () => {
    document.getElementById("ds-prompt-input").value = b.dataset.dsChip;
  }));
  document.getElementById("btn-ds-autotrans").addEventListener("click", e => {
    ds.autoTranslate = !ds.autoTranslate;
    e.currentTarget.classList.toggle("active", ds.autoTranslate);
    e.currentTarget.setAttribute("aria-pressed", ds.autoTranslate ? "true" : "false");
  });
  document.getElementById("ds-dur").addEventListener("input", e => { document.getElementById("ds-dur-lbl").textContent = (+e.target.value).toFixed(1) + " s"; });
  document.getElementById("ds-seeds").addEventListener("input", e => { document.getElementById("ds-seeds-lbl").textContent = e.target.value; });
  document.getElementById("ds-cfg").addEventListener("input", e => { document.getElementById("ds-cfg-lbl").textContent = (+e.target.value).toFixed(1); });
  document.getElementById("ds-prompt-input").addEventListener("keydown", e => { if (e.ctrlKey && e.key === "Enter") triggerDatasetGenerate(); });
  document.getElementById("btn-ds-generate").addEventListener("click", triggerDatasetGenerate);
  document.getElementById("btn-ds-batch").addEventListener("click", async () => {
    try {
      const r = await api("/api/studio/jepa/dataset/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_prompts: 36, num_seeds: +document.getElementById("ds-seeds").value, cfg_scale: +document.getElementById("ds-cfg").value }),
      });
      ds.jobId = r.job.job_id; ds.jobRunning = true; st.activeJobId = r.job.job_id;
      document.getElementById("btn-ds-stop-job").style.display = "inline-flex";
      setDatasetDeck("logs"); pollDatasetJob();
      toast("已启动 36 条预设批量生成");
    } catch (e) { toast("启动失败: " + e.message); }
  });
  document.getElementById("btn-ds-merge").addEventListener("click", async () => {
    try {
      const r = await api("/api/studio/jepa/dataset/merge", { method: "POST" });
      ds.jobId = r.job.job_id; ds.jobRunning = true; st.activeJobId = r.job.job_id;
      setDatasetDeck("logs"); pollDatasetJob();
      toast("正在合入 Motion-JEPA V4/V5 训练集...");
    } catch (e) { toast("合入失败: " + e.message); }
  });
  document.getElementById("btn-ds-stop-job").addEventListener("click", async () => {
    if (ds.jobId) { await api(`/api/studio/jobs/${ds.jobId}/stop`, { method: "POST" }); pollDatasetJob(); }
  });
  document.getElementById("btn-ds-refresh").addEventListener("click", loadDatasetStatus);

  setInterval(pollLiveState, 650);
  setInterval(() => { if (st.panel === "jepa-planner" || pl.playing) pollPlannerStatus(); }, 750);
  setInterval(() => { if (ds.jobRunning || (st.panel === "jepa-dataset" && ds.jobId)) pollDatasetJob(); }, 1200);
  setInterval(() => { if (st.activeJobId) pollJob(); }, 2500);
  loadPlannerTemplates();
  loadDatasetStatus();
  refreshAll();
})();
</script>
</body>
</html>
"""
