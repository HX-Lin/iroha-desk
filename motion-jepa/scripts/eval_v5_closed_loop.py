#!/usr/bin/env python3
"""End-to-end Closed-Loop Evaluation of Motion-JEPA V5 (NO Depth) driving Rust iroha-avatar --mode closed-loop-sim."""
from __future__ import annotations

import asyncio
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

MONOREPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MONOREPO / "daemon" / "src"))

from iroha_daemon.config import Settings  # noqa: E402
from iroha_daemon.motion import MotionEngine, read_live_obs  # noqa: E402


def _save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows, 6)) + _chunk(b"IEND", b"")
    path.write_bytes(png)


class SimClient:
    def __init__(self) -> None:
        avatar_bin = MONOREPO / "avatar-rust" / "target" / "release" / "iroha-avatar"
        self.proc = subprocess.Popen(
            [str(avatar_bin), "--mode", "closed-loop-sim"],
            cwd=str(MONOREPO / "avatar-rust"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None

    def cmd(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("closed-loop-sim EOF")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.cmd({"cmd": "quit"})
        except Exception:
            pass
        self.proc.wait(timeout=5)


async def run_eval() -> None:
    cfg = Settings()
    eng = MotionEngine(cfg.motion_runtime_dir, obs_shm_path="/dev/shm/iroha_v5_obs.bin")
    assert eng.model_version == "v5_closed_loop", f"Expected v5_closed_loop, got {eng.model_version}"

    sim = SimClient()
    snap_pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
    try:
        # Case A: Negative control (wave)
        sim.cmd({"cmd": "reset", "s": 0.0})
        max_wave_s = 0.0
        for step in range(4):
            obs = read_live_obs("/dev/shm/iroha_v5_obs.bin", max_age_sec=10.0)
            assert obs is not None
            payload, meta = await eng.generate_closed_loop_step("wave", obs, step_idx=step, chunk_frames=16)
            assert payload is not None
            res = sim.cmd({"cmd": "step_chunk", "clip": payload, "sim_frames": 30})
            max_wave_s = max(max_wave_s, float(res["s"]))
        print(f"[Case A: wave neg control] max_s={max_wave_s:.4f}")
        assert max_wave_s < 0.05, f"Negative control failed: wave s={max_wave_s}"

        # Case B: Closed-loop sling_keytar_back
        sim.cmd({"cmd": "reset", "s": 0.0})
        eng._last_tail_norm = None
        aux_errs = []
        max_kt_b, max_aa_b = 0.0, 0.0
        s_back_final = 0.0
        for step in range(10):
            obs = read_live_obs("/dev/shm/iroha_v5_obs.bin", max_age_sec=10.0)
            assert obs is not None
            payload, meta = await eng.generate_closed_loop_step("sling_keytar_back", obs, step_idx=step, chunk_frames=16)
            assert payload is not None
            if meta["aux_geo_s"] is not None:
                aux_errs.append(abs(float(meta["aux_geo_s"]) - float(obs.s)))
            if step in (0, 2, 4):
                fr = np.transpose((obs.front_rgb[0] * 255.0).clip(0, 255).astype(np.uint8), (1, 2, 0))
                sd = np.transpose((obs.side_rgb[0] * 255.0).clip(0, 255).astype(np.uint8), (1, 2, 0))
                snap_pairs.append((f"B_s{step}", fr, sd))
            res = sim.cmd({"cmd": "step_chunk", "clip": payload, "sim_frames": 80})
            s_back_final = float(res["s"])
            max_kt_b = max(max_kt_b, float(res["max_audit"]["hands_arms_kt"]))
            max_aa_b = max(max_aa_b, float(res["max_audit"]["arm_arm"]))
            print(f"  [B step={step}] z_ref={meta['z_ref_idx']} obs_s={obs.s:.3f} aux_s={meta['aux_geo_s']:.3f} -> sim_s={s_back_final:.3f} kt={res['max_audit']['hands_arms_kt']:.4f}")
            if s_back_final >= 0.96 and step >= 2:
                break
        mean_aux_err = float(np.mean(aux_errs)) if aux_errs else 0.0
        print(f"[Case B: closed-loop back] s_final={s_back_final:.4f} | mean_aux_s_err={mean_aux_err:.4f} | kt={max_kt_b:.4f} | arm_arm={max_aa_b:.4f}")
        assert s_back_final >= 0.96, f"Case B failed: s={s_back_final}"
        assert mean_aux_err < 0.20, f"Case B aux_geo_s err too high: {mean_aux_err}"
        assert max_kt_b <= 0.0005 and max_aa_b == 0.0

        # Case C: Mid-sling perturbation recovery (perturb s -> 0.18 once s >= 0.40)
        sim.cmd({"cmd": "reset", "s": 0.0})
        eng._last_tail_norm = None
        perturbed = False
        s_pert_final = 0.0
        max_kt_c, max_aa_c = 0.0, 0.0
        for step in range(12):
            obs = read_live_obs("/dev/shm/iroha_v5_obs.bin", max_age_sec=10.0)
            assert obs is not None
            if (not perturbed) and obs.s >= 0.25:
                sim.cmd({"cmd": "perturb", "s": 0.18})
                perturbed = True
                obs = read_live_obs("/dev/shm/iroha_v5_obs.bin", max_age_sec=10.0)
                assert obs is not None
                fr = np.transpose((obs.front_rgb[0] * 255.0).clip(0, 255).astype(np.uint8), (1, 2, 0))
                sd = np.transpose((obs.side_rgb[0] * 255.0).clip(0, 255).astype(np.uint8), (1, 2, 0))
                snap_pairs.append(("C_pert", fr, sd))
            payload, meta = await eng.generate_closed_loop_step("sling_keytar_back", obs, step_idx=step, chunk_frames=16)
            assert payload is not None
            res = sim.cmd({"cmd": "step_chunk", "clip": payload, "sim_frames": 80})
            s_pert_final = float(res["s"])
            max_kt_c = max(max_kt_c, float(res["max_audit"]["hands_arms_kt"]))
            max_aa_c = max(max_aa_c, float(res["max_audit"]["arm_arm"]))
            print(f"  [C step={step}] z_ref={meta['z_ref_idx']} obs_s={obs.s:.3f} aux_s={meta['aux_geo_s']:.3f} -> sim_s={s_pert_final:.3f} kt={res['max_audit']['hands_arms_kt']:.4f}")
            if perturbed and s_pert_final >= 0.96:
                obs_end = read_live_obs("/dev/shm/iroha_v5_obs.bin", max_age_sec=10.0)
                if obs_end is not None:
                    fr = np.transpose((obs_end.front_rgb[0] * 255.0).clip(0, 255).astype(np.uint8), (1, 2, 0))
                    sd = np.transpose((obs_end.side_rgb[0] * 255.0).clip(0, 255).astype(np.uint8), (1, 2, 0))
                    snap_pairs.append(("C_recov", fr, sd))
                break
        print(f"[Case C: perturbation recovery] perturbed={perturbed} | s_final={s_pert_final:.4f} | kt={max_kt_c:.4f} | arm_arm={max_aa_c:.4f}")
        assert perturbed and s_pert_final >= 0.96, f"Case C failed: perturbed={perturbed} s={s_pert_final}"
        assert max_kt_c <= 0.0005 and max_aa_c == 0.0

        # Case D: Closed-loop sling_keytar_front
        sim.cmd({"cmd": "reset", "s": 1.0})
        eng._last_tail_norm = None
        s_front_final = 1.0
        max_kt_d, max_aa_d = 0.0, 0.0
        for step in range(10):
            obs = read_live_obs("/dev/shm/iroha_v5_obs.bin", max_age_sec=10.0)
            assert obs is not None
            payload, meta = await eng.generate_closed_loop_step("sling_keytar_front", obs, step_idx=step, chunk_frames=16)
            assert payload is not None
            res = sim.cmd({"cmd": "step_chunk", "clip": payload, "sim_frames": 80})
            s_front_final = float(res["s"])
            max_kt_d = max(max_kt_d, float(res["max_audit"]["hands_arms_kt"]))
            max_aa_d = max(max_aa_d, float(res["max_audit"]["arm_arm"]))
            print(f"  [D step={step}] z_ref={meta['z_ref_idx']} obs_s={obs.s:.3f} aux_s={meta['aux_geo_s']:.3f} -> sim_s={s_front_final:.3f} kt={res['max_audit']['hands_arms_kt']:.4f}")
            if s_front_final <= 0.04 and step >= 2:
                break
        print(f"[Case D: closed-loop front] s_final={s_front_final:.4f} | kt={max_kt_d:.4f} | arm_arm={max_aa_d:.4f}")
        assert s_front_final <= 0.04, f"Case D failed: s={s_front_final}"
        assert max_kt_d <= 0.0005 and max_aa_d == 0.0

        if snap_pairs:
            cols = len(snap_pairs)
            sheet = np.full((256, cols * 128, 3), 20, dtype=np.uint8)
            for idx, (_lbl, fr, sd) in enumerate(snap_pairs):
                sheet[0:128, idx * 128 : (idx + 1) * 128] = fr
                sheet[128:256, idx * 128 : (idx + 1) * 128] = sd
            out_png = Path("/home/lin/.gemini/antigravity-cli/brain/32f82ad8-ff00-416d-8b7e-dda972c95c28/scratch/v5_closed_loop_verify.png")
            out_png.parent.mkdir(parents=True, exist_ok=True)
            _save_rgb_png(out_png, sheet)
            print(f"Saved Dual-View closed-loop verification sheet -> {out_png}")
    finally:
        sim.close()


if __name__ == "__main__":
    asyncio.run(run_eval())
