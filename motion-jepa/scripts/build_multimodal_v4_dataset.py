#!/usr/bin/env python3
"""Download paired BEAT2-female wave16k WAVs and build data/multimodal_v4 corpus."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

from motion_jepa.audio_features import extract_audio_prosody_30fps
from motion_jepa.face_head import arkit51_to_vroid18, compute_flame_pinv, flame103_to_arkit51


def _infer_emotion_from_caption(captions: list[str]) -> int:
    text = " ".join(captions).lower()
    if any(k in text for k in ("smile", "happy", "happily", "laugh", "joy", "dance", "clap", "cheer")):
        return 1  # happy
    if any(k in text for k in ("alert", "look around", "punch", "kick", "guard", "surprise", "shock")):
        return 2  # alert
    if any(k in text for k in ("think", "thoughtful", "sad", "ponder", "nod", "calmly")):
        return 3  # thinking
    return 0  # neutral


def _download_paired_wave16k(beat2_dir: Path, stems: set[str]) -> dict[str, Path]:
    wav_dir = beat2_dir / "wave16k"
    wav_dir.mkdir(parents=True, exist_ok=True)
    local_map: dict[str, Path] = {p.stem: p for p in wav_dir.glob("*.wav")}
    missing = stems - set(local_map.keys())
    if not missing:
        return local_map

    api = HfApi()
    repo_wavs: dict[str, str] = {}
    for sub in ("beat_japanese_v2.0.0/wave16k", "beat_english_v2.0.0/wave16k"):
        try:
            entries = api.list_repo_tree("haiyangliu0/BEAT2", path_in_repo=sub, repo_type="dataset")
        except Exception as exc:
            print(f"[v4-data] WARN listing {sub}: {exc}")
            continue
        for e in entries:
            if e.path.endswith(".wav"):
                st = Path(e.path).stem
                if st in missing:
                    repo_wavs[st] = e.path

    print(f"[v4-data] Downloading {len(repo_wavs)} paired wave16k files (missing={len(missing)})...")
    for idx, (st, repo_path) in enumerate(sorted(repo_wavs.items()), 1):
        dst = wav_dir / f"{st}.wav"
        cached = hf_hub_download(repo_id="haiyangliu0/BEAT2", filename=repo_path, repo_type="dataset")
        shutil.copy2(cached, dst)
        local_map[st] = dst
        if idx % 20 == 0 or idx == len(repo_wavs):
            print(f"[v4-data] Downloaded {idx}/{len(repo_wavs)} WAVs")
    return local_map


def _build_beat2_audio_and_face(
    root: Path,
    graceful_dir: Path,
    out_dir: Path,
) -> tuple[set[str], dict[str, int]]:
    beat2_dir = root / "data" / "beat2_female"
    npz_files = sorted((beat2_dir / "smplxflame_30").glob("*.npz"))
    stems = {p.stem for p in npz_files}
    wav_map = _download_paired_wave16k(beat2_dir, stems)

    mat_final = np.load(beat2_dir / "mat_final.npy")
    pinv_mat = compute_flame_pinv(mat_final)

    audio_out = out_dir / "audio"
    face_out = out_dir / "face"
    audio_out.mkdir(parents=True, exist_ok=True)
    face_out.mkdir(parents=True, exist_ok=True)

    ready_ids: set[str] = set()
    emotion_map: dict[str, int] = {}

    for npz_path in npz_files:
        stem = npz_path.stem
        cid = f"beat2_{stem}"
        motion_path = graceful_dir / "motions" / f"{cid}.npy"
        wav_path = wav_map.get(stem)
        if not motion_path.exists() or wav_path is None or not wav_path.exists():
            continue

        t_motion = int(np.load(motion_path, mmap_mode="r").shape[0])
        audio_feat = extract_audio_prosody_30fps(wav_path, target_frames=t_motion, fps=30.0)
        assert np.isfinite(audio_feat).all(), f"Non-finite audio in {stem}"

        with np.load(npz_path) as data:
            expr = data["expressions"][:t_motion, :100].astype(np.float32)
            jaw = data["poses"][:t_motion, 66:69].astype(np.float32)
        if expr.shape[0] < t_motion:
            pad_n = t_motion - expr.shape[0]
            expr = np.concatenate([expr, np.repeat(expr[-1:], pad_n, axis=0)], axis=0)
            jaw = np.concatenate([jaw, np.repeat(jaw[-1:], pad_n, axis=0)], axis=0)

        flame103 = np.concatenate([expr, jaw], axis=-1)
        arkit51 = flame103_to_arkit51(flame103, pinv_mat)
        bs16, gaze2 = arkit51_to_vroid18(arkit51)
        face18 = np.concatenate([bs16, gaze2], axis=-1).astype(np.float32)
        assert np.isfinite(face18).all(), f"Non-finite face in {stem}"

        np.save(audio_out / f"{cid}.npy", audio_feat)
        np.save(face_out / f"{cid}.npy", face18)
        ready_ids.add(cid)

        smile = float((arkit51[:, 43] + arkit51[:, 44]).mean())
        brow_up = float(arkit51[:, 2].mean())
        brow_down = float((arkit51[:, 0] + arkit51[:, 1]).mean())
        if smile > 0.28:
            emotion_map[cid] = 1
        elif brow_down > 0.25:
            emotion_map[cid] = 2
        elif brow_up > 0.20:
            emotion_map[cid] = 3
        else:
            emotion_map[cid] = 0

    return ready_ids, emotion_map


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    graceful_dir = root / "data" / "graceful_v3"
    out_dir = root / "data" / "multimodal_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    ready_ids, beat2_emotions = _build_beat2_audio_and_face(root, graceful_dir, out_dir)
    print(f"[v4-data] Prepared paired audio+face for {len(ready_ids)} BEAT2-female clips.")

    for split in ("train", "val"):
        src_manifest = json.loads((graceful_dir / f"manifest_{split}.json").read_text(encoding="utf-8"))
        out_entries: list[dict] = []
        n_mm = 0
        for entry in src_manifest:
            cid = entry["id"]
            has_mm = cid in ready_ids
            if has_mm:
                n_mm += 1
            out_entries.append(
                {
                    "id": cid,
                    "motion_path": f"../graceful_v3/{entry['path']}",
                    "audio_path": f"audio/{cid}.npy" if has_mm else "",
                    "face_path": f"face/{cid}.npy" if has_mm else "",
                    "has_audio": has_mm,
                    "has_face": has_mm,
                    "emotion_id": beat2_emotions.get(cid, _infer_emotion_from_caption(entry["captions"])),
                    "captions": entry["captions"],
                    "weight": 8.0 if has_mm else float(entry.get("weight", 1.0)),
                    "source": entry.get("source", "humanml3d"),
                }
            )
        (out_dir / f"manifest_{split}.json").write_text(
            json.dumps(out_entries, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[v4-data] manifest_{split}.json: total={len(out_entries)}, multimodal_beat2={n_mm}")


if __name__ == "__main__":
    main()
