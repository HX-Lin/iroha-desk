#!/usr/bin/env python3
"""Build curated graceful female-compatible 30 FPS training corpus (BEAT2 Female + Clean HumanML3D)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModel, AutoTokenizer

from motion_jepa.face_head import beat2_smplx_to_272, compute_flame_pinv, flame103_to_arkit51
from motion_jepa.retarget import enforce_anatomical_leg_dof

FEMALE_SPEAKERS = (
    "17_itoi",
    "21_ayana",
    "23_hailing",
    "24_kexin",
    "7_sophie",
    "9_miranda",
    "30_katya",
)

BAD_KEYWORDS = (
    "crawl", "floor", "lying", "lie down", "drunk", "stumble", "limp", "limping",
    "zombie", "fight", "punch", "kick", "boxing", "cartwheel", "handstand",
    "swim", "sprint", "run ", "running", "jog", "sit down", "sits", "sitting",
    "kneel", "pushup", "push-up", "backwards",
)


def _download_beat2_female(root: Path) -> tuple[list[Path], Path]:
    beat2_dir = root / "data" / "beat2_female"
    npz_dir = beat2_dir / "smplxflame_30"
    npz_dir.mkdir(parents=True, exist_ok=True)

    # Reuse mat_final.npy from beat2_subset if present
    mat_dst = beat2_dir / "mat_final.npy"
    sub_mat = root / "data" / "beat2_subset" / "mat_final.npy"
    if not mat_dst.exists():
        if sub_mat.exists():
            shutil.copy2(sub_mat, mat_dst)
        else:
            cached = hf_hub_download(repo_id="H-Liu1997/BEAT2_Tools", filename="mat_final.npy", repo_type="dataset")
            shutil.copy2(cached, mat_dst)

    existing_sub = {p.name: p for p in (root / "data" / "beat2_subset" / "smplxflame_30").glob("*.npz")}
    api = HfApi()

    picked: list[tuple[str, str]] = []  # (repo_path, filename)
    per_spk_count: dict[str, int] = {s: 0 for s in FEMALE_SPEAKERS}

    for sub in ("beat_japanese_v2.0.0/smplxflame_30", "beat_english_v2.0.0/smplxflame_30"):
        entries = list(api.list_repo_tree("haiyangliu0/BEAT2", path_in_repo=sub, repo_type="dataset"))
        for e in sorted(entries, key=lambda x: x.path):
            if not e.path.endswith(".npz"):
                continue
            fname = Path(e.path).name
            spk = "_".join(fname.split("_")[:2])
            if spk not in per_spk_count or per_spk_count[spk] >= 12:
                continue
            # Prefer emotional acted segments (_0_65_.._0_118_) and conversational segments (_0_1_.._0_64_)
            picked.append((e.path, fname))
            per_spk_count[spk] += 1

    print(f"[graceful] BEAT2 female selection: {sum(per_spk_count.values())} clips -> {per_spk_count}")
    for repo_path, fname in picked:
        dst = npz_dir / fname
        if dst.exists():
            continue
        if fname in existing_sub:
            shutil.copy2(existing_sub[fname], dst)
        else:
            cached = hf_hub_download(repo_id="haiyangliu0/BEAT2", filename=repo_path, repo_type="dataset")
            shutil.copy2(cached, dst)

    return sorted(npz_dir.glob("*.npz")), mat_dst


def _beat2_caption(arkit51: np.ndarray) -> str:
    smile = float((arkit51[:, 43] + arkit51[:, 44]).mean())
    brow_up = float(arkit51[:, 2].mean())
    jaw_open = float(arkit51[:, 24].mean())
    if smile > 0.30:
        return "a woman smiles happily and gestures expressively"
    if brow_up > 0.22:
        return "a woman nods calmly and thoughtfully while standing"
    if jaw_open > 0.25:
        return "a woman stands gracefully gesturing warmly while speaking"
    return "a woman stands calmly looking around gracefully"


def _encode_all_captions(captions: list[str], out_path: Path) -> dict[str, torch.Tensor]:
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    enc = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = enc.to(device)
    mapping: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for i in range(0, len(captions), 256):
            chunk = captions[i : i + 256]
            inp = tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = enc(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = F.normalize(pooled, p=2, dim=-1).cpu().to(torch.float16)
            for c, v in zip(chunk, pooled):
                mapping[c] = v
    torch.save(mapping, out_path)
    return mapping


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    hml_dir = root / "data" / "humanml3d_272"
    out_dir = root / "data" / "graceful_v3"
    mot_out = out_dir / "motions"
    ms_out = out_dir / "mean_std"
    mot_out.mkdir(parents=True, exist_ok=True)
    ms_out.mkdir(parents=True, exist_ok=True)

    mean = np.load(hml_dir / "mean_std" / "Mean.npy").astype(np.float32)
    std = np.clip(np.load(hml_dir / "mean_std" / "Std.npy").astype(np.float32), 1e-4, None)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    np.save(ms_out / "Mean.npy", mean)
    np.save(ms_out / "Std.npy", std)

    train_manifest: list[dict] = []
    val_manifest: list[dict] = []
    all_captions: set[str] = set()

    # Part A: BEAT2 Female Speakers
    npz_files, mat_path = _download_beat2_female(root)
    pinv_mat = compute_flame_pinv(np.load(mat_path))
    n_val_b2 = max(4, len(npz_files) // 10)
    b2_val_stems = {p.stem for p in npz_files[-n_val_b2:]}

    for npz_p in npz_files:
        z = np.load(npz_p, allow_pickle=True)
        poses = z["poses"].astype(np.float32)
        trans = z["trans"].astype(np.float32)
        exp100 = z["expressions"].astype(np.float32)
        if poses.shape[0] < 64:
            continue
        m272 = beat2_smplx_to_272(poses, trans, mean)
        m272 = enforce_anatomical_leg_dof(m272)
        cid = f"beat2_{npz_p.stem}"
        dst_npy = mot_out / f"{cid}.npy"
        np.save(dst_npy, m272.astype(np.float32))

        flame103 = np.concatenate([exp100, poses[:, 66:69]], axis=-1).astype(np.float32)
        arkit51 = flame103_to_arkit51(flame103, pinv_mat)
        cap = _beat2_caption(arkit51)
        all_captions.add(cap)
        entry = {
            "id": cid,
            "path": f"motions/{cid}.npy",
            "captions": [cap],
            "weight": 3.0,
            "source": "beat2_female",
            "tag": "beat2_female",
        }
        if npz_p.stem in b2_val_stems:
            val_manifest.append(entry)
        else:
            train_manifest.append(entry)

    # Part B: Strictly Curated HumanML3D
    motion_map = {p.stem: p for p in (hml_dir / "motion_data").rglob("*.npy")}
    text_map = {p.stem: p for p in (hml_dir / "texts").rglob("*.txt")}

    for split_name, max_keep, bucket in (("train", 4500, train_manifest), ("val", 400, val_manifest)):
        ids = [l.strip() for l in (hml_dir / "split" / f"{split_name}.txt").read_text().splitlines() if l.strip()]
        golden_entries: list[dict] = []
        clean_entries: list[dict] = []

        for cid in ids:
            mp, tp = motion_map.get(cid), text_map.get(cid)
            if mp is None or tp is None:
                continue
            caps = [
                line.split("#")[0].strip()
                for line in tp.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.split("#")[0].strip()
            ]
            if not caps:
                continue
            joined_low = " ".join(caps).lower()
            if any(bad in joined_low for bad in BAD_KEYWORDS):
                continue

            arr = np.load(mp).astype(np.float32)
            if arr.shape[0] < 48:
                continue
            pos = arr[:, 8:74].reshape(-1, 22, 3)
            hips_y_min = float(pos[:, 0, 1].min())
            mean_spd = float(np.linalg.norm(arr[:, 0:2], axis=-1).mean())
            if hips_y_min < 0.46 or mean_spd > 0.048:
                continue

            head_fwd_max = float((pos[:, 15, 2] - pos[:, 0, 2]).max())
            knee_w_mean = float(np.abs(pos[:, 4, 0] - pos[:, 5, 0]).mean())
            knee_w_max = float(np.abs(pos[:, 4, 0] - pos[:, 5, 0]).max())
            if hips_y_min < 0.72 and head_fwd_max > 0.34:
                continue
            if hips_y_min < 0.72 and knee_w_max > 0.38:
                continue

            tag = "hml_clean"
            weight = 1.0

            if "wave" in joined_low or "waving" in joined_low:
                rhand = pos[:, 21]
                rsho = pos[:, 17]
                mask = rhand[:, 1] > 1.25
                if np.sum(mask) < 12:
                    continue
                x_osc = float(np.ptp(rhand[mask, 0]))
                dist_sh = float(np.linalg.norm(rhand[mask] - rsho[mask], axis=-1).min())
                if dist_sh >= 0.46 or x_osc < 0.14 or hips_y_min <= 0.78:
                    continue
                tag = "golden_wave"
                weight = 4.0
            elif "squat" in joined_low:
                hand_max = float(max(pos[:, 20, 1].max(), pos[:, 21, 1].max()))
                head_y = float(pos[:, 15, 1].mean())
                if not (0.48 <= hips_y_min <= 0.74 and hand_max < head_y - 0.05 and knee_w_max < 0.36):
                    continue
                tag = "golden_squat"
                weight = 4.0
            elif "walk" in joined_low:
                if knee_w_mean > 0.25 or knee_w_max > 0.30:
                    continue
                if knee_w_mean <= 0.22 and knee_w_max <= 0.27 and hips_y_min > 0.80:
                    tag = "golden_walk"
                    weight = 3.5

            cleaned = enforce_anatomical_leg_dof(arr)
            dst_npy = mot_out / f"hml_{cid}.npy"
            np.save(dst_npy, cleaned.astype(np.float32))
            for c in caps:
                all_captions.add(c)
            entry = {
                "id": f"hml_{cid}",
                "path": f"motions/hml_{cid}.npy",
                "captions": caps,
                "weight": weight,
                "source": "humanml3d",
                "tag": tag,
            }
            if tag.startswith("golden_"):
                golden_entries.append(entry)
            else:
                clean_entries.append(entry)

        rem = max(0, max_keep - len(golden_entries))
        chosen = golden_entries + clean_entries[:rem]
        bucket.extend(chosen)

    _encode_all_captions(sorted(all_captions), out_dir / "text_embeddings.pt")
    (out_dir / "manifest_train.json").write_text(json.dumps(train_manifest, indent=2), encoding="utf-8")
    (out_dir / "manifest_val.json").write_text(json.dumps(val_manifest, indent=2), encoding="utf-8")

    tag_counts: dict[str, int] = {}
    for e in train_manifest:
        tag_counts[e["tag"]] = tag_counts.get(e["tag"], 0) + 1
    print(f"[graceful] Train={len(train_manifest)} ({tag_counts}), Val={len(val_manifest)}, Captions={len(all_captions)}")


if __name__ == "__main__":
    main()
