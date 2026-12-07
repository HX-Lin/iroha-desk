from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from iroha_daemon.config import Settings
from iroha_daemon.main import create_app
from iroha_daemon.voice_packs import CharacterPackManager

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_character_pack_manager_lifecycle(tmp_path: Path) -> None:
    mgr = CharacterPackManager(tmp_path)
    packs = mgr.list_packs()
    ids = {p["pack_id"] for p in packs}
    assert {"iroha", "tsukuyomi", "feibi", "kokoro_alpha"} <= ids
    assert mgr.get_active_pack_id() == "iroha"

    created = mgr.create_pack(
        {
            "pack_id": "bocchi_test",
            "display_name": "Bocchi Test",
            "language": "ja",
            "sample_text": "テストです",
        }
    )
    assert created["pack_id"] == "bocchi_test"
    updated = mgr.update_pack("bocchi_test", {"params": {"length_scale": 0.92}})
    assert updated["params"]["length_scale"] == 0.92
    mgr.set_active_pack("bocchi_test")
    assert mgr.get_active_pack_id() == "bocchi_test"
    mgr.delete_pack("bocchi_test")
    assert mgr.get_active_pack_id() == "iroha"


def test_studio_routes_and_real_probe_endpoints(tmp_path: Path) -> None:
    # Point workspace_root to real Monorepo so seeded packs & real probe caches are tested
    cfg = Settings(workspace_root=REPO_ROOT)
    app = create_app(cfg)
    with TestClient(app) as client:
        r_html = client.get("/studio")
        assert r_html.status_code == 200
        assert "AetherLab" in r_html.text
        assert "#F5FAF8" in r_html.text
        assert "live-stream" in r_html.text
        assert "ensureLiveStartedAndAttach" in r_html.text
        assert "100vh" in r_html.text
        assert "ref-compare-hud" in r_html.text
        assert "ref-err-readout" in r_html.text
        assert "3D 对比试播" in r_html.text

        r_live = client.get("/api/studio/jepa/live-state")
        assert r_live.status_code == 200
        assert "motion_available" in r_live.json()

        r_live_obs = client.get("/api/studio/jepa/live-obs-img")
        assert r_live_obs.status_code == 200
        assert r_live_obs.content[:8] == b"\x89PNG\r\n\x1a\n"

        r_ds = client.get("/api/studio/tts/packs/iroha/dataset")
        assert r_ds.status_code == 200
        ds_json = r_ds.json()
        assert ds_json["exists"] is True
        assert ds_json["samples"][0]["duration_sec"] > 0.0

        r_obs_meta = client.get("/api/studio/jepa/obs-meta")
        assert r_obs_meta.status_code == 200
        assert r_obs_meta.json()["total_frames"] > 0

        r_obs_png = client.get("/api/studio/jepa/obs-frame?frame=0")
        assert r_obs_png.status_code == 200
        assert r_obs_png.headers["content-type"].startswith("image/png")
        assert r_obs_png.content[:8] == b"\x89PNG\r\n\x1a\n"

        r_ov = client.get("/api/studio/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert "hardware" in ov and "active_pack_id" in ov

        r_packs = client.get("/api/studio/tts/packs")
        assert r_packs.status_code == 200
        packs = {p["pack_id"]: p for p in r_packs.json()["packs"]}
        assert "iroha" in packs
        assert packs["iroha"]["model_exists"] is True
        assert packs["iroha"]["config_exists"] is True

        # Create -> Update -> Delete custom pack cleanly
        pid = "pytest_pack_tmp"
        r_create = client.post(
            "/api/studio/tts/packs",
            json={"pack_id": pid, "display_name": "Pytest Pack", "language": "ja"},
        )
        assert r_create.status_code == 200
        r_upd = client.put(f"/api/studio/tts/packs/{pid}", json={"params": {"volume": 0.77}})
        assert r_upd.status_code == 200
        assert r_upd.json()["pack"]["params"]["volume"] == 0.77
        r_del = client.delete(f"/api/studio/tts/packs/{pid}")
        assert r_del.status_code == 200

        r_jepa = client.get("/api/studio/jepa/overview")
        assert r_jepa.status_code == 200
        jepa = r_jepa.json()
        assert len(jepa["versions"]) == 5
        assert isinstance(jepa["benchmark"], list)

        r_p5 = client.get("/api/studio/jepa/probe?version=v5")
        assert r_p5.status_code == 200
        p5 = r_p5.json()
        assert len(p5["modalities"]) == 7
        assert len(p5["alignment"]["cka_matrix"]) == 7

        r_p4 = client.get("/api/studio/jepa/probe?version=v4")
        assert r_p4.status_code == 200
        assert len(r_p4.json()["modalities"]) == 5

        r_bad_job = client.post(
            "/api/studio/jobs/start",
            json={"job_type": "rm_rf_invalid", "params": {}},
        )
        assert r_bad_job.status_code == 400

        r_phys = client.post(
            "/api/studio/jepa/live/physics",
            json={
                "enabled": True,
                "kp": 999.0,
                "kd": 22.0,
                "gravity": 1.62,
                "keytar_mass": 4.2,
                "solref_tc": 0.001,
                "show_floor": True,
                "show_com": True,
                "show_forces": True,
                "show_skeleton": True,
                "show_colliders": False,
            },
        )
        assert r_phys.status_code == 200
        phys = r_phys.json()
        assert phys["ok"] is True
        assert phys["physics"]["kp"] == 400.0
        assert phys["physics"]["gravity"] == 1.62
        assert phys["physics"]["solref_tc"] == 0.006
        assert phys["physics"]["show_skeleton"] is True

        r_imp = client.post(
            "/api/studio/jepa/live/physics/impulse",
            json={"kind": "drop", "magnitude": 1.0},
        )
        assert r_imp.status_code == 200
        assert r_imp.json()["ok"] is True


def test_dataset_panel_omits_intent_and_integrates_walking_root_motion(tmp_path: Path):
    from iroha_daemon.studio import load_hymotion_clip_as_ws_motion, translate_zh_motion_prompt
    from iroha_daemon.studio_ui import STUDIO_HTML

    assert 'id="ds-intent"' not in STUDIO_HTML

    en = translate_zh_motion_prompt("向前走动")
    assert "walk" in en.lower(), f"Expected walking verb in translation: {en}"

    ws_root = Path("/home/lin/data/workspace/Monorepo")
    walk_npy = ws_root / "motion-jepa" / "data" / "hymotion_1b" / "motions" / "hy1b_custom_1796562125_000.npy"
    if walk_npy.is_file():
        payload = load_hymotion_clip_as_ws_motion(ws_root, "hy1b_custom_1796562125_000")
        assert payload["root_motion"] is True
        assert payload["frames"][-1]["p"][2] > 1.5, f"Expected forward root motion >1.5m: {payload['frames'][-1]['p']}"
        assert len(payload.get("return_walk_frames", [])) >= 24
