"""Unit tests for the post-opening T1-T6 final-model re-evaluation runner."""

from __future__ import annotations

import json
import py_compile
import zipfile
from pathlib import Path

import pytest

from scripts.run_t1_t6_final_model_eval import (
    FROZEN_BLIND_SUITE_T1_T6_SHA256,
    HISTORICAL_GEN16_BEST_SHA256,
    build_official_blind_cmd,
    build_reeval_record,
    package_json_bundle,
    resolve_checkpoint_from_v58b_verdict,
    sha256_file,
    validate_and_stage_beso_cache,
    validate_isolated_out_dir,
)


def test_validate_isolated_out_dir_blocks_historical_dirs(tmp_path: Path) -> None:
    for forbidden in ("blind_t1_t6", "v57_blind_t1_t6", "blind_t1_t6_gen16"):
        with pytest.raises(ValueError, match="reserved historical directory"):
            validate_isolated_out_dir(tmp_path / forbidden)

    # Also block any directory whose existing verdict belongs to historical v57_gen16_best
    hist_dir = tmp_path / "custom_dir"
    hist_dir.mkdir()
    (hist_dir / "blind_t1_t6_verdict.json").write_text(
        json.dumps({"checkpoint_sha256": HISTORICAL_GEN16_BEST_SHA256}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="historical single-shot v57_gen16_best"):
        validate_isolated_out_dir(hist_dir)

    # Clean isolated directory passes
    validate_isolated_out_dir(tmp_path / "blind_t1_t6_finalmodel")


def test_build_official_blind_cmd_preserves_frozen_v45_protocol(tmp_path: Path) -> None:
    ckpt = tmp_path / "v58b_winner.pt"
    out_dir = tmp_path / "blind_t1_t6_finalmodel"
    cmd = build_official_blind_cmd(checkpoint=ckpt, out_dir=out_dir)
    assert "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "run-blind"
    assert "--checkpoint" in cmd and cmd[cmd.index("--checkpoint") + 1] == str(ckpt)
    assert "--out-dir" in cmd and cmd[cmd.index("--out-dir") + 1] == str(out_dir)
    assert "--num-simulations" in cmd and cmd[cmd.index("--num-simulations") + 1] == "160"
    assert "--seed" in cmd and cmd[cmd.index("--seed") + 1] == "2026"
    # Strictly NEVER passes --forbid-p1-remove to official blind evaluation
    assert "--forbid-p1-remove" not in cmd


def test_validate_and_stage_beso_cache_checks_suite_sha(tmp_path: Path) -> None:
    good_cache = tmp_path / "beso3d_blind_t1_t6.json"
    good_cache.write_text(
        json.dumps({
            "blind_suite_sha256": FROZEN_BLIND_SUITE_T1_T6_SHA256,
            "scenarios": [{"scenario_id": f"T{i}"} for i in range(1, 7)],
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "blind_t1_t6_finalmodel"
    staged = validate_and_stage_beso_cache(good_cache, out_dir)
    assert staged is not None and staged.is_file()

    bad_cache = tmp_path / "bad_beso.json"
    bad_cache.write_text(
        json.dumps({"blind_suite_sha256": "deadbeef", "scenarios": [{}] * 6}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="blind_suite_sha256"):
        validate_and_stage_beso_cache(bad_cache, out_dir)


def test_resolve_checkpoint_from_v58b_verdict_handles_win_and_skip(tmp_path: Path) -> None:
    ckpt = tmp_path / "weights" / "armA_ep1_5.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"fake-ckpt-v58b")

    # Case 1: Did not beat BESO G2 -> returns None (nothing to re-run)
    v_lose = tmp_path / "v_lose.json"
    v_lose.write_text(
        json.dumps({
            "promoted_candidate": "armA_ep1_5",
            "g2_direct_victory": False,
            "gen16_best_combo": 0.650979,
            "full_dev_summary": {"ab_combo": 0.640, "gates": {"all_connected_10_10": True}},
            "g2_screening": [{"name": "armA_ep1_5", "checkpoint": str(ckpt)}],
        }),
        encoding="utf-8",
    )
    res_ckpt, res_lbl, info = resolve_checkpoint_from_v58b_verdict(v_lose, [tmp_path])
    assert res_ckpt is None and res_lbl is None
    assert info["eligible_for_manuscript_promotion"] is False

    # Case 2: Beat G2 & preserved Combo >= Gen16 -> disambiguates identical basenames (epoch_3.pt) via parent dir!
    c1_ckpt = tmp_path / "kaggle_in" / "train_armC1_p2_exact" / "epoch_3.pt"
    c2_ckpt = tmp_path / "kaggle_in" / "train_armC2_p2_val" / "epoch_3.pt"
    c1_ckpt.parent.mkdir(parents=True)
    c2_ckpt.parent.mkdir(parents=True)
    c1_ckpt.write_bytes(b"fake-armC1-ep3")
    c2_ckpt.write_bytes(b"fake-armC2-ep3")
    v_win = tmp_path / "v_win.json"
    v_win.write_text(
        json.dumps({
            "promoted_candidate": "armC1_ep3p0",
            "g2_direct_victory": True,
            "gen16_best_combo": 0.650979,
            "full_dev_summary": {"ab_combo": 0.662, "gates": {"all_connected_10_10": True}},
            "g2_screening": [
                {"name": "armC1_ep3p0", "checkpoint": "/kaggle/working/v58c_p2only_work/train_armC1_p2_exact/epoch_3.pt"},
                {"name": "armC2_ep3p0", "checkpoint": "/kaggle/working/v58c_p2only_work/train_armC2_p2_val/epoch_3.pt"},
            ],
        }),
        encoding="utf-8",
    )
    res_ckpt, res_lbl, info = resolve_checkpoint_from_v58b_verdict(v_win, [tmp_path / "kaggle_in"])
    assert res_ckpt == c1_ckpt
    assert res_lbl == "v58_final_armC1_ep3p0"
    assert info["eligible_for_manuscript_promotion"] is True


def test_resolve_checkpoint_from_v58c_verdict_resolves_soup_c1_50(tmp_path: Path) -> None:
    """Verify exact Kaggle mount resolution for promoted_candidate = 'soup_C1_50'."""
    mount_work = (
        tmp_path
        / "kaggle_input"
        / "alphabuilder-v5-8c-p2-only-gen17"
        / "v58c_p2only_work"
    )
    soup_c1 = mount_work / "soups" / "soup_C1_50.pt"
    soup_c2 = mount_work / "soups" / "soup_C2_50.pt"
    c1_ep3 = mount_work / "train_armC1_p2_exact" / "epoch_3.pt"
    c2_ep3 = mount_work / "train_armC2_p2_val" / "epoch_3.pt"
    for p, tag in [
        (soup_c1, b"soup-c1-50-weights"),
        (soup_c2, b"soup-c2-50-weights"),
        (c1_ep3, b"arm-c1-ep3-weights"),
        (c2_ep3, b"arm-c2-ep3-weights"),
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(tag)

    verdict_p = mount_work / "v58c_eval" / "v58c_p2only_final_verdict.json"
    verdict_p.parent.mkdir(parents=True, exist_ok=True)
    verdict_p.write_text(
        json.dumps({
            "promoted_candidate": "soup_C1_50",
            "g2_direct_victory": True,
            "gen16_best_combo": 0.650979,
            "full_dev_summary": {"ab_combo": 0.665, "gates": {"all_connected_10_10": True}},
            "g2_screening": [
                {"name": "soup_C1_50", "checkpoint": "/kaggle/working/v58c_p2only_work/soups/soup_C1_50.pt", "g2_connected": True, "g2_score": 0.829},
                {"name": "armC1_ep3p0", "checkpoint": "/kaggle/working/v58c_p2only_work/train_armC1_p2_exact/epoch_3.pt", "g2_connected": True, "g2_score": 0.822},
                {"name": "soup_C2_50", "checkpoint": "/kaggle/working/v58c_p2only_work/soups/soup_C2_50.pt", "g2_connected": True, "g2_score": 0.801},
            ],
        }),
        encoding="utf-8",
    )
    res_ckpt, res_lbl, info = resolve_checkpoint_from_v58b_verdict(verdict_p, [tmp_path / "kaggle_input"])
    assert res_ckpt == soup_c1
    assert res_lbl == "v58c_final_soup_C1_50"
    assert info["eligible_for_manuscript_promotion"] is True
    assert info["promoted_candidate"] == "soup_C1_50"

    # Also test dry-run CLI invocation using --from-v58b-verdict with basename auto-discovery
    import subprocess
    import sys

    out_dir = tmp_path / "blind_t1_t6_finalmodel"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_t1_t6_final_model_eval.py",
            "--from-v58b-verdict",
            "v58c_p2only_final_verdict.json",
            "--search-roots",
            str(tmp_path / "kaggle_input"),
            "--out-dir",
            str(out_dir),
            "--no-beso-cache",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "v58c_final_soup_C1_50" in proc.stdout
    assert "soups/soup_C1_50.pt" in proc.stdout
    assert "[DRY-RUN]" in proc.stdout


def test_build_reeval_record_and_bundle_with_real_4way_snapshot(tmp_path: Path) -> None:
    out_dir = tmp_path / "blind_t1_t6_finalmodel"
    out_dir.mkdir()
    ckpt = tmp_path / "v58b_final.pt"
    ckpt.write_bytes(b"new-final-model-weights")
    ckpt_sha = sha256_file(ckpt)

    verdict_data = {
        "verdict": "EMPATE_TECNICO",
        "checkpoint_sha256": ckpt_sha,
        "blind_suite_sha256": FROZEN_BLIND_SUITE_T1_T6_SHA256,
        "connected_count": 6,
        "total_count": 6,
        "bootstrap": {"mean_a": 0.56, "mean_b": 0.5777, "mean_delta": -0.0177},
        "per_scenario": [
            {
                "scenario_id": "T1_cantilever_asymmetric_top",
                "ab_score": 0.60,
                "beso_score": 0.639117,
                "ab_connected": True,
                "ab_volume_pct": 11.5,
                "ab_compliance": 270.0,
                "ab_hollow_pct": 42.0,
                "end_reason": "REWARD_CONVERGENCE",
            },
            {
                "scenario_id": "T4_unseen_res_56x28x8",
                "ab_score": 0.55,
                "beso_score": 0.478498,
                "ab_connected": True,
                "ab_volume_pct": 10.1,
                "ab_compliance": 530.0,
                "ab_hollow_pct": 48.0,
                "end_reason": "REWARD_CONVERGENCE",
            },
        ],
    }
    (out_dir / "blind_t1_t6_verdict.json").write_text(json.dumps(verdict_data), encoding="utf-8")

    ood_4way = Path("data/analysis/ood_baselines_benchmark.json")
    rec = build_reeval_record(
        model_label="v58b_test",
        checkpoint=ckpt,
        checkpoint_sha256=ckpt_sha,
        out_dir=out_dir,
        verdict_data=verdict_data,
        ood_4way_json=ood_4way if ood_4way.is_file() else None,
    )
    assert rec["evaluation_kind"] == "post_opening_final_model_reevaluation"
    assert rec["is_virgin_blind_suite"] is False
    assert rec["historical_single_shot_preserved_unmodified"] is True
    assert rec["matches_frozen_t1_t6_suite_sha256"] is True
    assert rec["artifacts_sha256"]["blind_t1_t6_verdict.json"] is not None
    if ood_4way.is_file():
        t4_row = next(r for r in rec["per_scenario_side_by_side"] if r["scenario_id"] == "T4_unseen_res_56x28x8")
        assert abs(t4_row["ea_hc_64_score"] - 0.008896) < 1e-6
        assert abs(t4_row["simp_topv_halo_score"] - 0.505048) < 1e-6
        assert abs(t4_row["historical_gen16_score"] - 0.536244) < 1e-6
        assert rec["connected_subset_summary"]["n_connected"] == 2

    (out_dir / "final_model_t1_t6_reeval_record.json").write_text(json.dumps(rec), encoding="utf-8")
    zpath = package_json_bundle(out_dir)
    assert zpath.is_file()
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        assert "blind_t1_t6_verdict.json" in names
        assert "final_model_t1_t6_reeval_record.json" in names


def test_t1_t6_runner_and_notebook_compile_cleanly() -> None:
    py_compile.compile("scripts/run_t1_t6_final_model_eval.py", doraise=True)
    py_compile.compile("scripts/build_t1_t6_final_model_notebook.py", doraise=True)
    nb_path = Path("notebooks/alphabuilder-t1-t6-final-model-eval.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) == 5
