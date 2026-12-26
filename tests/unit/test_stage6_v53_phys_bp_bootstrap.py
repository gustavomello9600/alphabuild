"""Unit tests for Stage 6 v5.3 Path A: 100% BESO-Free Euler-Bernoulli Physics-Ignited Option 2 Bootstrap."""

from __future__ import annotations

import random

import numpy as np
import pytest

from alphabuilder.src.logic.selfplay.p2_control import (
    build_euler_bernoulli_blueprint,
    compute_blueprint_growth_fields,
    measure_blueprint_truss_quality,
)
from alphabuilder.src.logic.selfplay.runner import EpisodeConfig, create_empty_state
from alphabuilder.src.logic.selfplay.scenarios_stage6 import (
    build_ood_benchmark_scenarios,
    sample_curriculum_scenario,
)


def test_euler_bernoulli_blueprint_builds_wide_hollow_cantilever_and_rail():
    pytest.importorskip("scipy")
    for bct, lc in (
        ("FULL_CLAMP", {"x": 63, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"}),
        ("RAIL_XY", {"x": 58, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "RAIL_XY"}),
        ("FULL_CLAMP", {"x": 44, "y": 24, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"}),
    ):
        st = create_empty_state((64, 32, 8), lc, bc_type=bct)
        bc_t = (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2])
        f_t = (st.forces[0], st.forces[1], st.forces[2])
        bp = build_euler_bernoulli_blueprint(bc_t, f_t, lc)
        assert bp is not None and bp.shape == (64, 32, 8)
        valid, tgt, core, stats = compute_blueprint_growth_fields(bp, bc_t, f_t, lc, adaptive_lean=True)
        assert valid is True
        assert tgt is not None and core is not None
        hol, iy = measure_blueprint_truss_quality(tgt > 0.0)
        assert 0.04 <= stats["bp_vol"] <= 0.14
        assert hol >= 0.45
        assert iy >= 0.35
        assert stats["bp_core_voxels"] >= 1000


def test_euler_bernoulli_blueprint_handles_all_ood_topologies_including_bridge_keepout_3d():
    pytest.importorskip("scipy")
    for sc in build_ood_benchmark_scenarios():
        res = tuple(sc.get("resolution", (64, 32, 8)))
        st = create_empty_state(
            res,
            sc["load_config"],
            bc_type=sc["bc_type"],
            bc_masks=sc.get("bc_masks"),
            forces=sc.get("forces"),
            domain_mask=sc.get("domain_mask"),
        )
        bc_t = (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2])
        f_t = (st.forces[0], st.forces[1], st.forces[2])
        bp = build_euler_bernoulli_blueprint(bc_t, f_t, sc["load_config"], domain_mask=st.domain_mask)
        assert bp is not None
        if st.domain_mask is not None:
            # Must never put probability inside forbidden keepout voxels
            keepout = (st.domain_mask < 0.5) & ~((st.bc_masks[0] > 0.5) | (st.bc_masks[1] > 0.5) | (st.bc_masks[2] > 0.5))
            assert float(bp[keepout].max()) == 0.0 if np.any(keepout) else True
        valid, tgt, core, stats = compute_blueprint_growth_fields(
            bp, bc_t, f_t, sc["load_config"], domain_mask=st.domain_mask, adaptive_lean=True
        )
        assert valid is True, f"Failed on {sc['id']}"
        assert tgt is not None and core is not None
        hol, iy = measure_blueprint_truss_quality(tgt > 0.0)
        assert hol >= 0.40
        assert iy >= 0.35
        assert stats["bp_core_voxels"] >= 1000


def test_euler_bernoulli_blueprint_100pct_valid_across_curriculum_tiers():
    pytest.importorskip("scipy")
    rng = random.Random(5301)
    for _ in range(12):
        sc = sample_curriculum_scenario(generation=8, rng=rng)
        st = create_empty_state(
            sc.resolution,
            sc.load_config,
            bc_type=sc.bc_type,
            bc_masks=sc.bc_masks,
            forces=sc.forces,
            domain_mask=sc.domain_mask,
        )
        bc_t = (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2])
        f_t = (st.forces[0], st.forces[1], st.forces[2])
        bp = build_euler_bernoulli_blueprint(bc_t, f_t, sc.load_config, domain_mask=st.domain_mask)
        assert bp is not None
        valid, _, _, _ = compute_blueprint_growth_fields(
            bp, bc_t, f_t, sc.load_config, domain_mask=st.domain_mask, adaptive_lean=True
        )
        assert valid is True, f"Failed on curriculum family={sc.family}"


def test_v53_path_a_remains_strictly_opt_in_training_only():
    cfg = EpisodeConfig()
    assert cfg.v51_bp_p1_guide is False
    assert cfg.v51_bp_source == "neural"


def test_balanced_family_quota_covers_all_families_without_canonical_leakage():
    pytest.importorskip("scipy")
    from alphabuilder.src.logic.selfplay.scenarios_stage6 import (
        is_near_canonical_scenario,
        sample_balanced_family_scenario,
    )

    rng = random.Random(5400)
    scens = [sample_balanced_family_scenario(i, rng=rng) for i in range(24)]
    bc_counts = {}
    for sc in scens:
        bc_counts[sc.bc_type] = bc_counts.get(sc.bc_type, 0) + 1
        if sc.resolution == (64, 32, 8) and sc.bc_type in ("FULL_CLAMP", "RAIL_XY"):
            assert not is_near_canonical_scenario(sc.load_config, sc.bc_type, tol_xy=1)
        st = create_empty_state(
            sc.resolution, sc.load_config, bc_type=sc.bc_type,
            bc_masks=sc.bc_masks, forces=sc.forces, domain_mask=sc.domain_mask,
        )
        bc_t = (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2])
        f_t = (st.forces[0], st.forces[1], st.forces[2])
        bp = build_euler_bernoulli_blueprint(bc_t, f_t, sc.load_config, domain_mask=st.domain_mask)
        assert bp is not None
        valid, _, _, _ = compute_blueprint_growth_fields(
            bp, bc_t, f_t, sc.load_config, domain_mask=st.domain_mask, adaptive_lean=True
        )
        assert valid is True, f"Failed Euler-Bernoulli on balanced slot {sc.scenario_id}"

    assert bc_counts["FULL_CLAMP"] >= 6
    assert bc_counts["RAIL_XY"] >= 6
    assert bc_counts["BRIDGE_MBB"] == 2
    assert bc_counts["KEEPOUT_WINDOW"] == 2
    assert bc_counts["DUAL_PAD_CLAMP"] == 2
    assert bc_counts["PARTIAL_CLAMP"] == 2


def test_warmup_dataset_none_mutes_all_warmup_blueprints(tmp_path):
    pytest.importorskip("torch")
    from alphabuilder.src.neural.dataset import TopologyDatasetV31
    from tests.unit.test_stage6_v52_neural_bp_bootstrap import _make_tiny_warmup_db

    db = tmp_path / "wu_none.db"
    _make_tiny_warmup_db(db)
    ds = TopologyDatasetV31(db, augment=False, compute_legal_mask=False, bp_allowed_strategies=["NONE"])
    assert len(ds) == 2
    assert all(float(ds[i]["blueprint_mask"].item()) == 0.0 for i in range(len(ds)))


def test_save_game_and_inspect_counts_for_shard_resume(tmp_path):
    from alphabuilder.src.logic.selfplay.storage import (
        GameInfo,
        initialize_selfplay_db,
        inspect_selfplay_db_counts,
        save_game,
    )

    shard_db = tmp_path / "shard_0.db"
    initialize_selfplay_db(shard_db)
    zeros = np.zeros((3, 16, 8, 4), dtype=np.float32)
    for k in range(2):
        save_game(
            shard_db,
            GameInfo(
                game_id=f"pre_{k}",
                neural_engine="phys_uvit",
                checkpoint_version="v54-gen9",
                bc_masks=zeros,
                forces=zeros,
                load_config={"x": 15, "y": 4, "z": 2, "fx": 0.0, "fy": -1.0, "fz": 0.0},
                bc_type="FULL_CLAMP",
                resolution=(16, 8, 4),
                final_score=0.5,
                final_compliance=400.0,
                final_volume=0.12,
                total_steps=10,
            ),
        )
    n_g, n_s, n_p = inspect_selfplay_db_counts(shard_db)
    assert n_g == 2 and n_s == 0 and n_p == 0


def test_worker_shard_resume_skips_completed_episodes(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import argparse
    import json
    from alphabuilder.src.logic.selfplay.storage import GameInfo, initialize_selfplay_db, save_game
    import scripts.run_selfplay_pipeline as rsp

    shard_db = tmp_path / "shard_0.db"
    shard_stats = tmp_path / "stats_0.json"
    initialize_selfplay_db(shard_db)
    zeros = np.zeros((3, 16, 8, 4), dtype=np.float32)
    for k in range(2):
        save_game(
            shard_db,
            GameInfo(
                game_id=f"pre_{k}",
                neural_engine="phys_uvit",
                checkpoint_version="v54-gen9",
                bc_masks=zeros,
                forces=zeros,
                load_config={"x": 15, "y": 4, "z": 2, "fx": 0.0, "fy": -1.0, "fz": 0.0},
                bc_type="FULL_CLAMP",
                resolution=(16, 8, 4),
                final_score=0.5,
                final_compliance=400.0,
                final_volume=0.12,
                total_steps=10,
            ),
        )
    shard_stats.write_text(json.dumps([{"seed_ep": 0}, {"seed_ep": 1}]), encoding="utf-8")

    called_slots = []
    monkeypatch.setattr(rsp, "AlphaBuilderInference", lambda *a, **kw: object())

    def _fake_run_ep(model, db_path, ep_cfg, scenario=None):
        called_slots.append((ep_cfg.seed, scenario.scenario_id if scenario else None))
        return None, None, None, {
            "tier": 1, "family": "FAKE", "end_reason": "MCTS_STOP",
            "connected_final": True, "phase1_steps": 4, "phase2_steps": 4,
            "final_volume": 0.11, "final_compliance": 350.0, "final_score": 0.55,
            "p2_rem_actions": 1, "probes_adopted": 0, "probes_run": 0, "elapsed_sec": 0.1,
        }

    monkeypatch.setattr(rsp, "run_episode_with_stats", _fake_run_ep)

    args = argparse.Namespace(
        shard_db=shard_db,
        shard_stats=shard_stats,
        checkpoint=tmp_path / "fake.pt",
        generation=9,
        episodes=4,
        tier_weights="",
        num_simulations=16,
        max_phase1_steps=20,
        max_phase2_steps=20,
        p2_batch_early=16,
        p2_batch_late=8,
        probe_prob=0.5,
        fem_backend="fast_amg",
        device="cpu",
        legacy_mcts=False,
        v42_mcts=False,
        v43_mcts=False,
        v44_mcts=False,
        v45_mcts=True,
        v50_train_only=False,
        v50_train_tournament=True,
        v51_bp_p1_guide=True,
        v51_bp_source="neural_or_physics",
        balanced_family_quota=True,
        shard_offset=0,
        resume_shard=True,
        seed=5400,
    )
    rsp._run_worker_shard(args)
    assert len(called_slots) == 2
    assert [s[0] for s in called_slots] == [5400002, 5400003]
    flushed = json.loads(shard_stats.read_text(encoding="utf-8"))
    assert len(flushed) == 4


