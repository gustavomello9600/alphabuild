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

