"""Unit tests for Stage 6 v5.5 Path A training-only dual-chord sync, Phase-2 closure,
anti-amputation shield, and hollowness-filtered replay/blueprint supervision.

Zero inference changes are introduced in v5.5; all new behavior is strictly behind
training-only flags defaulting to False / 0.0.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from alphabuilder.src.logic.selfplay.p2_control import (
    build_euler_bernoulli_blueprint,
    compute_blueprint_growth_fields,
    compute_blueprint_p1_potential,
    compute_bp_closure_status,
    compute_dynamic_branch_policy_bias,
    measure_blueprint_truss_quality,
    split_blueprint_branches,
)


def _make_cantilever_setup(res=(64, 32, 8)):
    nx, ny, nz = res
    bc = np.zeros((3, nx, ny, nz), dtype=np.float32)
    bc[:, 0, :, :] = 1.0
    forces = np.zeros((3, nx, ny, nz), dtype=np.float32)
    forces[1, nx - 1, 15:18, 3:5] = -1.0
    load_cfg = {"x": nx - 1, "y": 16, "z_range": [3, 5], "direction": [0.0, -1.0, 0.0]}
    return (bc[0], bc[1], bc[2]), (forces[0], forces[1], forces[2]), load_cfg


def _make_bridge_setup(res=(64, 32, 8)):
    nx, ny, nz = res
    bc = np.zeros((3, nx, ny, nz), dtype=np.float32)
    bc[:, 0, 0:6, :] = 1.0
    bc[1, nx - 1, 0:6, :] = 1.0
    forces = np.zeros((3, nx, ny, nz), dtype=np.float32)
    forces[1, nx // 2, ny - 2 : ny, 3:5] = -1.0
    load_cfg = {"x": nx // 2, "y": ny - 1, "z_range": [3, 5], "direction": [0.0, -1.0, 0.0]}
    return (bc[0], bc[1], bc[2]), (forces[0], forces[1], forces[2]), load_cfg


def test_split_blueprint_branches_cantilever_and_bridge():
    """Both cantilever (top/bottom chords) and bridge (left/right arches) split cleanly."""
    bc_c, f_c, lcfg_c = _make_cantilever_setup()
    bp_c = build_euler_bernoulli_blueprint(bc_c, f_c, lcfg_c)
    assert bp_c is not None
    br_a, br_b = split_blueprint_branches(bp_c, bc_c, f_c)
    assert br_a is not None and br_b is not None
    assert (br_a > 0).sum() >= 50 and (br_b > 0).sum() >= 50
    assert not np.any((br_a > 0) & (br_b > 0)), "Branches must be disjoint"
    # Upper branch should have higher mean y than lower branch
    ya = np.argwhere(br_a > 0)[:, 1].mean()
    yb = np.argwhere(br_b > 0)[:, 1].mean()
    assert ya > yb + 8.0

    bc_b, f_b, lcfg_b = _make_bridge_setup()
    bp_b = build_euler_bernoulli_blueprint(bc_b, f_b, lcfg_b)
    assert bp_b is not None
    ba_b, bb_b = split_blueprint_branches(bp_b, bc_b, f_b)
    assert ba_b is not None and bb_b is not None
    assert (ba_b > 0).sum() >= 50 and (bb_b > 0).sum() >= 50
    assert not np.any((ba_b > 0) & (bb_b > 0))
    # Bridge branches should separate along X (left support vs right support)
    xa = np.argwhere(ba_b > 0)[:, 0].mean()
    xb = np.argwhere(bb_b > 0)[:, 0].mean()
    assert abs(xb - xa) > 15.0


def test_sync_p1_potential_and_dynamic_policy_bias_favor_lagging_chord():
    """When chord A runs ahead of chord B, v5.5 potential & bias strongly reward advancing B."""
    bc_c, f_c, lcfg_c = _make_cantilever_setup()
    bp_c = build_euler_bernoulli_blueprint(bc_c, f_c, lcfg_c)
    valid, bp_tgt, bp_core, _ = compute_blueprint_growth_fields(bp_c, bc_c, f_c, lcfg_c)
    assert valid and bp_tgt is not None and bp_core is not None
    branches = split_blueprint_branches(bp_tgt, bc_c, f_c)
    br_a, br_b = branches
    assert br_a is not None and br_b is not None

    # Build asymmetric density: 60% of branch A filled, only 20% of branch B filled
    a_pts = np.argwhere(br_a > 0)
    b_pts = np.argwhere(br_b > 0)
    a_pts = a_pts[np.argsort(a_pts[:, 0])]
    b_pts = b_pts[np.argsort(b_pts[:, 0])]

    d_base = np.zeros_like(bp_tgt, dtype=np.float32)
    na = int(0.60 * len(a_pts))
    nb = int(0.20 * len(b_pts))
    for p in a_pts[:na]:
        d_base[tuple(p)] = 1.0
    for p in b_pts[:nb]:
        d_base[tuple(p)] = 1.0

    # Candidate 1: advance leading branch A by 40 voxels
    d_lead = d_base.copy()
    for p in a_pts[na : na + 40]:
        d_lead[tuple(p)] = 1.0
    # Candidate 2: advance lagging branch B by 40 voxels
    d_lag = d_base.copy()
    for p in b_pts[nb : nb + 40]:
        d_lag[tuple(p)] = 1.0

    phi_lead = compute_blueprint_p1_potential(d_lead, bp_tgt, bp_core, phi_geo=0.5, bp_branches=branches)
    phi_lag = compute_blueprint_p1_potential(d_lag, bp_tgt, bp_core, phi_geo=0.5, bp_branches=branches)
    assert phi_lag > phi_lead + 0.03, f"Expected lagging branch progress ({phi_lag:.4f}) >> leading ({phi_lead:.4f})"

    dyn = compute_dynamic_branch_policy_bias(d_base, branches)
    assert dyn is not None
    assert float(dyn[br_b > 0].mean()) > 0.8
    assert float(dyn[br_a > 0].mean()) < -0.5


def test_v55_close_truss_add_targets_dangling_chord_and_shield_blocks_amputation():
    """Core v5.5 regression test for the 'dangling 2nd chord' syndrome."""
    from alphabuilder.src.logic.selfplay.runner import (
        _build_beso_filtered_rem_batch,
        _build_v55_close_truss_add_batch,
    )

    bc_c, f_c, lcfg_c = _make_cantilever_setup(res=(32, 16, 4))
    nx, ny, nz = 32, 16, 4

    # Construct clean two-chord blueprint target: top chord (y=13..14) + bottom chord (y=1..2) + vertical tie at load x=31
    bp_tgt = np.zeros((nx, ny, nz), dtype=np.float32)
    bp_tgt[:, 13:15, 1:3] = 1.0
    bp_tgt[:, 1:3, 1:3] = 1.0
    bp_tgt[30:32, 1:15, 1:3] = 1.0
    bp_core = np.zeros((nx, ny, nz), dtype=bool)
    bp_core[2:29, 4:12, 1:3] = True
    branches = split_blueprint_branches(bp_tgt, bc_c, f_c)

    # Current density: top chord CONNECTED to load (high SED!), bottom chord DANGLING 3 voxels short (x=0..26, SED=0!)
    # plus a small unprotected excess bump at y=12 (outside bp_tgt) with low SED.
    dens = np.zeros((nx, ny, nz), dtype=np.float32)
    dens[:, 13:15, 1:3] = 1.0
    dens[30:32, 7:15, 1:3] = 1.0       # load connected via top chord
    dens[0:27, 1:3, 1:3] = 1.0         # dangling bottom chord stops at x=26!
    dens[4:12, 12, 1:3] = 1.0          # unprotected low-SED excess outside bp_tgt

    sed = np.zeros((nx, ny, nz), dtype=np.float32)
    sed[:, 13:15, 1:3] = 10.0          # high SED on connected top chord
    sed[30:32, 7:15, 1:3] = 10.0
    sed[4:12, 12, 1:3] = 0.05          # low SED excess
    # Dangling bottom chord has SED == 0.0!

    needs, recall = compute_bp_closure_status(dens, bp_tgt, compliance=150000.0, phase2_steps_run=0)
    assert needs is True
    assert recall < 0.95

    # 1) Close-truss ADD candidate must pick boundary voxels on the dangling bottom chord (x=27, y=1..2)
    # and NEVER inside bp_core!
    close_acts = _build_v55_close_truss_add_batch(
        dens, bc_c, bp_tgt, bp_core, sed_map=sed, k_target=12, bp_branches=branches
    )
    assert len(close_acts) > 0
    for ch, ax, ay, az in close_acts:
        assert ch == 0
        assert not bp_core[ax, ay, az], "Must never fill neutral core void"
        assert bp_tgt[ax, ay, az] > 0.15
    # Majority of chosen voxels must lie on the dangling bottom chord / load closure side (y < 8)
    n_low = sum(1 for _, _, ay, _ in close_acts if ay < 8)
    assert n_low >= max(4, len(close_acts) // 2), f"Expected dangling-chord closure voxels, got {close_acts}"

    # 2) Anti-amputation shield MUST protect every voxel of the SED=0 dangling bottom chord!
    protect = bp_tgt > 0.35
    rem_unshielded = _build_beso_filtered_rem_batch(
        dens, bc_c, f_c, lcfg_c, sed_map=sed, k_target=12, min_vol_frac=0.05, protect_mask=None
    )
    rem_shielded = _build_beso_filtered_rem_batch(
        dens, bc_c, f_c, lcfg_c, sed_map=sed, k_target=12, min_vol_frac=0.05, protect_mask=protect
    )
    # Without shield, SED=0 dangling chord gets amputated!
    assert any(protect[ax, ay, az] for _, ax, ay, az in rem_unshielded)
    # With shield, ZERO protected dangling-chord voxels are removed; only unprotected excess is touched!
    assert all(not protect[ax, ay, az] for _, ax, ay, az in rem_shielded)
    assert len(rem_shielded) > 0


def test_selfplay_dataset_v55_hollow_filters(tmp_path: Path):
    """bp_min_hollow and policy_min_hollow filter collapsed-solid games while preserving Value/probes."""
    torch = pytest.importorskip("torch")
    _ = torch
    from alphabuilder.src.logic.storage import serialize_array
    from alphabuilder.src.neural.selfplay_dataset import SelfPlayDataset

    db = tmp_path / "v55_filter_test.db"
    res = (32, 16, 4)
    bc_c, f_c, _ = _make_cantilever_setup(res=res)
    bc_arr = np.stack(bc_c, axis=0)
    f_arr = np.stack(f_c, axis=0)
    dm_arr = np.ones(res, dtype=np.float32)

    # Hollow truss (top y=13..14 + bottom y=1..2 + tip tie -> high hollowness > 0.50)
    d_hollow = np.zeros(res, dtype=np.float32)
    d_hollow[:, 13:15, 1:3] = 1.0
    d_hollow[:, 1:3, 1:3] = 1.0
    d_hollow[30:32, 1:15, 1:3] = 1.0
    hol_h, _ = measure_blueprint_truss_quality(d_hollow > 0.5)
    assert hol_h >= 0.45

    # Solid wedge (y=6..10 continuous -> hollowness == 0.0)
    d_solid = np.zeros(res, dtype=np.float32)
    d_solid[:, 6:11, 1:3] = 1.0
    hol_s, _ = measure_blueprint_truss_quality(d_solid > 0.5)
    assert hol_s < 0.05

    visits_add = np.zeros(res, dtype=np.float32)
    visits_add[5, 5, 1] = 10.0
    visits_rem = np.zeros(res, dtype=np.float32)

    conn = sqlite3.connect(str(db))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            bc_masks_blob BLOB,
            forces_blob BLOB,
            resolution TEXT,
            final_score REAL,
            domain_mask_blob BLOB,
            bc_type TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE game_steps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT,
            step INTEGER,
            phase TEXT,
            density_blob BLOB,
            mcts_visit_add_blob BLOB,
            mcts_visit_remove_blob BLOB,
            is_connected INTEGER,
            compliance_fem REAL,
            value_target REAL,
            fem_reward REAL,
            final_reward REAL,
            sed_map_blob BLOB
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE fem_probes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT,
            step INTEGER,
            density_blob BLOB,
            is_connected INTEGER,
            compliance_fem REAL,
            fem_reward REAL,
            sed_map_blob BLOB
        )
        """
    )
    va_blob = serialize_array(visits_add)
    vr_blob = serialize_array(visits_rem)
    for gid, d_fin in [("g_hollow", d_hollow), ("g_solid", d_solid)]:
        cur.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?)",
            (gid, serialize_array(bc_arr), serialize_array(f_arr), json.dumps(list(res)), 0.60, serialize_array(dm_arr), "FULL_CLAMP"),
        )
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (gid, 0, "GROWTH", serialize_array(np.zeros(res, dtype=np.float32)), va_blob, vr_blob, 0, None, 0.55, None, 0.55, None),
        )
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (gid, 1, "REFINEMENT", serialize_array(d_fin), va_blob, vr_blob, 1, 200.0, 0.60, 0.60, 0.60, None),
        )
        cur.execute(
            "INSERT INTO fem_probes (game_id, step, density_blob, is_connected, compliance_fem, fem_reward, sed_map_blob) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (gid, 1, serialize_array(d_fin), 1, 190.0, 0.62, None),
        )
    conn.commit()
    conn.close()

    ds = SelfPlayDataset(
        [db],
        augment=False,
        include_probes=True,
        enable_selfplay_blueprint=True,
        bp_top_quantile=1.0,
        bp_min_reward=0.20,
        bp_max_volume=0.40,
        bp_min_hollow=0.25,
        policy_min_hollow=0.22,
    )
    # 1) Only g_hollow gets a blueprint target!
    assert ds.bp_eligible_games_count == 1
    assert ds.games["g_hollow"].get("blueprint") is not None
    assert ds.games["g_solid"].get("blueprint") is None

    # 2) g_solid has its Phase-2 policy masked, while retaining GROWTH policy + Value + FEM probe!
    assert ds.p2_policy_masked_games_count == 1
    g_h_idx = ds._game_idx_to_id.index("g_hollow")
    g_s_idx = ds._game_idx_to_id.index("g_solid")
    ref_h = np.where((ds._game_indices == g_h_idx) & (ds._phases == 1) & (ds._is_probe == 0))[0]
    ref_s = np.where((ds._game_indices == g_s_idx) & (ds._phases == 1) & (ds._is_probe == 0))[0]
    gro_s = np.where((ds._game_indices == g_s_idx) & (ds._phases == 0) & (ds._is_probe == 0))[0]
    prb_s = np.where((ds._game_indices == g_s_idx) & (ds._is_probe == 1))[0]
    assert int(ds._policy_valid_flag[ref_h[0]]) == 1
    assert int(ds._policy_valid_flag[ref_s[0]]) == 0, "Collapsed-solid game must have P2 policy masked"
    assert int(ds._policy_valid_flag[gro_s[0]]) == 1, "GROWTH policy stays intact"
    assert len(prb_s) == 1, "FEM probes on solid game stay intact for Value/Pairwise calibration"


def test_v55_defaults_preserve_zero_inference_change():
    """Default EpisodeConfig and evaluate_inference_scenarios.py stay 100% untouched."""
    from alphabuilder.src.logic.selfplay.runner import EpisodeConfig

    cfg = EpisodeConfig()
    assert cfg.v55_sync_p1_chords is False
    assert cfg.v55_close_truss_tournament is False
    eval_src = Path("scripts/evaluate_inference_scenarios.py").read_text(encoding="utf-8")
    assert "v55_sync_p1_chords" not in eval_src
    assert "v55_close_truss_tournament" not in eval_src
    assert "build_euler_bernoulli_blueprint" not in eval_src
