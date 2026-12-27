"""Unit tests for Stage 6 v5.6:
1. Physical multi-support connectivity fix (D10.2) across BRIDGE_MBB & DUAL_PAD_CLAMP.
2. Training-only Phase-1 distance-based arrival sync + load-halo brake (--v56-arrival-sync).
3. Training-only Phase-2 1-step shortest-path bridge closure (_build_v55_close_truss_add_batch bridge_mode).
4. Training-only Phase-1 policy hollow hygiene + legacy multi-support filtering in SelfPlayDataset.
5. v5.6 balanced family quota (2x asym FULL_CLAMP, 2x asym RAIL_XY, 2x BRIDGE_MBB; zero S1-S6 / T1-T6 leakage).
"""

from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from alphabuilder.src.logic.selfplay.p2_control import (
    build_euler_bernoulli_blueprint,
    compute_blueprint_growth_fields,
    compute_blueprint_p1_potential,
    compute_dynamic_branch_policy_bias,
    measure_blueprint_truss_quality,
    split_blueprint_branches,
)
from alphabuilder.src.logic.selfplay.reward import (
    analyze_structure_islands,
    calculate_connectivity_reward,
    calculate_pbrs_potential,
    check_structure_connectivity,
    compute_geodesic_load_distance,
)
from alphabuilder.src.logic.selfplay.scenarios_stage6 import (
    build_ood_benchmark_scenarios,
    is_near_blind_scenario,
    is_near_canonical_scenario,
    sample_balanced_family_scenario,
)


def _make_bridge_domain(res=(32, 16, 4)):
    nx, ny, nz = res
    bc = np.zeros((3, nx, ny, nz), dtype=np.float32)
    bc[:, 0, 0:4, :] = 1.0
    bc[1, nx - 1, 0:4, :] = 1.0
    forces = np.zeros((3, nx, ny, nz), dtype=np.float32)
    forces[1, nx // 2, ny - 2 : ny, 1:3] = -1.0
    cfg = {"x": nx // 2, "y": ny - 1, "z_start": 1, "z_end": 3, "bc_type": "BRIDGE_MBB"}
    return (bc[0], bc[1], bc[2]), (forces[0], forces[1], forces[2]), cfg


def _make_asym_cantilever(res=(64, 32, 8)):
    nx, ny, nz = res
    bc = np.zeros((3, nx, ny, nz), dtype=np.float32)
    bc[:, 0, :, :] = 1.0
    forces = np.zeros((3, nx, ny, nz), dtype=np.float32)
    forces[1, nx - 1, 5:8, 3:5] = -1.0
    cfg = {"x": nx - 1, "y": 6, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"}
    return (bc[0], bc[1], bc[2]), (forces[0], forces[1], forces[2]), cfg


def test_multisupport_connectivity_requires_all_supports_on_bridge_and_dualpad():
    """Connecting only 1 of 2 supports on BRIDGE_MBB must be disconnected, with PBRS pulling 2nd arch."""
    res = (32, 16, 4)
    bc, forces, cfg = _make_bridge_domain(res=res)
    nx, ny, nz = res

    # Only left support connected to midspan top load; right support has only a small seed
    half_bridge = np.zeros(res, dtype=np.float32)
    half_bridge[0 : nx // 2 + 1, 0:2, 1:3] = 1.0
    half_bridge[nx // 2, 0:ny, 1:3] = 1.0
    half_bridge[nx - 3 : nx, 0:2, 1:3] = 1.0  # right support seed growing, not yet connected

    sup_ok, load_ok = check_structure_connectivity(half_bridge, cfg, bc_masks=bc, forces=forces)
    assert sup_ok is True
    assert load_ok is False, "Half-bridge connected to only 1 of 2 supports must NOT count as connected"

    isl_half = analyze_structure_islands(half_bridge, cfg, bc_masks=bc, forces=forces)
    assert isl_half["is_connected"] is False
    assert isl_half["loose_voxels"] == 0, "Growing 2nd support front must NOT be penalized as loose debris"

    _, cfrac_half = calculate_connectivity_reward(half_bridge, bc, forces)
    assert 0.4 <= cfrac_half <= 0.6, f"Expected ~0.5 connectivity fraction for 1/2 supports, got {cfrac_half}"

    # Advancing the 2nd arch closer to the load MUST increase PBRS potential smoothly!
    dist_f = compute_geodesic_load_distance(res, forces)
    phi_far, _ = calculate_pbrs_potential(half_bridge, bc, forces, cfg, dist_field=dist_f)
    half_bridge_closer = half_bridge.copy()
    half_bridge_closer[nx - 10 : nx, 0:2, 1:3] = 1.0
    phi_closer, _ = calculate_pbrs_potential(half_bridge_closer, bc, forces, cfg, dist_field=dist_f)
    assert phi_closer > phi_far + 0.02, f"PBRS must pull 2nd support arch ({phi_closer:.4f} > {phi_far:.4f})"

    # Now connect the right arch all the way to the load -> full connection!
    full_bridge = half_bridge.copy()
    full_bridge[nx // 2 : nx, 0:2, 1:3] = 1.0
    sup_full, load_full = check_structure_connectivity(full_bridge, cfg, bc_masks=bc, forces=forces)
    assert sup_full is True and load_full is True
    isl_full = analyze_structure_islands(full_bridge, cfg, bc_masks=bc, forces=forces)
    assert isl_full["is_connected"] is True
    _, cfrac_full = calculate_connectivity_reward(full_bridge, bc, forces)
    assert cfrac_full >= 0.999

    # Also verify DUAL_PAD_CLAMP (G1) rejects single-pad cantilever and accepts dual-pad truss
    g1 = build_ood_benchmark_scenarios()[0]
    g1_bc = tuple(g1["bc_masks"])
    g1_f = tuple(g1["forces"])
    g1_one_pad = np.zeros(g1["resolution"], dtype=np.float32)
    g1_one_pad[:, 0:6, 3:6] = 1.0
    g1_one_pad[57:60, 0:18, 3:6] = 1.0
    assert analyze_structure_islands(g1_one_pad, g1["load_config"], bc_masks=g1_bc, forces=g1_f)["is_connected"] is False
    g1_two_pad = g1_one_pad.copy()
    g1_two_pad[:, 26:30, 3:6] = 1.0
    g1_two_pad[57:60, 14:30, 3:6] = 1.0
    assert analyze_structure_islands(g1_two_pad, g1["load_config"], bc_masks=g1_bc, forces=g1_f)["is_connected"] is True


def test_v56_arrival_sync_brakes_short_chord_on_asymmetric_cantilever():
    """On S2-like asymmetric cantilever (y=6), arrival_sync holds short bottom chord outside load halo."""
    bc, forces, cfg = _make_asym_cantilever()
    bp = build_euler_bernoulli_blueprint(bc, forces, cfg)
    assert bp is not None
    valid, bp_tgt, bp_core, _ = compute_blueprint_growth_fields(bp, bc, forces, cfg)
    assert valid and bp_tgt is not None and bp_core is not None
    branches = split_blueprint_branches(bp_tgt, bc, forces)
    br_a, br_b = branches  # br_a = top (long diagonal), br_b = bottom (short horizontal)
    assert br_a is not None and br_b is not None

    ldf = compute_geodesic_load_distance((64, 32, 8), forces)
    assert ldf is not None

    # Fill bottom chord nearly to the load (dist <= 5), while top diagonal chord is still ~18 voxels away
    d = np.zeros((64, 32, 8), dtype=np.float32)
    b_pts = np.argwhere(br_b > 0)
    a_pts = np.argwhere(br_a > 0)
    for p in b_pts:
        if ldf[tuple(p)] >= 4.0:
            d[tuple(p)] = 1.0
    for p in a_pts:
        if ldf[tuple(p)] >= 20.0:
            d[tuple(p)] = 1.0

    bias = compute_dynamic_branch_policy_bias(
        d, branches, load_dist_field=ldf, arrival_sync=True
    )
    assert bias is not None
    # Halo around the load outside lagging top branch must be heavily braked (< -4.0)
    halo_brake_zone = (ldf <= 6.0) & (~(br_a > 0))
    assert float(bias[halo_brake_zone].mean()) < -3.5
    # Lagging top diagonal branch must be strongly boosted (> +1.5)
    assert float(bias[br_a > 0].mean()) > 1.5

    # Potential must strongly prefer advancing lagging top chord toward load over pushing bottom chord closer
    d_adv_a = d.copy()
    for p in a_pts:
        if 14.0 <= ldf[tuple(p)] < 20.0:
            d_adv_a[tuple(p)] = 1.0
    d_adv_b = d.copy()
    for p in b_pts:
        if ldf[tuple(p)] < 4.0:
            d_adv_b[tuple(p)] = 1.0
    phi_a = compute_blueprint_p1_potential(d_adv_a, bp_tgt, bp_core, 0.5, bp_branches=branches, load_dist_field=ldf, arrival_sync=True)
    phi_b = compute_blueprint_p1_potential(d_adv_b, bp_tgt, bp_core, 0.5, bp_branches=branches, load_dist_field=ldf, arrival_sync=True)
    assert phi_a > phi_b + 0.04


def test_v56_bridge_closure_closes_dangling_gap_in_one_step():
    """v5.6 bridge_mode closes a 4-voxel dangling chord gap directly into the load in ONE candidate batch."""
    from alphabuilder.src.logic.selfplay.runner import _build_v55_close_truss_add_batch

    res = (32, 16, 4)
    nx, ny, nz = res
    bc = np.zeros((3, nx, ny, nz), dtype=np.float32)
    bc[:, 0, :, :] = 1.0
    forces = np.zeros((3, nx, ny, nz), dtype=np.float32)
    forces[1, nx - 1, 7:9, 1:3] = -1.0
    load_mask = np.abs(forces[1]) > 1e-6

    bp_tgt = np.zeros(res, dtype=np.float32)
    bp_tgt[:, 13:15, 1:3] = 1.0
    bp_tgt[:, 1:3, 1:3] = 1.0
    bp_tgt[30:32, 1:15, 1:3] = 1.0
    bp_core = np.zeros(res, dtype=bool)
    bp_core[2:29, 4:12, 1:3] = True
    branches = split_blueprint_branches(bp_tgt, tuple(bc), tuple(forces))

    # Top chord connected to load; bottom chord stops at x=26 (4-voxel horizontal gap x=27..30 + vertical tie y=3..6!)
    dens = np.zeros(res, dtype=np.float32)
    dens[:, 13:15, 1:3] = 1.0
    dens[30:32, 7:15, 1:3] = 1.0
    dens[0:27, 1:3, 1:3] = 1.0

    acts = _build_v55_close_truss_add_batch(
        dens,
        tuple(bc),
        bp_tgt,
        bp_core,
        sed_map=None,
        k_target=16,
        bp_branches=branches,
        load_mask=load_mask,
        bridge_mode=True,
    )
    assert len(acts) > 0
    post = dens.copy()
    for ch, x, y, z in acts:
        assert ch == 0
        assert not bp_core[x, y, z]
        post[x, y, z] = 1.0

    # After this SINGLE candidate batch, bottom chord (x=5, y=1, z=1) must be 6-connected to top/load!
    from scipy import ndimage

    lbl, _ = ndimage.label(post > 0.5)
    assert lbl[5, 1, 1] > 0 and lbl[5, 1, 1] == lbl[31, 7, 1], "1-step bridge closure must connect dangling bottom chord to load!"


def test_v56_balanced_quota_doubles_bottlenecks_without_leakage():
    """Verify v5.6 12-slot quota doubles bottleneck families with zero canonical/blind leakage."""
    rng = random.Random(5600)
    scens = [sample_balanced_family_scenario(i, rng=rng, mode="v56") for i in range(24)]
    bc_counts = {}
    for sc in scens:
        bc_counts[sc.bc_type] = bc_counts.get(sc.bc_type, 0) + 1
        if sc.resolution == (64, 32, 8) and sc.bc_type in ("FULL_CLAMP", "RAIL_XY"):
            assert not is_near_canonical_scenario(sc.load_config, sc.bc_type, tol_xy=1)
            assert not is_near_blind_scenario(sc.load_config, sc.bc_type, tol_xy=2)
    assert bc_counts["BRIDGE_MBB"] == 4
    assert bc_counts["FULL_CLAMP"] >= 6
    assert bc_counts["RAIL_XY"] >= 6
    assert bc_counts["DUAL_PAD_CLAMP"] == 2
    assert bc_counts["KEEPOUT_WINDOW"] == 2


def test_v56_dataset_p1_hollow_and_multisup_hygiene(tmp_path: Path):
    """Verify SelfPlayDataset v5.6 P1 hollow + multi-support filters preserve Value while cleaning policy/BP."""
    pytest.importorskip("torch")
    from alphabuilder.src.logic.storage import serialize_array, serialize_sparse, sparse_encode
    from alphabuilder.src.neural.selfplay_dataset import SelfPlayDataset

    res = (32, 16, 4)
    bc_b, f_b, _ = _make_bridge_domain(res=res)
    bc_arr = np.stack(bc_b, axis=0)
    f_arr = np.stack(f_b, axis=0)

    # Game 1: valid 2-support hollow bridge; Game 2: legacy 1-support half-bridge
    d_good = np.zeros(res, dtype=np.float32)
    d_good[:, 0:2, 1:3] = 1.0
    d_good[:, 14:16, 1:3] = 1.0
    d_good[0:2, :, 1:3] = 1.0
    d_good[30:32, :, 1:3] = 1.0
    hol_g, _ = measure_blueprint_truss_quality(d_good > 0.5)
    assert hol_g >= 0.40

    d_half = np.zeros(res, dtype=np.float32)
    d_half[0:17, 0:2, 1:3] = 1.0
    d_half[16, :, 1:3] = 1.0

    va = np.zeros(res, dtype=np.float32)
    va[4, 4, 1] = 10.0
    va_blob = serialize_sparse(*sparse_encode(va))
    vr_blob = serialize_sparse(*sparse_encode(np.zeros(res, dtype=np.float32)))

    db = tmp_path / "v56_ds.db"
    conn = sqlite3.connect(str(db))
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE games (game_id TEXT PRIMARY KEY, bc_masks_blob BLOB, forces_blob BLOB, "
        "resolution TEXT, final_score REAL, domain_mask_blob BLOB, bc_type TEXT)"
    )
    cur.execute(
        "CREATE TABLE game_steps (id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, step INTEGER, "
        "phase TEXT, density_blob BLOB, mcts_visit_add_blob BLOB, mcts_visit_remove_blob BLOB, "
        "is_connected INTEGER, compliance_fem REAL, value_target REAL, fem_reward REAL, final_reward REAL, sed_map_blob BLOB)"
    )
    for gid, d_arr in (("g_good", d_good), ("g_half", d_half)):
        cur.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?)",
            (gid, serialize_array(bc_arr), serialize_array(f_arr), json.dumps(list(res)), 0.70, None, "BRIDGE_MBB"),
        )
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, "
            "is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (gid, 0, "GROWTH", serialize_array(d_arr), va_blob, vr_blob, 0, None, 0.70, None, 0.70, None),
        )
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, "
            "is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (gid, 1, "REFINEMENT", serialize_array(d_arr), va_blob, vr_blob, 1, 200.0, 0.70, 0.70, 0.70, None),
        )
    conn.commit()
    conn.close()

    ds = SelfPlayDataset(
        [db],
        augment=False,
        include_probes=False,
        enable_selfplay_blueprint=True,
        bp_min_hollow=0.25,
        policy_min_hollow=0.22,
        p1_policy_min_hollow=0.22,
        require_multisup_connected=True,
    )
    assert ds.multisup_rejected_games_count == 1
    assert ds.bp_eligible_games_count == 1
    assert ds.games["g_good"]["blueprint"] is not None
    assert ds.games["g_half"]["blueprint"] is None
    # Policy valid ONLY for g_good (2 steps), masked for g_half (0 steps), yet all 4 samples remain for Value!
    assert len(ds) == 4
    assert int(ds._policy_valid_flag.sum()) == 2
