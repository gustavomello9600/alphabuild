"""Unit tests for Stage 6 v5.8-MBB (Gen 17-MBB) surgical tied-arch training upgrades."""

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
)
from alphabuilder.src.logic.selfplay.runner import _build_v58_mbb_tie_add_batch
from alphabuilder.src.logic.selfplay.scenarios_stage6 import (
    BALANCED_FAMILY_SLOTS_V58_MBB,
    sample_balanced_family_scenario,
)
from alphabuilder.src.logic.selfplay.storage import initialize_selfplay_db
from alphabuilder.src.logic.storage import serialize_array


def test_v58_mbb_quota_composition_and_anti_leakage() -> None:
    assert len(BALANCED_FAMILY_SLOTS_V58_MBB) == 12
    assert sum(1 for s in BALANCED_FAMILY_SLOTS_V58_MBB if s == "bridge_mbb_top") == 8
    mbb_lxs = set()
    anchors = []
    for i in range(24):
        sc = sample_balanced_family_scenario(slot_index=i, rng=random.Random(5800 + i), mode="v58_mbb")
        if sc.family == "bridge_mbb_top":
            assert sc.bc_type == "BRIDGE_MBB"
            assert sc.resolution == (64, 32, 8)
            lx = int(sc.load_config["x"])
            ly = int(sc.load_config["y"])
            assert ly == 30, f"Expected top-deck ly=30, got {ly}"
            assert abs(lx - 32) >= 2, f"Leaked G2 neighborhood lx={lx}!"
            assert lx != 20, "Leaked blind T5 lx=20!"
            assert 24 <= lx <= 40
            mbb_lxs.add(lx)
        else:
            anchors.append(sc.family)
    assert len(mbb_lxs) >= 5
    assert len(anchors) == 8


def test_v58_mbb_tie_add_closes_open_bottom_tie_in_one_step() -> None:
    res = (64, 32, 8)
    nx, ny, nz = res
    bc = np.zeros((3, *res), dtype=np.float32)
    bc[:, 0, 0:6, :] = 1.0
    bc[1, 63, 0:6, :] = 1.0
    f = np.zeros((3, *res), dtype=np.float32)
    f[1, 28, 29:31, 3:5] = -1.0
    cfg = {"x": 28, "y": 30, "z_start": 3, "z_end": 5, "bc_type": "BRIDGE_MBB"}
    bc_t = (bc[0], bc[1], bc[2])
    f_t = (f[0], f[1], f[2])

    bp_raw = build_euler_bernoulli_blueprint(bc_t, f_t, cfg, bridge_core_repulsion=2.2)
    assert bp_raw is not None
    ok, bp_tgt, bp_core, _ = compute_blueprint_growth_fields(bp_raw, bc_t, f_t, cfg, adaptive_lean=True)
    assert ok and bp_tgt is not None

    # Construct an open-tie top-deck bridge: upper arch connected, bottom tie MISSING across x=8..55
    dens = np.zeros(res, dtype=np.float32)
    dens[0:6, 0:6, 3:5] = 1.0
    dens[58:64, 0:6, 3:5] = 1.0
    # Upper arch from (5,5) -> (28,30) -> (58,5)
    for x in range(5, 29):
        y = int(round(5 + (x - 5) * (25.0 / 23.0)))
        dens[x, max(0, y - 1) : min(ny, y + 2), 3:5] = 1.0
    for x in range(28, 59):
        y = int(round(30 - (x - 28) * (25.0 / 30.0)))
        dens[x, max(0, y - 1) : min(ny, y + 2), 3:5] = 1.0

    is_open, acts = _build_v58_mbb_tie_add_batch(dens, bc_t, bp_tgt, bp_core, k_target=48)
    assert is_open is True
    assert len(acts) >= 48
    assert all(ch == 0 for ch, _, _, _ in acts)
    # Apply the single-step tie batch -> bottom tie must now span continuously across x in [5..58]
    cand = dens.copy()
    for ch, x, y, z in acts:
        cand[x, y, z] = 1.0
    is_open_after, acts_after = _build_v58_mbb_tie_add_batch(cand, bc_t, bp_tgt, bp_core, k_target=48)
    assert is_open_after is False
    assert acts_after == []


def test_selfplay_dataset_bc_policy_weights_boosts_mbb(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from alphabuilder.src.neural.selfplay_dataset import SelfPlayDataset

    db_path = tmp_path / "mini_v58.db"
    initialize_selfplay_db(db_path)
    res = (16, 8, 4)
    dens = np.zeros(res, dtype=np.float32)
    dens[:, 0, :] = 1.0
    bc = np.zeros((3, *res), dtype=np.float32)
    bc[:, 0, :, :] = 1.0
    f = np.zeros((3, *res), dtype=np.float32)
    f[1, 15, 4, 1:3] = -1.0
    v_add = np.zeros(res, dtype=np.float32)
    v_add[1, 1, 1] = 1.0
    v_rem = np.zeros(res, dtype=np.float32)

    con = sqlite3.connect(str(db_path))
    for gid, bct in [("g_fc", "FULL_CLAMP"), ("g_mbb", "BRIDGE_MBB")]:
        con.execute(
            "INSERT INTO games (game_id, neural_engine, checkpoint_version, bc_masks_blob, forces_blob, "
            "load_config, bc_type, resolution, final_score, final_compliance, final_volume, total_steps) "
            "VALUES (?, 'phys_uvit', 'v58', ?, ?, ?, ?, ?, 0.80, 50.0, 0.12, 2)",
            (gid, serialize_array(bc), serialize_array(f), json.dumps({"x": 15, "y": 4, "bc_type": bct}), bct, json.dumps(list(res))),
        )
        for st, ph, conn_i in [(0, "GROWTH", 0), (1, "REFINEMENT", 1)]:
            con.execute(
                "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, "
                "is_connected, value, compliance_fem, value_target, fem_reward, final_reward, volume_fraction) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0.50, 50.0, 0.80, 0.80, 0.80, 0.12)",
                (gid, st, ph, serialize_array(dens), serialize_array(v_add), serialize_array(v_rem), conn_i),
            )
    con.commit()
    con.close()

    ds = SelfPlayDataset(
        [db_path],
        augment=False,
        include_probes=False,
        awr_beta=0.20,
        multisup_p1_weight=2.0,
        bc_policy_weights={"BRIDGE_MBB": 3.0},
    )
    assert ds.game_policy_weights["g_mbb"] > ds.game_policy_weights["g_fc"] * 2.5
    # Verify both Phase-1 and Phase-2 policy weights are boosted for BRIDGE_MBB
    mbb_idx = ds._game_idx_to_id.index("g_mbb")
    fc_idx = ds._game_idx_to_id.index("g_fc")
    w_mbb_p1 = ds._policy_weights[(ds._game_indices == mbb_idx) & (ds._phases == 0)][0]
    w_fc_p1 = ds._policy_weights[(ds._game_indices == fc_idx) & (ds._phases == 0)][0]
    w_mbb_p2 = ds._policy_weights[(ds._game_indices == mbb_idx) & (ds._phases == 1)][0]
    w_fc_p2 = ds._policy_weights[(ds._game_indices == fc_idx) & (ds._phases == 1)][0]
    assert w_mbb_p1 > w_fc_p1 * 4.0
    assert w_mbb_p2 > w_fc_p2 * 2.5

    # v5.8b safeguard: bc_p2_only must NOT multiply bc_policy_weights onto Phase-1,
    # and p1_policy_exclude_db_indices=[0] must mask Phase-1 GROWTH policy while keeping Phase-2 intact!
    ds_p2_only = SelfPlayDataset(
        [db_path],
        augment=False,
        include_probes=False,
        awr_beta=0.20,
        multisup_p1_weight=1.3,
        bc_policy_weights={"BRIDGE_MBB": 2.5},
        bc_p2_only=True,
        p1_policy_exclude_db_indices=[0],
    )
    mbb_i2 = ds_p2_only._game_idx_to_id.index("g_mbb")
    fc_i2 = ds_p2_only._game_idx_to_id.index("g_fc")
    w_mbb_p1_safe = ds_p2_only._policy_weights[(ds_p2_only._game_indices == mbb_i2) & (ds_p2_only._phases == 0)][0]
    w_fc_p1_safe = ds_p2_only._policy_weights[(ds_p2_only._game_indices == fc_i2) & (ds_p2_only._phases == 0)][0]
    w_mbb_p2_safe = ds_p2_only._policy_weights[(ds_p2_only._game_indices == mbb_i2) & (ds_p2_only._phases == 1)][0]
    w_fc_p2_safe = ds_p2_only._policy_weights[(ds_p2_only._game_indices == fc_i2) & (ds_p2_only._phases == 1)][0]
    # Phase-1 weight must stay bounded at ~1.3x (not 15x!) while Phase-2 keeps the ~2.5x MBB boost
    assert w_mbb_p1_safe <= 2.0
    assert abs((w_mbb_p1_safe / w_fc_p1_safe) - 1.3) < 0.05
    assert w_mbb_p2_safe > w_fc_p2_safe * 2.0
    # Phase-1 policy mask excluded on db_idx=0 while Phase-2 remains valid
    p1_flags = ds_p2_only._policy_valid_flag[ds_p2_only._phases == 0]
    p2_flags = ds_p2_only._policy_valid_flag[ds_p2_only._phases == 1]
    assert int(p1_flags.sum()) == 0
    assert int(p2_flags.sum()) == len(p2_flags)


def test_v58b_scripts_compile_cleanly() -> None:
    import py_compile

    for rel in [
        "alphabuilder/src/neural/selfplay_dataset.py",
        "scripts/train_selfplay_step.py",
        "scripts/run_v58b_mbb_kaggle.py",
        "scripts/build_v58b_mbb_kaggle_notebook.py",
    ]:
        py_compile.compile(str(Path(rel)), doraise=True)
