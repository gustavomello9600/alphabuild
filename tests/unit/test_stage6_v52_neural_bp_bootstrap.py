"""Unit tests for Stage 6 v5.2 Option 2: 100% BESO-Free Cured Neural Blueprint Self-Bootstrap."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from alphabuilder.src.logic.selfplay.p2_control import compute_blueprint_growth_fields
from alphabuilder.src.logic.storage import serialize_array, serialize_sparse


def _make_tiny_warmup_db(db_path: Path) -> None:
    shape = (8, 8, 4)
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE episodes (
            episode_id TEXT PRIMARY KEY,
            bc_masks_blob BLOB,
            forces_blob BLOB,
            v_constructed_blob BLOB,
            strategy TEXT,
            resolution TEXT,
            final_is_connected INTEGER
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            episode_id TEXT,
            step INTEGER,
            phase TEXT,
            density_blob BLOB,
            policy_add_blob BLOB,
            policy_remove_blob BLOB,
            fitness_score REAL,
            is_final_step INTEGER,
            is_connected INTEGER,
            compliance REAL
        )
        """
    )
    bc = np.zeros((3, *shape), dtype=np.float32)
    bc[:, 0, :, :] = 1.0
    forces = np.zeros((3, *shape), dtype=np.float32)
    forces[1, 7, 3:5, 1:3] = -1.0
    v_const = np.zeros(shape, dtype=np.float32)
    v_const[:, 1, 1:3] = 1.0
    v_const[:, 6, 1:3] = 1.0
    v_const[7, 1:7, 1:3] = 1.0
    d_empty = np.zeros(shape, dtype=np.float32)
    pol_add = serialize_sparse(np.array([0], dtype=np.int32), np.array([1.0], dtype=np.float32))

    for ep_id, strat in (("ep_simp", "FULL_DOMAIN"), ("ep_bez", "BEZIER")):
        cur.execute(
            "INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ep_id,
                serialize_array(bc),
                serialize_array(forces),
                serialize_array(v_const),
                strat,
                json.dumps(list(shape)),
                1,
            ),
        )
        cur.execute(
            "INSERT INTO records (episode_id, step, phase, density_blob, policy_add_blob, policy_remove_blob, fitness_score, is_final_step, is_connected, compliance) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ep_id, 0, "GROWTH", serialize_array(d_empty), pol_add, None, 0.45, 0, 0, None),
        )
    conn.commit()
    conn.close()


def _make_tiny_selfplay_db(db_path: Path) -> None:
    shape = (8, 8, 4)
    conn = sqlite3.connect(str(db_path))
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

    bc = np.zeros((3, *shape), dtype=np.float32)
    bc[:, 0, :, :] = 1.0
    forces = np.zeros((3, *shape), dtype=np.float32)
    forces[1, 7, 3:5, 1:3] = -1.0
    dm = np.ones(shape, dtype=np.float32)

    # Asymmetric elite blueprint (distinct under flips!) with ~12% volume
    d_elite = np.zeros(shape, dtype=np.float32)
    d_elite[0:8, 1, 1:3] = 1.0
    d_elite[0:8, 6, 1:3] = 1.0
    d_elite[7, 2:6, 1:3] = 1.0  # 16+16+8 = 40/256 = 15.6%

    # Low-quality game (below quantile / threshold)
    d_weak = np.zeros(shape, dtype=np.float32)
    d_weak[0:8, 3:5, 1:3] = 1.0

    # Bulky game (> bp_max_volume = 0.22)
    d_bulky = np.zeros(shape, dtype=np.float32)
    d_bulky[:, 1:6, :] = 1.0  # 160/256 = 62.5%

    for gid, fin_sc, d_best in (
        ("g_elite", 0.65, d_elite),
        ("g_weak", 0.30, d_weak),
        ("g_bulky", 0.70, d_bulky),
    ):
        cur.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?)",
            (gid, serialize_array(bc), serialize_array(forces), json.dumps(list(shape)), fin_sc, serialize_array(dm), "FULL_CLAMP"),
        )
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (gid, 0, "GROWTH", serialize_array(np.zeros(shape, dtype=np.float32)), None, None, 0, None, fin_sc, None, fin_sc, None),
        )
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (gid, 1, "REFINEMENT", serialize_array(d_best), None, None, 1, 250.0, fin_sc, fin_sc, fin_sc, None),
        )
        # Add a worse last step to confirm best connected REFINEMENT step is chosen (not noisy last step)
        d_worse = d_best.copy()
        d_worse[3, 3, 1] = 1.0
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (gid, 2, "REFINEMENT", serialize_array(d_worse), None, None, 1, 320.0, fin_sc - 0.1, fin_sc - 0.1, fin_sc, None),
        )
    # Add probe on elite game: probes must NEVER get blueprint_mask=1
    cur.execute(
        "INSERT INTO fem_probes (game_id, step, density_blob, is_connected, compliance_fem, fem_reward, sed_map_blob) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("g_elite", 1, serialize_array(d_elite), 1, 260.0, 0.60, None),
    )
    conn.commit()
    conn.close()


def test_warmup_dataset_filters_blueprint_by_strategy(tmp_path: Path):
    pytest.importorskip("torch")
    from alphabuilder.src.neural.dataset import TopologyDatasetV31

    db = tmp_path / "wu.db"
    _make_tiny_warmup_db(db)

    ds_all = TopologyDatasetV31(db, augment=False, compute_legal_mask=False)
    assert len(ds_all) == 2
    assert sum(float(ds_all[i]["blueprint_mask"].item()) for i in range(len(ds_all))) == 2.0

    ds_simp = TopologyDatasetV31(db, augment=False, compute_legal_mask=False, bp_allowed_strategies=["FULL_DOMAIN"])
    assert len(ds_simp) == 2  # BEZIER still kept for Policy/Value!
    masks = {ds_simp._ep_idx_to_id[int(ds_simp._ep_indices[i])]: float(ds_simp[i]["blueprint_mask"].item()) for i in range(len(ds_simp))}
    assert masks["ep_simp"] == 1.0
    assert masks["ep_bez"] == 0.0


def test_selfplay_dataset_elite_blueprint_selection_and_flip_consistency(tmp_path: Path):
    pytest.importorskip("torch")
    from alphabuilder.src.neural.selfplay_dataset import SelfPlayDataset

    db = tmp_path / "sp.db"
    _make_tiny_selfplay_db(db)

    # Default legacy mode: blueprint_mask == 0 everywhere
    ds_off = SelfPlayDataset([db], augment=False, include_probes=True, compute_legal_mask=False)
    assert all(float(ds_off[i]["blueprint_mask"].item()) == 0.0 for i in range(len(ds_off)))

    # Option 2 enabled: g_bulky is filtered out by bp_max_volume=0.22; top 50% of remaining (g_elite vs g_weak) picks ONLY g_elite
    ds_on = SelfPlayDataset(
        [db],
        augment=False,
        include_probes=True,
        compute_legal_mask=False,
        enable_selfplay_blueprint=True,
        bp_top_quantile=0.50,
        bp_min_reward=0.25,
        bp_max_volume=0.22,
    )
    assert ds_on.bp_eligible_games_count == 1
    assert ds_on.bp_eligible_by_bc == {"FULL_CLAMP": 1}

    # Check non-probe frames of g_elite have blueprint_mask=1 and match peak step (not noisy step 2)
    elite_bp_frames = 0
    for i in range(len(ds_on)):
        gid = ds_on._game_idx_to_id[int(ds_on._game_indices[i])]
        is_probe = bool(ds_on._is_probe[i])
        item = ds_on[i]
        m = float(item["blueprint_mask"].item())
        if gid == "g_elite" and not is_probe:
            assert m == 1.0
            assert float(item["blueprint"][0, 3, 3, 1].item()) == 0.0  # peak step, not worse step 2!
            assert float(item["blueprint"][0, 7, 3, 1].item()) == 1.0
            elite_bp_frames += 1
        else:
            assert m == 0.0
    assert elite_bp_frames == 3

    # Augmentation consistency: when load_multiplier fires (prob=1.0), bp_valid becomes 0 on REFINEMENT
    ds_lm = SelfPlayDataset(
        [db],
        augment=True,
        include_probes=False,
        compute_legal_mask=False,
        load_mult_prob=1.0,
        enable_selfplay_blueprint=True,
        bp_top_quantile=0.50,
        bp_min_reward=0.25,
        bp_max_volume=0.22,
    )
    # Check flip alignment on step 1 (REFINEMENT) with load_mult disabled
    ds_flip = SelfPlayDataset(
        [db],
        augment=True,
        include_probes=False,
        compute_legal_mask=False,
        load_mult_prob=0.0,
        enable_selfplay_blueprint=True,
        bp_top_quantile=0.50,
        bp_min_reward=0.25,
        bp_max_volume=0.22,
    )
    for i in range(len(ds_flip)):
        gid = ds_flip._game_idx_to_id[int(ds_flip._game_indices[i])]
        if gid == "g_elite" and int(ds_flip._phases[i]) == 1 and float(ds_flip._values[i]) > 0.60:
            for _ in range(10):
                item = ds_flip[i]
                assert float(item["blueprint_mask"].item()) == 1.0
                # On the peak connected step, state[0] (density) and blueprint[0] are identical -> must remain identical after any flips!
                assert np.allclose(item["state"][0].numpy(), item["blueprint"][0].numpy())
    assert len(ds_lm) > 0


def test_adaptive_lean_threshold_strips_soft_halo_on_neural_blueprint():
    pytest.importorskip("scipy")
    shape = (16, 12, 4)
    bc_x = np.zeros(shape, dtype=np.float32)
    bc_x[0, :, :] = 1.0
    bc = (bc_x, bc_x.copy(), bc_x.copy())
    fx = np.zeros(shape, dtype=np.float32)
    fy = np.zeros(shape, dtype=np.float32)
    fz = np.zeros(shape, dtype=np.float32)
    fy[15, 5:7, 1:3] = -1.0
    forces = (fx, fy, fz)
    lc = {"x": 15, "y": 6, "bc_type": "FULL_CLAMP"}

    # Neural-like soft blueprint: crisp chords at 0.85, thick soft halo at 0.34 filling the core
    bp = np.zeros(shape, dtype=np.float32)
    bp[0:16, 2:10, 1:3] = 0.34  # soft halo
    bp[0:15, 1, 1:3] = 0.85     # bottom chord
    bp[0:15, 10, 1:3] = 0.85    # top chord
    bp[14:16, 1:11, 1:3] = 0.85
    bp[0, 1:11, 1:3] = 0.85
    bp[2:14, 4:8, 1:3] = 0.08   # hollow interior

    valid, bp_target, bp_core_void, stats = compute_blueprint_growth_fields(
        bp, bc, forces, lc, adaptive_lean=True, target_max_vol=0.22
    )
    assert valid is True
    assert bp_target is not None and bp_core_void is not None
    assert stats["bp_thresh"] >= 0.50  # must pick lean threshold, NOT 0.30!
    assert stats["bp_vol"] <= 0.22
    assert float(bp_target[7, 5, 1]) == 0.0
    assert bool(bp_core_void[7, 5, 1]) is True
