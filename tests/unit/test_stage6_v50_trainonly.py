"""Unit tests for Stage 6 v5.0 Option A (training-only upgrades; zero inference changes)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import numpy as np
import pytest

from alphabuilder.src.logic.selfplay.p2_control import (
    compute_beso_filtered_sed,
    select_v50_rem_batch_sizes,
)


def test_beso_filtered_sed_solid_normalization_and_smoothing():
    density = np.zeros((10, 8, 4), dtype=np.float32)
    density[2:8, 2:6, 1:3] = 1.0
    # Uniform SED=5.0 inside solid and 0.0 outside: solid-normalized filter must stay ~5.0 even on faces!
    sed_uniform = density * 5.0
    filt = compute_beso_filtered_sed(density, sed_uniform, sigma=1.15)
    solid_vals = filt[density > 0.5]
    assert np.allclose(solid_vals, 5.0, atol=1e-4)

    # High SED on top/bottom flanges, 0 in core: core must remain strictly lower than flanges
    sed_grad = np.zeros_like(density)
    sed_grad[2:8, 2, 1:3] = 10.0
    sed_grad[2:8, 5, 1:3] = 10.0
    sed_grad[2:8, 3:5, 1:3] = 0.0
    filt_g = compute_beso_filtered_sed(density, sed_grad, sigma=1.15)
    assert float(filt_g[5, 3, 1]) < float(filt_g[5, 2, 1])


def test_select_v50_rem_batch_sizes_caps_single_shot_web_tearing():
    # At canonical 64x32x8 (16384 voxels), early schedule K=48 must be safely capped <= 20
    k_main_hi, k_safe_hi = select_v50_rem_batch_sizes(48, 64 * 32 * 8, 0.165)
    assert k_main_hi == 20
    assert k_safe_hi == 10

    k_main_mid, k_safe_mid = select_v50_rem_batch_sizes(48, 64 * 32 * 8, 0.135)
    assert k_main_mid == 16
    assert k_safe_mid == 8

    k_main_lo, k_safe_lo = select_v50_rem_batch_sizes(48, 64 * 32 * 8, 0.110)
    assert k_main_lo == 12
    assert k_safe_lo == 6

    # Never exceeds current action_batch_size
    k_main_small, k_safe_small = select_v50_rem_batch_sizes(8, 64 * 32 * 8, 0.170)
    assert k_main_small == 8
    assert k_safe_small == 4


def test_replace_winning_tournament_visits_avoids_50_50_dilution():
    pytest.importorskip("scipy")
    from alphabuilder.src.logic.mcts.engine import SearchResult
    from alphabuilder.src.logic.selfplay.runner import (
        EpisodeConfig,
        _replace_winning_tournament_visits,
    )

    # Confirm training-only tournament defaults False (never enabled in inference!)
    assert EpisodeConfig().v50_train_tournament is False

    old_visits = {(0, i, 2, 1): 20 for i in range(10)}  # 200 visits all on ADD
    res = SearchResult(actions=[], visit_distribution=dict(old_visits), root_value=0.4, num_simulations=160, root=None)
    win_rem = [(1, i, 3, 1) for i in range(8)]
    stats = _replace_winning_tournament_visits(res, win_rem, winning_reward=0.52, keep_mcts_ratio=0.15)
    assert len(stats) == 8

    add_mass = sum(v for act, v in res.visit_distribution.items() if act[0] == 0)
    rem_mass = sum(v for act, v in res.visit_distribution.items() if act[0] == 1)
    rem_share = rem_mass / (add_mass + rem_mass)
    assert abs(rem_share - 0.85) < 1e-4


def test_v45_inference_configs_remain_untouched():
    pytest.importorskip("scipy")
    from alphabuilder.src.logic.mcts.engine import PHASE1_V45_CONFIG, PHASE2_V45_CONFIG

    assert PHASE1_V45_CONFIG.bidirectional_p1 is False
    assert PHASE1_V45_CONFIG.forbid_remove_in_growth is False
    assert PHASE1_V45_CONFIG.surface_only_remove is False
    assert PHASE2_V45_CONFIG.allow_swap_macro is False
    assert PHASE2_V45_CONFIG.surface_only_remove is False
    assert PHASE2_V45_CONFIG.stop_prior_cap == 0.12
    assert PHASE2_V45_CONFIG.overweight_rem_boost is True


def test_counterfactual_pairwise_loss_and_dataset_end_to_end(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from alphabuilder.src.logic.selfplay.storage import (
        GameInfo,
        initialize_selfplay_db,
        record_fem_probe,
        record_step,
        save_game,
    )
    from alphabuilder.src.logic.selfplay.runner import EpisodeState
    from alphabuilder.src.logic.mcts.engine import SearchResult
    from alphabuilder.src.logic.storage import Phase
    from alphabuilder.src.neural.selfplay_dataset import CounterfactualPairDataset
    from alphabuilder.src.neural.trainer import counterfactual_pairwise_loss

    # 1. Test loss gradients & ranking accuracy
    va = torch.tensor([0.52, 0.40, 0.61], requires_grad=True)
    vb = torch.tensor([0.48, 0.45, 0.55], requires_grad=True)
    ta = torch.tensor([0.53, 0.39, 0.60])
    tb = torch.tensor([0.47, 0.46, 0.56])
    lca = torch.tensor([2.40, 2.70, 2.20], requires_grad=True)
    lcb = torch.tensor([2.50, 2.60, 2.35], requires_grad=True)
    tlca = torch.tensor([2.42, 2.71, 2.22])
    tlcb = torch.tensor([2.52, 2.59, 2.36])

    loss, metrics = counterfactual_pairwise_loss(va, vb, ta, tb, lca, lcb, tlca, tlcb)
    assert torch.isfinite(loss)
    assert metrics["pair_rank_acc"] == 1.0
    loss.backward()
    assert va.grad is not None and torch.isfinite(va.grad).all()
    assert vb.grad is not None and torch.isfinite(vb.grad).all()

    # 2. Test CounterfactualPairDataset on synthetic SQLite DB with sibling REM vs ADD probes
    db_path = tmp_path / "poc_pairs.db"
    initialize_selfplay_db(db_path)
    shape = (8, 6, 4)
    bc = np.zeros((3, *shape), dtype=np.float32)
    bc[0, 0, :, :] = 1.0
    forces = np.zeros((3, *shape), dtype=np.float32)
    forces[1, 7, 2:4, 1:3] = -1.0

    save_game(
        db_path,
        GameInfo(
            game_id="g_pair_01",
            neural_engine="phys_uvit",
            checkpoint_version="v50-test",
            bc_masks=bc,
            forces=forces,
            load_config={"x": 7, "y": 3, "bc_type": "FULL_CLAMP"},
            bc_type="FULL_CLAMP",
            resolution=shape,
            final_score=0.55,
            final_compliance=300.0,
            final_volume=0.14,
            total_steps=2,
        ),
    )

    d_cur = np.zeros(shape, dtype=np.float32)
    d_cur[:, 1:5, 1:3] = 1.0
    d_rem = d_cur.copy()
    d_rem[3:5, 2:4, 1:3] = 0.0  # REM sibling (lower V, higher R)
    d_add = d_cur.copy()
    d_add[2:4, 0, 1:3] = 1.0    # ADD sibling (higher V, lower R)

    st = EpisodeState(density=d_cur, bc_masks=bc, forces=forces, load_config={"x": 7, "y": 3}, current_step=0, phase=Phase.REFINEMENT, is_connected=True, game_id="g_pair_01")
    dummy_res = SearchResult(actions=[], visit_distribution={(1, 3, 2, 1): 10}, root_value=0.48, num_simulations=8, root=None)
    zeros = np.zeros(shape, dtype=np.float32)
    record_step(db_path, st, dummy_res, 0.48, zeros, zeros, island_analysis={"is_connected": True, "n_islands": 1, "loose_voxels": 0}, compliance_fem=320.0, max_displacement=100.0, volume_fraction=float(d_cur.mean()), fem_reward=0.48)
    record_fem_probe(db_path, "g_pair_01", 0, "v50_beso_rem", d_rem, True, 322.0, 101.0, float(d_rem.mean()), 0.51)
    record_fem_probe(db_path, "g_pair_01", 0, "v50_beso_add", d_add, True, 315.0, 99.0, float(d_add.mean()), 0.47)

    ds = CounterfactualPairDataset([db_path], augment=False)
    assert len(ds) >= 2
    item = ds[0]
    assert item["state_a"].shape == (7, *shape)
    assert item["state_b"].shape == (7, *shape)
    assert item["is_sibling"].item() == 1.0  # Opposite-volume REM vs ADD sibling prioritized first!
    assert abs(item["val_a"].item() - item["val_b"].item()) >= 0.039
    assert ds.get_sample_resolution(0) == shape

    # Sanity-check DB integrity
    conn = sqlite3.connect(db_path)
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()
