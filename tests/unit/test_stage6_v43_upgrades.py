"""Unit tests verifying Stage 6 v4.3 upgrades (GROWTH REM lock, multi-patch PBRS, SED adapters, symmetric STOP)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.harvest.generators import generate_bc_masks
from alphabuilder.src.logic.mcts.engine import (
    PHASE1_V43_CONFIG,
    PHASE2_V43_CONFIG,
    run_mcts_search,
)
from alphabuilder.src.logic.mcts.node import STOP_ACTION
from alphabuilder.src.logic.selfplay.p2_control import select_sed_probe_mode
from alphabuilder.src.logic.selfplay.reward import (
    calculate_pbrs_potential,
    compute_geodesic_load_distance,
    compute_geodesic_load_distance_fields,
)
from alphabuilder.src.logic.selfplay.runner import EpisodeConfig


def test_v43_growth_forbids_remove_even_under_huge_remove_policy():
    """PHASE1_V43_CONFIG masks out REMOVE legally during GROWTH even if network prefers REM."""
    assert PHASE1_V43_CONFIG.forbid_remove_in_growth is True
    assert PHASE2_V43_CONFIG.remove_floor_vol_frac == pytest.approx(0.125)

    shape = (12, 8, 4)
    dens = np.zeros(shape, dtype=np.float32)
    dens[0:4, 3:5, 1:3] = 1.0
    mx, my, mz = generate_bc_masks(shape, "FULL_CLAMP")
    bc = (mx, my, mz)
    forces = (
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
    )
    forces[1][11, 3:5, 1:3] = -1.0

    # Adversarial network logits: huge REMOVE logit everywhere, tiny ADD logit
    pa = np.full(shape, 0.01, dtype=np.float32)
    pr = np.full(shape, 50.0, dtype=np.float32)

    def _pred_single(_st):
        return -0.6, pa, pr

    def _pred_batch(sts):
        return [-0.6] * len(sts), [pa] * len(sts), [pr] * len(sts)

    for bsz in (1, 4):
        cfg = PHASE1_V43_CONFIG._replace(num_simulations=12, batch_size=bsz, action_batch_size=8)
        res = run_mcts_search(
            dens,
            bc,
            forces,
            _pred_single,
            config=cfg,
            predict_batch_fn=_pred_batch if bsz > 1 else None,
        )
        assert res.root.children
        for edge in res.root.children:
            assert edge != STOP_ACTION
            assert edge[0] == 0, f"Unexpected non-ADD edge during v4.3 GROWTH: {edge}"
        assert all(act[0] == 0 for act in res.actions)
        assert all(act[0] == 0 for act in res.visit_distribution)


def test_v43_multipatch_pbrs_avoids_two_point_load_plateau():
    """After touching L1 in two_point_load, moving toward L2 must strictly increase PBRS potential."""
    shape = (24, 12, 4)
    mx, my, mz = generate_bc_masks(shape, "FULL_CLAMP")
    bc = (mx, my, mz)
    forces = (
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
    )
    forces[1][10, 2:4, 1:3] = -0.5  # L1 (closer)
    forces[1][22, 8:10, 1:3] = -0.5  # L2 (farther)
    lcfg = {"x": 22, "y": 9, "z_start": 1, "z_end": 3, "bc_type": "FULL_CLAMP"}

    fields = compute_geodesic_load_distance_fields(shape, forces)
    assert len(fields) == 2

    # Bridge connects full support to L1 completely, while L2 remains unreached
    dens_a = np.zeros(shape, dtype=np.float32)
    dens_a[0:11, 2:4, 1:3] = 1.0

    # Extend a 6-connected branch from x=10,y=3 up/forward toward L2 (still not touching L2)
    dens_b = dens_a.copy()
    dens_b[10:16, 3:6, 1:3] = 1.0

    # Legacy single dist_field plateaus once L1 is touched (min_dist == 0 in both A and B)
    single_df = compute_geodesic_load_distance(shape, forces)
    phi_single_a, _ = calculate_pbrs_potential(dens_a, bc, forces, lcfg, dist_field=single_df)
    phi_single_b, _ = calculate_pbrs_potential(dens_b, bc, forces, lcfg, dist_field=single_df)
    assert phi_single_b == pytest.approx(phi_single_a, abs=1e-6)

    # Multi-patch dist_fields strictly progresses toward remaining patch L2
    phi_multi_a, _ = calculate_pbrs_potential(dens_a, bc, forces, lcfg, dist_fields=fields)
    phi_multi_b, _ = calculate_pbrs_potential(dens_b, bc, forces, lcfg, dist_fields=fields)
    assert phi_multi_b > phi_multi_a + 1e-3

    # Single-patch scenario stays compatible cleanly
    f_one = (forces[0], np.zeros(shape, dtype=np.float32), forces[2])
    f_one[1][22, 8:10, 1:3] = -1.0
    fields_one = compute_geodesic_load_distance_fields(shape, f_one)
    assert len(fields_one) == 1


def test_v43_root_policy_override_sed_modes_and_defaults():
    """Verify root_policy_override drives root expansion, tighter carve thresholds work, and defaults are preserved."""
    ep_def = EpisodeConfig()
    assert ep_def.use_v43_mcts is False
    assert ep_def.p2_min_stop_steps_after_vol == 16
    assert ep_def.p2_min_stop_no_improve == 6
    assert ep_def.p2_carve_high_vol == pytest.approx(0.150)

    assert select_sed_probe_mode(0.128, remove_min_vol=0.105, expand_target_vol=0.125, carve_high_vol=0.150) == (
        "sed_hybrid_topk",
        0.50,
    )
    assert select_sed_probe_mode(0.155, remove_min_vol=0.105, expand_target_vol=0.125, carve_high_vol=0.150) == (
        "sed_carve_topk",
        pytest.approx(2.0 / 3.0),
    )

    shape = (12, 8, 4)
    dens = np.zeros(shape, dtype=np.float32)
    dens[:, 3:5, 1:3] = 1.0
    mx, my, mz = generate_bc_masks(shape, "FULL_CLAMP")
    bc = (mx, my, mz)
    forces = (
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
    )
    forces[1][11, 3:5, 1:3] = -1.0

    # Network returns flat policy + high STOP vs uniform child values; root override injects strong ADD preference on y=5
    flat = np.ones(shape, dtype=np.float32)
    ov_add = np.full(shape, -5.0, dtype=np.float32)
    ov_add[:, 5, 1:3] = 12.0
    ov_rem = np.full(shape, -5.0, dtype=np.float32)

    def _pred_single(_st):
        return 0.1, flat, flat

    def _pred_batch(sts):
        return [0.1] * len(sts), [flat] * len(sts), [flat] * len(sts)

    cfg = PHASE2_V43_CONFIG._replace(num_simulations=12, batch_size=4, action_batch_size=8, allow_stop_action=True)
    res = run_mcts_search(
        dens,
        bc,
        forces,
        _pred_single,
        config=cfg,
        predict_batch_fn=_pred_batch,
        stop_value=0.1,
        root_op_probs=(0.8, 0.1, 0.1),
        root_policy_override=(ov_add, ov_rem),
    )
    assert STOP_ACTION in res.root.children
    top_non_stop = max(
        ((k, c) for k, c in res.root.children.items() if k != STOP_ACTION),
        key=lambda it: it[1].visit_count,
    )[0]
    ys_chosen = [a[2] for a in top_non_stop if a[0] == 0]
    assert ys_chosen and all(y == 5 for y in ys_chosen[:4])


def test_v43_phys_uvit_sed_adapter_zero_init_compat_and_grad():
    """Verify PhysUViT3D zero-init SED adapters load v4.2 ckpts, gate off cleanly, and receive gradients."""
    torch = pytest.importorskip("torch")
    from alphabuilder.src.neural.phys_uvit import PhysUViT3D

    model = PhysUViT3D(in_channels=7, out_channels=2, feature_size=16, embed_dim=64, transformer_depth=1, num_heads=4)
    # 1. Simulate loading a v4.2 checkpoint (missing op_head + sed_*_adapter keys)
    v42_sd = {
        k: v
        for k, v in model.state_dict().items()
        if not k.startswith(("sed_enc_adapter.", "sed_dec_adapter."))
    }
    fresh = PhysUViT3D(in_channels=7, out_channels=2, feature_size=16, embed_dim=64, transformer_depth=1, num_heads=4)
    incompat = fresh.load_state_dict(v42_sd, strict=False)
    assert not incompat.unexpected_keys
    assert all(k.startswith(("sed_enc_adapter.", "sed_dec_adapter.")) for k in incompat.missing_keys)

    fresh.eval()
    x = torch.randn(1, 7, 16, 12, 8)
    sed_raw = torch.rand(1, 1, 16, 12, 8) * 10.0
    sed_norm = PhysUViT3D.normalize_sed_log_tensor(torch.log1p(sed_raw))
    sed_on = torch.cat([torch.ones_like(sed_norm), sed_norm], dim=1)
    sed_off = torch.zeros_like(sed_on)

    # 2. Zero-init guarantee: sed_input=None and sed_on produce exact identical outputs
    with torch.no_grad():
        pol0, val0, aux0 = fresh(x, return_aux=True, sed_input=None)
        pol1, val1, aux1 = fresh(x, return_aux=True, sed_input=sed_on)
    assert torch.allclose(pol0, pol1, atol=0.0, rtol=0.0)
    assert torch.allclose(val0, val1, atol=0.0, rtol=0.0)
    assert torch.allclose(aux0["op_logits"], aux1["op_logits"], atol=0.0, rtol=0.0)

    # 3. After perturbing adapter weights: gate=0 stays bit-exact, gate=1 diverges & gets non-zero gradients
    with torch.no_grad():
        for p in fresh.sed_enc_adapter.parameters():
            p.fill_(0.25)
        for p in fresh.sed_dec_adapter.parameters():
            p.fill_(0.25)
        pol_none, val_none = fresh(x, sed_input=None)
        pol_off, val_off = fresh(x, sed_input=sed_off)
    assert torch.allclose(pol_none, pol_off, atol=0.0, rtol=0.0)
    assert torch.allclose(val_none, val_off, atol=0.0, rtol=0.0)

    fresh.train()
    pol_active, _ = fresh(x, sed_input=sed_on)
    assert not torch.allclose(pol_none, pol_active, atol=1e-6)
    loss = (pol_active ** 2).mean()
    loss.backward()
    assert fresh.sed_enc_adapter[-1].weight.grad is not None
    assert float(fresh.sed_enc_adapter[-1].weight.grad.abs().sum().item()) > 0.0
    assert fresh.sed_dec_adapter[-1].weight.grad is not None
    assert float(fresh.sed_dec_adapter[-1].weight.grad.abs().sum().item()) > 0.0


def test_v43_selfplay_dataset_zeroes_growth_remove_mask(tmp_path: Path):
    """Verify SelfPlayDataset masks out REMOVE actions on GROWTH steps so training cannot reinforce REM."""
    pytest.importorskip("torch")
    from alphabuilder.src.logic.selfplay import GameInfo, initialize_selfplay_db, record_step, save_game
    from alphabuilder.src.logic.selfplay.runner import EpisodeState
    from alphabuilder.src.logic.storage import Phase
    from alphabuilder.src.neural.selfplay_dataset import SelfPlayDataset

    shape = (8, 6, 4)
    db_path = tmp_path / "growth_mask.db"
    initialize_selfplay_db(db_path)
    mx, my, mz = generate_bc_masks(shape, "FULL_CLAMP")
    bc = np.stack([mx, my, mz], axis=0)
    forces = np.zeros((3, *shape), dtype=np.float32)
    forces[1][7, 2:4, 1:3] = -1.0
    lcfg = {"x": 7, "y": 3, "z_start": 1, "z_end": 3, "bc_type": "FULL_CLAMP"}
    save_game(db_path, GameInfo("g1", "phys_uvit", "v4.3", bc, forces, lcfg, "FULL_CLAMP", shape))

    dens = np.zeros(shape, dtype=np.float32)
    dens[0:2, 2:4, 1:3] = 1.0  # Solid material present so raw get_legal_moves would allow REM!
    sr = type(
        "SR",
        (),
        {"actions": [(0, 2, 2, 1)], "visit_distribution": {(0, 2, 2, 1): 10}, "root_value": 0.0, "num_simulations": 1, "root": None},
    )()
    es = EpisodeState(density=dens, bc_masks=bc, forces=forces, load_config=lcfg, current_step=0, phase=Phase.GROWTH, game_id="g1")
    dum = np.ones(shape, dtype=np.float32)
    record_step(db_path, es, sr, 0.0, dum, dum, island_analysis={"n_islands": 1, "loose_voxels": 0, "is_connected": False}, volume_fraction=0.05)

    ds = SelfPlayDataset([db_path], augment=False, include_probes=False)
    sample = ds[0]
    assert sample["phase"] == "GROWTH"
    assert float(sample["legal_mask"][0].sum().item()) > 0.0
    assert float(sample["legal_mask"][1].sum().item()) == 0.0


def test_v43_train_selfplay_step_sed_input_batch_and_epoch_step():
    """Verify gated SED batch construction matches spatial dims, blocks leakage, and trains cleanly."""
    torch = pytest.importorskip("torch")
    from alphabuilder.src.neural.phys_uvit import PhysUViT3D
    from scripts.train_selfplay_step import _build_sed_input_batch, _run_epoch

    t_sed = torch.rand(3, 1, 16, 12, 8)
    sed_mask = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
    sed_in, eff_mask = _build_sed_input_batch(t_sed, sed_mask, sed_input_prob=1.0)
    assert sed_in.shape == (3, 2, 16, 12, 8)
    assert torch.all(sed_in[0, 0] == 1.0)
    assert torch.all(sed_in[2, 0] == 1.0)
    assert torch.all(sed_in[1, 0] == 0.0)
    assert torch.all(sed_in[1, 1] == 0.0)
    assert float(sed_in[0, 1].min().item()) >= 0.0
    assert float(sed_in[0, 1].max().item()) <= 1.0 + 1e-6
    assert torch.allclose(eff_mask, torch.zeros(3))

    model = PhysUViT3D(in_channels=7, out_channels=2, feature_size=16, embed_dim=64, transformer_depth=1, num_heads=4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    B, D, H, W = 2, 16, 12, 8
    state = torch.zeros(B, 7, D, H, W)
    state[:, 0, 0:4, 4:8, 2:6] = 1.0
    state[:, 1:4, 0, :, :] = 1.0
    state[:, 5, 15, 5:7, 3:5] = -1.0

    policy = torch.zeros(B, 2, D, H, W)
    policy[:, 0, 4, 5, 3] = 1.0

    batch = {
        "state": state,
        "domain_mask": torch.ones(B, 1, D, H, W),
        "policy": policy,
        "legal_mask": torch.ones(B, 2, D, H, W),
        "policy_mask": torch.ones(B),
        "value": torch.tensor([[0.4], [-0.2]]),
        "blueprint": torch.zeros(B, 1, D, H, W),
        "blueprint_mask": torch.zeros(B),
        "log_compliance": torch.tensor([[2.1], [0.0]]),
        "compliance_mask": torch.tensor([1.0, 0.0]),
        "conn_target": torch.tensor([[1.0], [0.0]]),
        "conn_mask": torch.ones(B),
        "sed_target": torch.rand(B, 1, D, H, W) * 2.0,
        "sed_mask": torch.tensor([1.0, 0.0]),
        "op_target": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "op_mask": torch.ones(B),
    }

    metrics = _run_epoch(
        model,
        [batch],
        opt,
        None,
        torch.device("cpu"),
        False,
        False,
        False,
        1.0,
        2.0,
        0.0,
        0.35,
        0.25,
        0.15,
        0.20,
        1.0,
        "test-sed",
        sed_input_prob=1.0,
    )
    assert np.isfinite(metrics["loss"])
    assert metrics["sed_loss"] == pytest.approx(0.0)
    assert model.sed_enc_adapter[-1].weight.grad is not None
    assert float(model.sed_enc_adapter[-1].weight.grad.abs().sum().item()) > 0.0
    assert model.sed_dec_adapter[-1].weight.grad is not None
    assert float(model.sed_dec_adapter[-1].weight.grad.abs().sum().item()) > 0.0


def test_v43_run_selfplay_pipeline_reuse_existing_gen_db(tmp_path: Path):
    """Verify read-only DB count inspection used by --reuse-existing-gen-db (plus CLI bridge when torch exists)."""
    import sqlite3
    from alphabuilder.src.logic.selfplay import (
        GameInfo,
        initialize_selfplay_db,
        inspect_selfplay_db_counts,
        record_fem_probe,
        record_step,
        save_game,
    )
    from alphabuilder.src.logic.selfplay.runner import EpisodeState
    from alphabuilder.src.logic.storage import Phase

    assert inspect_selfplay_db_counts(tmp_path / "missing.db") == (0, 0, 0)

    bad_db = tmp_path / "corrupt.db"
    bad_db.write_bytes(b"not a sqlite file")
    assert inspect_selfplay_db_counts(bad_db) == (0, 0, 0)

    shape = (8, 6, 4)
    db_path = tmp_path / "selfplay_gen6.db"
    initialize_selfplay_db(db_path)
    mx, my, mz = generate_bc_masks(shape, "FULL_CLAMP")
    bc = np.stack([mx, my, mz], axis=0)
    forces = np.zeros((3, *shape), dtype=np.float32)
    forces[1][7, 2:4, 1:3] = -1.0
    lcfg = {"x": 7, "y": 3, "z_start": 1, "z_end": 3, "bc_type": "FULL_CLAMP"}

    dens = np.zeros(shape, dtype=np.float32)
    dens[0:2, 2:4, 1:3] = 1.0
    sr = type(
        "SR",
        (),
        {"actions": [(0, 2, 2, 1)], "visit_distribution": {(0, 2, 2, 1): 10}, "root_value": 0.0, "num_simulations": 1, "root": None},
    )()
    dum = np.ones(shape, dtype=np.float32)

    for gid, n_steps in (("g1", 2), ("g2", 1)):
        save_game(db_path, GameInfo(gid, "phys_uvit", "v4.3", bc, forces, lcfg, "FULL_CLAMP", shape))
        for st in range(n_steps):
            es = EpisodeState(density=dens, bc_masks=bc, forces=forces, load_config=lcfg, current_step=st, phase=Phase.GROWTH, game_id=gid)
            record_step(db_path, es, sr, 0.0, dum, dum, island_analysis={"n_islands": 1, "loose_voxels": 0, "is_connected": False}, volume_fraction=0.05)

    record_fem_probe(db_path, "g1", 1, "sed", dens, True, 100.0, 0.1, 0.1, 0.5)
    record_fem_probe(db_path, "g2", 0, "sed", dens, True, 90.0, 0.1, 0.1, 0.6)

    assert inspect_selfplay_db_counts(db_path) == (2, 3, 2)

    # Also verify gracefully handles DBs without fem_probes table
    conn = sqlite3.connect(db_path)
    conn.execute("DROP TABLE fem_probes")
    conn.commit()
    conn.close()
    assert inspect_selfplay_db_counts(db_path) == (2, 3, 0)

    try:
        import torch  # noqa: F401
    except ImportError:
        return

    from scripts.run_selfplay_pipeline import _inspect_existing_gen_db, _summarize_generation_stats

    assert _inspect_existing_gen_db(db_path) == (2, 3, 0)
    empty_stats = _summarize_generation_stats([])
    assert empty_stats["conn_rate"] == 0.0
    assert empty_stats["p2_rem_fraction"] == 0.0
    assert empty_stats["probes_run"] == 0
    assert empty_stats["probes_adopted"] == 0
