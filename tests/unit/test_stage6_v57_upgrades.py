"""Unit tests for Stage 6 v5.7 (100% BESO-free upgrades & frozen T1-T6 protocol):
1. Family-normalized AWR/RWR policy weights + episode-length norm + recency + LR invariance.
2. Strict STOP supervision filter (blocks overweight / MAX_PHASE2_STEPS / low-hollow premature STOP).
3. Phase-2 short-horizon TD lookahead blending.
4. Stratified (bc_type, resolution) train/val split protecting rare 3D resolutions.
5. Temperature-balanced rare-resolution bucket upsampling.
6. Paired bootstrap CI95% and frozen T1-T6 verdict rules (VITORIA / EMPATE_TECNICO / DERROTA).
7. Analytical hollow arch-and-tie BRIDGE_MBB blueprint (bridge_core_void).
8. v5.7 balanced family quota (25% multires w/ nz=12) + zero S1-S6/G4/T1-T6 leakage + proxy P1-P4.
9. Training-only outer-fiber ADD inertia-push candidate bias.
10. Colab v5.7 notebook structural, CLI, and anti-leakage safety checks.
11. Torch-guarded weighted policy_loss / SWA verification (executes automatically on Colab/CUDA).
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sqlite3

import numpy as np
import pytest

from alphabuilder.src.logic.selfplay.p2_control import (
    build_euler_bernoulli_blueprint,
    measure_blueprint_truss_quality,
)
from alphabuilder.src.logic.selfplay.runner import (
    _apply_actions_to_density,
    _build_beso_filtered_rem_batch,
    _build_v57_outer_fiber_add_batch,
)
from alphabuilder.src.logic.selfplay.scenarios_stage6 import (
    build_blind_test_scenarios,
    build_ood_benchmark_scenarios,
    build_proxy_validation_scenarios,
    is_near_blind_scenario,
    is_near_canonical_scenario,
    is_near_ood_multires_scenario,
    sample_balanced_family_scenario,
)
from alphabuilder.src.logic.selfplay.v57_training import (
    build_resolution_balanced_bucket_indices,
    compute_awr_game_weights,
    compute_td_lookahead_values,
    evaluate_blind_verdict,
    is_stop_target_eligible,
    paired_bootstrap_ci,
    stratified_train_val_game_split,
)
from scripts.evaluate_blind_suite_t1_t6 import compute_blind_suite_fingerprint

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_v57_awr_weights_prefer_crisp_winners_and_preserve_lr_scale():
    records = [
        {"game_id": "g_crisp", "group_key": ("FULL_CLAMP", (64, 32, 8)), "score": 0.78, "n_pol_steps": 36, "recency_weight": 1.4, "connected": True},
        {"game_id": "g_heavy", "group_key": ("FULL_CLAMP", (64, 32, 8)), "score": 0.45, "n_pol_steps": 96, "recency_weight": 0.6, "connected": True},
        {"game_id": "g_mid",   "group_key": ("FULL_CLAMP", (64, 32, 8)), "score": 0.60, "n_pol_steps": 60, "recency_weight": 1.0, "connected": True},
        {"game_id": "g_fail",  "group_key": ("BRIDGE_MBB", (64, 32, 8)), "score": -1.0, "n_pol_steps": 0,  "recency_weight": 0.6, "connected": False},
        {"game_id": "g_brg",   "group_key": ("BRIDGE_MBB", (64, 32, 8)), "score": 0.76, "n_pol_steps": 50, "recency_weight": 1.4, "connected": True},
    ]
    w_legacy = compute_awr_game_weights(
        [{**r, "recency_weight": 1.0} for r in records],
        awr_beta=0.0,
        episode_len_norm=False,
    )
    assert all(abs(v - 1.0) < 1e-6 for v in w_legacy.values())

    w = compute_awr_game_weights(
        records, awr_beta=0.15, episode_len_norm=True, clip_min=0.25, clip_max=4.0
    )
    assert w["g_crisp"] > w["g_mid"] > w["g_heavy"]
    assert all(0.25 - 1e-6 <= v <= 4.0 + 1e-6 for v in w.values())
    # Weighted mean over valid policy steps stays near 1.0 (LR invariant)
    tot_steps = sum(r["n_pol_steps"] for r in records)
    w_mean = sum(w[r["game_id"]] * r["n_pol_steps"] for r in records) / tot_steps
    assert 0.80 <= w_mean <= 1.25


def test_v57_strict_stop_filter_blocks_heavy_and_truncated_trajectories():
    # Heavy S2-like wedge (V=17.5%) must NOT teach STOP
    assert not is_stop_target_eligible(
        is_final=True, is_connected=True, is_probe=False, phase="REFINEMENT",
        value=0.48, strict_stop_filter=True, final_volume=0.175, final_hollow=0.10,
        n_p2_steps=45, bc_type="FULL_CLAMP",
    )
    # MAX_PHASE2_STEPS-truncated episode must NOT teach STOP
    assert not is_stop_target_eligible(
        is_final=True, is_connected=True, is_probe=False, phase="REFINEMENT",
        value=0.72, strict_stop_filter=True, final_volume=0.11, final_hollow=0.45,
        n_p2_steps=96, bc_type="FULL_CLAMP",
    )
    # Crisp converged hollow cantilever MUST teach STOP
    assert is_stop_target_eligible(
        is_final=True, is_connected=True, is_probe=False, phase="REFINEMENT",
        value=0.68, strict_stop_filter=True, final_volume=0.095, final_hollow=0.48,
        n_p2_steps=42, bc_type="FULL_CLAMP",
    )
    # Stiff converged MBB bridge (score >= 0.70, V <= 0.14) allowed even at lower hollow
    assert is_stop_target_eligible(
        is_final=True, is_connected=True, is_probe=False, phase="REFINEMENT",
        value=0.78, strict_stop_filter=True, final_volume=0.132, final_hollow=0.05,
        n_p2_steps=70, bc_type="BRIDGE_MBB",
    )
    # Legacy mode keeps exact v5.6 behavior
    assert is_stop_target_eligible(
        is_final=True, is_connected=True, is_probe=False, phase="REFINEMENT",
        value=0.48, strict_stop_filter=False, final_volume=0.175, final_hollow=0.05,
        n_p2_steps=96, bc_type="FULL_CLAMP",
    )


def test_v57_td_lookahead_rewards_stepping_stone_states():
    phases = ["GROWTH", "REFINEMENT", "REFINEMENT", "REFINEMENT", "REFINEMENT"]
    conns = [False, True, True, True, True]
    vals = [-0.40, 0.50, 0.48, 0.62, 0.64]
    id_vals = compute_td_lookahead_values(phases, conns, vals, alpha=0.0)
    assert id_vals == pytest.approx(vals)

    adj = compute_td_lookahead_values(phases, conns, vals, alpha=0.30, horizon=3, gamma=0.97)
    assert adj[0] == pytest.approx(-0.40)  # Phase 1 untouched
    assert adj[2] > vals[2] + 0.03        # Stepping-stone dip before jump to 0.64 is boosted
    assert adj[4] == pytest.approx(0.64)  # Final step unchanged


def test_v57_stratified_split_and_resolution_upsampling(tmp_path: Path):
    db = tmp_path / "toy_sp.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, bc_type TEXT, resolution TEXT, created_at TEXT)")
    for i in range(18):
        conn.execute("INSERT INTO games VALUES (?, ?, ?, ?)", (f"fc_{i}", "FULL_CLAMP", "[64,32,8]", f"2026-12-30T00:{i:02d}:00"))
    for i in range(6):
        conn.execute("INSERT INTO games VALUES (?, ?, ?, ?)", (f"br_{i}", "BRIDGE_MBB", "[64,32,8]", f"2026-12-30T01:{i:02d}:00"))
    for i in range(2):
        conn.execute("INSERT INTO games VALUES (?, ?, ?, ?)", (f"mr_{i}", "FULL_CLAMP", "[48,24,12]", f"2026-12-30T02:{i:02d}:00"))
    conn.commit()
    conn.close()

    tr, va = stratified_train_val_game_split([db], val_frac=0.15, seed=42)
    assert len(tr) + len(va) == 26
    assert set(tr).isdisjoint(set(va))
    # Both rare (48,24,12) games MUST stay in train (never starved!)
    assert "mr_0" in tr and "mr_1" in tr
    assert any(g.startswith("fc_") for g in va)
    assert any(g.startswith("br_") for g in va)

    buckets = {
        (64, 32, 8): list(range(1000)),
        (48, 24, 12): list(range(1000, 1050)),
    }
    bal0 = build_resolution_balanced_bucket_indices(buckets, res_balance_alpha=0.0)
    assert len(bal0[(48, 24, 12)]) == 50
    bal4 = build_resolution_balanced_bucket_indices(buckets, res_balance_alpha=0.40, max_bucket_repeat=6)
    assert 50 < len(bal4[(48, 24, 12)]) <= 300
    assert len(bal4[(64, 32, 8)]) == 1000


def test_v57_paired_bootstrap_and_blind_verdict_rules():
    b_win = paired_bootstrap_ci([0.65, 0.70, 0.62, 0.68, 0.74, 0.61], [0.60, 0.64, 0.58, 0.63, 0.70, 0.57], n_resamples=4000, seed=1)
    assert b_win["ci95_low"] > 0.0 and b_win["wins"] == 6
    assert evaluate_blind_verdict(6, 6, b_win) == "VITORIA"
    assert evaluate_blind_verdict(5, 6, b_win) == "DERROTA"

    b_tie = paired_bootstrap_ci([0.62, 0.58, 0.63, 0.59, 0.61, 0.60], [0.61, 0.60, 0.62, 0.61, 0.60, 0.60], n_resamples=4000, seed=1)
    assert evaluate_blind_verdict(6, 6, b_tie) == "EMPATE_TECNICO"

    b_loss = paired_bootstrap_ci([0.50, 0.52, 0.48, 0.51, 0.49, 0.53], [0.60, 0.62, 0.58, 0.61, 0.59, 0.63], n_resamples=4000, seed=1)
    assert evaluate_blind_verdict(6, 6, b_loss) == "DERROTA"


def test_v57_bridge_blueprint_has_open_hollow_arch_and_tie():
    res = (64, 32, 8)
    bc = np.zeros((3, *res), dtype=np.float32)
    bc[:, 0, 0:6, :] = 1.0
    bc[1, 63, 0:6, :] = 1.0
    # Top-deck MBB bridge (G2-like)
    forces = np.zeros((3, *res), dtype=np.float32)
    forces[1, 32, 29:31, 3:5] = -1.0
    cfg = {"x": 32, "y": 30, "z_start": 3, "z_end": 5, "bc_type": "BRIDGE_MBB"}
    bp = build_euler_bernoulli_blueprint((bc[0], bc[1], bc[2]), (forces[0], forces[1], forces[2]), cfg)
    assert bp is not None
    hol, iy = measure_blueprint_truss_quality(bp > 0.35)
    assert hol >= 0.30, f"Expected hollow arch+tie MBB blueprint >= 0.30, got {hol:.3f}"
    assert iy >= 0.25, f"Expected high transverse inertia on MBB blueprint, got {iy:.3f}"
    assert bool((bp[0, 0:6, :] > 0.35).any()) and bool((bp[63, 0:6, :] > 0.35).any())

    # Bottom-deck symmetric MBB bridge (c_load ~= c_sup edge case) must also detect is_bridge=True!
    f_bot = np.zeros((3, *res), dtype=np.float32)
    f_bot[1, 32, 1:3, 3:5] = -1.0
    cfg_bot = {"x": 32, "y": 2, "z_start": 3, "z_end": 5, "bc_type": "BRIDGE_MBB"}
    bp_bot = build_euler_bernoulli_blueprint((bc[0], bc[1], bc[2]), (f_bot[0], f_bot[1], f_bot[2]), cfg_bot)
    assert bp_bot is not None
    hol_b, iy_b = measure_blueprint_truss_quality(bp_bot > 0.35)
    assert hol_b >= 0.25, f"Expected open arch on bottom-deck MBB bridge, got hol={hol_b:.3f}"
    assert iy_b >= 0.25
    assert bool((bp_bot[0, 0:6, :] > 0.35).any()) and bool((bp_bot[63, 0:6, :] > 0.35).any())


def test_v57b_balanced_quota_bridge_boost_and_zero_leakage():
    thick_nz12 = 0
    bridges = 0
    for slot in range(36):
        sc = sample_balanced_family_scenario(slot_index=slot, rng=random.Random(5716 + slot), mode="v57b")
        if sc.resolution[2] == 12:
            thick_nz12 += 1
        if sc.bc_type == "BRIDGE_MBB":
            bridges += 1
        assert sc.resolution != (56, 28, 8), "Must never sample blind T4 unseen resolution!"
        assert not is_near_ood_multires_scenario(sc.resolution, sc.load_config, sc.bc_type, tol_xy=2)
        if sc.resolution == (64, 32, 8):
            assert not is_near_canonical_scenario(sc.load_config, sc.bc_type, tol_xy=1)
            assert not is_near_blind_scenario(sc.load_config, sc.bc_type, tol_xy=2)
            if sc.bc_type == "BRIDGE_MBB":
                assert abs(int(sc.load_config["x"]) - 20) >= 6, "Must stay outside blind T5 x=20"
    assert bridges == 9, f"Expected 9/36 (3/12) BRIDGE_MBB in v57b quota, got {bridges}"
    assert thick_nz12 == 6, f"Expected 6/36 (2/12) thick nz=12 in v57b quota, got {thick_nz12}"


def test_v57_balanced_quota_thick_3d_coverage_zero_leakage_and_proxy_disjoint():
    thick_nz12 = 0
    multires_tot = 0
    bridges = 0
    for slot in range(36):
        sc = sample_balanced_family_scenario(slot_index=slot, rng=random.Random(5700 + slot), mode="v57")
        if sc.resolution != (64, 32, 8):
            multires_tot += 1
        if sc.resolution[2] == 12:
            thick_nz12 += 1
        if sc.bc_type == "BRIDGE_MBB":
            bridges += 1
        # Zero leakage into S1-S6, G4, or blind T1-T6
        assert sc.resolution != (56, 28, 8), "Must never sample blind T4 unseen resolution!"
        assert not is_near_ood_multires_scenario(sc.resolution, sc.load_config, sc.bc_type, tol_xy=2)
        if sc.resolution == (64, 32, 8):
            assert not is_near_canonical_scenario(sc.load_config, sc.bc_type, tol_xy=1)
            assert not is_near_blind_scenario(sc.load_config, sc.bc_type, tol_xy=2)
            if sc.bc_type == "BRIDGE_MBB":
                assert abs(int(sc.load_config["x"]) - 20) >= 6, "Must stay outside blind T5 x=20"

    assert multires_tot == 9, f"Expected 9/36 (25%) multires in v57 quota, got {multires_tot}"
    assert thick_nz12 >= 6, f"Expected >= 6 thick nz=12 episodes in 36-ep v57 quota, got {thick_nz12}"
    assert bridges == 6, f"Expected 6/36 BRIDGE_MBB in v57 quota, got {bridges}"

    proxy = build_proxy_validation_scenarios()
    ood = build_ood_benchmark_scenarios()
    blind = build_blind_test_scenarios()
    assert len(proxy) == 4
    assert len(blind) == 6
    ood_ids = {s["id"] for s in ood}
    blind_ids = {s["id"] for s in blind}
    for p in proxy:
        assert p["id"] not in ood_ids and p["id"] not in blind_ids
        assert not is_near_ood_multires_scenario(p["resolution"], p["load_config"], p["bc_type"], tol_xy=1)
        if p["resolution"] == (64, 32, 8):
            assert not is_near_canonical_scenario(p["load_config"], p["bc_type"], tol_xy=1)
            assert not is_near_blind_scenario(p["load_config"], p["bc_type"], tol_xy=2)

    sha1, entries1 = compute_blind_suite_fingerprint()
    sha2, _ = compute_blind_suite_fingerprint()
    assert sha1 == sha2 and len(sha1) == 64 and len(entries1) == 6


def test_v57_outer_fiber_add_prefers_extreme_y_under_equal_sed():
    res = (16, 16, 4)
    density = np.zeros(res, dtype=np.float32)
    density[:, 2:14, 1:3] = 1.0  # solid slab spanning y=2..13 -> legal boundary at y=1, y=14 (outer) and z=0,3 (mid-y)
    bc = np.zeros((3, *res), dtype=np.float32)
    bc[:, 0, :, :] = 1.0
    sed = np.ones(res, dtype=np.float32)  # uniform SED everywhere
    acts = _build_v57_outer_fiber_add_batch(density, (bc[0], bc[1], bc[2]), sed, k_target=16)
    assert len(acts) == 16
    ys = [a[2] for a in acts]
    # Under uniform SED, all top-16 choices must lie on extreme outer fibers (y in {0, 1, 14, 15})!
    assert all(y in (0, 1, 14, 15) for y in ys), f"Expected extreme outer-fiber bias, got {set(ys)}"
    assert min(abs(y - 7.5) for y in ys) >= 6.5


def test_v57_inertia_push_2step_smoke_end_to_end(tmp_path: Path):
    """Real smoke test of the full v57_inertia_push_tournament 2-step ndarray branch + SQLite probe recording."""
    from alphabuilder.src.logic.selfplay.evaluator import evaluate_main_island
    from alphabuilder.src.logic.selfplay.reward import analyze_structure_islands, calculate_reward
    from alphabuilder.src.logic.selfplay.storage import initialize_selfplay_db, record_fem_probe

    res = (16, 12, 4)
    density = np.zeros(res, dtype=np.float32)
    density[:, 3:9, 1:3] = 1.0  # connected solid cantilever slab (V=25%)
    bc = np.zeros((3, *res), dtype=np.float32)
    bc[:, 0, :, :] = 1.0
    forces = np.zeros((3, *res), dtype=np.float32)
    forces[1, 15, 5:7, 1:3] = -1.0
    cfg = {"x": 15, "y": 6, "z_start": 1, "z_end": 3, "bc_type": "FULL_CLAMP"}
    bc_t = (bc[0], bc[1], bc[2])
    f_t = (forces[0], forces[1], forces[2])

    sed0 = np.ones(res, dtype=np.float32)
    outer_add = _build_v57_outer_fiber_add_batch(density, bc_t, sed0, k_target=8)
    assert len(outer_add) == 8
    d_mid = _apply_actions_to_density(density, outer_add)
    assert isinstance(d_mid, np.ndarray) and d_mid.shape == res
    assert int((d_mid > 0.5).sum()) == int((density > 0.5).sum()) + len(outer_add)

    rem_core = _build_beso_filtered_rem_batch(
        d_mid, bc_t, f_t, cfg, sed0, k_target=8, min_vol_frac=0.06, prefer_thick_interior=True
    )
    assert len(rem_core) > 0
    d_push = _apply_actions_to_density(d_mid, rem_core)
    assert isinstance(d_push, np.ndarray) and d_push.shape == res

    isl = analyze_structure_islands(d_push, cfg, threshold=0.5, bc_masks=bc_t, forces=f_t)
    assert isl["is_connected"] is True

    try:
        import pyamg  # noqa: F401
        has_pyamg = True
    except ImportError:
        has_pyamg = False

    if has_pyamg:
        f_res = evaluate_main_island(
            d_push, cfg, isl["main_island_mask"], bc_type="FULL_CLAMP",
            backend="fast_amg", bc_masks=bc, forces=forces, compute_sed=True,
        )
        assert f_res.valid and f_res.compliance > 0.0
        comp_val, disp_val, sed_out = float(f_res.compliance), float(f_res.max_displacement), f_res.sed_map
    else:
        comp_val, disp_val, sed_out = 120.0, 10.0, sed0

    fr = float(calculate_reward(comp_val, float((d_push > 0.5).mean()), True, disp_val))
    assert -1.0 <= fr <= 1.0

    db = tmp_path / "probe_smoke.db"
    initialize_selfplay_db(db)
    record_fem_probe(
        db_path=db, game_id="smoke_g0", step=10, probe_type="v57_inertia_push_2step",
        density=d_push, is_connected=True, compliance_fem=comp_val,
        max_displacement=disp_val, volume_fraction=float((d_push > 0.5).mean()),
        fem_reward=fr, sed_map=sed_out,
    )
    conn = sqlite3.connect(db)
    cnt = conn.execute("SELECT COUNT(*) FROM fem_probes WHERE probe_type='v57_inertia_push_2step'").fetchone()[0]
    conn.close()
    assert cnt == 1


def test_v57_colab_notebook_integrity_and_inviolable_rules():
    nb_v56 = REPO_ROOT / "notebooks" / "alphabuilder_v56_colab_gen14_gen15.ipynb"
    nb_v57 = REPO_ROOT / "notebooks" / "alphabuilder_v57_colab_gen15.ipynb"
    assert nb_v56.exists(), "Old v5.6 notebook must be preserved intact!"
    assert nb_v57.exists(), "New v5.7 notebook must exist!"

    nb = json.loads(nb_v57.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    full_code = "\n".join(code_sources)

    # Zero placeholders & zero BESO supervision
    assert "Placeholder" not in full_code and "eval_benchmark" not in full_code
    assert "beso_fast" not in full_code
    # Must PASS --allow-p1-remove (so softmax suppresses P1 REMOVE logits on --forbid-p1-remove data),
    # --selfplay-fraction 1.0 (avoid Stage-5 warmup dilution), and --sp-hollow-exempt-bcs BRIDGE_MBB!
    for src in code_sources:
        if "train_selfplay_step.py" in src:
            assert "'--allow-p1-remove'" in src
            assert "'--selfplay-fraction', '1.0'" in src
            assert "'--sp-hollow-exempt-bcs', 'BRIDGE_MBB'" in src
            assert "'--wu-bp-strategies', 'NONE'" in src
            assert "'--awr-beta'" in src
            assert "'--strict-stop-filter'" in src
            assert "'--swa-last-k'" in src
            assert "'--early-stopping-patience'" in src
        if "def run_eval_suite" in src:
            eval_fn = src.split("def run_eval_suite", 1)[1].split("def rank_candidates_on_proxy", 1)[0]
            assert "'--v45-mcts'" in eval_fn
            assert "'--forbid-p1-remove'" not in eval_fn
        if "def collect_v57_sharded" in src:
            coll_fn = src.split("def collect_v57_sharded", 1)[1]
            assert "'--balanced-family-mode', str(balanced_family_mode)" in coll_fn
            assert "balanced_family_mode: str = 'v57'" in src
            assert "'--forbid-p1-remove'" in coll_fn
            assert "'--v51-bp-source', 'neural_or_physics'" in coll_fn
            assert "def state_dicts_equal" in src
        if "GEN16_DB = collect_v57_sharded" in src:
            assert "balanced_family_mode='v57b'" in src
            assert "v57_gen15_train/swa_model.pt" in src
            assert "'--multisup-p1-weight', '2.0'" in src
            assert "'--res-balance-alpha', '0.25'" in src
            assert "'--res-max-repeat', '4'" in src
            assert "selfplay_v56_gen13.db" not in src
            assert "state_dicts_equal" in src


def test_v57_torch_weighted_policy_loss_and_swa_optional(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from alphabuilder.src.neural.trainer import op_policy_loss, policy_loss
    from scripts.train_selfplay_step import _build_swa_checkpoint

    # Weighted policy_loss must shift loss toward high-weight sample
    logits = torch.zeros((2, 2, 4, 4, 2), dtype=torch.float32)
    logits[0, 0, 0, 0, 0] = 5.0   # sample 0 matches target closely (low KL)
    logits[1, 0, 0, 0, 0] = -5.0  # sample 1 mismatches target strongly (high KL)
    target = torch.zeros_like(logits)
    target[:, 0, 0, 0, 0] = 1.0
    l_unif = float(policy_loss(logits, target).item())
    l_hi0 = float(policy_loss(logits, target, sample_weights=torch.tensor([4.0, 0.25])).item())
    l_hi1 = float(policy_loss(logits, target, sample_weights=torch.tensor([0.25, 4.0])).item())
    assert l_hi0 < l_unif < l_hi1

    op_l = torch.tensor([[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0]], dtype=torch.float32)
    op_t = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    assert float(op_policy_loss(op_l, op_t, sample_weights=torch.tensor([4.0, 0.25])).item()) < float(
        op_policy_loss(op_l, op_t, sample_weights=torch.tensor([0.25, 4.0])).item()
    )

    # Verify softmax suppression mechanic: valid_remove=1 + target_remove=0 gives positive grad on REM logits
    # (pushing them DOWN), whereas valid_remove=0 gives exact 0.0 gradient!
    logits_p1 = torch.zeros((1, 2, 4, 4, 2), dtype=torch.float32, requires_grad=True)
    target_p1 = torch.zeros((1, 2, 4, 4, 2), dtype=torch.float32)
    target_p1[0, 0, 0, 0, 0] = 1.0
    lmask_allow = torch.ones_like(logits_p1)
    policy_loss(logits_p1, target_p1, legal_mask=lmask_allow).backward()
    assert float(logits_p1.grad[0, 1].mean().item()) > 0.0, "valid_remove=1 must push target=0 P1 REMOVE logits DOWN!"

    logits_p1_masked = torch.zeros((1, 2, 4, 4, 2), dtype=torch.float32, requires_grad=True)
    lmask_zero = torch.ones_like(logits_p1_masked)
    lmask_zero[:, 1] = 0.0
    policy_loss(logits_p1_masked, target_p1, legal_mask=lmask_zero).backward()
    assert float(logits_p1_masked.grad[0, 1].abs().max().item()) == 0.0, "valid_remove=0 masks out P1 REMOVE gradient!"

    # SWA averages parameters cleanly
    p1 = tmp_path / "ep1.pt"
    p2 = tmp_path / "ep2.pt"
    torch.save({"epoch": 0, "model_state_dict": {"w": torch.tensor([1.0, 3.0])}, "config": {}}, p1)
    torch.save({"epoch": 1, "model_state_dict": {"w": torch.tensor([3.0, 5.0])}, "config": {}}, p2)
    swa = _build_swa_checkpoint([p1, p2], tmp_path / "swa.pt", last_k=2, base_cfg={"architecture": "phys_uvit"})
    assert swa is not None and swa.exists()
    loaded = torch.load(swa, map_location="cpu", weights_only=False)
    assert torch.allclose(loaded["model_state_dict"]["w"], torch.tensor([2.0, 4.0]))


def test_v57b_multisup_p1_weight_boosts_only_multisup_growth_optional(tmp_path: Path):
    pytest.importorskip("torch")
    from alphabuilder.src.logic.storage import serialize_array, serialize_sparse, sparse_encode
    from alphabuilder.src.neural.selfplay_dataset import SelfPlayDataset

    res = (8, 8, 4)
    bc = np.zeros((3, *res), dtype=np.float32)
    bc[:, 0, 0:2, :] = 1.0
    forces = np.zeros((3, *res), dtype=np.float32)
    forces[1, 7, 3:5, 1:3] = -1.0
    dens = np.ones(res, dtype=np.float32)
    va = np.zeros(res, dtype=np.float32)
    va[1, 1, 1] = 10.0
    va_blob = serialize_sparse(*sparse_encode(va))
    vr_blob = serialize_sparse(*sparse_encode(np.zeros(res, dtype=np.float32)))

    db = tmp_path / "ms_p1.db"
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
    for gid, bc_type in (("g_bridge", "BRIDGE_MBB"), ("g_cant", "FULL_CLAMP")):
        cur.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?)",
            (gid, serialize_array(bc), serialize_array(forces), json.dumps(list(res)), 0.70, None, bc_type),
        )
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, "
            "is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (gid, 0, "GROWTH", serialize_array(dens), va_blob, vr_blob, 0, None, 0.70, None, 0.70, None),
        )
        cur.execute(
            "INSERT INTO game_steps (game_id, step, phase, density_blob, mcts_visit_add_blob, mcts_visit_remove_blob, "
            "is_connected, compliance_fem, value_target, fem_reward, final_reward, sed_map_blob) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (gid, 1, "REFINEMENT", serialize_array(dens), va_blob, vr_blob, 1, 120.0, 0.70, 0.70, 0.70, None),
        )
    conn.commit()
    conn.close()

    ds = SelfPlayDataset(
        [db],
        augment=False,
        include_probes=False,
        awr_beta=0.25,
        awr_clip_min=0.50,
        awr_clip_max=2.5,
        episode_len_norm=True,
        db_recency_weights=[1.6],
        multisup_p1_weight=2.0,
    )
    weights = {}
    for idx in range(len(ds)):
        gid = ds._game_idx_to_id[int(ds._game_indices[idx])]
        ph = int(ds._phases[idx])
        weights[(gid, ph)] = float(ds._policy_weights[idx])

    assert weights[("g_bridge", 0)] == pytest.approx(3.2, abs=1e-4)  # 1.6 recency * 2.0 multisup boost
    assert weights[("g_cant", 0)] == pytest.approx(1.6, abs=1e-4)    # single-support Phase-1 untouched
    assert weights[("g_bridge", 1)] == pytest.approx(1.0, abs=1e-4)  # Phase-2 uses AWR, not multisup_p1_weight
