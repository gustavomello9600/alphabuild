"""Pure-NumPy unit tests for Stage 6 v4.4 Gate A MCTS & local benchmark runner."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.harvest.generators import generate_bc_masks
from alphabuilder.src.logic.mcts.engine import (
    AlphaBuilderMCTS,
    PHASE1_V44_CONFIG,
    PHASE2_V44_CONFIG,
    run_mcts_search,
)
from alphabuilder.src.logic.mcts.legal_moves import get_legal_moves
from alphabuilder.src.logic.mcts.node import (
    MCTSNode,
    STOP_ACTION,
    _build_sed_macro_candidates,
    flatten_tree_action,
    is_stop_action,
)
from alphabuilder.src.logic.selfplay.p2_control import (
    extract_resume_incumbent,
    is_trust_region_accepted,
    select_v44_pure_probe_mode,
)
from alphabuilder.src.logic.selfplay.reward import analyze_structure_islands
from alphabuilder.src.logic.selfplay.runner import _build_sed_or_policy_probe_batch
from scripts.run_gate_a_local import (
    DEFAULT_BESO_PATH,
    DEFAULT_V43_PATH,
    build_gate_a_report,
)


def _dummy_beam(shape=(10, 8, 4)):
    mx, my, mz = generate_bc_masks(shape, "FULL_CLAMP")
    bc = (mx, my, mz)
    forces = (
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
    )
    forces[1][-1, 3:5, 1:3] = -1.0
    return bc, forces


def test_v44_configs_enforce_fixed_phase1_and_unlocked_phase2():
    """Phase 1 must remain strictly support->load with full ADD+REM; Phase 2 must unlock interior REM."""
    assert PHASE1_V44_CONFIG.bidirectional_p1 is False
    assert PHASE1_V44_CONFIG.forbid_remove_in_growth is False
    assert PHASE1_V44_CONFIG.surface_only_remove is False

    assert PHASE2_V44_CONFIG.surface_only_remove is False
    assert PHASE2_V44_CONFIG.remove_min_vol_frac == 0.0
    assert PHASE2_V44_CONFIG.remove_floor_vol_frac == 0.0
    assert PHASE2_V44_CONFIG.allow_swap_macro is True
    assert PHASE2_V44_CONFIG.sed_guided_candidates is False

    shape = (10, 8, 4)
    dens = np.zeros(shape, dtype=np.float32)
    dens[0:4, 2:6, 1:3] = 1.0
    bc, forces = _dummy_beam(shape)

    # Phase 1 empty load patch must NOT receive legal ADD moves (support->load only)
    va_p1, vr_p1 = get_legal_moves(
        dens,
        bc_masks=bc,
        forces=forces,
        surface_only_remove=False,
        include_load_seeds=PHASE1_V44_CONFIG.bidirectional_p1,
    )
    assert va_p1[-1, 3, 1] == 0.0
    # Full action spectrum: REM is legal in Phase 1
    assert np.any(vr_p1 > 0)

    pa = np.full(shape, 0.1, dtype=np.float32)
    pr = np.full(shape, 5.0, dtype=np.float32)
    res = run_mcts_search(
        dens,
        bc,
        forces,
        lambda _st: (0.0, pa, pr),
        config=PHASE1_V44_CONFIG._replace(num_simulations=12, batch_size=1),
    )
    assert any(not is_stop_action(e) and e[0] == 1 for e in res.root.children)


def test_v44_noswap_excludes_mixed_swap_and_unlocks_interior_remove():
    """allow_swap=False emits only pure ADD or pure REM macros, including interior voxels."""
    shape = (10, 8, 6)
    dens = np.zeros(shape, dtype=np.float32)
    dens[1:8, 1:7, 1:5] = 1.0  # (4, 3, 2) and neighbors are interior solids
    bc, forces = _dummy_beam(shape)

    va_surf, vr_surf = get_legal_moves(dens, bc_masks=bc, forces=forces, surface_only_remove=True)
    va_full, vr_full = get_legal_moves(dens, bc_masks=bc, forces=forces, surface_only_remove=False)
    assert vr_surf[4, 3, 2] == 0.0
    assert vr_full[4, 3, 2] > 0.0

    pa = np.full(shape, 1.0, dtype=np.float32)
    pr = np.full(shape, -2.0, dtype=np.float32)
    pr[3:6, 2:5, 2:4] = 8.0  # Strongly favor interior block for removal

    node = MCTSNode(prior=1.0)
    node.expand_macro(
        policy_add=pa,
        policy_remove=pr,
        valid_add=va_full,
        valid_remove=vr_full,
        action_batch_size=8,
        phase="REFINEMENT",
        allow_stop=False,
        allow_swap=False,
        max_candidates=18,
    )

    channels_per_edge = []
    has_interior_rem = False
    for edge in node.children:
        assert not is_stop_action(edge)
        flat = flatten_tree_action(edge)
        chs = {a[0] for a in flat}
        assert len(chs) == 1, f"Mixed SWAP edge leaked under allow_swap=False: {edge}"
        channels_per_edge.append(next(iter(chs)))
        if (1, 4, 3, 2) in flat:
            has_interior_rem = True

    assert 0 in channels_per_edge
    assert 1 in channels_per_edge
    assert has_interior_rem


def test_v44_swap_mode_includes_mixed_swap_macro_edges():
    """allow_swap=True retains mixed ADD+REM SWAP macro edges alongside pure ADD/REM."""
    shape = (10, 8, 6)
    dens = np.zeros(shape, dtype=np.float32)
    dens[1:8, 1:7, 1:5] = 1.0
    bc, forces = _dummy_beam(shape)
    va, vr = get_legal_moves(dens, bc_masks=bc, forces=forces, surface_only_remove=False)

    pa = np.full(shape, 1.0, dtype=np.float32)
    pr = np.full(shape, 1.0, dtype=np.float32)

    node = MCTSNode(prior=1.0)
    node.expand_macro(
        policy_add=pa,
        policy_remove=pr,
        valid_add=va,
        valid_remove=vr,
        action_batch_size=8,
        phase="REFINEMENT",
        allow_stop=False,
        allow_swap=True,
        max_candidates=18,
    )

    edge_kinds = set()
    for edge in node.children:
        chs = {a[0] for a in flatten_tree_action(edge)}
        edge_kinds.add(tuple(sorted(chs)))

    assert (0,) in edge_kinds
    assert (1,) in edge_kinds
    assert (0, 1) in edge_kinds


def test_v44_sed_guided_candidates_targets_low_sed_and_saturation_boosts_rem():
    """SED candidates recover low-SED interior voxels; c_sat boosts pure REM prior mass."""
    shape = (10, 8, 6)
    dens = np.zeros(shape, dtype=np.float32)
    dens[1:8, 1:7, 1:5] = 1.0
    bc, forces = _dummy_beam(shape)
    va, vr = get_legal_moves(dens, bc_masks=bc, forces=forces, surface_only_remove=False)

    # Neural REM policy wrongly prefers boundary y=1, while true SED is near zero in interior y=3..4
    pa = np.full(shape, 0.5, dtype=np.float32)
    pr = np.full(shape, -4.0, dtype=np.float32)
    pr[:, 1, :] = 6.0

    sed = np.full(shape, 120.0, dtype=np.float32)
    sed[3:6, 3:5, 2:4] = 0.001  # Near-zero interior SED zone (3*2*2 = 12 voxels)

    node_unsat = MCTSNode(prior=1.0)
    node_unsat.expand_macro(
        policy_add=pa,
        policy_remove=pr,
        valid_add=va,
        valid_remove=vr,
        action_batch_size=8,
        phase="REFINEMENT",
        allow_stop=False,
        allow_swap=True,
        max_candidates=18,
        seed=42,
        root_sed_map=sed,
        sed_guided_candidates=True,
        compliance_saturated=False,
    )

    node_sat = MCTSNode(prior=1.0)
    node_sat.expand_macro(
        policy_add=pa,
        policy_remove=pr,
        valid_add=va,
        valid_remove=vr,
        action_batch_size=8,
        phase="REFINEMENT",
        allow_stop=False,
        allow_swap=True,
        max_candidates=18,
        seed=42,
        root_sed_map=sed,
        sed_guided_candidates=True,
        compliance_saturated=True,
    )

    def _pure_rem_prior(nd: MCTSNode):
        total = 0.0
        found_low_sed = False
        for edge, ch in nd.children.items():
            flat = flatten_tree_action(edge)
            if flat and all(a[0] == 1 for a in flat):
                total += ch.prior
                if any((3 <= a[1] < 6 and 3 <= a[2] < 5 and 2 <= a[3] < 4) for a in flat):
                    found_low_sed = True
        return total, found_low_sed

    rem_unsat, found_unsat = _pure_rem_prior(node_unsat)
    rem_sat, found_sat = _pure_rem_prior(node_sat)
    assert found_unsat is True
    assert found_sat is True
    assert rem_sat > rem_unsat


def test_v44_tree_reuse_preserves_visits_injects_sed_and_enables_stop():
    """Promoted reused Phase-2 roots keep prior visit counts while accepting STOP & SED edges."""
    shape = (10, 8, 4)
    dens = np.zeros(shape, dtype=np.float32)
    dens[0:9, 2:6, 1:3] = 1.0
    dens[:, 3:5, 1:3] = 1.0
    bc, forces = _dummy_beam(shape)

    pa = np.full(shape, 0.2, dtype=np.float32)
    pr = np.full(shape, 0.2, dtype=np.float32)
    sed = np.full(shape, 50.0, dtype=np.float32)
    sed[3:6, 2:6, 1:3] = 0.01

    mcts = AlphaBuilderMCTS(
        predict_fn=lambda _st: (0.4, pa, pr),
        num_simulations=24,
        batch_size=1,
        action_batch_size=6,
    )
    mcts.config = PHASE2_V44_CONFIG._replace(
        num_simulations=24,
        batch_size=1,
        action_batch_size=6,
        allow_stop_action=False,
        sed_guided_candidates=False,
        add_root_noise=False,
    )
    res1 = mcts.search(dens, bc, forces)
    best_edge, best_child = res1.root.get_best_child()
    assert best_child.visit_count > 0
    # Ensure child has been explored past 1 level or track chosen child's prior visits directly
    prev_visits = int(best_child.visit_count)

    # Apply chosen edge and advance tree WITHOUT clearing
    next_dens = dens.copy()
    for ch, ax, ay, az in flatten_tree_action(best_edge):
        next_dens[ax, ay, az] = 1.0 if ch == 0 else 0.0
    assert mcts.step(best_edge) is True

    # Run first search at promoted root, then simulate step where STOP & SED inject onto expanded root
    mcts.config = mcts.config._replace(num_simulations=12, allow_stop_action=False)
    _ = mcts.search(next_dens, bc, forces)
    tracked_edge, tracked_child = mcts.root.get_best_child()
    visits_before_reuse = int(tracked_child.visit_count)
    assert prev_visits > 0 and visits_before_reuse > 0

    mcts.config = mcts.config._replace(
        num_simulations=8,
        allow_stop_action=True,
        sed_guided_candidates=True,
    )
    res2 = mcts.search(next_dens, bc, forces, root_sed_map=sed, compliance_saturated=True)
    assert STOP_ACTION in res2.root.children
    assert res2.root.children[tracked_edge].visit_count >= visits_before_reuse
    prior_sum = sum(c.prior for c in res2.root.children.values())
    assert prior_sum == pytest.approx(1.0, abs=1e-5)


def test_gate_a_runner_build_report_deltas_and_gates():
    """Aggregator produces valid snake_case JSON, swap-vs-noswap deltas, and Gate A verdict."""
    def _make_payload(variant: str, s1_score: float, s1_comp: float, s1_hol: float, swap: bool, sed: bool):
        return {
            "checkpoint": "checkpoints/v43_gen8/v43_full_phys_uvit_selfplay_gen8.pt",
            "device": "xpu",
            "num_simulations": 160,
            "max_phase2_steps": 96,
            "v44_mcts": True,
            "allow_swap_macro": swap,
            "sed_guided_candidates": sed,
            "forbid_p1_remove": False,
            "episodes": [
                {
                    "scenario_id": "S1_cantilever_long_center",
                    "connected_final": True,
                    "final_score": s1_score,
                    "best_score": s1_score,
                    "final_compliance": s1_comp,
                    "best_compliance": s1_comp,
                    "final_volume": 0.135,
                    "phase1_steps_to_connect": 19,
                    "phase2_steps_run": 60,
                    "end_reason": "REWARD_CONVERGENCE",
                    "elapsed_sec": 120.0,
                    "geometry": {"hollow_ratio_xy": s1_hol / 100.0, "inertia_y_norm": 0.35},
                    "mcts_diagnostics": {
                        "p2_add_actions_total": 120,
                        "p2_rem_actions_total": 240,
                        "tree_reuse_hits": 45,
                        "trust_rejects": 2,
                    },
                },
                {
                    "scenario_id": "G1_dual_pad_angled",
                    "connected_final": True,
                    "final_score": 0.48,
                    "best_score": 0.49,
                    "final_compliance": 260.0,
                    "best_compliance": 250.0,
                    "final_volume": 0.145,
                    "phase1_steps_to_connect": 22,
                    "phase2_steps_run": 55,
                    "end_reason": "MAX_PHASE2_STEPS",
                    "elapsed_sec": 140.0,
                    "geometry": {"hollow_ratio_xy": 0.30, "inertia_y_norm": 0.31},
                    "mcts_diagnostics": {
                        "p2_add_actions_total": 100,
                        "p2_rem_actions_total": 180,
                        "tree_reuse_hits": 40,
                        "trust_rejects": 1,
                    },
                },
            ],
        }

    payloads = {
        "noswap": _make_payload("noswap", 0.500, 620.0, 18.0, swap=False, sed=False),
        "swap": _make_payload("swap", 0.540, 480.0, 28.0, swap=True, sed=False),
        "swap_sed": _make_payload("swap_sed", 0.580, 270.0, 42.0, swap=True, sed=True),
    }
    summary, report_md = build_gate_a_report(payloads, beso_path=DEFAULT_BESO_PATH, v43_path=DEFAULT_V43_PATH)
    # Must serialize cleanly and maintain snake_case top-level keys
    dumped = json.loads(json.dumps(summary))
    assert dumped["best_variant"] == "swap_sed"
    assert dumped["any_passed_gate_a"] is True
    assert dumped["variants"]["noswap"]["gate_a"]["passed_gate_a"] is False
    assert dumped["variants"]["swap"]["gate_a"]["passed_gate_a"] is True
    assert dumped["variants"]["swap_sed"]["canonical"]["beats_beso_score_count"] == 1
    delta_can = dumped["pairwise_deltas"]["swap_minus_noswap"]["canonical"]
    assert delta_can["delta_mean_score"] == pytest.approx(0.04)
    assert delta_can["delta_mean_compliance"] == pytest.approx(-140.0)
    assert "noswap" in report_md and "swap_sed" in report_md
    assert "BESO 3D Pareto" in report_md


def test_v44_anchored_trust_region_blocks_cumulative_drift():
    """Anchored Trust Region allows limited non-convex steps near peak while halting drift."""
    # Small single-step valley near best_score=0.65 (cand=0.59, comp 300 -> 450) is accepted
    assert is_trust_region_accepted(
        cand_connected=True,
        cand_valid=True,
        cand_collapsed=False,
        cand_score=0.59,
        cur_score=0.64,
        cand_compliance=450.0,
        cur_compliance=300.0,
        drop_tol=0.08,
        comp_mult=2.0,
        best_score=0.65,
        best_compliance=280.0,
        best_drop_tol=0.10,
        best_comp_mult=2.2,
    )

    # Cumulative drift: cur stepped down to 0.56 so -0.05 relative to cur looks small,
    # yet cand=0.51 violates best_drop_tol=0.10 below best=0.65 -> MUST reject.
    assert not is_trust_region_accepted(
        cand_connected=True,
        cand_valid=True,
        cand_collapsed=False,
        cand_score=0.51,
        cur_score=0.56,
        cand_compliance=500.0,
        cur_compliance=450.0,
        drop_tol=0.08,
        comp_mult=2.0,
        best_score=0.65,
        best_compliance=280.0,
        best_drop_tol=0.10,
        best_comp_mult=2.2,
    )

    # Compliance drift: cur_comp already drifted to 450, cand=700 <= 2.0*450,
    # yet > 2.2 * 280 = 616 -> MUST reject on best compliance anchor.
    assert not is_trust_region_accepted(
        cand_connected=True,
        cand_valid=True,
        cand_collapsed=False,
        cand_score=0.60,
        cur_score=0.61,
        cand_compliance=700.0,
        cur_compliance=450.0,
        drop_tol=0.08,
        comp_mult=2.0,
        best_score=0.65,
        best_compliance=280.0,
        best_drop_tol=0.10,
        best_comp_mult=2.2,
    )

    # Legacy behavior preserved when best_* are omitted (None)
    assert is_trust_region_accepted(
        cand_connected=True,
        cand_valid=True,
        cand_collapsed=False,
        cand_score=0.51,
        cur_score=0.56,
        cand_compliance=500.0,
        cur_compliance=450.0,
        drop_tol=0.08,
        comp_mult=2.0,
    )


def test_v44_noswap_sed_targets_inner_web_and_outer_flange_without_swap():
    """allow_swap=False + SED emits neutral-axis low-SED REM and outer-flange ADD with zero SWAP."""
    shape = (10, 10, 4)
    dens = np.zeros(shape, dtype=np.float32)
    dens[1:8, 2:8, 1:3] = 1.0  # y_mid=4.5; outer boundary empty at y=1,8; inner solid web at y=4,5
    bc, forces = _dummy_beam(shape)
    va, vr = get_legal_moves(dens, bc_masks=bc, forces=forces, surface_only_remove=False)

    pa = np.full(shape, 0.2, dtype=np.float32)
    pr = np.full(shape, 0.2, dtype=np.float32)
    # High SED at mid-height surface near clamp vs tiny SED in inner web y=4..5, and moderate SED near y=2..7
    sed = np.full(shape, 40.0, dtype=np.float32)
    sed[3:6, 4:6, 1:3] = 0.005  # neutral-axis low-SED web
    sed[:, 2, 1:3] = 150.0
    sed[:, 7, 1:3] = 150.0

    cands = _build_sed_macro_candidates(
        policy_add=pa,
        policy_remove=pr,
        valid_add=va,
        valid_remove=vr,
        action_batch_size=8,
        root_sed_map=sed,
        allow_swap=False,
        allow_pure_rem=True,
        low_vol_expand_mode=False,
        compliance_saturated=False,
    )
    kinds = [k for k, _, _ in cands]
    assert "SWAP" not in kinds
    assert kinds.count("REM") >= 2
    assert "ADD" in kinds

    node = MCTSNode(prior=1.0)
    node.expand_macro(
        policy_add=pa,
        policy_remove=pr,
        valid_add=va,
        valid_remove=vr,
        action_batch_size=8,
        phase="REFINEMENT",
        allow_stop=False,
        allow_swap=False,
        root_sed_map=sed,
        sed_guided_candidates=True,
        max_candidates=18,
    )
    has_neutral_rem = False
    has_outer_add = False
    for edge in node.children:
        flat = flatten_tree_action(edge)
        chs = {a[0] for a in flat}
        assert len(chs) == 1
        if 1 in chs and any(a[2] in (4, 5) for a in flat):
            has_neutral_rem = True
        if 0 in chs and any(a[2] in (1, 8) for a in flat):
            has_outer_add = True
    assert has_neutral_rem
    assert has_outer_add


def test_gate_a_runner_noswap_vs_noswap_sed_deltas_and_rollbacks():
    """Report builder computes noswap_sed_minus_noswap, aggregates rollbacks, and shows fin/best."""
    def _ep(sid: str, fin: float, bst: float, cfin: float, cbst: float, rb: int, rest: bool):
        return {
            "scenario_id": sid,
            "connected_final": True,
            "final_score": fin,
            "best_score": bst,
            "final_compliance": cfin,
            "best_compliance": cbst,
            "final_volume": 0.125,
            "phase1_steps_to_connect": 18,
            "phase2_steps_run": 70,
            "end_reason": "REWARD_CONVERGENCE",
            "elapsed_sec": 110.0,
            "geometry": {"hollow_ratio_xy": 0.25, "inertia_y_norm": 0.22},
            "mcts_diagnostics": {
                "p2_add_actions_total": 100,
                "p2_rem_actions_total": 200,
                "tree_reuse_hits": 60,
                "trust_rejects": 3,
                "rollbacks_to_best": rb,
                "restored_best_final": rest,
            },
        }

    payloads = {
        "noswap": {
            "checkpoint": "v43_gen8.pt",
            "device": "xpu",
            "num_simulations": 160,
            "max_phase2_steps": 96,
            "v44_mcts": True,
            "allow_swap_macro": False,
            "sed_guided_candidates": False,
            "forbid_p1_remove": False,
            "episodes": [_ep("S1_cantilever_long_center", 0.51, 0.51, 520.0, 520.0, 2, True)],
        },
        "noswap_sed": {
            "checkpoint": "v43_gen8.pt",
            "device": "xpu",
            "num_simulations": 160,
            "max_phase2_steps": 96,
            "v44_mcts": True,
            "allow_swap_macro": False,
            "sed_guided_candidates": True,
            "forbid_p1_remove": False,
            "episodes": [_ep("S1_cantilever_long_center", 0.57, 0.57, 280.0, 280.0, 1, False)],
        },
    }
    summary, report_md = build_gate_a_report(payloads, beso_path=DEFAULT_BESO_PATH, v43_path=DEFAULT_V43_PATH)
    assert summary["variants"]["noswap"]["canonical"]["total_rollbacks_to_best"] == 2
    assert summary["variants"]["noswap"]["canonical"]["restored_best_final_count"] == 1
    assert summary["pairwise_deltas"]["noswap_sed_minus_noswap"]["canonical"]["delta_mean_score"] == pytest.approx(0.06)
    assert summary["variants"]["noswap_sed"]["gate_a"]["passed_gate_a"] is True
    assert "Score (fin / best)" in report_md
    assert "Rollbacks" in report_md
    assert "noswap_sed_minus_noswap" in report_md


def test_v44_select_pure_probe_mode_respects_saturation_and_volume():
    """v4.4 pure probe selector enforces core carve on KKT compliance saturation and volume bands."""
    import random

    for c_sat in (40.0, 51.7947):
        assert select_v44_pure_probe_mode(0.09, compliance=c_sat, rng=random.Random(0)) == "sed_core_carve_pure"

    low_counts = {"sed_flange_add_pure": 0, "sed_core_carve_pure": 0}
    mid_high_counts = {"sed_flange_add_pure": 0, "sed_core_carve_pure": 0}
    overweight_counts = {"sed_flange_add_pure": 0, "sed_core_carve_pure": 0}
    rng = random.Random(123)
    for _ in range(400):
        low_counts[select_v44_pure_probe_mode(0.09, compliance=400.0, rng=rng)] += 1
        mid_high_counts[select_v44_pure_probe_mode(0.155, compliance=400.0, rng=rng)] += 1
        overweight_counts[select_v44_pure_probe_mode(0.18, compliance=400.0, rng=rng)] += 1
    assert low_counts["sed_flange_add_pure"] > low_counts["sed_core_carve_pure"]
    assert mid_high_counts["sed_core_carve_pure"] > mid_high_counts["sed_flange_add_pure"]
    assert overweight_counts["sed_core_carve_pure"] / 400.0 > 0.80


def test_v44_extract_resume_incumbent_picks_last_promoted_generation():
    """extract_resume_incumbent recovers last promoted generation metrics and skips rolled-back entries."""
    assert extract_resume_incumbent([]) == (None, None)

    hist_gen2_promoted = [
        {
            "generation": 1,
            "promoted": False,
            "eval_canonical_extended": {"mean_score": 0.4865},
            "eval_ood_g1_g4": {"n_connected": 3, "mean_score": -0.0097},
        },
        {
            "generation": 2,
            "promoted": True,
            "eval_canonical_extended": {"mean_score": 0.5277},
            "eval_ood_g1_g4": {"n_connected": 4, "mean_score": 0.3808},
        },
    ]
    ood_c, combo = extract_resume_incumbent(hist_gen2_promoted)
    assert ood_c == 4
    assert combo == pytest.approx(0.5 * (0.5277 + 0.3808))

    hist_gen2_rollback = [
        {
            "generation": 1,
            "promoted": True,
            "eval_canonical_extended": {"mean_score": 0.50},
            "eval_ood_g1_g4": {"n_connected": 4, "mean_score": 0.40},
        },
        {
            "generation": 2,
            "promoted": False,
            "eval_canonical_extended": {"mean_score": 0.60},
            "eval_ood_g1_g4": {"n_connected": 2, "mean_score": 0.10},
        },
    ]
    ood_c_rb, combo_rb = extract_resume_incumbent(hist_gen2_rollback)
    assert ood_c_rb == 4
    assert combo_rb == pytest.approx(0.45)


def test_v44_pure_sed_probes_carve_interior_and_expand_flange_without_swap():
    """Pure SED probes emit 100% REM (unlocking interior, staying connected) or 100% ADD (outer flange)."""
    import random

    shape = (10, 10, 4)
    dens = np.zeros(shape, dtype=np.float32)
    dens[:, 2:8, 1:3] = 1.0  # Connected clamp->load slab with interior y=4..5 and empty outer flanges y=1,8
    bc, forces = _dummy_beam(shape)
    load_cfg = {"x": 9, "y": 5, "z_start": 1, "z_end": 3, "bc_type": "FULL_CLAMP"}
    pa_dummy = np.zeros(shape, dtype=np.float32)

    sed = np.full(shape, 50.0, dtype=np.float32)
    sed[2:7, 4:6, 1:3] = 0.002  # Very low SED interior core
    sed[:, 2, 1:3] = 180.0
    sed[:, 7, 1:3] = 180.0

    rem_acts = _build_sed_or_policy_probe_batch(
        dens,
        bc,
        forces,
        load_cfg,
        pa_dummy,
        sed_map=sed,
        max_k=8,
        surface_only_remove=False,
        pure_probe_mode="sed_core_carve_pure",
        rng=random.Random(7),
    )
    assert rem_acts and all(a[0] == 1 for a in rem_acts)
    assert any(a[2] in (4, 5) for a in rem_acts)
    post = dens.copy()
    for _, ax, ay, az in rem_acts:
        post[ax, ay, az] = 0.0
    assert analyze_structure_islands(post, load_cfg, bc_masks=bc, forces=forces)["is_connected"]

    add_acts = _build_sed_or_policy_probe_batch(
        dens,
        bc,
        forces,
        load_cfg,
        pa_dummy,
        sed_map=sed,
        max_k=8,
        pure_probe_mode="sed_flange_add_pure",
        rng=random.Random(7),
    )
    assert add_acts and all(a[0] == 0 for a in add_acts)
    assert any(a[2] in (1, 8) for a in add_acts)


def test_v44_notebook_is_valid_nbformat4_and_targets_v44_branch():
    """Generated dual-use Kaggle notebook parses cleanly and configures v4.4 self-play + incremental export."""
    nb_path = REPO_ROOT / "notebooks" / "alphabuilder-v4-4-stage-6-full.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_src = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert 'BRANCH = "feat/stage6-v44-gate-a"' in code_src
    assert "--v44-mcts" in code_src
    assert "--export-dir" in code_src
    assert "v43_full_phys_uvit_selfplay_gen8.pt" in code_src


