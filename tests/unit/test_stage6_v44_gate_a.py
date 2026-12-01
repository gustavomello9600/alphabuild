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
from alphabuilder.src.logic.mcts.node import MCTSNode, STOP_ACTION, flatten_tree_action, is_stop_action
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
