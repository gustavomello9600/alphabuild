"""Unit tests for Stage 6 v4.5 surgical upgrades (fair STOP cap, pure SED, inner REM, overweight boost)."""

from __future__ import annotations

import random
import numpy as np

from alphabuilder.src.logic.mcts.engine import (
    PHASE1_V45_CONFIG,
    PHASE2_V45_CONFIG,
    run_mcts_search,
)
from alphabuilder.src.logic.mcts.node import MCTSNode, STOP_ACTION, flatten_tree_action, is_stop_action
from alphabuilder.src.logic.selfplay.p2_control import (
    select_v45_pure_probe_mode,
    should_allow_p2_stop,
)


def _dummy_grid(shape=(12, 8, 4)):
    density = np.zeros(shape, dtype=np.float32)
    density[0:8, 2:6, 1:3] = 1.0
    valid_add = np.zeros(shape, dtype=np.float32)
    valid_add[0:8, 1, 1:3] = 1.0
    valid_add[0:8, 6, 1:3] = 1.0
    valid_rem = np.zeros(shape, dtype=np.float32)
    valid_rem[1:7, 2:6, 1:3] = 1.0
    policy_add = np.zeros(shape, dtype=np.float32)
    policy_rem = np.zeros(shape, dtype=np.float32)
    return density, valid_add, valid_rem, policy_add, policy_rem


def test_v45_presets_enforce_fixed_production_rules():
    assert PHASE1_V45_CONFIG.bidirectional_p1 is False
    assert PHASE1_V45_CONFIG.forbid_remove_in_growth is False
    assert PHASE1_V45_CONFIG.surface_only_remove is False

    assert PHASE2_V45_CONFIG.surface_only_remove is False
    assert PHASE2_V45_CONFIG.allow_swap_macro is False
    assert PHASE2_V45_CONFIG.sed_guided_candidates is True
    assert PHASE2_V45_CONFIG.remove_min_vol_frac == 0.0
    assert PHASE2_V45_CONFIG.remove_floor_vol_frac == 0.0
    assert PHASE2_V45_CONFIG.stop_prior_cap == 0.12
    assert PHASE2_V45_CONFIG.overweight_rem_boost is True


def test_stop_prior_cap_prevents_puct_domination():
    _, va, vr, pa, pr = _dummy_grid()
    # Even if op_head outputs 0.95 STOP probability, v4.5 caps STOP prior to <= 0.12
    node_v45 = MCTSNode(prior=1.0)
    node_v45.expand_macro(
        policy_add=pa,
        policy_remove=pr,
        valid_add=va,
        valid_remove=vr,
        action_batch_size=8,
        phase="REFINEMENT",
        op_probs=(0.03, 0.02, 0.95),
        allow_stop=True,
        allow_swap=False,
        stop_prior_cap=0.12,
        overweight_rem_boost=True,
        current_vol_frac=0.165,
    )
    assert STOP_ACTION in node_v45.children
    assert node_v45.children[STOP_ACTION].prior <= 0.1201

    # Legacy default cap (0.45) stays backward compatible
    node_v44 = MCTSNode(prior=1.0)
    node_v44.expand_macro(
        policy_add=pa,
        policy_remove=pr,
        valid_add=va,
        valid_remove=vr,
        action_batch_size=8,
        phase="REFINEMENT",
        op_probs=(0.03, 0.02, 0.95),
        allow_stop=True,
        allow_swap=False,
    )
    assert abs(node_v44.children[STOP_ACTION].prior - 0.45) < 1e-4


def test_overweight_rem_boost_increases_pure_rem_prior_mass_without_swap():
    _, va, vr, pa, pr = _dummy_grid()

    def _rem_prior_sum(cur_v: float, boost: bool) -> float:
        n = MCTSNode(prior=1.0)
        n.expand_macro(
            policy_add=pa,
            policy_remove=pr,
            valid_add=va,
            valid_remove=vr,
            action_batch_size=8,
            phase="REFINEMENT",
            op_probs=(0.80, 0.20, 0.0),
            allow_stop=False,
            allow_swap=False,
            remove_prior_floor=0.30,
            current_vol_frac=cur_v,
            overweight_rem_boost=boost,
        )
        # Verify zero SWAP actions exist (every child is pure ADD or pure REM)
        rem_sum = 0.0
        for act_key, child in n.children.items():
            flat = flatten_tree_action(act_key)
            channels = {a[0] for a in flat}
            assert len(channels) == 1, f"Mixed SWAP action leaked: {channels}"
            if 1 in channels:
                rem_sum += float(child.prior)
        return rem_sum

    low_v_rem = _rem_prior_sum(0.110, True)
    high_v_rem = _rem_prior_sum(0.170, True)
    unboosted_rem = _rem_prior_sum(0.170, False)
    assert high_v_rem > low_v_rem + 0.15
    assert high_v_rem > unboosted_rem + 0.15
    assert high_v_rem >= 0.50


def test_v45_reused_root_respects_stop_prior_cap_and_injects_pure_sed():
    shape = (10, 6, 4)
    density = np.zeros(shape, dtype=np.float32)
    density[0:8, 1:5, 1:3] = 1.0
    bc = (np.zeros(shape, dtype=np.float32),) * 3
    bc[0][0, :, :] = 1.0
    forces = (np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32))
    forces[1][7, 2:4, 1:3] = -1.0
    sed_map = np.ones(shape, dtype=np.float32) * 10.0
    sed_map[2:6, 2:4, 1:3] = 0.01  # low-SED interior core

    def _pred(st):
        return 0.4, np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)

    cfg1 = PHASE2_V45_CONFIG._replace(num_simulations=8, batch_size=1, action_batch_size=4, allow_stop_action=False)
    res1 = run_mcts_search(density, bc, forces, _pred, config=cfg1, root_sed_map=sed_map)
    assert STOP_ACTION not in res1.root.children

    cfg2 = cfg1._replace(allow_stop_action=True)
    res2 = run_mcts_search(
        density,
        bc,
        forces,
        _pred,
        config=cfg2,
        root_node=res1.root,
        root_op_probs=(0.05, 0.05, 0.90),
        root_sed_map=sed_map,
    )
    assert STOP_ACTION in res2.root.children
    assert res2.root.children[STOP_ACTION].prior <= 0.1201
    for act_key in res2.root.children:
        if not is_stop_action(act_key):
            channels = {a[0] for a in flatten_tree_action(act_key)}
            assert len(channels) == 1


def test_should_allow_p2_stop_unified_and_overweight_guard():
    # Blocked before min_stop_steps_after_vol=40
    assert not should_allow_p2_stop(
        phase2_steps_run=45,
        vol_frac=0.125,
        p2_steps_in_band=35,
        p2_no_improve_streak=18,
        min_stop_steps=20,
        min_stop_vol=0.08,
        min_stop_steps_after_vol=40,
        min_stop_no_improve=16,
        overweight_vol_thresh=0.155,
        overweight_no_improve=22,
    )
    # Allowed in healthy volume band once streak >= 16 and steps_in_band >= 40
    assert should_allow_p2_stop(
        phase2_steps_run=55,
        vol_frac=0.125,
        p2_steps_in_band=42,
        p2_no_improve_streak=16,
        min_stop_steps=20,
        min_stop_vol=0.08,
        min_stop_steps_after_vol=40,
        min_stop_no_improve=16,
        overweight_vol_thresh=0.155,
        overweight_no_improve=22,
    )
    # Blocked on overweight beam (V=16.7%) at streak=18 (< 22)
    assert not should_allow_p2_stop(
        phase2_steps_run=56,
        vol_frac=0.167,
        p2_steps_in_band=44,
        p2_no_improve_streak=18,
        min_stop_steps=20,
        min_stop_vol=0.08,
        min_stop_steps_after_vol=40,
        min_stop_no_improve=16,
        overweight_vol_thresh=0.155,
        overweight_no_improve=22,
    )
    # Allowed on overweight beam only after genuine prolonged stagnation (streak >= 22)
    assert should_allow_p2_stop(
        phase2_steps_run=62,
        vol_frac=0.167,
        p2_steps_in_band=48,
        p2_no_improve_streak=22,
        min_stop_steps=20,
        min_stop_vol=0.08,
        min_stop_steps_after_vol=40,
        min_stop_no_improve=16,
        overweight_vol_thresh=0.155,
        overweight_no_improve=22,
    )


def test_select_v45_pure_probe_mode_carve_progression():
    assert select_v45_pure_probe_mode(0.10, compliance=45.0) == "sed_core_carve_pure"
    rng = random.Random(42)
    carve_13 = sum(select_v45_pure_probe_mode(0.135, 300.0, rng) == "sed_core_carve_pure" for _ in range(1000)) / 1000.0
    carve_15 = sum(select_v45_pure_probe_mode(0.152, 300.0, rng) == "sed_core_carve_pure" for _ in range(1000)) / 1000.0
    carve_17 = sum(select_v45_pure_probe_mode(0.170, 300.0, rng) == "sed_core_carve_pure" for _ in range(1000)) / 1000.0
    assert 0.64 <= carve_13 <= 0.76
    assert 0.80 <= carve_15 <= 0.90
    assert 0.88 <= carve_17 <= 0.96
