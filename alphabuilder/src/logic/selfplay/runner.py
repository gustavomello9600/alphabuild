"""
Self-Play Episode Runner for AlphaBuilder v4.0 / v4.1 (Stage 6).

Implements the complete MCTS-DAG self-play loop with:
- 4-Tier progressive domain/BC/load/keep-out/multi-res scenarios (`scenarios_stage6.py`)
- v4.1 MCTS-DAG upgrades: relative FPU, surface-only removals + BFS articulation safety,
  bidirectional Phase-1 growth + PBRS, composite macro-actions (ADD/REMOVE/SWAP/STOP),
  and real subtree/DAG reuse (`mcts.step(macro_act)`)
- Protected lifecycle: post-connection Grace Period, adaptive trust-region batching
  (16 -> 8 -> 4 -> 2), cycle detection, R_total patience, and best-of-episode targets
- Fast PyAMG FEM (`fast_amg`) + SED_e supervision + counterfactual SED probes (`fem_probes`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import random
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple
import numpy as np
from scipy import ndimage

from ..storage import Phase
from ..mcts.engine import (
    AlphaBuilderMCTS,
    MCTSConfig,
    PHASE1_CONFIG,
    PHASE1_V41_CONFIG,
    PHASE1_V42_CONFIG,
    PHASE1_V43_CONFIG,
    PHASE1_V44_CONFIG,
    PHASE1_V45_CONFIG,
    PHASE2_CONFIG,
    PHASE2_V41_CONFIG,
    PHASE2_V42_CONFIG,
    PHASE2_V43_CONFIG,
    PHASE2_V44_CONFIG,
    PHASE2_V45_CONFIG,
    SearchResult,
    build_state_tensor,
    select_non_cycling_root_action,
    select_pv_branches,
)
from ..mcts.legal_moves import (
    filter_disconnect_safe_batch,
    get_legal_add_moves,
    get_legal_remove_moves,
)
from ..mcts.node import MCTSNode, STOP_ACTION, flatten_tree_action, is_stop_action
from .p2_control import (
    build_euler_bernoulli_blueprint,
    build_scaled_p2_schedule,
    compute_beso_filtered_sed,
    compute_blueprint_growth_fields,
    compute_blueprint_p1_potential,
    compute_bp_closure_status,
    compute_dynamic_branch_policy_bias,
    is_trust_region_accepted,
    measure_blueprint_truss_quality,
    select_sed_probe_mode,
    select_v44_pure_probe_mode,
    select_v45_pure_probe_mode,
    select_v50_rem_batch_sizes,
    should_allow_p2_stop,
    split_blueprint_branches,
)
from ..harvest.generators import (
    generate_bc_masks,
    get_load_region_bounds,
)
from .evaluator import evaluate_main_island
from .reward import (
    DISPLACEMENT_LIMIT_RAW,
    analyze_structure_islands,
    calculate_connectivity_reward,
    calculate_grace_displacement_reward,
    calculate_island_penalty,
    calculate_pbrs_potential,
    calculate_reward,
    check_structure_connectivity,
    compute_geodesic_load_distance,
    compute_geodesic_load_distance_fields,
    get_guidance_alpha,
    get_phase2_terminal_reward,
)
from .scenarios_stage6 import (
    HELD_OUT_CANONICAL_SCENARIOS,
    SelfPlayScenario,
    is_near_canonical_scenario,
    sample_curriculum_scenario,
)
from . import (
    GameInfo,
    backpropagate_value_targets,
    generate_game_id,
    get_last_step,
    load_game,
    load_game_step,
    record_fem_probe,
    record_step,
    save_game,
    update_game_final,
)

if TYPE_CHECKING:
    from ...neural.inference import AlphaBuilderInference


MCTS_CONFIG = MCTSConfig(num_simulations=80)


def sample_selfplay_scenario(
    resolution: Tuple[int, int, int] = (64, 32, 8),
    rng: Optional[random.Random] = None,
    rail_prob: float = 0.45,
    eccentric_z_prob: float = 0.45,
) -> Dict[str, Any]:
    """Sample a Tier-0 cantilever load configuration disjoint from held-out S1-S6."""
    r = rng if rng is not None else random.Random()
    nx, ny, nz = resolution
    x_lo = min(nx - 1, max(nx // 2, 24))
    x_hi = nx - 1
    y_lo = min(ny - 4, 4)
    y_hi = max(y_lo, ny - 5)

    for _ in range(128):
        lx = int(r.randint(x_lo, x_hi))
        ly = int(r.randint(y_lo, y_hi))
        if nz >= 6 and r.random() < eccentric_z_prob:
            z_start = int(r.randint(0, nz - 2))
            z_end = min(nz, z_start + 2)
        else:
            zc = nz // 2
            z_start = max(0, zc - 1)
            z_end = min(nz, zc + 1)
        bc_type = "RAIL_XY" if r.random() < rail_prob else "FULL_CLAMP"
        cfg = {"x": lx, "y": ly, "z_start": z_start, "z_end": z_end, "bc_type": bc_type}
        if resolution != (64, 32, 8) or not is_near_canonical_scenario(cfg, bc_type, tol_xy=1):
            return cfg

    return {"x": min(nx - 1, 48), "y": ny // 2, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"}


@dataclass
class EpisodeConfig:
    """Configuration for a single self-play episode."""

    max_steps: int = 600
    max_phase1_steps: int = 120
    max_phase2_steps: int = 64
    target_volume_fraction: float = 0.15
    resolution: Tuple[int, int, int] = (64, 32, 8)
    bc_type: str = "FULL_CLAMP"
    use_guided_value: bool = True
    generation: int = 1
    guidance_decay_generations: int = 5
    num_simulations_p1: int = 160
    num_simulations_p2: int = 160
    mcts_batch_size: int = 8
    add_root_noise: bool = True
    p1_explore_steps: int = 12
    p1_early_temperature: float = 1.35
    p1_early_dirichlet_frac: float = 0.35
    p1_stagnation_patience: int = 20
    p2_c_puct: float = 1.0
    p2_action_batch_size: int = 16
    p2_action_batch_size_late: int = 8
    p2_batch_schedule: Tuple[int, ...] = (16, 8, 4, 2)
    p2_min_remove_candidates: int = 16
    p2_remove_prior_floor: float = 0.25
    p2_remove_probe_prob: float = 0.50
    p2_remove_probe_min_vol: float = 0.055
    p2_grace_steps: int = 5
    p2_patience: int = 12
    p2_min_stop_steps: int = 6
    p2_max_vol_terminal: float = 0.65
    use_v41_mcts: bool = True
    use_v42_mcts: bool = False
    use_v43_mcts: bool = False
    use_v44_mcts: bool = False
    use_v45_mcts: bool = False
    v50_train_tournament: bool = False  # Training-only BESO-filtered counterfactual tournament (never used in eval)
    v51_bp_p1_guide: bool = False       # Training-only Phase-1 Blueprint growth reference (never used in eval)
    v51_bp_source: str = "neural"       # "neural" | "beso_fast" | "physics" | "neural_or_physics" (training-only)
    v51_bp_policy_beta: float = 3.00
    v51_bp_core_penalty: float = 4.00
    v55_sync_p1_chords: bool = False          # Training-only dual-chord / multi-support lockstep sync in Phase 1 (never used in eval)
    v55_close_truss_tournament: bool = False  # Training-only Phase-2 truss closure + anti-amputation shield + post-closure trim (never used in eval)
    v56_arrival_sync: bool = False            # Training-only Stage 6 v5.6 distance-based arrival gate in P1 + 1-step bridge closure in P2 (never used in eval)
    forbid_p1_remove: bool = False            # Training-only Phase-1 REMOVE mask (prevents early bridge_mbb/corner_l detachment; never used in eval)
    v57_inertia_push_tournament: bool = False # Training-only Stage 6 v5.7 2-step outer-fiber ADD + core REM counterfactual probe (100% BESO-free; never used in eval)
    v58_mbb_tie_tournament: bool = False      # Training-only Stage 6 v5.8-MBB Euler-Bernoulli tied-arch bottom tension-tie closure + P1 tie guidance (100% BESO-free; never used in eval)
    p2_v42_batch_schedule: Tuple[int, ...] = (48, 32, 16, 8, 4)
    p2_v44_batch_schedule: Tuple[int, ...] = (48, 32, 24, 16, 12)
    p2_sed_guided_candidates: bool = False
    p2_expand_target_vol: float = 0.130
    p2_remove_min_vol: float = 0.105
    p2_min_stop_vol: float = 0.100
    p2_min_stop_steps_after_vol: int = 16
    p2_min_stop_no_improve: int = 6
    p2_carve_high_vol: float = 0.150
    p2_trust_drop_tol: float = 0.08
    p2_trust_comp_mult: float = 1.80
    p2_max_consecutive_rejects: int = 3
    use_best_of_episode_targets: bool = True
    fem_backend: Optional[str] = None
    record_displacement_map: bool = False
    record_sed_map: bool = True
    tier_weights: Optional[Tuple[float, float, float, float]] = None
    seed: Optional[int] = None
    verbose: bool = True


@dataclass
class EpisodeState:
    """Mutable state for the current episode."""

    density: np.ndarray
    bc_masks: np.ndarray                 # (3, D, H, W)
    forces: np.ndarray                   # (3, D, H, W)
    load_config: Dict[str, Any]
    current_step: int = 0
    phase: Phase = Phase.GROWTH
    is_connected: bool = False
    game_id: str = ""
    compliance_history: List[float] = field(default_factory=list)
    domain_mask: Optional[np.ndarray] = None  # (D, H, W) optional keep-out mask


def create_empty_state(
    resolution: Tuple[int, int, int],
    load_config: Dict[str, Any],
    bc_type: str = "FULL_CLAMP",
    bc_masks: Optional[np.ndarray] = None,
    forces: Optional[np.ndarray] = None,
    domain_mask: Optional[np.ndarray] = None,
) -> EpisodeState:
    """Create initial empty episode state supporting arbitrary BCs, 3D forces, and keep-out masks."""
    density = np.zeros(resolution, dtype=np.float32)
    resolved_bc = str(load_config.get("bc_type", bc_type)).upper()

    if bc_masks is None:
        mask_x, mask_y, mask_z = generate_bc_masks(resolution, resolved_bc)
        bc_arr = np.stack([mask_x, mask_y, mask_z], axis=0).astype(np.float32)
    else:
        bc_arr = np.asarray(bc_masks, dtype=np.float32)

    if forces is None:
        fx = np.zeros(resolution, dtype=np.float32)
        fy = np.zeros(resolution, dtype=np.float32)
        fz = np.zeros(resolution, dtype=np.float32)
        lx, y_min, y_max, z_min, z_max = get_load_region_bounds(resolution, load_config)
        fy[lx, y_min:y_max, z_min:z_max] = -1.0
        forces_arr = np.stack([fx, fy, fz], axis=0).astype(np.float32)
    else:
        forces_arr = np.asarray(forces, dtype=np.float32)

    cfg_copy = dict(load_config)
    cfg_copy["bc_type"] = resolved_bc

    return EpisodeState(
        density=density,
        bc_masks=bc_arr,
        forces=forces_arr,
        load_config=cfg_copy,
        current_step=0,
        phase=Phase.GROWTH,
        is_connected=False,
        game_id=generate_game_id(),
        domain_mask=np.asarray(domain_mask, dtype=np.float32) if domain_mask is not None else None,
    )


def check_phase_transition(state: EpisodeState) -> bool:
    """Check if structure connects support to all load patches."""
    connected_to_support, reached_load = check_structure_connectivity(
        state.density,
        state.load_config,
        threshold=0.5,
        bc_masks=(state.bc_masks[0], state.bc_masks[1], state.bc_masks[2]),
        forces=(state.forces[0], state.forces[1], state.forces[2]),
    )
    return connected_to_support and reached_load


def _raw_predict_with_optional_op(
    model_or_fn: Any,
    state_tensor: np.ndarray,
    domain_mask: Optional[np.ndarray],
) -> Tuple[float, np.ndarray, np.ndarray, Optional[Tuple[float, float, float]]]:
    """Query raw network prediction along with optional `op_probs` when `predict_with_aux` exists."""
    op_probs: Optional[Tuple[float, float, float]] = None
    if hasattr(model_or_fn, "predict_with_aux"):
        try:
            v, pa, pr, aux = model_or_fn.predict_with_aux(state_tensor, compute_sed=False, domain_mask=domain_mask)
            raw_op = aux.get("op_probs") if isinstance(aux, dict) else None
            if raw_op is not None and len(raw_op) == 3:
                op_probs = (float(raw_op[0]), float(raw_op[1]), float(raw_op[2]))
            return float(v), pa, pr, op_probs
        except TypeError:
            pass

    pred_fn = model_or_fn.predict if hasattr(model_or_fn, "predict") else model_or_fn
    try:
        v, pa, pr = pred_fn(state_tensor, domain_mask=domain_mask)
    except TypeError:
        v, pa, pr = pred_fn(state_tensor)
    return float(v), pa, pr, None


def execute_mcts_step(
    state: EpisodeState,
    mcts: AlphaBuilderMCTS,
    raw_predict_fn: Optional[Callable[..., Tuple[float, np.ndarray, np.ndarray]]] = None,
    stop_value: Optional[float] = None,
    raw_model: Optional[Any] = None,
    root_policy_override: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    root_op_probs_override: Optional[Tuple[float, float, float]] = None,
    root_sed_map: Optional[np.ndarray] = None,
    compliance_saturated: bool = False,
) -> Tuple[SearchResult, float, np.ndarray, np.ndarray]:
    """Run MCTS search and also capture raw unshaped network prediction at root."""
    bc_tuple = (state.bc_masks[0], state.bc_masks[1], state.bc_masks[2])
    force_tuple = (state.forces[0], state.forces[1], state.forces[2])
    state_tensor = build_state_tensor(state.density, bc_tuple, force_tuple)

    if raw_model is not None:
        value, policy_add, policy_remove, op_probs = _raw_predict_with_optional_op(
            raw_model, state_tensor, state.domain_mask
        )
    elif raw_predict_fn is not None:
        value, policy_add, policy_remove, op_probs = _raw_predict_with_optional_op(
            raw_predict_fn, state_tensor, state.domain_mask
        )
    else:
        value, policy_add, policy_remove = mcts.predict_fn(state_tensor)
        op_probs = None

    if root_op_probs_override is not None:
        op_probs = root_op_probs_override

    result = mcts.search(
        density=state.density,
        bc_masks=bc_tuple,
        forces=force_tuple,
        domain_mask=state.domain_mask,
        stop_value=stop_value,
        root_op_probs=op_probs,
        root_policy_override=root_policy_override,
        root_sed_map=root_sed_map,
        compliance_saturated=compliance_saturated,
    )
    return result, float(value), policy_add, policy_remove


def apply_micro_batch(
    state: EpisodeState,
    actions: List[Tuple[int, int, int, int]],
) -> None:
    """Apply micro-batch of unitary voxel edits in place."""
    for channel, x, y, z in actions:
        state.density[x, y, z] = 1.0 if channel == 0 else 0.0


def _build_p2_batch_schedule(early_k: int, late_k: int, custom_sched: Tuple[int, ...]) -> List[int]:
    """Build monotonic coarse-to-fine batch schedule compatible with both full grids and unit tests."""
    if early_k == 16 and late_k == 8 and custom_sched:
        return [int(v) for v in custom_sched if v >= 1]
    cands = [int(early_k), max(2, int(early_k) // 2), int(late_k), max(2, int(late_k) // 2)]
    out: List[int] = []
    for c in cands:
        if c >= 1 and (not out or c < out[-1]):
            out.append(c)
    return out or [max(1, int(late_k))]


def _build_sed_or_policy_probe_batch(
    density: np.ndarray,
    bc_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    force_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    load_config: Dict[str, Any],
    policy_remove: np.ndarray,
    sed_map: Optional[np.ndarray] = None,
    domain_mask: Optional[np.ndarray] = None,
    max_k: int = 12,
    min_vol_frac: float = 0.015,
    bidirectional_expand: bool = False,
    remove_min_vol: float = 0.105,
    expand_target_vol: float = 0.130,
    carve_high_vol: float = 0.165,
    surface_only_remove: bool = True,
    pure_probe_mode: Optional[str] = None,
    rng: Optional[random.Random] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    Build a counterfactual Phase-2 batch that:
    - Under `pure_probe_mode` (`sed_core_carve_pure` / `sed_flange_add_pure` for v4.4):
      returns 100% pure REM (with interior unlocked) or 100% pure ADD (outer flanges), zero SWAP.
    - With `sed_map` and `bidirectional_expand=True`: adapts cleanly across pure expansion
      (`sed_expand_topk`), asymmetric growth-swap (`sed_grow_swap_topk`), iso-volume hybrid
      (`sed_hybrid_topk`), and high-volume hollowing (`sed_carve_topk`).
    - With `sed_map` (legacy): removes lowest-SED surface voxels (keeping connectivity)
      AND adds highest-neighbor-SED legal boundary voxels.
    - Without `sed_map`: removes top policy_remove legal surface voxels safely keeping connectivity.
    """
    if pure_probe_mode == "sed_core_carve_pure" and sed_map is not None:
        valid_rem = get_legal_remove_moves(
            density, threshold=0.5, bc_masks=bc_tuple, forces=force_tuple, surface_only=False
        )
        rem_coords = np.argwhere(valid_rem > 0)
        if rem_coords.size == 0:
            return []
        sed_r = np.maximum(
            np.asarray(sed_map, dtype=np.float64)[rem_coords[:, 0], rem_coords[:, 1], rem_coords[:, 2]],
            0.0,
        )
        pos_sed = sed_r[sed_r > 0.0]
        med_sed = float(np.median(pos_sed)) if pos_sed.size > 0 else 1.0
        use_core_bias = (rng.random() < 0.5) if rng is not None else True
        if use_core_bias:
            ny = density.shape[1]
            y_mid = float(ny - 1) * 0.5
            ys_r = rem_coords[:, 1].astype(np.float64)
            score_r = -1.5 * np.log1p(sed_r / max(med_sed, 1e-12)) + 0.6 * (
                1.0 - np.abs(ys_r - y_mid) / max(1.0, y_mid)
            )
            order = np.argsort(score_r)[::-1]
        else:
            order = np.argsort(sed_r)

        cur_solid = int((density > 0.5).sum())
        max_rem = max(0, cur_solid - int(np.ceil(min_vol_frac * float(density.size))))
        take = min(int(max_k), len(order), max_rem)
        if take <= 0:
            return []
        raw_acts = [(1, int(rem_coords[i, 0]), int(rem_coords[i, 1]), int(rem_coords[i, 2])) for i in order[:take]]
        base_isl = analyze_structure_islands(density, load_config, bc_masks=bc_tuple, forces=force_tuple)
        max_allowed_islands = max(1, int(base_isl["n_islands"]))
        cand = density.copy()
        for _, ax, ay, az in raw_acts:
            cand[ax, ay, az] = 0.0
        post_isl = analyze_structure_islands(cand, load_config, bc_masks=bc_tuple, forces=force_tuple)
        if post_isl["is_connected"] and int(post_isl["n_islands"]) <= max_allowed_islands:
            return raw_acts
        pool_k = min(len(order), max(take * 3, 48), max_rem)
        pool_acts = [(1, int(rem_coords[i, 0]), int(rem_coords[i, 1]), int(rem_coords[i, 2])) for i in order[:pool_k]]
        safe_acts = filter_disconnect_safe_batch(
            density, pool_acts, load_config, bc_masks=bc_tuple, forces=force_tuple
        )
        return safe_acts[: int(max_k)]

    if pure_probe_mode == "sed_flange_add_pure" and sed_map is not None:
        valid_add = get_legal_add_moves(
            density, threshold=0.5, bc_masks=bc_tuple, domain_mask=domain_mask
        )
        add_coords = np.argwhere(valid_add > 0)
        if add_coords.size == 0:
            return []
        sed_nbr = ndimage.maximum_filter(np.maximum(np.asarray(sed_map, dtype=np.float64), 0.0), size=3)
        add_scores = sed_nbr[add_coords[:, 0], add_coords[:, 1], add_coords[:, 2]]
        pos_a = add_scores[add_scores > 0.0]
        med_sed = float(np.median(pos_a)) if pos_a.size > 0 else 1.0
        use_flange_bias = (rng.random() < 0.5) if rng is not None else True
        if use_flange_bias:
            ny = density.shape[1]
            y_mid = float(ny - 1) * 0.5
            ys_a = add_coords[:, 1].astype(np.float64)
            score_a = np.log1p(add_scores / max(med_sed, 1e-12)) + 0.8 * np.abs(ys_a - y_mid) / max(1.0, y_mid)
            add_order = np.argsort(score_a)[::-1]
        else:
            add_order = np.argsort(add_scores)[::-1]
        return [
            (0, int(add_coords[idx, 0]), int(add_coords[idx, 1]), int(add_coords[idx, 2]))
            for idx in add_order[: int(max_k)]
        ]

    chosen: List[Tuple[int, int, int, int]] = []

    if sed_map is not None:
        if bidirectional_expand:
            cur_vol = float(np.mean(density > 0.5))
            _, rem_frac = select_sed_probe_mode(
                cur_vol,
                remove_min_vol=remove_min_vol,
                expand_target_vol=expand_target_vol,
                carve_high_vol=carve_high_vol,
            )
            n_rem_target = 0 if rem_frac <= 0.0 else max(1, int(round(max_k * rem_frac)))
        else:
            n_rem_target = max(1, max_k // 2)
    else:
        n_rem_target = max_k

    if n_rem_target > 0:
        base_isl = analyze_structure_islands(
            density, load_config, bc_masks=bc_tuple, forces=force_tuple
        )
        max_allowed_islands = max(1, int(base_isl["n_islands"]))
        cand_density = density.copy()

        valid_rem = get_legal_remove_moves(
            density, threshold=0.5, bc_masks=bc_tuple, forces=force_tuple, surface_only=surface_only_remove
        )
        rem_coords = np.argwhere(valid_rem > 0)

        if rem_coords.size > 0:
            if sed_map is not None:
                rem_scores = sed_map[rem_coords[:, 0], rem_coords[:, 1], rem_coords[:, 2]]
                order = np.argsort(rem_scores)
            else:
                rem_scores = policy_remove[rem_coords[:, 0], rem_coords[:, 1], rem_coords[:, 2]]
                order = np.argsort(rem_scores)[::-1]

            limit = min(len(order), max(n_rem_target * 5, 40))
            for idx in order[:limit]:
                if len(chosen) >= n_rem_target:
                    break
                x, y, z = int(rem_coords[idx, 0]), int(rem_coords[idx, 1]), int(rem_coords[idx, 2])
                cand_density[x, y, z] = 0.0
                if float(np.mean(cand_density > 0.5)) < min_vol_frac:
                    cand_density[x, y, z] = 1.0
                    continue
                post_isl = analyze_structure_islands(
                    cand_density, load_config, bc_masks=bc_tuple, forces=force_tuple
                )
                if post_isl["is_connected"] and int(post_isl["n_islands"]) <= max_allowed_islands:
                    chosen.append((1, x, y, z))
                else:
                    cand_density[x, y, z] = 1.0

    if sed_map is not None and len(chosen) < max_k:
        n_add_needed = max_k - len(chosen)
        valid_add = get_legal_add_moves(
            density, threshold=0.5, bc_masks=bc_tuple, domain_mask=domain_mask
        )
        add_coords = np.argwhere(valid_add > 0)
        if add_coords.size > 0:
            sed_nbr = ndimage.maximum_filter(sed_map, size=3)
            add_scores = sed_nbr[add_coords[:, 0], add_coords[:, 1], add_coords[:, 2]]
            add_order = np.argsort(add_scores)[::-1]
            for idx in add_order[:n_add_needed]:
                x, y, z = int(add_coords[idx, 0]), int(add_coords[idx, 1]), int(add_coords[idx, 2])
                chosen.append((0, x, y, z))

    return chosen


def _build_beso_filtered_rem_batch(
    density: np.ndarray,
    bc_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    force_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    load_config: Dict[str, Any],
    sed_map: np.ndarray,
    k_target: int,
    min_vol_frac: float = 0.06,
    prefer_thick_interior: bool = False,
    sigma: float = 1.15,
    protect_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    Training-only pure REM batch guided by solid-normalized 3D Gaussian-filtered SED
    (BESO 3D spatial sensitivity filter) with unlocked interior and zero-new-islands safety.
    Optional `protect_mask` (Stage 6 v5.5) shields an unclosed 2nd chord / 2nd support
    along `bp_target` from premature `SED=0` amputation during early Phase 2 closure.
    """
    valid_rem = get_legal_remove_moves(
        density, threshold=0.5, bc_masks=bc_tuple, forces=force_tuple, surface_only=False
    )
    if protect_mask is not None:
        unprotected = (valid_rem > 0) & (~(np.asarray(protect_mask) > 0.5))
        rem_coords = np.argwhere(unprotected)
    else:
        rem_coords = np.argwhere(valid_rem > 0)
    if rem_coords.size == 0:
        return []

    cur_solid = int((density > 0.5).sum())
    max_rem = max(0, cur_solid - int(np.ceil(min_vol_frac * float(density.size))))
    take = min(int(k_target), len(rem_coords), max_rem)
    if take <= 0:
        return []

    filt_sed = compute_beso_filtered_sed(density, sed_map, sigma=sigma)
    scores = filt_sed[rem_coords[:, 0], rem_coords[:, 1], rem_coords[:, 2]].astype(np.float64)

    if prefer_thick_interior:
        solid = (density > 0.5).astype(np.float64)
        nbr26 = ndimage.convolve(solid, np.ones((3, 3, 3), dtype=np.float64), mode="constant", cval=0.0) - solid
        nbr_vals = nbr26[rem_coords[:, 0], rem_coords[:, 1], rem_coords[:, 2]]
        thick_mask = nbr_vals >= 15.0
        if int(thick_mask.sum()) >= take:
            scores = np.where(thick_mask, scores, scores + 1e12)

    order = np.argsort(scores)
    raw_acts = [(1, int(rem_coords[i, 0]), int(rem_coords[i, 1]), int(rem_coords[i, 2])) for i in order[:take]]

    base_isl = analyze_structure_islands(density, load_config, bc_masks=bc_tuple, forces=force_tuple)
    max_allowed_islands = max(1, int(base_isl["n_islands"]))
    cand = density.copy()
    for _, ax, ay, az in raw_acts:
        cand[ax, ay, az] = 0.0
    post_isl = analyze_structure_islands(cand, load_config, bc_masks=bc_tuple, forces=force_tuple)
    if post_isl["is_connected"] and int(post_isl["n_islands"]) <= max_allowed_islands:
        return raw_acts

    pool_k = min(len(order), max(take * 3, 48), max_rem)
    pool_acts = [(1, int(rem_coords[i, 0]), int(rem_coords[i, 1]), int(rem_coords[i, 2])) for i in order[:pool_k]]
    safe_acts = filter_disconnect_safe_batch(
        density, pool_acts, load_config, bc_masks=bc_tuple, forces=force_tuple
    )
    return safe_acts[:take]


def _build_beso_filtered_add_batch(
    density: np.ndarray,
    bc_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    sed_map: np.ndarray,
    k_target: int,
    domain_mask: Optional[np.ndarray] = None,
    sigma: float = 1.15,
) -> List[Tuple[int, int, int, int]]:
    """Training-only pure ADD batch on legal boundary voxels with peak neighbor filtered SED."""
    valid_add = get_legal_add_moves(
        density, threshold=0.5, bc_masks=bc_tuple, domain_mask=domain_mask
    )
    add_coords = np.argwhere(valid_add > 0)
    if add_coords.size == 0 or k_target <= 0:
        return []
    filt_sed = compute_beso_filtered_sed(density, sed_map, sigma=sigma)
    sed_nbr = ndimage.maximum_filter(filt_sed, size=3)
    add_scores = sed_nbr[add_coords[:, 0], add_coords[:, 1], add_coords[:, 2]]
    add_order = np.argsort(add_scores)[::-1]
    return [
        (0, int(add_coords[idx, 0]), int(add_coords[idx, 1]), int(add_coords[idx, 2]))
        for idx in add_order[: int(k_target)]
    ]


def _apply_actions_to_density(
    density: np.ndarray,
    actions: Sequence[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Return a copy of `density` ndarray with `(ch, x, y, z)` micro-batch applied."""
    out = np.asarray(density, dtype=np.float32).copy()
    for ch, ax, ay, az in actions:
        out[int(ax), int(ay), int(az)] = 1.0 if int(ch) == 0 else 0.0
    return out


def _build_v57_outer_fiber_add_batch(
    density: np.ndarray,
    bc_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    sed_map: np.ndarray,
    k_target: int,
    domain_mask: Optional[np.ndarray] = None,
    sigma: float = 1.15,
) -> List[Tuple[int, int, int, int]]:
    """
    Training-only Stage 6 v5.7 outer-fiber ADD candidate biased by transverse lever arm
    `|y - y_mid| / (ny/2)` times filtered FEM SED (100% BESO-free). Used in 2-step
    counterfactual inertia-push probing to escape heavy low-hollow local minima (e.g. S2).
    """
    valid_add = get_legal_add_moves(
        density, threshold=0.5, bc_masks=bc_tuple, domain_mask=domain_mask
    )
    add_coords = np.argwhere(valid_add > 0)
    if add_coords.size == 0 or k_target <= 0:
        return []
    ny = int(density.shape[1])
    y_mid = 0.5 * float(ny - 1)
    filt_sed = compute_beso_filtered_sed(density, sed_map, sigma=sigma)
    sed_nbr = ndimage.maximum_filter(filt_sed, size=3)
    base_scores = sed_nbr[add_coords[:, 0], add_coords[:, 1], add_coords[:, 2]].astype(np.float64)
    lever = np.abs(add_coords[:, 1].astype(np.float64) - y_mid) / max(1.0, 0.5 * float(ny))
    scores = base_scores * (1.0 + 1.5 * lever * lever)
    add_order = np.argsort(scores)[::-1]
    return [
        (0, int(add_coords[idx, 0]), int(add_coords[idx, 1]), int(add_coords[idx, 2]))
        for idx in add_order[: int(k_target)]
    ]


def _build_v58_mbb_tie_add_batch(
    density: np.ndarray,
    bc_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    bp_target: np.ndarray,
    bp_core_void: Optional[np.ndarray],
    k_target: int,
    domain_mask: Optional[np.ndarray] = None,
) -> Tuple[bool, List[Tuple[int, int, int, int]]]:
    """
    Training-only Stage 6 v5.8-MBB helper (100% BESO-free, pure Euler-Bernoulli statics):
    For a top-deck two-support bridge (`BRIDGE_MBB`), detect whether the bottom tension-tie
    chord connecting the left pin and right roller along `y <= 5` is still open across the
    span; if so, trace a 6-connected shortest path through empty `bp_target` tie corridor
    voxels bridging the left and right lower fronts in ONE FEM-verified counterfactual step.

    Returns `(tie_is_open, add_actions)`.
    """
    nx, ny, nz = density.shape
    solid = density > 0.5
    sup_any = (bc_tuple[0] > 0.5) | (bc_tuple[1] > 0.5) | (bc_tuple[2] > 0.5)
    sup_lbl, n_sup = ndimage.label(sup_any, structure=np.ones((3, 3, 3), dtype=int))
    if n_sup < 2 or nx < 16 or ny < 12:
        return False, []

    tie_y_max = min(ny - 1, max(5, ny // 5))
    x_lo = max(2, nx // 12)
    x_hi = min(nx - 2, nx - x_lo)
    # Check if there is a continuous bottom tension-tie strip across x in [x_lo, x_hi)
    low_band_occ = np.any(solid[x_lo:x_hi, 0 : tie_y_max + 1, :], axis=(1, 2))
    if bool(np.all(low_band_occ)):
        return False, []

    if k_target <= 0:
        return True, []

    # Build lower tie corridor from physics blueprint (fallback to clean bottom band y in [0..3])
    corridor = (np.asarray(bp_target) > 0.15) & (np.arange(ny)[None, :, None] <= tie_y_max)
    if bp_core_void is not None:
        corridor = corridor & (~(np.asarray(bp_core_void) > 0.5))
    if domain_mask is not None:
        corridor = corridor & (np.asarray(domain_mask) > 0.5)
    if int(corridor.sum()) < max(8, (x_hi - x_lo) // 2):
        z_mid = nz // 2
        z0, z1 = max(0, z_mid - 1), min(nz, z_mid + 1)
        corridor = np.zeros_like(solid, dtype=bool)
        corridor[:, 0:3, z0:z1] = True
        if domain_mask is not None:
            corridor = corridor & (np.asarray(domain_mask) > 0.5)

    # Identify solid voxels anchored to left half vs right half in the lower tie zone
    mid_x = nx // 2
    left_low = solid & (np.arange(nx)[:, None, None] < mid_x) & (np.arange(ny)[None, :, None] <= tie_y_max + 1)
    right_low = solid & (np.arange(nx)[:, None, None] >= mid_x) & (np.arange(ny)[None, :, None] <= tie_y_max + 1)
    if not np.any(left_low):
        left_low = sup_any & (np.arange(nx)[:, None, None] < mid_x)
    if not np.any(right_low):
        right_low = sup_any & (np.arange(nx)[:, None, None] >= mid_x)
    if not (np.any(left_low) and np.any(right_low)):
        return True, []

    from collections import deque

    nbrs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    s6 = ndimage.generate_binary_structure(3, 1)
    empty_pass = corridor & (~solid)
    left_dil = ndimage.binary_dilation(left_low, structure=s6)
    right_dil = ndimage.binary_dilation(right_low, structure=s6)
    starts = np.argwhere(empty_pass & left_dil)
    if starts.size == 0:
        # Relax slightly to full y<=tie_y_max band so BFS always finds a legal 6-connected tie path
        z_mid = nz // 2
        z0, z1 = max(0, z_mid - 1), min(nz, z_mid + 2)
        fallback_corr = np.zeros_like(solid, dtype=bool)
        fallback_corr[:, 0 : min(4, ny), z0:z1] = True
        if domain_mask is not None:
            fallback_corr = fallback_corr & (np.asarray(domain_mask) > 0.5)
        empty_pass = (corridor | fallback_corr) & (~solid)
        starts = np.argwhere(empty_pass & left_dil)
    if starts.size == 0:
        return True, []

    visited = np.zeros_like(solid, dtype=bool)
    parent: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]] = {}
    q: deque[Tuple[int, int, int]] = deque()
    for sx, sy, sz in starts:
        pt = (int(sx), int(sy), int(sz))
        visited[pt] = True
        parent[pt] = None
        q.append(pt)

    hit: Optional[Tuple[int, int, int]] = None
    while q and hit is None:
        cx, cy, cz = q.popleft()
        if right_dil[cx, cy, cz]:
            hit = (cx, cy, cz)
            break
        for dx, dy, dz in nbrs:
            xx, yy, zz = cx + dx, cy + dy, cz + dz
            if 0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz and empty_pass[xx, yy, zz] and not visited[xx, yy, zz]:
                visited[xx, yy, zz] = True
                parent[(xx, yy, zz)] = (cx, cy, cz)
                q.append((xx, yy, zz))

    if hit is None:
        return True, []

    path_vox: List[Tuple[int, int, int]] = []
    cur_p: Optional[Tuple[int, int, int]] = hit
    while cur_p is not None:
        path_vox.append(cur_p)
        cur_p = parent.get(cur_p)
    path_vox.reverse()

    # Allow closing the full 1-voxel-thick bottom tie across the span in a single FEM step (cap 64)
    k_budget = min(64, max(int(k_target), len(path_vox)))
    chosen: List[Tuple[int, int, int]] = list(path_vox[:k_budget])
    chosen_set = set(chosen)
    if len(chosen) < k_budget:
        bp_f = np.asarray(bp_target, dtype=np.float64)
        thick_cands: List[Tuple[float, Tuple[int, int, int]]] = []
        for px, py, pz in list(chosen):
            for dx, dy, dz in nbrs:
                xx, yy, zz = px + dx, py + dy, pz + dz
                if (
                    0 <= xx < nx
                    and 0 <= yy < ny
                    and 0 <= zz < nz
                    and empty_pass[xx, yy, zz]
                    and (xx, yy, zz) not in chosen_set
                ):
                    chosen_set.add((xx, yy, zz))
                    thick_cands.append((float(bp_f[xx, yy, zz]), (xx, yy, zz)))
        thick_cands.sort(key=lambda t: t[0], reverse=True)
        for _, pt in thick_cands[: max(0, k_budget - len(chosen))]:
            chosen.append(pt)
    return True, [(0, x, y, z) for x, y, z in chosen]


def _build_v55_close_truss_add_batch(
    density: np.ndarray,
    bc_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    bp_target: np.ndarray,
    bp_core_void: Optional[np.ndarray],
    sed_map: Optional[np.ndarray],
    k_target: int,
    domain_mask: Optional[np.ndarray] = None,
    bp_branches: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None,
    load_mask: Optional[np.ndarray] = None,
    bridge_mode: bool = False,
) -> List[Tuple[int, int, int, int]]:
    """
    Training-only Stage 6 v5.5/v5.6 pure ADD batch targeting legal voxels inside
    `bp_target` (outside `bp_core_void`) that close a lagging / zero-SED 2nd chord or
    2nd bridge support in Phase 2, curing the "dangling 2nd chord" syndrome via direct
    FEM counterfactual supervision.

    When `bridge_mode=True` (v5.6), traces a shortest 6-connected bridge path from the
    dangling chord frontier straight to the load/connected high-SED body so small gaps
    (3-10 voxels) close in ONE single FEM-verified candidate step instead of stalling under
    1-step trust-region rejection.
    """
    if k_target <= 0:
        return []
    solid = density > 0.5
    valid_add = get_legal_add_moves(
        density, threshold=0.5, bc_masks=bc_tuple, domain_mask=domain_mask
    )
    corridor = np.asarray(bp_target) > 0.15
    if bp_core_void is not None:
        corridor = corridor & (~(np.asarray(bp_core_void) > 0.5))
    if domain_mask is not None:
        corridor = corridor & (np.asarray(domain_mask) > 0.5)

    # v5.6 1-step shortest-path bridge closure from lagging/dangling frontier to load
    if bridge_mode and load_mask is not None and np.any(load_mask):
        from collections import deque

        nx, ny, nz = density.shape
        nbrs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
        # Choose source frontier: prefer solid voxels in the lagging branch (or low-SED dangling tip)
        src_mask = np.zeros_like(solid, dtype=bool)
        if bp_branches is not None and bp_branches[0] is not None and bp_branches[1] is not None:
            br_a, br_b = bp_branches
            d_f = solid.astype(np.float32)
            fa = float(np.sum(d_f * br_a)) / max(float(np.sum(br_a)), 1e-6)
            fb = float(np.sum(d_f * br_b)) / max(float(np.sum(br_b)), 1e-6)
            lag_br = br_b if fa >= fb else br_a
            src_mask = solid & (lag_br > 0.0)
        if not np.any(src_mask) and sed_map is not None:
            pos_s = sed_map[solid & (sed_map > 0.0)]
            low_thr = float(np.percentile(pos_s, 20)) if pos_s.size > 0 else 0.0
            src_mask = solid & corridor & (sed_map <= low_thr)
        if not np.any(src_mask):
            src_mask = solid & corridor

        goal_mask = np.asarray(load_mask, dtype=bool)
        # Also allow connecting directly into solid voxels adjacent to the load (high-SED target)
        goal_dil = ndimage.binary_dilation(goal_mask, structure=ndimage.generate_binary_structure(3, 1))
        goal_targets = goal_mask | (solid & goal_dil & (~src_mask))

        # BFS through empty corridor voxels starting from legal 6-neighbors of src_mask
        empty_pass = corridor & (~solid)
        src_dil = ndimage.binary_dilation(src_mask, structure=ndimage.generate_binary_structure(3, 1))
        starts = np.argwhere(empty_pass & src_dil)
        if starts.size > 0:
            visited = np.zeros_like(solid, dtype=bool)
            parent: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]] = {}
            q: deque[Tuple[int, int, int]] = deque()
            for sx, sy, sz in starts:
                pt = (int(sx), int(sy), int(sz))
                visited[pt] = True
                parent[pt] = None
                q.append(pt)
            hit: Optional[Tuple[int, int, int]] = None
            while q and hit is None:
                cx, cy, cz = q.popleft()
                for dx, dy, dz in nbrs:
                    xx, yy, zz = cx + dx, cy + dy, cz + dz
                    if 0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz:
                        if goal_targets[xx, yy, zz]:
                            hit = (cx, cy, cz)
                            break
                        if empty_pass[xx, yy, zz] and not visited[xx, yy, zz]:
                            visited[xx, yy, zz] = True
                            parent[(xx, yy, zz)] = (cx, cy, cz)
                            q.append((xx, yy, zz))
            if hit is not None:
                path_vox: List[Tuple[int, int, int]] = []
                cur_p: Optional[Tuple[int, int, int]] = hit
                while cur_p is not None:
                    path_vox.append(cur_p)
                    cur_p = parent.get(cur_p)
                path_vox.reverse()  # Starts at legal boundary of src_mask and marches straight to goal
                k_budget = min(24, max(int(k_target), len(path_vox)))
                chosen: List[Tuple[int, int, int]] = list(path_vox[:k_budget])
                chosen_set = set(chosen)
                # Thicken the bridge cleanly by 1 voxel inside corridor up to k_budget so C drops sharply!
                if len(chosen) < k_budget:
                    thick_cands: List[Tuple[float, Tuple[int, int, int]]] = []
                    bp_f = np.asarray(bp_target, dtype=np.float64)
                    for px, py, pz in list(chosen):
                        for dx, dy, dz in nbrs:
                            xx, yy, zz = px + dx, py + dy, pz + dz
                            if (
                                0 <= xx < nx
                                and 0 <= yy < ny
                                and 0 <= zz < nz
                                and empty_pass[xx, yy, zz]
                                and (xx, yy, zz) not in chosen_set
                            ):
                                chosen_set.add((xx, yy, zz))
                                thick_cands.append((float(bp_f[xx, yy, zz]), (xx, yy, zz)))
                    thick_cands.sort(key=lambda t: t[0], reverse=True)
                    for _, pt in thick_cands[: max(0, k_budget - len(chosen))]:
                        chosen.append(pt)
                return [(0, x, y, z) for x, y, z in chosen]

    cand_mask = (valid_add > 0) & corridor
    coords = np.argwhere(cand_mask)
    if coords.size == 0:
        return []

    bp_vals = np.asarray(bp_target, dtype=np.float64)[coords[:, 0], coords[:, 1], coords[:, 2]]
    if sed_map is not None:
        sed_nbr = ndimage.maximum_filter(np.maximum(np.asarray(sed_map, dtype=np.float64), 0.0), size=3)
        pos = sed_nbr[sed_nbr > 0.0]
        scale_s = float(np.percentile(pos, 75)) if pos.size > 0 else 1.0
        sed_norm = sed_nbr[coords[:, 0], coords[:, 1], coords[:, 2]] / max(scale_s, 1e-8)
        # Prioritize low-SED dangling chord boundary voxels so they close to the load/2nd support
        scores = bp_vals * (1.0 + 2.0 / (1.0 + sed_norm))
    else:
        scores = bp_vals.copy()

    if bp_branches is not None and bp_branches[0] is not None and bp_branches[1] is not None:
        br_a, br_b = bp_branches
        d_f = solid.astype(np.float32)
        fa = float(np.sum(d_f * br_a)) / max(float(np.sum(br_a)), 1e-6)
        fb = float(np.sum(d_f * br_b)) / max(float(np.sum(br_b)), 1e-6)
        if abs(fa - fb) > 0.04:
            lag = br_b if fa > fb else br_a
            in_lag = lag[coords[:, 0], coords[:, 1], coords[:, 2]] > 0.0
            scores = np.where(in_lag, scores * 1.60, scores)

    order = np.argsort(scores)[::-1]
    return [
        (0, int(coords[idx, 0]), int(coords[idx, 1]), int(coords[idx, 2]))
        for idx in order[: int(k_target)]
    ]


def _replace_winning_tournament_visits(
    result: SearchResult,
    winning_actions: List[Tuple[int, int, int, int]],
    winning_reward: float,
    keep_mcts_ratio: float = 0.15,
) -> List[Tuple[Tuple[int, int, int, int], int, float]]:
    """
    Assign clean `(1 - keep_mcts_ratio)` posterior visit mass to a FEM-verified winning
    tournament batch while damping losing MCTS visits to `keep_mcts_ratio` (preventing
    the 50/50 ADD/REM op_target dilution observed under additive visit injection).
    """
    n_win = max(1, len(winning_actions))
    keep = float(min(max(keep_mcts_ratio, 0.0), 0.5))
    old_dist = dict(result.visit_distribution) if result.visit_distribution else {}
    old_total = float(sum(v for v in old_dist.values() if v > 0))
    target_total = max(200.0, old_total, float(n_win * 20))
    new_dist: Dict[Tuple[int, int, int, int], float] = {}

    if old_total > 0.0 and keep > 0.0:
        scale_old = (keep * target_total) / old_total
        for act, v in old_dist.items():
            if v > 0:
                new_dist[act] = float(v) * scale_old

    win_total = (1.0 - keep) * target_total
    weights = [float(n_win - idx) + 0.5 * float(n_win) for idx in range(n_win)]
    w_sum = max(1e-8, sum(weights))
    action_stats: List[Tuple[Tuple[int, int, int, int], int, float]] = []
    for act, w in zip(winning_actions, weights):
        add_mass = win_total * (w / w_sum)
        new_dist[act] = new_dist.get(act, 0.0) + add_mass
        action_stats.append((act, max(1, int(round(new_dist[act]))), float(winning_reward)))

    if result.visit_distribution is not None:
        result.visit_distribution.clear()
        result.visit_distribution.update(new_dist)
    return action_stats


def _inject_winning_probe_visits(
    result: SearchResult,
    probe_actions: List[Tuple[int, int, int, int]],
    probe_reward: float,
) -> List[Tuple[Tuple[int, int, int, int], int, float]]:
    """Record counterfactual winning actions into root visit counts for policy distillation."""
    root = getattr(result, "root", None)
    existing_total = sum(int(c.visit_count) for c in root.children.values()) if (root and root.children) else 0
    per_action_base = max(12, existing_total // max(len(probe_actions), 1))
    action_stats: List[Tuple[Tuple[int, int, int, int], int, float]] = []

    if root is not None:
        macro_key = tuple(sorted(probe_actions))
        child_macro = root.children.get(macro_key)
        if child_macro is not None:
            child_macro.visit_count += per_action_base * max(1, len(probe_actions))
            child_macro.value_sum += float(per_action_base * max(1, len(probe_actions))) * float(probe_reward)
            child_macro.max_value = max(child_macro.max_value, float(probe_reward))

    for rank_idx, act in enumerate(probe_actions):
        boost = per_action_base + (len(probe_actions) - rank_idx)
        if result.visit_distribution is not None:
            result.visit_distribution[act] = int(result.visit_distribution.get(act, 0)) + boost
        if root is not None and len(root.children) > 0:
            sample_key = next(iter(root.children.keys()))
            is_single_tree = isinstance(sample_key, tuple) and len(sample_key) == 4 and isinstance(sample_key[0], int)
            if is_single_tree:
                child = root.children.get(act)
                if child is None:
                    child = MCTSNode(prior=1.0 / max(len(probe_actions), 1), action_to_parent=act, parent=root)
                    root.children[act] = child
                child.visit_count += boost
                child.value_sum += float(boost) * float(probe_reward)
                child.max_value = max(child.max_value, float(probe_reward))
                v_count = int(child.visit_count)
            else:
                v_count = int(result.visit_distribution[act]) if result.visit_distribution else boost
        else:
            v_count = int(result.visit_distribution[act]) if result.visit_distribution else boost
        action_stats.append((act, v_count, float(probe_reward)))

    return action_stats


def _density_hash(density: np.ndarray) -> str:
    return hashlib.md5((density > 0.5).astype(np.uint8).tobytes()).hexdigest()


def _run_episode_loop(
    state: EpisodeState,
    model: AlphaBuilderInference,
    db_path: Path,
    config: EpisodeConfig,
    tier: int = 0,
    family: str = "cantilever",
) -> Tuple[str, float, int, Dict[str, Any]]:
    """Unified execution loop shared cleanly by run_episode and resume_episode."""
    load_config = state.load_config
    bc_type = str(load_config.get("bc_type", config.bc_type)).upper()
    rng = random.Random(config.seed) if config.seed is not None else random.Random()
    bc_masks_arg = state.bc_masks
    forces_arg = state.forces

    alpha_guide = (
        get_guidance_alpha(
            generation=config.generation,
            decay_generations=config.guidance_decay_generations,
        )
        if config.use_guided_value
        else 0.0
    )

    use_v45 = bool(config.use_v45_mcts)
    use_v44 = bool(config.use_v44_mcts or use_v45)
    use_v43 = bool(config.use_v43_mcts and not use_v44)
    use_v43_or_v44 = bool(use_v43 or use_v44)
    use_v42 = bool(config.use_v42_mcts or use_v43_or_v44)
    use_v41_or_v42 = bool(config.use_v41_mcts or use_v42)
    if use_v45:
        p1_template = PHASE1_V45_CONFIG
        p2_template = PHASE2_V45_CONFIG
    elif use_v44:
        p1_template = PHASE1_V44_CONFIG
        p2_template = PHASE2_V44_CONFIG._replace(
            allow_swap_macro=False,
            sed_guided_candidates=bool(config.p2_sed_guided_candidates),
        )
    elif use_v43:
        p1_template = PHASE1_V43_CONFIG
        p2_template = PHASE2_V43_CONFIG
    elif use_v42:
        p1_template = PHASE1_V42_CONFIG
        p2_template = PHASE2_V42_CONFIG
    elif config.use_v41_mcts:
        p1_template = PHASE1_V41_CONFIG
        p2_template = PHASE2_V41_CONFIG
    else:
        p1_template = PHASE1_CONFIG
        p2_template = PHASE2_CONFIG
    eff_expand_target = 0.0 if use_v44 else (0.125 if use_v43 else float(config.p2_expand_target_vol))
    eff_carve_high = float(config.p2_carve_high_vol) if use_v43_or_v44 else 0.165
    eff_p2_patience = max(int(config.p2_patience), 28) if use_v45 else (max(int(config.p2_patience), 24) if use_v44 else (max(int(config.p2_patience), 16) if use_v43 else int(config.p2_patience)))
    eff_p1_patience = max(int(config.p1_stagnation_patience), 25) if use_v43_or_v44 else int(config.p1_stagnation_patience)
    eff_min_stop_steps = 20 if use_v45 else (16 if use_v44 else int(config.p2_min_stop_steps))
    eff_min_stop_vol = 0.080 if use_v44 else float(config.p2_min_stop_vol)
    eff_min_stop_steps_after_vol = 40 if use_v45 else (24 if use_v44 else int(config.p2_min_stop_steps_after_vol))
    eff_min_stop_no_improve = 16 if use_v45 else (10 if use_v44 else int(config.p2_min_stop_no_improve))
    eff_stop_overweight_vol: Optional[float] = 0.155 if use_v45 else None
    eff_stop_overweight_no_improve = 22
    bidirectional_p1 = bool(p1_template.bidirectional_p1)
    geodesic_fields = compute_geodesic_load_distance_fields(
        state.density.shape,
        (state.forces[0], state.forces[1], state.forces[2]),
        domain_mask=state.domain_mask,
    )
    geodesic_dist = geodesic_fields[0] if geodesic_fields else None
    current_phi_root = [0.0]

    # Training-only Step-0 Blueprint reference for Phase-1 wide-chord growth (never used in eval)
    bp_p1_valid = False
    bp_p1_target: Optional[np.ndarray] = None
    bp_p1_core_void: Optional[np.ndarray] = None
    bp_p1_bias_base: Optional[np.ndarray] = None
    bp_p1_branches: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None
    bp_p1_source_used = "none"
    bp_p1_stats: Dict[str, Any] = {"bp_valid": False, "bp_vol": 0.0, "bp_core_voxels": 0}
    if config.v51_bp_p1_guide and state.phase == Phase.GROWTH:
        bp_prob0: Optional[np.ndarray] = None
        src_mode = str(config.v51_bp_source)
        bc_t_bp = (state.bc_masks[0], state.bc_masks[1], state.bc_masks[2])
        f_t_bp = (state.forces[0], state.forces[1], state.forces[2])
        is_v58_top_mbb = bool(
            config.v58_mbb_tie_tournament
            and bc_type == "BRIDGE_MBB"
            and int(load_config.get("y", 0)) > (state.density.shape[1] // 2)
        )
        if is_v58_top_mbb:
            try:
                bp_prob0 = build_euler_bernoulli_blueprint(
                    bc_t_bp,
                    f_t_bp,
                    load_config,
                    domain_mask=state.domain_mask,
                    bridge_core_repulsion=2.2,
                )
                if bp_prob0 is not None:
                    bp_p1_source_used = "physics_v58_mbb"
            except Exception:
                bp_prob0 = None
        elif src_mode == "beso_fast":
            try:
                from ..benchmarks.beso3d import run_beso3d

                beso_bp = run_beso3d(
                    resolution=state.density.shape,
                    load_config=load_config,
                    bc_type=bc_type,
                    bc_masks=state.bc_masks,
                    forces=state.forces,
                    domain_mask=state.domain_mask,
                    scenario_id=f"bp_{state.game_id[:8]}",
                    v_target_min=0.095,
                    v_iso_ref=0.130,
                    iso_stabilize_iters=0,
                    er_coarse=0.075,
                    er_fine=0.045,
                    ar_max=0.02,
                    r_min=1.8,
                    x_min=1e-2,
                    max_iter=36,
                    protect_cg1_halo=True,
                    clean_floaters=True,
                )
                snap = beso_bp.pareto_best if (beso_bp.pareto_best is not None and beso_bp.pareto_best.is_connected) else beso_bp.iso_v
                if snap is not None and snap.density is not None:
                    bp_prob0 = (np.asarray(snap.density) > 0.5).astype(np.float32)
                    bp_p1_source_used = "beso_fast"
            except Exception:
                bp_prob0 = None
        elif src_mode == "physics":
            try:
                bp_prob0 = build_euler_bernoulli_blueprint(
                    bc_t_bp, f_t_bp, load_config, domain_mask=state.domain_mask
                )
                if bp_prob0 is not None:
                    bp_p1_source_used = "physics"
            except Exception:
                bp_prob0 = None
        elif src_mode == "neural_or_physics":
            # Option 2 Path A self-fading bootstrap: use cured neural blueprint_head once it
            # predicts a hollow wide-chord truss; otherwise ignite Phase 1 with 100% BESO-free
            # Euler-Bernoulli outer-fiber mechanics (~100 ms, ZERO BESO, ZERO FEM).
            used_neural = False
            if hasattr(model, "predict_with_blueprint"):
                st0_bp = build_state_tensor(state.density, bc_t_bp, f_t_bp)
                try:
                    _, _, _, bp_nn = model.predict_with_blueprint(st0_bp, domain_mask=state.domain_mask)
                    v_nn, tgt_nn, core_nn, st_nn = compute_blueprint_growth_fields(
                        bp_nn, bc_t_bp, f_t_bp, load_config, domain_mask=state.domain_mask, adaptive_lean=True
                    )
                    if v_nn and tgt_nn is not None and core_nn is not None:
                        hol_nn, iy_nn = measure_blueprint_truss_quality(tgt_nn > 0.0)
                        if hol_nn >= 0.22 and iy_nn >= 0.26 and int(st_nn.get("bp_core_voxels", 0)) >= 400:
                            bp_p1_valid = True
                            bp_p1_target = tgt_nn
                            bp_p1_core_void = core_nn
                            bp_p1_stats = st_nn
                            bp_p1_source_used = "neural"
                            used_neural = True
                except Exception:
                    used_neural = False
            if not used_neural:
                try:
                    bp_prob0 = build_euler_bernoulli_blueprint(
                        bc_t_bp, f_t_bp, load_config, domain_mask=state.domain_mask
                    )
                    if bp_prob0 is not None:
                        bp_p1_source_used = "physics"
                except Exception:
                    bp_prob0 = None
        elif hasattr(model, "predict_with_blueprint"):
            st0_bp = build_state_tensor(state.density, bc_t_bp, f_t_bp)
            try:
                _, _, _, bp_prob0 = model.predict_with_blueprint(st0_bp, domain_mask=state.domain_mask)
                if bp_prob0 is not None:
                    bp_p1_source_used = "neural"
            except Exception:
                bp_prob0 = None

        if (not bp_p1_valid) and bp_prob0 is not None:
            try:
                bp_p1_valid, bp_p1_target, bp_p1_core_void, bp_p1_stats = compute_blueprint_growth_fields(
                    bp_prob0,
                    bc_masks=bc_t_bp,
                    forces=f_t_bp,
                    load_config=load_config,
                    domain_mask=state.domain_mask,
                    adaptive_lean=True,
                )
            except Exception:
                bp_p1_valid = False
                bp_p1_target = None
                bp_p1_core_void = None
                bp_p1_source_used = "none"

        if bp_p1_valid and bp_p1_target is not None and bp_p1_core_void is not None:
            bp_p1_bias_base = (
                float(config.v51_bp_policy_beta) * np.log(np.clip(bp_p1_target, 0.01, 1.0))
                - float(config.v51_bp_core_penalty) * bp_p1_core_void.astype(np.float32)
            ).astype(np.float32)
            if (
                config.v58_mbb_tie_tournament
                and bc_type == "BRIDGE_MBB"
                and int(load_config.get("y", 0)) > (state.density.shape[1] // 2)
            ):
                ny_b = state.density.shape[1]
                tie_y_lim = min(ny_b - 1, max(5, ny_b // 5))
                tie_corr = (bp_p1_target > 0.20) & (np.arange(ny_b)[None, :, None] <= tie_y_lim)
                bp_p1_bias_base = (bp_p1_bias_base + 1.25 * tie_corr.astype(np.float32)).astype(np.float32)
            if config.v55_sync_p1_chords or config.v55_close_truss_tournament or config.v56_arrival_sync:
                bp_p1_branches = split_blueprint_branches(
                    bp_p1_target, bc_t_bp, f_t_bp, domain_mask=state.domain_mask
                )
        else:
            bp_p1_source_used = "none"

    def _shape_value(net_val: float, density_grid: np.ndarray, masks, force_vecs) -> float:
        is_p1 = state.phase == Phase.GROWTH
        isl = analyze_structure_islands(
            density_grid,
            load_config,
            bc_masks=masks,
            forces=force_vecs,
            bidirectional=(bidirectional_p1 and is_p1),
        )
        total_voxels = int((density_grid > 0.5).sum())
        eff_isl = (
            1
            if (bidirectional_p1 and is_p1 and not isl["is_connected"] and isl["loose_voxels"] == 0)
            else isl["n_islands"]
        )
        island_pen = calculate_island_penalty(eff_isl, isl["loose_voxels"], total_voxels)

        if state.phase == Phase.REFINEMENT:
            if not isl["is_connected"]:
                return -1.0
            val = float(net_val) - island_pen
            return max(-1.0, min(1.0, val))

        if bp_p1_valid and bp_p1_target is not None and bp_p1_core_void is not None:
            phi_geo_leaf, _ = calculate_pbrs_potential(
                density_grid,
                masks,
                force_vecs,
                load_config,
                bidirectional=bidirectional_p1,
                dist_field=geodesic_dist,
                dist_fields=geodesic_fields,
            )
            phi_leaf = compute_blueprint_p1_potential(
                density_grid,
                bp_p1_target,
                bp_p1_core_void,
                phi_geo=phi_geo_leaf,
                island_pen=island_pen,
                bp_branches=bp_p1_branches if (config.v55_sync_p1_chords or config.v56_arrival_sync) else None,
                load_dist_field=geodesic_dist if config.v56_arrival_sync else None,
                arrival_sync=bool(config.v56_arrival_sync),
            )
            shaping = 0.85 * (phi_leaf - current_phi_root[0])
            return max(-1.0, min(1.0, float(net_val) + shaping))

        if alpha_guide > 0.0:
            phi_leaf, _ = calculate_pbrs_potential(
                density_grid,
                masks,
                force_vecs,
                load_config,
                bidirectional=bidirectional_p1,
                dist_field=geodesic_dist,
                dist_fields=geodesic_fields,
            )
            shaping = alpha_guide * (phi_leaf - current_phi_root[0])
            return max(-1.0, min(1.0, float(net_val) + shaping))
        return max(-1.0, min(1.0, float(net_val)))

    def hybrid_predictor(state_tensor: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        try:
            net_val, p_add, p_remove = model.predict(state_tensor, domain_mask=state.domain_mask)
        except TypeError:
            net_val, p_add, p_remove = model.predict(state_tensor)
        if state.phase == Phase.GROWTH and bp_p1_valid and bp_p1_bias_base is not None:
            bp_sc = 0.5 if state.current_step >= 35 else 1.0
            p_add = (p_add + bp_sc * bp_p1_bias_base).astype(np.float32)
            if (config.v55_sync_p1_chords or config.v56_arrival_sync) and bp_p1_branches is not None:
                dyn_b = compute_dynamic_branch_policy_bias(
                    state_tensor[0],
                    bp_p1_branches,
                    load_dist_field=geodesic_dist if config.v56_arrival_sync else None,
                    arrival_sync=bool(config.v56_arrival_sync),
                )
                if dyn_b is not None:
                    p_add = (p_add + bp_sc * dyn_b).astype(np.float32)
        masks = (state_tensor[1], state_tensor[2], state_tensor[3])
        force_vecs = (state_tensor[4], state_tensor[5], state_tensor[6])
        return _shape_value(net_val, state_tensor[0], masks, force_vecs), p_add, p_remove

    def hybrid_batch_predictor(
        state_tensors: List[np.ndarray],
    ) -> Tuple[List[float], List[np.ndarray], List[np.ndarray]]:
        try:
            net_vals, ps_add, ps_remove = model.predict_batch(state_tensors, domain_mask=state.domain_mask)
        except TypeError:
            net_vals, ps_add, ps_remove = model.predict_batch(state_tensors)
        if state.phase == Phase.GROWTH and bp_p1_valid and bp_p1_bias_base is not None:
            bp_sc = 0.5 if state.current_step >= 35 else 1.0
            bias_scaled = (bp_sc * bp_p1_bias_base).astype(np.float32)
            if (config.v55_sync_p1_chords or config.v56_arrival_sync) and bp_p1_branches is not None:
                new_ps_add: List[np.ndarray] = []
                for st, pa in zip(state_tensors, ps_add):
                    pa_adj = pa + bias_scaled
                    dyn_b = compute_dynamic_branch_policy_bias(
                        st[0],
                        bp_p1_branches,
                        load_dist_field=geodesic_dist if config.v56_arrival_sync else None,
                        arrival_sync=bool(config.v56_arrival_sync),
                    )
                    if dyn_b is not None:
                        pa_adj = pa_adj + bp_sc * dyn_b
                    new_ps_add.append(pa_adj.astype(np.float32))
                ps_add = new_ps_add
            else:
                ps_add = [(pa + bias_scaled).astype(np.float32) for pa in ps_add]
        final_vals = [
            _shape_value(
                nv,
                st[0],
                (st[1], st[2], st[3]),
                (st[4], st[5], st[6]),
            )
            for nv, st in zip(net_vals, state_tensors)
        ]
        return final_vals, ps_add, ps_remove

    # Resolution-scaled P1 batch & budget (canonical 64x32x8 keeps exact baseline values)
    domain_scale = (float(state.density.size) / 16384.0) ** (1.0 / 3.0)
    p1_action_batch = max(4, min(p1_template.action_batch_size, int(round(p1_template.action_batch_size * domain_scale))))
    eff_max_p1_steps = config.max_phase1_steps

    if use_v44:
        p2_schedule = build_scaled_p2_schedule(config.p2_v44_batch_schedule, state.density.size)
    elif use_v42:
        p2_schedule = build_scaled_p2_schedule(config.p2_v42_batch_schedule, state.density.size)
    else:
        p2_schedule = _build_p2_batch_schedule(
            config.p2_action_batch_size, config.p2_action_batch_size_late, config.p2_batch_schedule
        )

    base_p1_cfg = p1_template._replace(
        num_simulations=config.num_simulations_p1,
        batch_size=config.mcts_batch_size,
        action_batch_size=p1_action_batch,
        add_root_noise=config.add_root_noise,
        min_remove_candidates=0,
        remove_prior_floor=0.0,
        forbid_remove_in_growth=bool(config.forbid_p1_remove or p1_template.forbid_remove_in_growth),
    )
    base_p2_cfg = p2_template._replace(
        num_simulations=config.num_simulations_p2,
        batch_size=config.mcts_batch_size,
        action_batch_size=p2_schedule[0],
        c_puct=config.p2_c_puct,
        add_root_noise=config.add_root_noise,
        min_remove_candidates=config.p2_min_remove_candidates,
        remove_prior_floor=p2_template.remove_prior_floor if use_v42 else config.p2_remove_prior_floor,
    )

    init_cfg = base_p1_cfg if state.phase == Phase.GROWTH else base_p2_cfg
    mcts_wrapper = AlphaBuilderMCTS(
        predict_fn=hybrid_predictor,
        num_simulations=init_cfg.num_simulations,
        batch_size=init_cfg.batch_size,
        action_batch_size=init_cfg.action_batch_size,
        c_puct=init_cfg.c_puct,
        top_k_expansion=init_cfg.top_k_expansion,
        predict_batch_fn=hybrid_batch_predictor,
    )
    mcts_wrapper.config = init_cfg

    final_score = -1.0
    last_valid_compliance: Optional[float] = None
    last_recorded_step = -1
    phase1_steps_to_connect: Optional[int] = None
    phase2_steps_run = 0
    p2_steps_in_band = 0
    p2_add_actions = 0
    p2_rem_actions = 0
    probes_run = 0
    probes_adopted = 0
    v55_closure_tried = 0
    v55_closure_wins = 0
    p2_start_compliance: Optional[float] = None
    grace_saves = 0
    tree_reuse_hits = 0
    end_reason = "MAX_STEPS"
    start_time = time.time()

    best_p1_phi = -float("inf")
    p1_no_improve = 0
    best_p2_score = -float("inf")
    best_p2_compliance: Optional[float] = None
    best_p2_volume: Optional[float] = None
    best_p2_step: Optional[int] = None
    best_p2_density: Optional[np.ndarray] = None
    best_p2_hash: Optional[str] = None
    best_p2_fem_res: Optional[Any] = None
    best_p2_isl: Optional[Dict[str, Any]] = None
    excursion_steps = 0
    rollbacks_to_best = 0
    restored_best_final = False
    p2_no_improve_streak = 0
    prev_p2_score: Optional[float] = None
    p2_batch_idx = 0
    seen_p2_hashes: Set[str] = set()
    cached_p2_eval: Optional[Tuple[str, Any, Dict[str, Any]]] = None
    last_p2_scored_hash: Optional[str] = None
    consecutive_rejects = 0
    trust_rejects = 0
    cycle_avoided = 0
    total_p2_attempts = 0

    bc_tuple = (state.bc_masks[0], state.bc_masks[1], state.bc_masks[2])
    force_tuple = (state.forces[0], state.forces[1], state.forces[2])
    has_forces = float(np.abs(state.forces).sum()) > 1e-6

    while state.current_step < config.max_steps:
        step_start = time.time()
        cur_phase = state.phase
        vol_frac = float(np.mean(state.density > 0.5))
        allow_stop = False
        if cur_phase == Phase.GROWTH:
            if config.add_root_noise and state.current_step < config.p1_explore_steps:
                current_config = base_p1_cfg._replace(
                    policy_temperature=config.p1_early_temperature,
                    root_exploration_fraction=config.p1_early_dirichlet_frac,
                )
            else:
                current_config = base_p1_cfg
        else:
            p2_batch = p2_schedule[min(p2_batch_idx, len(p2_schedule) - 1)]
            stop_vol_ok = (not use_v42) or (vol_frac >= eff_min_stop_vol)
            if use_v43_or_v44:
                allow_stop = bool(
                    use_v41_or_v42
                    and should_allow_p2_stop(
                        phase2_steps_run=phase2_steps_run,
                        vol_frac=vol_frac,
                        p2_steps_in_band=p2_steps_in_band,
                        p2_no_improve_streak=p2_no_improve_streak,
                        min_stop_steps=eff_min_stop_steps,
                        min_stop_vol=eff_min_stop_vol if use_v42 else 0.0,
                        min_stop_steps_after_vol=eff_min_stop_steps_after_vol,
                        min_stop_no_improve=eff_min_stop_no_improve,
                        overweight_vol_thresh=eff_stop_overweight_vol,
                        overweight_no_improve=eff_stop_overweight_no_improve,
                    )
                )
            else:
                allow_stop = bool(use_v41_or_v42 and phase2_steps_run >= eff_min_stop_steps and stop_vol_ok)
            current_config = base_p2_cfg._replace(
                action_batch_size=p2_batch,
                allow_stop_action=allow_stop,
            )

        mcts_wrapper.config = current_config

        cur_density_hash = _density_hash(state.density) if cur_phase == Phase.REFINEMENT else ""
        if cur_phase == Phase.REFINEMENT and cached_p2_eval is not None and cached_p2_eval[0] == cur_density_hash:
            island_analysis = cached_p2_eval[2]
        else:
            island_analysis = analyze_structure_islands(
                state.density,
                state.load_config,
                bc_masks=bc_tuple,
                forces=force_tuple if has_forces else None,
                bidirectional=(bidirectional_p1 and cur_phase == Phase.GROWTH),
            )
        n_islands = island_analysis["n_islands"]
        loose_voxels = island_analysis["loose_voxels"]
        total_voxels = int((state.density > 0.5).sum())
        eff_isl = (
            1
            if (bidirectional_p1 and cur_phase == Phase.GROWTH and not island_analysis["is_connected"] and loose_voxels == 0)
            else n_islands
        )
        island_penalty = calculate_island_penalty(eff_isl, loose_voxels, total_voxels)

        compliance: Optional[float] = None
        max_disp: Optional[float] = None
        fem_reward: Optional[float] = None
        displacement_map: Optional[np.ndarray] = None
        sed_map: Optional[np.ndarray] = None
        fem_collapsed = False
        root_stop_val: Optional[float] = None
        cur_total = -1.0
        in_grace_cur = False

        # Evaluate physical FEM state first so MCTS STOP has exact ground-truth terminal value
        if cur_phase == Phase.REFINEMENT:
            seen_p2_hashes.add(cur_density_hash)
            if not island_analysis["is_connected"]:
                fem_reward = -1.0
                fem_collapsed = True
                root_stop_val = -1.0
            else:
                if cached_p2_eval is not None and cached_p2_eval[0] == cur_density_hash:
                    fem_result = cached_p2_eval[1]
                else:
                    fem_result = evaluate_main_island(
                        state.density,
                        state.load_config,
                        island_analysis["main_island_mask"],
                        bc_type=bc_type,
                        backend=config.fem_backend,
                        bc_masks=bc_masks_arg,
                        forces=forces_arg,
                        compute_sed=config.record_sed_map,
                    )
                    if fem_result.valid:
                        cached_p2_eval = (cur_density_hash, fem_result, island_analysis)
                if fem_result.valid:
                    compliance = float(fem_result.compliance)
                    if p2_start_compliance is None:
                        p2_start_compliance = compliance
                    max_disp = float(fem_result.max_displacement)
                    displacement_map = fem_result.displacement_map if config.record_displacement_map else None
                    sed_map = fem_result.sed_map if config.record_sed_map else None
                    fem_reward = float(
                        calculate_reward(
                            compliance=compliance,
                            vol_frac=vol_frac,
                            is_valid=True,
                            max_displacement=max_disp,
                        )
                    )
                    last_valid_compliance = compliance
                    if fem_reward == -1.0:
                        if max_disp is not None and max_disp > DISPLACEMENT_LIMIT_RAW and phase2_steps_run < config.p2_grace_steps:
                            fem_reward = calculate_grace_displacement_reward(max_disp)
                            fem_collapsed = False
                            in_grace_cur = True
                            if cur_density_hash != last_p2_scored_hash:
                                grace_saves += 1
                        else:
                            fem_collapsed = True
                    elif cur_density_hash != last_p2_scored_hash:
                        state.compliance_history.append(compliance)

                    if not fem_collapsed:
                        cur_total = float(max(-1.0, min(1.0, fem_reward - island_penalty)))
                        root_stop_val = cur_total
                        if cur_density_hash != last_p2_scored_hash:
                            last_p2_scored_hash = cur_density_hash
                            if cur_total > best_p2_score + 1e-3:
                                best_p2_score = cur_total
                                best_p2_compliance = compliance
                                best_p2_volume = vol_frac
                                best_p2_step = state.current_step
                                if not in_grace_cur or best_p2_density is None:
                                    best_p2_density = state.density.copy()
                                    best_p2_hash = cur_density_hash
                                    best_p2_fem_res = fem_result
                                    best_p2_isl = island_analysis
                                p2_no_improve_streak = 0
                            else:
                                p2_no_improve_streak += 1
                                if cur_total > best_p2_score:
                                    best_p2_score = cur_total
                                    best_p2_compliance = compliance
                                    best_p2_volume = vol_frac
                                    best_p2_step = state.current_step
                                    if not in_grace_cur or best_p2_density is None:
                                        best_p2_density = state.density.copy()
                                        best_p2_hash = cur_density_hash
                                        best_p2_fem_res = fem_result
                                        best_p2_isl = island_analysis
                            if cur_total >= best_p2_score - 0.005:
                                excursion_steps = 0
                            else:
                                excursion_steps += 1
                            if (
                                use_v44
                                and best_p2_density is not None
                                and best_p2_hash is not None
                                and best_p2_fem_res is not None
                                and best_p2_isl is not None
                                and excursion_steps >= 4
                                and cur_density_hash != best_p2_hash
                            ):
                                state.density = best_p2_density.copy()
                                cached_p2_eval = (best_p2_hash, best_p2_fem_res, best_p2_isl)
                                last_p2_scored_hash = best_p2_hash
                                excursion_steps = 0
                                consecutive_rejects = 0
                                rollbacks_to_best += 1
                                if rollbacks_to_best % 2 == 0 and p2_batch_idx < len(p2_schedule) - 1:
                                    p2_batch_idx += 1
                                mcts_wrapper.clear_tree()
                                prev_p2_score = best_p2_score
                                continue
                            if use_v44:
                                if (p2_no_improve_streak > 0 and p2_no_improve_streak % 5 == 0) and (
                                    p2_batch_idx < len(p2_schedule) - 1
                                ):
                                    p2_batch_idx += 1
                                    mcts_wrapper.clear_tree()
                            elif use_v42:
                                if p2_batch_idx == 0 and vol_frac >= eff_expand_target and len(p2_schedule) > 1:
                                    p2_batch_idx = 1
                                elif (p2_no_improve_streak > 0 and p2_no_improve_streak % 3 == 0) and (
                                    p2_batch_idx < len(p2_schedule) - 1
                                ):
                                    p2_batch_idx += 1
                            elif (p2_no_improve_streak > 0 and p2_no_improve_streak % 3 == 0) or (
                                prev_p2_score is not None and cur_total < prev_p2_score - 0.005
                            ):
                                if p2_batch_idx < len(p2_schedule) - 1:
                                    p2_batch_idx += 1
                            prev_p2_score = cur_total
                else:
                    fem_reward = -1.0
                    fem_collapsed = True
                    root_stop_val = -1.0

        phi_geo_root, _ = calculate_pbrs_potential(
            state.density,
            bc_tuple,
            force_tuple,
            state.load_config,
            bidirectional=bidirectional_p1,
            dist_field=geodesic_dist,
            dist_fields=geodesic_fields,
        )
        if cur_phase == Phase.GROWTH and bp_p1_valid and bp_p1_target is not None and bp_p1_core_void is not None:
            current_phi_root[0] = compute_blueprint_p1_potential(
                state.density,
                bp_p1_target,
                bp_p1_core_void,
                phi_geo=phi_geo_root,
                island_pen=island_penalty,
                bp_branches=bp_p1_branches if (config.v55_sync_p1_chords or config.v56_arrival_sync) else None,
                load_dist_field=geodesic_dist if config.v56_arrival_sync else None,
                arrival_sync=bool(config.v56_arrival_sync),
            )
        else:
            current_phi_root[0] = phi_geo_root
        if cur_phase == Phase.GROWTH:
            if current_phi_root[0] > best_p1_phi + 1e-3:
                best_p1_phi = current_phi_root[0]
                p1_no_improve = 0
            else:
                p1_no_improve += 1

        root_pol_ov: Optional[Tuple[np.ndarray, np.ndarray]] = None
        root_op_ov: Optional[Tuple[float, float, float]] = None
        if cur_phase == Phase.GROWTH and bp_p1_valid and bp_p1_bias_base is not None:
            root_st_p1 = build_state_tensor(state.density, bc_tuple, force_tuple)
            _, p1_pa, p1_pr, _ = _raw_predict_with_optional_op(model, root_st_p1, state.domain_mask)
            bp_step_scale = 0.5 if state.current_step >= 35 else 1.0
            root_pa = p1_pa + bp_step_scale * bp_p1_bias_base
            if config.v56_arrival_sync and bp_p1_branches is not None:
                root_dyn_b = compute_dynamic_branch_policy_bias(
                    state.density,
                    bp_p1_branches,
                    load_dist_field=geodesic_dist,
                    arrival_sync=True,
                )
                if root_dyn_b is not None:
                    root_pa = root_pa + bp_step_scale * root_dyn_b
            root_pol_ov = (root_pa.astype(np.float32), p1_pr)
        elif use_v43_or_v44 and cur_phase == Phase.REFINEMENT and not fem_collapsed:
            root_st_t = build_state_tensor(state.density, bc_tuple, force_tuple)
            val_nosed, _, _, _ = _raw_predict_with_optional_op(model, root_st_t, state.domain_mask)
            root_stop_val = float(max(-1.0, min(1.0, val_nosed - island_penalty)))
            if sed_map is not None and hasattr(model, "predict_with_aux"):
                if use_v43 and not use_v44:
                    mcts_wrapper.clear_tree()
                _, sed_pa, sed_pr, sed_aux = model.predict_with_aux(
                    root_st_t,
                    compute_sed=False,
                    domain_mask=state.domain_mask,
                    sed_map=sed_map,
                )
                root_pol_ov = (sed_pa, sed_pr)
                raw_sed_op = sed_aux.get("op_probs") if isinstance(sed_aux, dict) else None
                if raw_sed_op is not None and len(raw_sed_op) == 3:
                    root_op_ov = (float(raw_sed_op[0]), float(raw_sed_op[1]), float(raw_sed_op[2]))

        compliance_sat = bool(use_v44 and compliance is not None and compliance <= 51.7947)
        result, raw_net_val, policy_add, policy_remove = execute_mcts_step(
            state,
            mcts_wrapper,
            raw_predict_fn=model.predict,
            stop_value=root_stop_val,
            raw_model=model,
            root_policy_override=root_pol_ov,
            root_op_probs_override=root_op_ov,
            root_sed_map=(sed_map if use_v44 else None),
            compliance_saturated=compliance_sat,
        )

        connectivity_bonus = 0.0
        connected_load_fraction = 0.0
        if cur_phase == Phase.GROWTH:
            connectivity_bonus, connected_load_fraction = calculate_connectivity_reward(
                state.density, bc_tuple, force_tuple
            )
        else:
            _, connected_load_fraction = calculate_connectivity_reward(
                state.density, bc_tuple, force_tuple
            )

        best_child_pair = mcts_wrapper.root.get_best_child() if mcts_wrapper.root is not None else None
        chosen_tree_action = best_child_pair[0] if best_child_pair is not None else None
        stopped_by_mcts = bool(
            cur_phase == Phase.REFINEMENT
            and not fem_collapsed
            and chosen_tree_action is not None
            and is_stop_action(chosen_tree_action)
            and allow_stop
        )

        executed_actions: List[Tuple[int, int, int, int]] = []
        executed_action_stats = None
        pv_branches: List[List[Tuple[Tuple[int, int, int, int], int, float]]] = []

        if use_v42 and cur_phase == Phase.REFINEMENT:
            (
                chosen_tree_action,
                executed_actions,
                executed_action_stats,
                stopped_by_mcts,
                avoided_cycle,
            ) = select_non_cycling_root_action(
                mcts_wrapper.root,
                state.density,
                seen_p2_hashes,
                allow_stop=bool(allow_stop and not fem_collapsed),
                max_actions=current_config.action_batch_size,
            )
            if avoided_cycle:
                cycle_avoided += 1
            if not fem_collapsed and not stopped_by_mcts and not executed_actions:
                end_reason = "CYCLE_DETECTED"
                break
        elif stopped_by_mcts:
            executed_actions = []
            executed_action_stats = None
        else:
            pv_branches = select_pv_branches(
                mcts_wrapper.root,
                max_actions=current_config.action_batch_size,
                max_depth=4,
            )
            if pv_branches:
                executed_actions = [act for branch in pv_branches for act, _, _ in branch]
                executed_action_stats = [entry for branch in pv_branches for entry in branch]
            elif result.actions:
                executed_actions = list(result.actions)
                executed_action_stats = None

        adopted_probe = False
        cand_fem_cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
        eff_probe_min_vol = 0.015 if use_v42 else config.p2_remove_probe_min_vol
        if (
            config.v50_train_tournament
            and cur_phase == Phase.REFINEMENT
            and not fem_collapsed
            and not stopped_by_mcts
            and fem_reward is not None
            and sed_map is not None
            and config.p2_remove_probe_prob > 0.0
            and vol_frac >= eff_probe_min_vol
            and rng.random() < config.p2_remove_probe_prob
        ):
            k_rem_main, k_rem_safe = select_v50_rem_batch_sizes(
                current_config.action_batch_size, state.density.size, vol_frac
            )
            tr_drop_tol_t = 0.08 if use_v44 else config.p2_trust_drop_tol
            tr_comp_mult_t = 2.00 if use_v44 else config.p2_trust_comp_mult
            tr_best_sc_t = best_p2_score if (use_v44 and best_p2_score > -float("inf")) else None
            tr_best_c_t = best_p2_compliance if use_v44 else None
            tr_best_dt_t = 0.10 if use_v44 else None
            tr_best_cm_t = 2.20 if use_v44 else None

            def _eval_tournament_actions(
                acts: List[Tuple[int, int, int, int]],
            ) -> Tuple[np.ndarray, str, float, Dict[str, Any], Optional[Any], Optional[float], Optional[float], Optional[np.ndarray], float, float]:
                d_cand = state.density.copy()
                for ch, ax, ay, az in acts:
                    d_cand[ax, ay, az] = 1.0 if ch == 0 else 0.0
                h_cand = _density_hash(d_cand)
                v_cand = float(np.mean(d_cand > 0.5))
                cached = cand_fem_cache.get(h_cand)
                if cached is not None:
                    f_res, i_res = cached
                else:
                    i_res = analyze_structure_islands(
                        d_cand, state.load_config, bc_masks=bc_tuple, forces=force_tuple
                    )
                    if i_res["is_connected"]:
                        f_res = evaluate_main_island(
                            d_cand,
                            state.load_config,
                            i_res["main_island_mask"],
                            bc_type=bc_type,
                            backend=config.fem_backend,
                            bc_masks=bc_masks_arg,
                            forces=forces_arg,
                            compute_sed=config.record_sed_map,
                        )
                        if f_res.valid:
                            cand_fem_cache[h_cand] = (f_res, i_res)
                    else:
                        f_res = None
                if i_res["is_connected"] and f_res is not None and f_res.valid:
                    c_val = float(f_res.compliance)
                    dp_val = float(f_res.max_displacement)
                    s_val = f_res.sed_map if config.record_sed_map else None
                    fr_val = float(calculate_reward(c_val, v_cand, True, dp_val))
                    vox_c = int((d_cand > 0.5).sum())
                    pen_c = calculate_island_penalty(i_res["n_islands"], i_res["loose_voxels"], vox_c)
                    tot_c = float(max(-1.0, min(1.0, fr_val - pen_c))) if fr_val > -1.0 else -1.0
                    return d_cand, h_cand, v_cand, i_res, f_res, c_val, dp_val, s_val, fr_val, tot_c
                return d_cand, h_cand, v_cand, i_res, f_res, None, None, None, -1.0, -1.0

            mcts_score = float(cur_total)
            mcts_eval_tuple = None
            mcts_hash: Optional[str] = None
            mcts_is_rem = bool(executed_actions and all(ch == 1 for ch, _, _, _ in executed_actions))
            if executed_actions:
                mcts_eval_tuple = _eval_tournament_actions(executed_actions)
                mcts_hash = mcts_eval_tuple[1]
                mcts_score = mcts_eval_tuple[9]

            tournament_candidates: List[Tuple[str, List[Tuple[int, int, int, int]], Any]] = []
            seen_t_hashes: set = set()
            if mcts_hash is not None:
                seen_t_hashes.add(mcts_hash)

            def _try_candidate(tag: str, acts: List[Tuple[int, int, int, int]]) -> Optional[Any]:
                if not acts:
                    return None
                probes_run_local[0] += 1
                ev = _eval_tournament_actions(acts)
                d_c, h_c, v_c, i_c, f_c, c_c, dp_c, s_c, fr_c, tot_c = ev
                if h_c not in seen_t_hashes:
                    seen_t_hashes.add(h_c)
                    record_fem_probe(
                        db_path=db_path,
                        game_id=state.game_id,
                        step=state.current_step,
                        probe_type=tag,
                        density=d_c,
                        is_connected=bool(i_c["is_connected"]),
                        compliance_fem=c_c,
                        max_displacement=dp_c,
                        volume_fraction=v_c,
                        fem_reward=fr_c,
                        sed_map=s_c,
                    )
                    tournament_candidates.append((tag, acts, ev))
                return ev

            probes_run_local = [0]
            v55_needs_closure = False
            v55_protect_mask: Optional[np.ndarray] = None
            if config.v55_close_truss_tournament and bp_p1_valid and bp_p1_target is not None:
                v55_needs_closure, _ = compute_bp_closure_status(
                    state.density,
                    bp_p1_target,
                    compliance=compliance,
                    phase2_steps_run=phase2_steps_run,
                )
                if v55_needs_closure:
                    v55_protect_mask = bp_p1_target > 0.35
                    fmag_c = np.abs(force_tuple[0]) + np.abs(force_tuple[1]) + np.abs(force_tuple[2])
                    close_acts = _build_v55_close_truss_add_batch(
                        state.density,
                        bc_tuple,
                        bp_p1_target,
                        bp_p1_core_void,
                        sed_map=sed_map,
                        k_target=int(current_config.action_batch_size),
                        domain_mask=state.domain_mask,
                        bp_branches=bp_p1_branches,
                        load_mask=(fmag_c > 1e-6) if config.v56_arrival_sync else None,
                        bridge_mode=bool(config.v56_arrival_sync),
                    )
                    if close_acts:
                        v55_closure_tried += 1
                        _try_candidate("v55_close_truss_add", close_acts)

            if (
                config.v58_mbb_tie_tournament
                and bc_type == "BRIDGE_MBB"
                and int(state.load_config.get("y", 0)) > (state.density.shape[1] // 2)
                and phase2_steps_run < 30
            ):
                # Support pure on-policy Phase 1 (v5.8d --collect-open-tie-mbb without --v51-bp-p1-guide):
                # compute the Euler-Bernoulli tied-arch reference lazily upon entering Phase 2 so
                # Phase 1 remains 100% pure v4.5 while Phase 2 still fires the bottom-tie tournament.
                if (not bp_p1_valid) or (bp_p1_target is None):
                    try:
                        bp_p2_raw = build_euler_bernoulli_blueprint(
                            bc_tuple,
                            force_tuple,
                            state.load_config,
                            domain_mask=state.domain_mask,
                            bridge_core_repulsion=2.2,
                        )
                        if bp_p2_raw is not None:
                            bp_p1_valid, bp_p1_target, bp_p1_core_void, _ = compute_blueprint_growth_fields(
                                bp_p2_raw,
                                bc_tuple,
                                force_tuple,
                                state.load_config,
                                domain_mask=state.domain_mask,
                                adaptive_lean=True,
                            )
                    except Exception:
                        pass
                if bp_p1_valid and bp_p1_target is not None:
                    v58_tie_open, v58_tie_acts = _build_v58_mbb_tie_add_batch(
                        state.density,
                        bc_tuple,
                        bp_p1_target,
                        bp_p1_core_void,
                        k_target=int(current_config.action_batch_size),
                        domain_mask=state.domain_mask,
                    )
                    if v58_tie_open:
                        ny_t = state.density.shape[1]
                        tie_y_lim = min(ny_t - 1, max(5, ny_t // 5))
                        tie_shield = (bp_p1_target > 0.25) & (np.arange(ny_t)[None, :, None] <= tie_y_lim)
                        v55_protect_mask = tie_shield if v55_protect_mask is None else (v55_protect_mask | tie_shield)
                        if v58_tie_acts:
                            _try_candidate("v58_mbb_tie_add", v58_tie_acts)

            thick_thresh = 0.115 if (config.v55_close_truss_tournament and not v55_needs_closure) else 0.140
            rem_acts_main = _build_beso_filtered_rem_batch(
                state.density,
                bc_tuple,
                force_tuple,
                state.load_config,
                sed_map,
                k_target=k_rem_main,
                min_vol_frac=0.06,
                prefer_thick_interior=(vol_frac >= thick_thresh),
                protect_mask=v55_protect_mask,
            )
            ev_rem_main = _try_candidate("v50_beso_rem", rem_acts_main)
            need_safe_rem = (
                ev_rem_main is None
                or ev_rem_main[5] is None
                or (compliance is not None and ev_rem_main[5] > 1.03 * float(compliance))
                or ev_rem_main[9] < float(cur_total)
            )
            if need_safe_rem:
                rem_acts_safe = _build_beso_filtered_rem_batch(
                    state.density,
                    bc_tuple,
                    force_tuple,
                    state.load_config,
                    sed_map,
                    k_target=k_rem_safe,
                    min_vol_frac=0.06,
                    prefer_thick_interior=False,
                    protect_mask=v55_protect_mask,
                )
                _try_candidate("v50_beso_rem_safe", rem_acts_safe)

            allow_beso_add = (
                (vol_frac < 0.112 or (compliance is not None and compliance > 2500.0) or mcts_is_rem)
                if (config.v55_close_truss_tournament and not v55_needs_closure)
                else (vol_frac < 0.125 or mcts_is_rem)
            )
            if allow_beso_add:
                k_add_t = min(
                    int(current_config.action_batch_size),
                    max(8, k_rem_main * 2 if vol_frac < 0.115 else k_rem_main),
                )
                add_acts_t = _build_beso_filtered_add_batch(
                    state.density,
                    bc_tuple,
                    sed_map,
                    k_target=k_add_t,
                    domain_mask=state.domain_mask,
                )
                _try_candidate("v50_beso_add", add_acts_t)

            # Stage 6 v5.7 training-only 2-step inertia-push counterfactual probe (100% BESO-free):
            # When overweight (>=11.5%) or stalled, probe outer-fiber ADD followed by core REM
            # so Value/Pair heads see high-inertia redistribution while keeping every executed
            # step a pure single-op ADD or REMOVE move compatible with unchanged v4.5 inference.
            if (
                config.v57_inertia_push_tournament
                and not v55_needs_closure
                and (vol_frac >= 0.115 or p2_no_improve_streak >= 2)
            ):
                k_push = min(int(current_config.action_batch_size), max(8, k_rem_main))
                outer_add = _build_v57_outer_fiber_add_batch(
                    state.density,
                    bc_tuple,
                    sed_map,
                    k_target=k_push,
                    domain_mask=state.domain_mask,
                )
                ev_mid = _try_candidate("v57_outer_add_probe", outer_add)
                if ev_mid is not None and ev_mid[3]["is_connected"] and ev_mid[7] is not None:
                    d_mid, _h_mid, _v_mid, _i_mid, _f_mid, _c_mid, _dp_mid, sed_mid, _fr_mid, _tot_mid = ev_mid
                    rem_core_after = _build_beso_filtered_rem_batch(
                        d_mid,
                        bc_tuple,
                        force_tuple,
                        state.load_config,
                        sed_mid,
                        k_target=k_push,
                        min_vol_frac=0.06,
                        prefer_thick_interior=True,
                        protect_mask=v55_protect_mask,
                    )
                    if rem_core_after:
                        probes_run_local[0] += 1
                        d_push = _apply_actions_to_density(d_mid, rem_core_after)
                        h_push = _density_hash(d_push)
                        if h_push not in seen_t_hashes:
                            seen_t_hashes.add(h_push)
                            v_push = float((d_push > 0.5).mean())
                            i_push = analyze_structure_islands(
                                d_push, state.load_config, threshold=0.5, bc_masks=bc_tuple, forces=force_tuple
                            )
                            if i_push["is_connected"]:
                                f_push = evaluate_main_island(
                                    d_push,
                                    state.load_config,
                                    i_push["main_island_mask"],
                                    bc_type=bc_type,
                                    backend=config.fem_backend,
                                    bc_masks=bc_masks_arg,
                                    forces=forces_arg,
                                    compute_sed=config.record_sed_map,
                                )
                                if f_push.valid:
                                    c_push = float(f_push.compliance)
                                    dp_push = float(f_push.max_displacement)
                                    fr_push = float(calculate_reward(c_push, v_push, True, dp_push))
                                    record_fem_probe(
                                        db_path=db_path,
                                        game_id=state.game_id,
                                        step=state.current_step,
                                        probe_type="v57_inertia_push_2step",
                                        density=d_push,
                                        is_connected=True,
                                        compliance_fem=c_push,
                                        max_displacement=dp_push,
                                        volume_fraction=v_push,
                                        fem_reward=fr_push,
                                        sed_map=f_push.sed_map if config.record_sed_map else None,
                                    )

            probes_run += probes_run_local[0]

            best_t_tag: Optional[str] = None
            best_t_acts: Optional[List[Tuple[int, int, int, int]]] = None
            best_t_score = -2.0
            for tag_c, acts_c, ev_c in tournament_candidates:
                d_c, h_c, v_c, i_c, f_c, c_c, dp_c, s_c, fr_c, tot_c = ev_c
                if h_c in seen_p2_hashes:
                    continue
                c_valid = bool(f_c is not None and f_c.valid)
                c_coll = (not i_c["is_connected"]) or (not c_valid) or (fr_c <= -1.0)
                if not is_trust_region_accepted(
                    cand_connected=bool(i_c["is_connected"]),
                    cand_valid=c_valid,
                    cand_collapsed=c_coll,
                    cand_score=tot_c,
                    cur_score=cur_total,
                    cand_compliance=c_c,
                    cur_compliance=compliance,
                    in_grace_cur=in_grace_cur,
                    drop_tol=tr_drop_tol_t,
                    comp_mult=tr_comp_mult_t,
                    best_score=tr_best_sc_t,
                    best_compliance=tr_best_c_t,
                    best_drop_tol=tr_best_dt_t,
                    best_comp_mult=tr_best_cm_t,
                ):
                    continue
                if tot_c > best_t_score:
                    best_t_score = tot_c
                    best_t_tag = tag_c
                    best_t_acts = acts_c

            if (
                best_t_acts is not None
                and best_t_tag is not None
                and best_t_score > mcts_score + 1e-4
                and best_t_score >= float(cur_total) - 0.002
            ):
                if mcts_eval_tuple is not None:
                    md_c, _, mv_c, mi_c, _, mc_c, mdp_c, ms_c, mfr_c, _ = mcts_eval_tuple
                    record_fem_probe(
                        db_path=db_path,
                        game_id=state.game_id,
                        step=state.current_step,
                        probe_type="v50_mcts_alt",
                        density=md_c,
                        is_connected=bool(mi_c["is_connected"]),
                        compliance_fem=mc_c,
                        max_displacement=mdp_c,
                        volume_fraction=mv_c,
                        fem_reward=mfr_c,
                        sed_map=ms_c,
                    )
                executed_actions = best_t_acts
                executed_action_stats = _replace_winning_tournament_visits(
                    result, best_t_acts, best_t_score, keep_mcts_ratio=0.15
                )
                adopted_probe = True
                probes_adopted += 1
                if best_t_tag == "v55_close_truss_add":
                    v55_closure_wins += 1
        elif (
            cur_phase == Phase.REFINEMENT
            and not fem_collapsed
            and not stopped_by_mcts
            and fem_reward is not None
            and config.p2_remove_probe_prob > 0.0
            and vol_frac >= eff_probe_min_vol
            and rng.random() < config.p2_remove_probe_prob
        ):
            pure_probe_mode: Optional[str] = None
            if use_v45 and sed_map is not None:
                pure_probe_mode = select_v45_pure_probe_mode(vol_frac, compliance, rng)
            elif use_v44 and sed_map is not None:
                pure_probe_mode = select_v44_pure_probe_mode(vol_frac, compliance, rng)
            probe_actions = _build_sed_or_policy_probe_batch(
                state.density,
                bc_tuple,
                force_tuple,
                state.load_config,
                policy_remove,
                sed_map=sed_map,
                domain_mask=state.domain_mask,
                max_k=current_config.action_batch_size,
                bidirectional_expand=bool(use_v42 and not use_v44),
                remove_min_vol=config.p2_remove_min_vol,
                expand_target_vol=eff_expand_target,
                carve_high_vol=eff_carve_high,
                surface_only_remove=not use_v44,
                pure_probe_mode=pure_probe_mode,
                rng=rng,
            )
            if probe_actions:
                probes_run += 1
                probe_density = state.density.copy()
                for ch, ax, ay, az in probe_actions:
                    probe_density[ax, ay, az] = 1.0 if ch == 0 else 0.0
                probe_vol = float(np.mean(probe_density > 0.5))
                probe_isl = analyze_structure_islands(
                    probe_density, state.load_config, bc_masks=bc_tuple, forces=force_tuple
                )
                probe_sed: Optional[np.ndarray] = None
                probe_fem: Optional[Any] = None
                if probe_isl["is_connected"]:
                    probe_fem = evaluate_main_island(
                        probe_density,
                        state.load_config,
                        probe_isl["main_island_mask"],
                        bc_type=bc_type,
                        backend=config.fem_backend,
                        bc_masks=bc_masks_arg,
                        forces=forces_arg,
                        compute_sed=config.record_sed_map,
                    )
                    probe_comp = float(probe_fem.compliance) if probe_fem.valid else None
                    probe_disp = float(probe_fem.max_displacement) if probe_fem.valid else None
                    probe_sed = probe_fem.sed_map if (probe_fem.valid and config.record_sed_map) else None
                    probe_fem_r = (
                        float(calculate_reward(probe_comp, probe_vol, True, probe_disp))
                        if probe_fem.valid and probe_comp is not None
                        else -1.0
                    )
                    if use_v42 and probe_fem.valid:
                        cand_fem_cache[_density_hash(probe_density)] = (probe_fem, probe_isl)
                else:
                    probe_comp = None
                    probe_disp = None
                    probe_fem_r = -1.0

                if pure_probe_mode is not None:
                    probe_tag = pure_probe_mode
                elif use_v42 and sed_map is not None:
                    probe_tag, _ = select_sed_probe_mode(
                        vol_frac,
                        remove_min_vol=config.p2_remove_min_vol,
                        expand_target_vol=eff_expand_target,
                        carve_high_vol=eff_carve_high,
                    )
                else:
                    probe_tag = "sed_hybrid_topk" if sed_map is not None else "remove_topk"
                record_fem_probe(
                    db_path=db_path,
                    game_id=state.game_id,
                    step=state.current_step,
                    probe_type=probe_tag,
                    density=probe_density,
                    is_connected=bool(probe_isl["is_connected"]),
                    compliance_fem=probe_comp,
                    max_displacement=probe_disp,
                    volume_fraction=probe_vol,
                    fem_reward=probe_fem_r,
                    sed_map=probe_sed,
                )

                has_remove_in_mcts = any(ch == 1 for ch, _, _, _ in executed_actions)
                if probe_isl["is_connected"] and probe_fem_r > -1.0 and ((not has_remove_in_mcts) or sed_map is not None):
                    mcts_next_r = float(fem_reward)
                    if executed_actions:
                        mcts_next_dens = state.density.copy()
                        for ch, ax, ay, az in executed_actions:
                            mcts_next_dens[ax, ay, az] = 1.0 if ch == 0 else 0.0
                        mcts_isl = analyze_structure_islands(
                            mcts_next_dens, state.load_config, bc_masks=bc_tuple, forces=force_tuple
                        )
                        if mcts_isl["is_connected"]:
                            mcts_fem = evaluate_main_island(
                                mcts_next_dens,
                                state.load_config,
                                mcts_isl["main_island_mask"],
                                bc_type=bc_type,
                                backend=config.fem_backend,
                                bc_masks=bc_masks_arg,
                                forces=forces_arg,
                                compute_sed=bool(use_v42 and config.record_sed_map),
                            )
                            if mcts_fem.valid:
                                if use_v42:
                                    cand_fem_cache[_density_hash(mcts_next_dens)] = (mcts_fem, mcts_isl)
                                mcts_next_r = float(
                                    calculate_reward(
                                        float(mcts_fem.compliance),
                                        float(np.mean(mcts_next_dens > 0.5)),
                                        True,
                                        float(mcts_fem.max_displacement),
                                    )
                                )
                            else:
                                mcts_next_r = -1.0
                        else:
                            mcts_next_r = -1.0

                    if probe_fem_r > mcts_next_r and probe_fem_r >= fem_reward - 0.002:
                        executed_actions = probe_actions
                        executed_action_stats = _inject_winning_probe_visits(
                            result, probe_actions, probe_fem_r
                        )
                        adopted_probe = True
                        probes_adopted += 1

        batch_filtered_by_bfs = False
        if (
            cur_phase == Phase.REFINEMENT
            and not fem_collapsed
            and not adopted_probe
            and use_v41_or_v42
            and executed_actions
            and any(ch == 1 for ch, _, _, _ in executed_actions)
        ):
            safe_actions = filter_disconnect_safe_batch(
                state.density,
                executed_actions,
                state.load_config,
                bc_masks=bc_tuple,
                forces=force_tuple if has_forces else None,
            )
            if safe_actions != executed_actions:
                batch_filtered_by_bfs = True
                executed_actions = safe_actions
                if executed_action_stats:
                    allowed_set = set(safe_actions)
                    executed_action_stats = [e for e in executed_action_stats if e[0] in allowed_set]

        next_cand_fem: Optional[Any] = None
        next_cand_isl: Optional[Dict[str, Any]] = None
        if (
            use_v42
            and cur_phase == Phase.REFINEMENT
            and not fem_collapsed
            and not stopped_by_mcts
            and executed_actions
        ):
            cand_density = state.density.copy()
            for ch, ax, ay, az in executed_actions:
                cand_density[ax, ay, az] = 1.0 if ch == 0 else 0.0
            cand_hash = _density_hash(cand_density)
            cand_vol = float(np.mean(cand_density > 0.5))
            cached_cand = cand_fem_cache.get(cand_hash)
            if cached_cand is not None:
                cand_fem, cand_isl = cached_cand
            else:
                cand_isl = analyze_structure_islands(
                    cand_density, state.load_config, bc_masks=bc_tuple, forces=force_tuple
                )
                if cand_isl["is_connected"]:
                    cand_fem = evaluate_main_island(
                        cand_density,
                        state.load_config,
                        cand_isl["main_island_mask"],
                        bc_type=bc_type,
                        backend=config.fem_backend,
                        bc_masks=bc_masks_arg,
                        forces=forces_arg,
                        compute_sed=config.record_sed_map,
                    )
                else:
                    cand_fem = None

            cand_comp: Optional[float] = None
            cand_disp: Optional[float] = None
            cand_sed: Optional[np.ndarray] = None
            cand_fem_r: Optional[float] = -1.0
            cand_valid = bool(cand_fem is not None and cand_fem.valid)
            cand_collapsed = not cand_isl["is_connected"] or not cand_valid
            cand_score = -1.0

            if not cand_collapsed and cand_fem is not None:
                cand_comp = float(cand_fem.compliance)
                cand_disp = float(cand_fem.max_displacement)
                cand_sed = cand_fem.sed_map if config.record_sed_map else None
                cand_fem_r = float(calculate_reward(cand_comp, cand_vol, True, cand_disp))
                if cand_fem_r == -1.0:
                    if (
                        cand_disp is not None
                        and cand_disp > DISPLACEMENT_LIMIT_RAW
                        and (phase2_steps_run + 1) < config.p2_grace_steps
                    ):
                        cand_fem_r = calculate_grace_displacement_reward(cand_disp)
                    else:
                        cand_collapsed = True
                if not cand_collapsed:
                    cand_vox = int((cand_density > 0.5).sum())
                    cand_isl_pen = calculate_island_penalty(
                        cand_isl["n_islands"], cand_isl["loose_voxels"], cand_vox
                    )
                    cand_score = float(max(-1.0, min(1.0, cand_fem_r - cand_isl_pen)))

            tr_drop_tol = 0.08 if use_v44 else config.p2_trust_drop_tol
            tr_comp_mult = 2.00 if use_v44 else config.p2_trust_comp_mult
            tr_max_rejects = max(int(config.p2_max_consecutive_rejects), 6) if use_v44 else int(config.p2_max_consecutive_rejects)
            tr_best_score = best_p2_score if (use_v44 and best_p2_score > -float("inf")) else None
            tr_best_comp = best_p2_compliance if use_v44 else None
            tr_best_drop_tol = 0.10 if use_v44 else None
            tr_best_comp_mult = 2.20 if use_v44 else None
            accepted = is_trust_region_accepted(
                cand_connected=bool(cand_isl["is_connected"]),
                cand_valid=cand_valid,
                cand_collapsed=cand_collapsed,
                cand_score=cand_score,
                cur_score=cur_total,
                cand_compliance=cand_comp,
                cur_compliance=compliance,
                in_grace_cur=in_grace_cur,
                drop_tol=tr_drop_tol,
                comp_mult=tr_comp_mult,
                best_score=tr_best_score,
                best_compliance=tr_best_comp,
                best_drop_tol=tr_best_drop_tol,
                best_comp_mult=tr_best_comp_mult,
            )
            if not accepted:
                record_fem_probe(
                    db_path=db_path,
                    game_id=state.game_id,
                    step=state.current_step,
                    probe_type="rejected_throttle",
                    density=cand_density,
                    is_connected=bool(cand_isl["is_connected"]),
                    compliance_fem=cand_comp,
                    max_displacement=cand_disp,
                    volume_fraction=cand_vol,
                    fem_reward=cand_fem_r if cand_isl["is_connected"] else -1.0,
                    sed_map=cand_sed,
                )
                seen_p2_hashes.add(cand_hash)
                consecutive_rejects += 1
                trust_rejects += 1
                total_p2_attempts += 1
                if use_v44:
                    batch_changed = False
                    if consecutive_rejects >= 2 and p2_batch_idx < len(p2_schedule) - 1:
                        p2_batch_idx += 1
                        batch_changed = True
                    if batch_changed or consecutive_rejects >= 3:
                        mcts_wrapper.clear_tree()
                else:
                    if p2_batch_idx < len(p2_schedule) - 1:
                        p2_batch_idx += 1
                    mcts_wrapper.clear_tree()
                if (
                    consecutive_rejects >= tr_max_rejects
                    or total_p2_attempts >= config.max_phase2_steps * 3
                ):
                    if (
                        use_v44
                        and best_p2_density is not None
                        and best_p2_hash is not None
                        and best_p2_fem_res is not None
                        and best_p2_isl is not None
                        and cur_density_hash != best_p2_hash
                        and rollbacks_to_best < 6
                        and total_p2_attempts < config.max_phase2_steps * 3
                    ):
                        state.density = best_p2_density.copy()
                        cached_p2_eval = (best_p2_hash, best_p2_fem_res, best_p2_isl)
                        last_p2_scored_hash = best_p2_hash
                        excursion_steps = 0
                        consecutive_rejects = 0
                        rollbacks_to_best += 1
                        mcts_wrapper.clear_tree()
                        continue
                    end_reason = "TRUST_REGION_CONVERGENCE"
                    break
                continue
            consecutive_rejects = 0
            total_p2_attempts += 1
            next_cand_fem = cand_fem
            next_cand_isl = cand_isl

        reward_components = {
            "base_reward": 0.0,
            "connectivity_bonus": float(connectivity_bonus),
            "connected_load_fraction": float(connected_load_fraction),
            "fem_reward": float(fem_reward) if fem_reward is not None else 0.0,
            "island_penalty": float(island_penalty),
            "loose_penalty": calculate_island_penalty(1, loose_voxels, total_voxels, penalty_per_island=0.0)
            if loose_voxels > 0
            else 0.0,
            "volume_penalty": 0.0,
            "validity_penalty": -1.0 if fem_collapsed else 0.0,
            "n_islands": int(n_islands),
            "loose_voxels": int(loose_voxels),
            "disconnected_volume_fraction": loose_voxels / total_voxels if total_voxels > 0 else 0.0,
            "total": (float(fem_reward) if fem_reward is not None else float(connectivity_bonus)) - float(island_penalty),
        }

        value_target = (
            float(max(-1.0, min(1.0, fem_reward - island_penalty)))
            if (cur_phase == Phase.REFINEMENT and fem_reward is not None)
            else None
        )

        record_step(
            db_path,
            state,
            result,
            float(raw_net_val),
            policy_add,
            policy_remove,
            island_analysis=island_analysis,
            compliance_fem=compliance,
            max_displacement=max_disp,
            island_penalty=island_penalty,
            volume_fraction=vol_frac,
            reward_components=reward_components,
            executed_actions=executed_actions,
            connected_load_fraction=connected_load_fraction,
            value_target=value_target,
            fem_reward=fem_reward,
            displacement_map=displacement_map,
            executed_action_stats=executed_action_stats,
            sed_map=sed_map,
        )
        last_recorded_step = state.current_step

        if fem_collapsed:
            if config.verbose:
                print(f"\n>>> Physical Collapse / Disconnection in Phase 2 at step {state.current_step}! <<<")
            final_score = -1.0
            end_reason = "COLLAPSE"
            state.current_step += 1
            break

        if stopped_by_mcts:
            final_score = float(max(-1.0, min(1.0, (fem_reward or -1.0) - island_penalty)))
            end_reason = "MCTS_STOP"
            state.current_step += 1
            break

        if cur_phase == Phase.REFINEMENT:
            phase2_steps_run += 1
            if vol_frac >= config.p2_remove_min_vol:
                p2_steps_in_band += 1
            p2_add_actions += sum(1 for c, _, _, _ in executed_actions if c == 0)
            p2_rem_actions += sum(1 for c, _, _, _ in executed_actions if c == 1)

        if executed_actions:
            apply_micro_batch(state, executed_actions)
            if cur_phase == Phase.REFINEMENT and next_cand_fem is not None and next_cand_fem.valid and next_cand_isl is not None:
                cached_p2_eval = (_density_hash(state.density), next_cand_fem, next_cand_isl)

        if cur_phase == Phase.REFINEMENT:
            terminal_reward = get_phase2_terminal_reward(
                state.density,
                state.load_config,
                bc_masks=bc_tuple,
                forces=force_tuple,
                max_vol_frac=config.p2_max_vol_terminal,
            )
            if terminal_reward is not None:
                if config.verbose:
                    print(f"\n>>> Terminal state detected: reward={terminal_reward} <<<")
                final_score = float(terminal_reward)
                end_reason = "TERMINAL"
                state.current_step += 1
                break

            post_h = _density_hash(state.density)
            if phase2_steps_run >= config.p2_min_stop_steps and post_h in seen_p2_hashes:
                end_reason = "CYCLE_DETECTED"
                state.current_step += 1
                break

            if p2_no_improve_streak >= eff_p2_patience:
                end_reason = "REWARD_CONVERGENCE"
                state.current_step += 1
                break

            if phase2_steps_run >= config.max_phase2_steps:
                end_reason = "MAX_PHASE2_STEPS"
                state.current_step += 1
                break

        # Clean tree/DAG advancement across both macro-edges and unitary branches
        if executed_actions and not adopted_probe and not batch_filtered_by_bfs:
            if (
                current_config.macro_action_mode
                and chosen_tree_action is not None
                and not is_stop_action(chosen_tree_action)
                and mcts_wrapper.step(chosen_tree_action)
            ):
                tree_reuse_hits += 1
                if cur_phase == Phase.GROWTH:
                    mcts_wrapper.eval_cache = {}
            elif len(pv_branches) == 1 and pv_branches[0]:
                reused_all = True
                for act, _, _ in pv_branches[0]:
                    if not mcts_wrapper.step(act):
                        reused_all = False
                        break
                if reused_all:
                    tree_reuse_hits += 1
                if cur_phase == Phase.GROWTH:
                    mcts_wrapper.eval_cache = {}
            elif not pv_branches and len(executed_actions) == 1:
                if mcts_wrapper.step(executed_actions[0]):
                    tree_reuse_hits += 1
                if cur_phase == Phase.GROWTH:
                    mcts_wrapper.eval_cache = {}
            else:
                if cur_phase == Phase.GROWTH:
                    mcts_wrapper.reset()
                else:
                    mcts_wrapper.clear_tree()
        else:
            if cur_phase == Phase.GROWTH:
                mcts_wrapper.reset()
            else:
                mcts_wrapper.clear_tree()

        if cur_phase == Phase.GROWTH:
            if check_phase_transition(state):
                phase1_steps_to_connect = state.current_step + 1
                if config.verbose:
                    print(f"\n>>> Phase Transition at step {phase1_steps_to_connect}! <<<")
                state.phase = Phase.REFINEMENT
                state.is_connected = True
                state.compliance_history = []
                mcts_wrapper.reset()
            elif p1_no_improve >= eff_p1_patience and state.current_step + 1 >= eff_p1_patience:
                final_score = -1.0
                end_reason = "PHASE1_STAGNATION"
                state.current_step += 1
                break
            elif state.current_step + 1 >= eff_max_p1_steps:
                if config.verbose:
                    print(f"\n>>> Phase 1 timeout at step {state.current_step + 1} <<<")
                final_score = -1.0
                end_reason = "PHASE1_TIMEOUT"
                state.current_step += 1
                break

        if cur_phase == Phase.REFINEMENT and fem_reward is not None:
            final_score = float(max(-1.0, min(1.0, fem_reward - island_penalty)))
        else:
            final_score = float(max(-1.0, min(1.0, raw_net_val)))

        step_time = time.time() - step_start
        if config.verbose and state.current_step % 10 == 0:
            comp_str = f"C: {compliance:.1f}" if compliance is not None else "C: ---"
            print(
                f"Step {state.current_step:4d} | Phase: {cur_phase.value:10s} | "
                f"V: {raw_net_val:+.3f} | {comp_str} | Vol: {vol_frac:.3f} | "
                f"Isl: {n_islands} | B: {connectivity_bonus:.2f} | T: {step_time:.1f}s"
            )

        state.current_step += 1

    # Restore best verified Phase-2 state if terminal v4.4 state regressed or collapsed
    if (
        use_v44
        and best_p2_density is not None
        and best_p2_hash is not None
        and best_p2_fem_res is not None
        and best_p2_isl is not None
    ):
        cur_end_h = _density_hash(state.density)
        if cur_end_h != best_p2_hash:
            end_is_better = False
            end_isl = (
                cached_p2_eval[2]
                if (cached_p2_eval is not None and cached_p2_eval[0] == cur_end_h)
                else analyze_structure_islands(state.density, state.load_config, bc_masks=bc_tuple, forces=force_tuple)
            )
            if end_isl["is_connected"]:
                end_fem = (
                    cached_p2_eval[1]
                    if (cached_p2_eval is not None and cached_p2_eval[0] == cur_end_h)
                    else evaluate_main_island(
                        state.density,
                        state.load_config,
                        end_isl["main_island_mask"],
                        bc_type=bc_type,
                        backend=config.fem_backend,
                        bc_masks=bc_masks_arg,
                        forces=forces_arg,
                        compute_sed=config.record_sed_map,
                    )
                )
                if end_fem.valid:
                    end_vol = float(np.mean(state.density > 0.5))
                    end_r = float(
                        calculate_reward(
                            float(end_fem.compliance),
                            end_vol,
                            True,
                            float(end_fem.max_displacement),
                        )
                    )
                    end_vox = int((state.density > 0.5).sum())
                    end_pen = calculate_island_penalty(end_isl["n_islands"], end_isl["loose_voxels"], end_vox)
                    end_total = float(max(-1.0, min(1.0, end_r - end_pen))) if end_r > -1.0 else -1.0
                    cached_p2_eval = (cur_end_h, end_fem, end_isl)
                    if end_total >= best_p2_score - 1e-4:
                        end_is_better = True
            if not end_is_better:
                state.density = best_p2_density.copy()
                cached_p2_eval = (best_p2_hash, best_p2_fem_res, best_p2_isl)
                restored_best_final = True
                if state.current_step == last_recorded_step:
                    state.current_step += 1

    # Record final post-action terminal snapshot grounded in real FEM
    isl_final = analyze_structure_islands(
        state.density, state.load_config, bc_masks=bc_tuple, forces=force_tuple
    )
    vol_final = float(np.mean(state.density > 0.5))
    vox_final = int((state.density > 0.5).sum())
    isl_pen_final = calculate_island_penalty(isl_final["n_islands"], isl_final["loose_voxels"], vox_final)
    _, conn_frac_final = calculate_connectivity_reward(state.density, bc_tuple, force_tuple)

    comp_final: Optional[float] = None
    max_disp_final: Optional[float] = None
    fem_reward_final: Optional[float] = None
    disp_map_final: Optional[np.ndarray] = None
    sed_map_final: Optional[np.ndarray] = None
    if isl_final["is_connected"]:
        if cached_p2_eval is not None and cached_p2_eval[0] == _density_hash(state.density):
            fem_res_f = cached_p2_eval[1]
        else:
            fem_res_f = evaluate_main_island(
                state.density,
                state.load_config,
                isl_final["main_island_mask"],
                bc_type=bc_type,
                backend=config.fem_backend,
                bc_masks=bc_masks_arg,
                forces=forces_arg,
                compute_sed=config.record_sed_map,
            )
        if fem_res_f.valid:
            comp_final = float(fem_res_f.compliance)
            max_disp_final = float(fem_res_f.max_displacement)
            disp_map_final = fem_res_f.displacement_map if config.record_displacement_map else None
            sed_map_final = fem_res_f.sed_map if config.record_sed_map else None
            fem_reward_final = float(calculate_reward(comp_final, vol_final, True, max_disp_final))
            last_valid_compliance = comp_final
            final_score = float(max(-1.0, min(1.0, fem_reward_final - isl_pen_final)))
            if final_score > best_p2_score:
                best_p2_score = final_score
                best_p2_compliance = comp_final
                best_p2_volume = vol_final
                best_p2_step = state.current_step
        else:
            final_score = -1.0
    else:
        final_score = -1.0

    state.is_connected = bool(isl_final["is_connected"])

    if state.current_step != last_recorded_step:
        st_final = build_state_tensor(state.density, bc_tuple, force_tuple)
        raw_val_final, pa_final, pr_final, _ = _raw_predict_with_optional_op(
            model, st_final, state.domain_mask
        )
        dummy_res = SearchResult(
            actions=[],
            visit_distribution={},
            root_value=float(raw_val_final),
            num_simulations=0,
            root=None,
        )
        rc_final = {
            "base_reward": 0.0,
            "connectivity_bonus": 0.0,
            "connected_load_fraction": float(conn_frac_final),
            "fem_reward": float(fem_reward_final) if fem_reward_final is not None else -1.0,
            "island_penalty": float(isl_pen_final),
            "loose_penalty": 0.0,
            "volume_penalty": 0.0,
            "validity_penalty": 0.0 if isl_final["is_connected"] else -1.0,
            "n_islands": int(isl_final["n_islands"]),
            "loose_voxels": int(isl_final["loose_voxels"]),
            "disconnected_volume_fraction": isl_final["loose_voxels"] / vox_final if vox_final > 0 else 0.0,
            "total": float(final_score),
        }
        record_step(
            db_path,
            state,
            dummy_res,
            float(raw_val_final),
            pa_final,
            pr_final,
            island_analysis=isl_final,
            compliance_fem=comp_final,
            max_displacement=max_disp_final,
            island_penalty=isl_pen_final,
            volume_fraction=vol_final,
            reward_components=rc_final,
            executed_actions=[],
            connected_load_fraction=conn_frac_final,
            value_target=float(final_score) if isl_final["is_connected"] else -1.0,
            fem_reward=fem_reward_final,
            displacement_map=disp_map_final,
            executed_action_stats=None,
            sed_map=sed_map_final,
        )

    total_recorded_steps = state.current_step + 1
    total_time = time.time() - start_time
    if config.verbose:
        print(f"\n{'='*60}")
        print(
            f"Episode Complete ({end_reason}, T{tier}:{family})! Steps={total_recorded_steps}, Phase={state.phase.value}, "
            f"Score={final_score:.4f}, Best={best_p2_score:.4f}, Vol={vol_final:.3f}, C={comp_final}, Time={total_time:.1f}s"
        )
        print(f"{'='*60}")

    update_game_final(
        db_path=db_path,
        game_id=state.game_id,
        final_score=final_score,
        final_compliance=last_valid_compliance,
        final_volume=vol_final,
        total_steps=total_recorded_steps,
    )
    backpropagate_value_targets(
        db_path,
        state.game_id,
        use_best_of_episode=config.use_best_of_episode_targets,
    )

    stats = {
        "game_id": state.game_id,
        "tier": int(tier),
        "family": str(family),
        "resolution": list(state.density.shape),
        "bc_type": bc_type,
        "load_config": dict(state.load_config),
        "end_reason": end_reason,
        "connected_final": bool(isl_final["is_connected"]),
        "reached_phase2": bool(phase1_steps_to_connect is not None or state.phase == Phase.REFINEMENT),
        "phase1_steps": phase1_steps_to_connect,
        "phase2_steps": phase2_steps_run,
        "total_steps": total_recorded_steps,
        "final_score": float(final_score),
        "best_score": float(best_p2_score) if best_p2_score > -float("inf") else float(final_score),
        "best_step": best_p2_step,
        "best_compliance": best_p2_compliance,
        "best_volume": best_p2_volume,
        "final_compliance": comp_final,
        "final_volume": float(vol_final),
        "p2_add_actions": p2_add_actions,
        "p2_rem_actions": p2_rem_actions,
        "probes_run": probes_run,
        "probes_adopted": probes_adopted,
        "trust_rejects": trust_rejects,
        "cycle_avoided": cycle_avoided,
        "grace_saves": grace_saves,
        "tree_reuse_hits": tree_reuse_hits,
        "dag_transpositions": int(mcts_wrapper.total_dag_hits),
        "rollbacks_to_best": rollbacks_to_best,
        "restored_best_final": restored_best_final,
        "bp_p1_valid": bool(bp_p1_valid),
        "bp_p1_source_used": str(bp_p1_source_used),
        "bp_p1_vol": float(bp_p1_stats.get("bp_vol", 0.0)),
        "bp_p1_core_voxels": int(bp_p1_stats.get("bp_core_voxels", 0)),
        "p2_start_compliance": round(float(p2_start_compliance), 2) if p2_start_compliance is not None else None,
        "v55_closure_tried": int(v55_closure_tried),
        "v55_closure_wins": int(v55_closure_wins),
        "elapsed_sec": round(total_time, 2),
    }
    return state.game_id, float(final_score), total_recorded_steps, stats


def run_episode_with_stats(
    model: AlphaBuilderInference,
    db_path: Path,
    config: EpisodeConfig,
    load_config: Optional[Dict[str, Any]] = None,
    scenario: Optional[SelfPlayScenario] = None,
) -> Tuple[str, float, int, Dict[str, Any]]:
    """Run a fresh self-play episode with optional `SelfPlayScenario` or `load_config` and return telemetry."""
    rng = random.Random(config.seed) if config.seed is not None else None
    if scenario is not None:
        res = scenario.resolution
        cfg = dict(scenario.load_config)
        resolved_bc = scenario.bc_type
        bc_masks = scenario.bc_masks
        forces = scenario.forces
        domain_mask = scenario.domain_mask
        tier = scenario.tier
        family = scenario.family
    else:
        res = config.resolution
        cfg = dict(load_config) if load_config is not None else None
        if cfg is None:
            scen = sample_curriculum_scenario(
                generation=config.generation,
                tier_weights=config.tier_weights,
                rng=rng,
            )
            res = scen.resolution
            cfg = dict(scen.load_config)
            resolved_bc = scen.bc_type
            bc_masks = scen.bc_masks
            forces = scen.forces
            domain_mask = scen.domain_mask
            tier = scen.tier
            family = scen.family
        else:
            resolved_bc = str(cfg.get("bc_type", config.bc_type)).upper()
            cfg["bc_type"] = resolved_bc
            bc_masks = None
            forces = None
            domain_mask = None
            tier = 0
            family = "custom"

    state = create_empty_state(
        resolution=res,
        load_config=cfg,
        bc_type=resolved_bc,
        bc_masks=bc_masks,
        forces=forces,
        domain_mask=domain_mask,
    )
    engine_name = getattr(
        model,
        "architecture",
        "swin-unetr" if getattr(model, "use_swin", False) else "simple",
    )
    game_info = GameInfo(
        game_id=state.game_id,
        neural_engine=engine_name,
        checkpoint_version=f"selfplay-gen{config.generation}-T{tier}",
        bc_masks=state.bc_masks,
        forces=state.forces,
        load_config=state.load_config,
        bc_type=resolved_bc,
        resolution=res,
        final_compliance=None,
        final_volume=None,
        total_steps=0,
        initial_cantilever_problem_real_scale_factor=500000.0,
        stiffness_E=200e9,
        domain_mask=state.domain_mask,
    )
    save_game(db_path, game_info)
    return _run_episode_loop(state, model, db_path, config, tier=tier, family=family)


def run_episode(
    model: AlphaBuilderInference,
    db_path: Path,
    config: EpisodeConfig,
    load_config: Optional[Dict[str, Any]] = None,
    scenario: Optional[SelfPlayScenario] = None,
) -> Tuple[str, float, int]:
    """Run a fresh self-play episode."""
    game_id, score, steps, _ = run_episode_with_stats(
        model, db_path, config, load_config=load_config, scenario=scenario
    )
    return game_id, score, steps


def resume_episode(
    model: AlphaBuilderInference,
    db_path: Path,
    game_id: str,
    config: EpisodeConfig,
) -> Tuple[str, float, int]:
    """Resume an interrupted self-play episode cleanly from the last recorded step."""
    game_info = load_game(db_path, game_id)
    if game_info is None:
        raise ValueError(f"Game {game_id} not found in database")

    last_step = get_last_step(db_path, game_id)
    if last_step is None:
        raise ValueError(f"Game {game_id} has no recorded steps to resume from")

    last_game_step = load_game_step(db_path, game_id, last_step, game_info.resolution)
    if last_game_step is None:
        raise ValueError(f"Could not load step {last_step} for game {game_id}")

    load_cfg = dict(game_info.load_config)
    load_cfg.setdefault("bc_type", game_info.bc_type)

    state = EpisodeState(
        density=last_game_step.density.copy(),
        bc_masks=game_info.bc_masks.copy(),
        forces=game_info.forces.copy(),
        load_config=load_cfg,
        current_step=last_step + 1,
        phase=last_game_step.phase,
        is_connected=last_game_step.is_connected,
        game_id=game_id,
        compliance_history=[],
        domain_mask=game_info.domain_mask.copy() if game_info.domain_mask is not None else None,
    )

    if last_game_step.selected_actions:
        actions = [
            (a.channel, a.x, a.y, a.z) for a in last_game_step.selected_actions
        ]
        apply_micro_batch(state, actions)

    if state.phase == Phase.GROWTH and check_phase_transition(state):
        state.phase = Phase.REFINEMENT
        state.is_connected = True

    gid, score, steps, _ = _run_episode_loop(state, model, db_path, config)
    return gid, score, steps
