"""Pure-NumPy Phase-2 expansion, SED probe mode, and trust-region helpers for Stage 6 v4.2."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


def select_sed_probe_mode(
    vol_frac: float,
    remove_min_vol: float = 0.105,
    expand_target_vol: float = 0.130,
    carve_high_vol: float = 0.165,
) -> Tuple[str, float]:
    """
    Select counterfactual SED probe tag and target removal fraction for `vol_frac`:
    - `vol_frac < remove_min_vol`   -> `sed_expand_topk`    (0.00 remove, pure outer-SED ADD)
    - `vol_frac < expand_target_vol` -> `sed_grow_swap_topk` (0.25 remove / 0.75 ADD)
    - `vol_frac > carve_high_vol`    -> `sed_carve_topk`     (0.67 remove / 0.33 ADD)
    - intermediate volumes           -> `sed_hybrid_topk`    (0.50 remove / 0.50 ADD)
    """
    v = float(vol_frac)
    if v < float(remove_min_vol):
        return "sed_expand_topk", 0.0
    if v < float(expand_target_vol):
        return "sed_grow_swap_topk", 0.25
    if v > float(carve_high_vol):
        return "sed_carve_topk", 2.0 / 3.0
    return "sed_hybrid_topk", 0.50


def is_trust_region_accepted(
    cand_connected: bool,
    cand_valid: bool,
    cand_collapsed: bool,
    cand_score: float,
    cur_score: float,
    cand_compliance: Optional[float],
    cur_compliance: Optional[float],
    in_grace_cur: bool = False,
    drop_tol: float = 0.08,
    comp_mult: float = 1.80,
    best_score: Optional[float] = None,
    best_compliance: Optional[float] = None,
    best_drop_tol: Optional[float] = None,
    best_comp_mult: Optional[float] = None,
) -> bool:
    """
    Validate a Phase-2 candidate move against physical trust-region guards so thin-beam
    neck throttling (`52k -> 637k J`), catastrophic drops, or cumulative drift away from
    the best verified Phase-2 state are rejected before state mutation.
    """
    if not cand_connected or not cand_valid or cand_collapsed:
        return False
    if in_grace_cur:
        return bool(float(cand_score) >= float(cur_score) - 0.02)
    if float(cand_score) < float(cur_score) - float(drop_tol):
        return False
    if (
        cur_compliance is not None
        and cand_compliance is not None
        and float(cur_compliance) > 0.0
        and float(cand_compliance) > float(comp_mult) * float(cur_compliance)
    ):
        return False
    if (
        best_score is not None
        and best_drop_tol is not None
        and float(best_score) > -0.99
        and float(cand_score) < float(best_score) - float(best_drop_tol)
    ):
        return False
    if (
        best_compliance is not None
        and best_comp_mult is not None
        and cand_compliance is not None
        and float(best_compliance) > 0.0
        and float(cand_compliance) > float(best_comp_mult) * float(best_compliance)
    ):
        return False
    return True


def build_scaled_p2_schedule(
    base_schedule: Tuple[int, ...],
    domain_size: int,
) -> List[int]:
    """
    Scale a Phase-2 coarse-to-fine batch schedule monotonically by domain size
    (`(domain_size / 16384)**(1/3)`), preserving exact values at canonical `64x32x8`.
    """
    scale = (float(max(1, int(domain_size))) / 16384.0) ** (1.0 / 3.0)
    out: List[int] = []
    for v in base_schedule:
        scaled = max(2, int(round(float(v) * scale)))
        if not out or scaled < out[-1]:
            out.append(scaled)
    return out or [4]


def extract_resume_incumbent(
    history: Sequence[Dict[str, Any]],
) -> Tuple[Optional[int], Optional[float]]:
    """
    Recover `(incumbent_ood_conn, incumbent_combo_score)` from the last promoted generation
    in a prior self-play evolution history (falling back to the final entry if none is marked
    promoted).
    """
    if not history:
        return None, None
    chosen = next((e for e in reversed(history) if e.get("promoted", True)), history[-1])
    ext = chosen.get("eval_canonical_extended") or chosen.get("eval_canonical_30x8") or {}
    ood = chosen.get("eval_ood_g1_g4") or {}
    ood_conn = int(ood["n_connected"]) if ood.get("n_connected") is not None else None
    ext_sc = ext.get("mean_score")
    ood_sc = ood.get("mean_score")
    if ext_sc is not None and ood_sc is not None:
        combo_score: Optional[float] = 0.5 * float(ext_sc) + 0.5 * float(ood_sc)
    elif ext_sc is not None:
        combo_score = float(ext_sc)
    else:
        combo_score = None
    return ood_conn, combo_score


def select_v44_pure_probe_mode(
    vol_frac: float,
    compliance: Optional[float] = None,
    rng: Optional[Any] = None,
) -> str:
    """
    Select pure (non-SWAP) counterfactual SED probe mode for Stage 6 v4.4:
    - When compliance <= 51.7947 (KKT saturation C/25 >= 2.07), always thin low-SED interior (`sed_core_carve_pure`).
    - Below 11.0% volume, bias 75/25 toward outer-flange reinforcement (`sed_flange_add_pure`).
    - Above 16.5% volume, bias 88/12 toward interior hollowing (`sed_core_carve_pure`).
    - Above 14.5% volume, bias 75/25 toward interior hollowing (`sed_core_carve_pure`).
    - In the intermediate band, bias 60/40 toward interior hollowing (`sed_core_carve_pure`).
    """
    if compliance is not None and float(compliance) <= 51.7947:
        return "sed_core_carve_pure"
    u = float(rng.random()) if rng is not None else 0.5
    v = float(vol_frac)
    if v < 0.110:
        return "sed_flange_add_pure" if u < 0.75 else "sed_core_carve_pure"
    if v > 0.165:
        return "sed_core_carve_pure" if u < 0.88 else "sed_flange_add_pure"
    if v > 0.145:
        return "sed_core_carve_pure" if u < 0.75 else "sed_flange_add_pure"
    return "sed_core_carve_pure" if u < 0.60 else "sed_flange_add_pure"


def select_v45_pure_probe_mode(
    vol_frac: float,
    compliance: Optional[float] = None,
    rng: Optional[Any] = None,
) -> str:
    """
    Select pure (non-SWAP) counterfactual SED probe mode for Stage 6 v4.5:
    - When compliance <= 51.7947, always thin low-SED interior (`sed_core_carve_pure`).
    - Below 11.0% volume: 75/25 flange add (`sed_flange_add_pure`).
    - 11.0%..12.5% volume: 50/50 balanced.
    - 12.5%..14.5% volume: 70/30 interior hollowing (`sed_core_carve_pure`).
    - 14.5%..16.0% volume: 85/15 interior hollowing (`sed_core_carve_pure`).
    - Above 16.0% volume: 92/8 interior hollowing (`sed_core_carve_pure`).
    """
    if compliance is not None and float(compliance) <= 51.7947:
        return "sed_core_carve_pure"
    u = float(rng.random()) if rng is not None else 0.5
    v = float(vol_frac)
    if v < 0.110:
        return "sed_flange_add_pure" if u < 0.75 else "sed_core_carve_pure"
    if v < 0.125:
        return "sed_core_carve_pure" if u < 0.50 else "sed_flange_add_pure"
    if v < 0.145:
        return "sed_core_carve_pure" if u < 0.70 else "sed_flange_add_pure"
    if v < 0.160:
        return "sed_core_carve_pure" if u < 0.85 else "sed_flange_add_pure"
    return "sed_core_carve_pure" if u < 0.92 else "sed_flange_add_pure"


def should_allow_p2_stop(
    phase2_steps_run: int,
    vol_frac: float,
    p2_steps_in_band: int,
    p2_no_improve_streak: int,
    min_stop_steps: int,
    min_stop_vol: float,
    min_stop_steps_after_vol: int,
    min_stop_no_improve: int,
    overweight_vol_thresh: Optional[float] = None,
    overweight_no_improve: int = 22,
) -> bool:
    """
    Unified Phase-2 `MCTS_STOP` eligibility gate shared between self-play and evaluation.

    When `overweight_vol_thresh` is set (Stage 6 v4.5), prevents premature termination on
    overweight solid beams (`vol_frac > overweight_vol_thresh`) unless genuine prolonged
    stagnation (`p2_no_improve_streak >= overweight_no_improve`) has occurred.
    """
    if int(phase2_steps_run) < int(min_stop_steps):
        return False
    if float(vol_frac) < float(min_stop_vol):
        return False
    if int(p2_steps_in_band) < int(min_stop_steps_after_vol):
        return False
    if int(p2_no_improve_streak) < int(min_stop_no_improve):
        return False
    if overweight_vol_thresh is not None and float(vol_frac) > float(overweight_vol_thresh):
        return int(p2_no_improve_streak) >= int(overweight_no_improve)
    return True


def _gaussian_filter_3d_zero(arr: Any, sigma: float) -> Any:
    """Apply zero-padded 3D isotropic Gaussian smoothing (SciPy if installed, else pure NumPy)."""
    import numpy as np

    data = np.asarray(arr, dtype=np.float64)
    sig = float(sigma)
    if sig <= 0.0:
        return data.copy()
    try:
        from scipy import ndimage  # type: ignore[import-untyped]

        return ndimage.gaussian_filter(data, sigma=sig, mode="constant", cval=0.0)
    except ImportError:
        radius = max(1, int(round(3.0 * sig)))
        xs = np.arange(-radius, radius + 1, dtype=np.float64)
        k = np.exp(-0.5 * (xs / sig) ** 2)
        k /= max(float(k.sum()), 1e-12)
        out = data
        for axis in range(3):
            out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), axis, out)
        return out


def compute_beso_filtered_sed(
    density: Any,
    sed_map: Any,
    sigma: float = 1.15,
) -> Any:
    """
    Compute solid-normalized 3D Gaussian-filtered Strain Energy Density sensitivity
    (discrete equivalent of Huang & Xie 2007/2010 BESO 3D spatial sensitivity filter).
    """
    import numpy as np

    solid = (np.asarray(density) > 0.5).astype(np.float64)
    sed_pos = np.maximum(np.asarray(sed_map, dtype=np.float64), 0.0)
    num = _gaussian_filter_3d_zero(sed_pos * solid, sigma=sigma)
    den = _gaussian_filter_3d_zero(solid, sigma=sigma)
    return num / np.maximum(den, 1e-8)


def select_v50_rem_batch_sizes(
    action_batch_size: int,
    domain_size: int,
    vol_frac: float,
) -> Tuple[int, int]:
    """
    Choose `(k_main, k_safe)` voxel counts for Stage 6 v5.0 training-only BESO-filtered
    removal candidates so single-shot removals never tear thin shear webs (preventing
    the `K=48` compliance explosions observed in v4.5 self-play probes).
    """
    scale = (float(max(1, int(domain_size))) / 16384.0) ** (1.0 / 3.0)
    base_cap = 20 if float(vol_frac) >= 0.155 else (16 if float(vol_frac) >= 0.125 else 12)
    k_cap = max(8, int(round(float(base_cap) * scale)))
    k_main = max(4, min(int(action_batch_size), k_cap))
    k_safe = max(4, k_main // 2)
    return k_main, k_safe


def compute_blueprint_growth_fields(
    bp_prob: Any,
    bc_masks: Tuple[Any, Any, Any],
    forces: Tuple[Any, Any, Any],
    load_config: Dict[str, Any],
    domain_mask: Optional[Any] = None,
    prob_thresh: float = 0.30,
    min_vol: float = 0.04,
    max_vol: float = 0.32,
    adaptive_lean: bool = True,
    target_max_vol: float = 0.22,
) -> Tuple[bool, Optional[Any], Optional[Any], Dict[str, Any]]:
    """
    Validate a step-0 neural `Blueprint` probability field (ZERO FEM, pure BFS) and
    extract `(bp_valid, bp_target, bp_core_void, stats)` for training-only Phase-1 growth:
    - `bp_target`: float32 probability map restricted to the connected main island
    - `bp_core_void`: bool mask of enclosed low-probability interior voxels sitting
      between separated vertical chords (prevents Phase 1 from collapsing into a solid core)

    When `adaptive_lean=True`, sweeps descending probability thresholds from strict (`0.60`)
    to loose (`prob_thresh - 0.08`) and picks the leanest connected skeleton under
    `target_max_vol` (falling back to `max_vol`), preventing soft probability halos from
    inflating volume on cured neural blueprints.
    """
    import numpy as np
    from .reward import analyze_structure_islands

    bp = np.clip(np.asarray(bp_prob, dtype=np.float32), 0.0, 1.0)
    if domain_mask is not None:
        bp = bp * (np.asarray(domain_mask) > 0.5).astype(np.float32)

    if adaptive_lean:
        raw_thrs = [0.60, 0.50, 0.42, float(prob_thresh), max(0.20, float(prob_thresh) - 0.08)]
        thrs = sorted({round(t, 4) for t in raw_thrs if t > 0.0}, reverse=True)
        vol_caps = (min(float(target_max_vol), float(max_vol)), float(max_vol))
    else:
        thrs = [float(prob_thresh), max(0.20, float(prob_thresh) - 0.08)]
        vol_caps = (float(max_vol),)

    chosen_mask = None
    chosen_isl = None
    chosen_thresh = float(prob_thresh)
    for v_cap in vol_caps:
        for thr in thrs:
            m = bp >= thr
            vol = float(m.mean())
            if vol < float(min_vol) or vol > v_cap:
                continue
            isl = analyze_structure_islands(
                m.astype(np.float32), load_config, bc_masks=bc_masks, forces=forces
            )
            if isl["is_connected"]:
                chosen_mask = m
                chosen_isl = isl
                chosen_thresh = thr
                break
        if chosen_mask is not None:
            break

    if chosen_mask is None or chosen_isl is None:
        return (
            False,
            None,
            None,
            {
                "bp_valid": False,
                "bp_vol": float((bp >= float(prob_thresh)).mean()),
                "bp_thresh": float(prob_thresh),
                "bp_core_voxels": 0,
            },
        )

    main_mask = np.asarray(chosen_isl["main_island_mask"], dtype=bool)
    bp_target = (bp * main_mask.astype(np.float32)).astype(np.float32)

    # Identify enclosed hollow core between top and bottom chords of `main_mask`
    nx, ny, nz = main_mask.shape
    bp_core_void = np.zeros((nx, ny, nz), dtype=bool)
    core_prob_cap = min(0.25, 0.55 * float(chosen_thresh))
    for ix in range(nx):
        for iz in range(nz):
            ys = np.where(main_mask[ix, :, iz])[0]
            if ys.size >= 2 and int(ys[-1] - ys[0]) >= 3:
                y_lo, y_hi = int(ys[0]) + 1, int(ys[-1])
                inner_void = (~main_mask[ix, y_lo:y_hi, iz]) & (bp[ix, y_lo:y_hi, iz] < core_prob_cap)
                bp_core_void[ix, y_lo:y_hi, iz] = inner_void

    if domain_mask is not None:
        bp_core_void &= np.asarray(domain_mask) > 0.5

    return (
        True,
        bp_target,
        bp_core_void,
        {
            "bp_valid": True,
            "bp_vol": float(main_mask.mean()),
            "bp_thresh": chosen_thresh,
            "bp_core_voxels": int(bp_core_void.sum()),
        },
    )


def split_blueprint_branches(
    bp_target: Any,
    bc_masks: Tuple[Any, Any, Any],
    forces: Tuple[Any, Any, Any],
    domain_mask: Optional[Any] = None,
    min_branch_voxels: int = 12,
) -> Tuple[Optional[Any], Optional[Any]]:
    """
    Training-only Stage 6 v5.5 helper: partition a connected Step-0 blueprint target into
    two opposing structural branches `(branch_a, branch_b)` so Phase-1 growth advances both
    chords (cantilever tension/compression chords) or both support arches (`BRIDGE_MBB`)
    in lockstep and closes them simultaneously at the load.
    """
    import numpy as np

    bp = np.asarray(bp_target, dtype=np.float32)
    active = bp > 0.20
    if domain_mask is not None:
        active = active & (np.asarray(domain_mask) > 0.5)
    if int(active.sum()) < 2 * int(min_branch_voxels):
        return None, None

    bc_any = (np.asarray(bc_masks[0]) > 0.5) | (np.asarray(bc_masks[1]) > 0.5) | (np.asarray(bc_masks[2]) > 0.5)
    fx = np.asarray(forces[0], dtype=np.float64)
    fy = np.asarray(forces[1], dtype=np.float64)
    fz = np.asarray(forces[2], dtype=np.float64)
    f_mag = np.sqrt(fx * fx + fy * fy + fz * fz)
    load_mask = f_mag > 1e-3
    sup_pts = np.argwhere(bc_any)
    load_pts = np.argwhere(load_mask)
    if sup_pts.size == 0 or load_pts.size == 0:
        return None, None

    nx, ny, nz = bp.shape
    gx, gy, gz = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )

    f_vec = np.array([fx[load_mask].sum(), fy[load_mask].sum(), fz[load_mask].sum()], dtype=np.float64)
    f_norm = float(np.linalg.norm(f_vec))
    u_f = f_vec / max(f_norm, 1e-9)
    c_sup = sup_pts.mean(axis=0)
    c_load = load_pts.mean(axis=0)
    span_vec = c_load - c_sup
    span_norm = float(np.linalg.norm(span_vec))

    if span_norm > 1e-3:
        u_span = span_vec / span_norm
        w = u_f - float(np.dot(u_f, u_span)) * u_span
        w_norm = float(np.linalg.norm(w))
        u_perp = (w / w_norm) if w_norm > 0.25 else (u_f if f_norm > 1e-6 else np.array([0.0, 1.0, 0.0]))
    else:
        u_perp = u_f if f_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
    if u_perp[int(np.argmax(np.abs(u_perp)))] < 0.0:
        u_perp = -u_perp

    # Detect multi-support bridge (two supports separated orthogonal to u_perp, e.g., BRIDGE_MBB)
    is_bridge = False
    sup_c0 = sup_c1 = None
    try:
        from scipy import ndimage  # type: ignore[import-untyped]

        sup_lbl, n_sup = ndimage.label(bc_any, structure=ndimage.generate_binary_structure(3, 3))
        if n_sup >= 2:
            centroids = [np.argwhere(sup_lbl == k).mean(axis=0) for k in range(1, n_sup + 1)]
            best_pair = None
            best_sep = -1.0
            for i in range(n_sup):
                for j in range(i + 1, n_sup):
                    dv = centroids[i] - centroids[j]
                    sep = float(np.linalg.norm(dv - float(np.dot(dv, u_perp)) * u_perp))
                    if sep > best_sep:
                        best_sep = sep
                        best_pair = (centroids[i], centroids[j])
            if best_pair is not None and best_sep > 0.45 * float(max(nx, ny)):
                is_bridge = True
                sup_c0, sup_c1 = best_pair
    except Exception:
        is_bridge = False

    # Exclude immediate 2-voxel halo around the load so branches measure independent chord arrival
    load_halo = np.zeros_like(active, dtype=bool)
    for lx, ly, lz in load_pts:
        x0, x1 = max(0, int(lx) - 2), min(nx, int(lx) + 3)
        y0, y1 = max(0, int(ly) - 2), min(ny, int(ly) + 3)
        z0, z1 = max(0, int(lz) - 2), min(nz, int(lz) + 3)
        load_halo[x0:x1, y0:y1, z0:z1] = True
    split_active = active & (~load_halo)
    if int(split_active.sum()) < 2 * int(min_branch_voxels):
        split_active = active

    if is_bridge and sup_c0 is not None and sup_c1 is not None:
        axis = sup_c1 - sup_c0
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        mid = 0.5 * (sup_c0 + sup_c1)
        proj = (gx - mid[0]) * axis[0] + (gy - mid[1]) * axis[1] + (gz - mid[2]) * axis[2]
        mask_a = split_active & (proj < 0.0)
        mask_b = split_active & (proj >= 0.0)
    else:
        perp_coord = gx * u_perp[0] + gy * u_perp[1] + gz * u_perp[2]
        p_vals = perp_coord[split_active]
        p_split = float(np.median(p_vals))
        mask_a = split_active & (perp_coord >= p_split)
        mask_b = split_active & (perp_coord < p_split)

    if int(mask_a.sum()) < int(min_branch_voxels) or int(mask_b.sum()) < int(min_branch_voxels):
        return None, None
    return (bp * mask_a.astype(np.float32)).astype(np.float32), (bp * mask_b.astype(np.float32)).astype(np.float32)


def _branch_load_frontier_distances(
    density_bool: Any,
    br_a: Any,
    br_b: Any,
    load_dist_field: Any,
) -> Tuple[float, float, float]:
    """Return `(dist_a, dist_b, max_branch_dist)` from each branch's grown frontier to load."""
    import numpy as np

    ldf = np.asarray(load_dist_field, dtype=np.float32)
    ba_m = np.asarray(br_a) > 0.0
    bb_m = np.asarray(br_b) > 0.0
    fin_a = ldf[ba_m & np.isfinite(ldf)]
    fin_b = ldf[bb_m & np.isfinite(ldf)]
    max_a = float(fin_a.max()) if fin_a.size > 0 else 64.0
    max_b = float(fin_b.max()) if fin_b.size > 0 else 64.0
    d_scale = max(max_a, max_b, 8.0)

    occ_a = density_bool & ba_m & np.isfinite(ldf)
    occ_b = density_bool & bb_m & np.isfinite(ldf)
    da = float(ldf[occ_a].min()) if np.any(occ_a) else max_a
    db = float(ldf[occ_b].min()) if np.any(occ_b) else max_b
    return da, db, d_scale


def compute_dynamic_branch_policy_bias(
    density: Any,
    bp_branches: Optional[Tuple[Optional[Any], Optional[Any]]],
    lag_gain: float = 1.60,
    lead_damp: float = 1.00,
    min_gap: float = 0.06,
    load_dist_field: Optional[Any] = None,
    arrival_sync: bool = False,
    load_gate_radius: float = 6.5,
    load_gate_damp: float = 5.0,
) -> Optional[Any]:
    """
    Training-only Stage 6 v5.5/v5.6 Phase-1 policy nudge: whenever one chord/support branch runs
    ahead of the other, boost `policy_add` logits on the lagging branch and damp the leading
    branch so both reach the load simultaneously.

    When `arrival_sync=True` (v5.6) and `load_dist_field` is supplied, synchronizes actual
    frontier distance-to-load (curing asymmetric cantilevers like S2/S3 where the shorter chord
    otherwise touches the load 8-15 voxels before the longer diagonal chord) and applies a
    strong load-halo brake to prevent premature single-chord arrival.
    """
    import numpy as np

    if bp_branches is None or bp_branches[0] is None or bp_branches[1] is None:
        return None
    br_a, br_b = bp_branches
    d_bool = np.asarray(density) > 0.5
    d = d_bool.astype(np.float32)
    fa = float(np.sum(d * br_a)) / max(float(np.sum(br_a)), 1e-6)
    fb = float(np.sum(d * br_b)) / max(float(np.sum(br_b)), 1e-6)
    gap = fa - fb

    bias = np.zeros_like(d, dtype=np.float32)
    has_signal = False

    if arrival_sync and load_dist_field is not None:
        ldf = np.asarray(load_dist_field, dtype=np.float32)
        da, db, d_scale = _branch_load_frontier_distances(d_bool, br_a, br_b, ldf)
        # Positive d_gap means branch A is closer to load than branch B (B is lagging in distance!)
        d_gap = (db - da) / max(d_scale, 1.0)
        eff_gap = d_gap if abs(d_gap) >= abs(gap) else gap
        if abs(eff_gap) > float(min_gap):
            scale = min(1.0, abs(eff_gap) / 0.16)
            if eff_gap > 0.0:
                bias += (scale * float(lag_gain) * 1.25) * (br_b > 0.0).astype(np.float32) - (scale * float(lead_damp)) * (br_a > 0.0).astype(np.float32)
            else:
                bias += (scale * float(lag_gain) * 1.25) * (br_a > 0.0).astype(np.float32) - (scale * float(lead_damp)) * (br_b > 0.0).astype(np.float32)
            has_signal = True

        # Load-halo arrival brake: hold the near-load chord outside the final halo until the lagging
        # chord catches up within `load_gate_radius + 2.5` voxels of the load!
        near_load = np.isfinite(ldf) & (ldf <= float(load_gate_radius))
        if da <= float(load_gate_radius) + 1.5 and (db - da) > 4.0 and db > float(load_gate_radius) + 1.5:
            gate_mask = near_load & (~(br_b > 0.0))
            bias[gate_mask] -= float(load_gate_damp)
            bias[br_b > 0.0] += 1.50
            has_signal = True
        elif db <= float(load_gate_radius) + 1.5 and (da - db) > 4.0 and da > float(load_gate_radius) + 1.5:
            gate_mask = near_load & (~(br_a > 0.0))
            bias[gate_mask] -= float(load_gate_damp)
            bias[br_a > 0.0] += 1.50
            has_signal = True
        return bias.astype(np.float32) if has_signal else None

    if abs(gap) <= float(min_gap):
        return None
    scale = min(1.0, abs(gap) / 0.20)
    if gap > 0.0:
        # Branch A is ahead -> boost lagging B, damp leading A
        bias = (scale * float(lag_gain)) * (br_b > 0.0).astype(np.float32) - (scale * float(lead_damp)) * (br_a > 0.0).astype(np.float32)
    else:
        bias = (scale * float(lag_gain)) * (br_a > 0.0).astype(np.float32) - (scale * float(lead_damp)) * (br_b > 0.0).astype(np.float32)
    return bias.astype(np.float32)


def compute_bp_closure_status(
    density: Any,
    bp_target: Optional[Any],
    compliance: Optional[float],
    phase2_steps_run: int,
    max_closure_steps: int = 20,
    comp_thresh: float = 4500.0,
    recall_thresh: float = 0.72,
) -> Tuple[bool, float]:
    """
    Training-only Stage 6 v5.5 Phase-2 detector for the "dangling 2nd chord" syndrome:
    returns `(needs_closure, bp_recall)` while early Phase 2 still has an unclosed branch
    of `bp_target` or elevated single-chord compliance (`C > comp_thresh`).
    """
    import numpy as np

    if bp_target is None:
        return False, 1.0
    bp_mask = np.asarray(bp_target) > 0.35
    bp_cnt = int(bp_mask.sum())
    if bp_cnt == 0:
        return False, 1.0
    d_mask = np.asarray(density) > 0.5
    recall = float(np.sum(d_mask & bp_mask)) / float(bp_cnt)
    high_c = compliance is not None and float(compliance) > float(comp_thresh)
    needs = bool(int(phase2_steps_run) < int(max_closure_steps) and (high_c or recall < float(recall_thresh)))
    return needs, recall


def compute_blueprint_p1_potential(
    density: Any,
    bp_target: Any,
    bp_core_void: Any,
    phi_geo: float,
    island_pen: float = 0.0,
    bp_branches: Optional[Tuple[Optional[Any], Optional[Any]]] = None,
    load_dist_field: Optional[Any] = None,
    arrival_sync: bool = False,
) -> float:
    """
    Training-only Phase-1 potential combining Blueprint Soft-F1 fidelity, geodesic
    support->load connectivity progress, neutral-core anti-fill penalty, and (in v5.5/v5.6
    when `bp_branches` is provided) dual-chord / multi-support arrival synchronization.
    """
    import numpy as np

    d_bool = np.asarray(density) > 0.5
    d = d_bool.astype(np.float32)
    d_sum = float(d.sum())
    bp_sum = float(np.asarray(bp_target, dtype=np.float32).sum())
    inter = float(np.sum(d * bp_target))
    soft_f1 = (2.0 * inter) / max(d_sum + bp_sum, 1e-6)
    core_leak = float(np.sum(d * bp_core_void)) / max(d_sum, 1.0)
    if bp_branches is not None and bp_branches[0] is not None and bp_branches[1] is not None:
        br_a, br_b = bp_branches
        fa = float(np.sum(d * br_a)) / max(float(np.sum(br_a)), 1e-6)
        fb = float(np.sum(d * br_b)) / max(float(np.sum(br_b)), 1e-6)
        if arrival_sync and load_dist_field is not None:
            da, db, d_scale = _branch_load_frontier_distances(d_bool, br_a, br_b, load_dist_field)
            pa = max(0.0, 1.0 - da / max(d_scale, 1.0))
            pb = max(0.0, 1.0 - db / max(d_scale, 1.0))
            sync_prog = 0.5 * min(fa, fb) + 0.5 * min(pa, pb)
            asym = 0.5 * abs(fa - fb) + 0.5 * abs(pa - pb)
            return float(0.40 * soft_f1 + 0.35 * sync_prog + 0.25 * float(phi_geo) - 0.45 * asym - 0.50 * core_leak - float(island_pen))
        sync_prog = min(fa, fb)
        asym = abs(fa - fb)
        return float(0.45 * soft_f1 + 0.30 * sync_prog + 0.25 * float(phi_geo) - 0.35 * asym - 0.50 * core_leak - float(island_pen))
    return float(0.65 * soft_f1 + 0.35 * float(phi_geo) - 0.50 * core_leak - float(island_pen))


def measure_blueprint_truss_quality(mask: Any) -> Tuple[float, float]:
    """
    Measure `(hollow_ratio_xy, inertia_y_norm)` on a binary 3D structure mask to detect
    whether a neural `blueprint_head` prediction has escaped the solid-spine local optimum
    into a wide-chord hollow truss (enabling automatic self-fading in Option 2 Path A).
    """
    import numpy as np

    m = np.asarray(mask) > 0.5
    if not np.any(m):
        return 0.0, 0.0
    xy = m.any(axis=2)
    hx: List[float] = []
    for ix in range(xy.shape[0]):
        ys = np.where(xy[ix])[0]
        if ys.size >= 3:
            span = int(ys[-1] - ys[0] + 1)
            hx.append((span - int(xy[ix, ys[0] : ys[-1] + 1].sum())) / float(span))
    hollow = float(np.mean(hx)) if hx else 0.0
    coords = np.argwhere(m)
    ny = m.shape[1]
    y_norm = (coords[:, 1].astype(np.float64) - (ny - 1) * 0.5) / max(1.0, (ny - 1) * 0.5)
    iy = float(np.mean(y_norm * y_norm)) if coords.size > 0 else 0.0
    return hollow, iy


def _dijkstra_3d_path(
    cost_grid: Any,
    valid_mask: Any,
    start_voxel: Tuple[int, int, int],
    goal_mask: Any,
) -> List[Tuple[int, int, int]]:
    """6-connected 3D Dijkstra shortest path strictly inside `valid_mask`."""
    import heapq
    import numpy as np

    nx, ny, nz = cost_grid.shape
    dist = np.full((nx, ny, nz), np.inf, dtype=np.float64)
    parent: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
    sx, sy, sz = start_voxel
    dist[sx, sy, sz] = 0.0
    pq: List[Tuple[float, int, int, int]] = [(0.0, sx, sy, sz)]
    nbrs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    end_v: Optional[Tuple[int, int, int]] = None
    while pq:
        d, x, y, z = heapq.heappop(pq)
        if d > dist[x, y, z]:
            continue
        if goal_mask[x, y, z]:
            end_v = (x, y, z)
            break
        for dx, dy, dz in nbrs:
            nx_, ny_, nz_ = x + dx, y + dy, z + dz
            if 0 <= nx_ < nx and 0 <= ny_ < ny and 0 <= nz_ < nz and valid_mask[nx_, ny_, nz_]:
                nd = d + float(cost_grid[nx_, ny_, nz_])
                if nd < dist[nx_, ny_, nz_]:
                    dist[nx_, ny_, nz_] = nd
                    parent[(nx_, ny_, nz_)] = (x, y, z)
                    heapq.heappush(pq, (nd, nx_, ny_, nz_))
    if end_v is None:
        return []
    path: List[Tuple[int, int, int]] = []
    cur: Optional[Tuple[int, int, int]] = end_v
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    return path


def build_euler_bernoulli_blueprint(
    bc_masks: Tuple[Any, Any, Any],
    forces: Tuple[Any, Any, Any],
    load_config: Dict[str, Any],
    domain_mask: Optional[Any] = None,
) -> Optional[Any]:
    """
    Training-only, 100% BESO-free, zero-FEM elementary structural mechanics Phase-1 guide
    (Stage 6 v5.3 Path A).

    Constructs a soft 3D probability field representing an optimal Euler-Bernoulli / Michell
    wide-chord bending envelope:
    - Places tension & compression chords along extreme outer fibers to maximize transverse
      moment of inertia `I = integral r_perp^2 dA`, tapering with bending moment `M(s)` toward
      the load while repelling the neutral axis so the interior core stays hollow.
    - For two-support bridge domains (`BRIDGE_MBB`), constructs an arch-and-tie envelope
      connecting both supports to the load(s) plus the opposing tension tie chord.
    - Uses 6-connected 3D Dijkstra strictly inside `domain_mask`, automatically routing
      cleanly around keepout obstacles, eccentric 3D loads, multi-point loads, and arbitrary
      3D resolutions in ~100 ms with ZERO BESO, ZERO SIMP, and ZERO FEM.
    """
    import numpy as np
    from scipy import ndimage

    bc_any = (np.asarray(bc_masks[0]) > 0.5) | (np.asarray(bc_masks[1]) > 0.5) | (np.asarray(bc_masks[2]) > 0.5)
    fx = np.asarray(forces[0], dtype=np.float64)
    fy = np.asarray(forces[1], dtype=np.float64)
    fz = np.asarray(forces[2], dtype=np.float64)
    f_mag = np.sqrt(fx * fx + fy * fy + fz * fz)
    load_mask = f_mag > 1e-3
    shape = bc_any.shape
    nx, ny, nz = shape
    valid = (np.ones(shape, dtype=bool) if domain_mask is None else (np.asarray(domain_mask) > 0.5)) | bc_any | load_mask

    sup_pts = np.argwhere(bc_any)
    load_pts = np.argwhere(load_mask)
    if sup_pts.size == 0 or load_pts.size == 0:
        return None

    conn26 = ndimage.generate_binary_structure(3, 3)
    sup_lbl, n_sup = ndimage.label(bc_any, structure=conn26)
    load_lbl, n_load = ndimage.label(load_mask, structure=conn26)

    f_vec = np.array([fx[load_mask].sum(), fy[load_mask].sum(), fz[load_mask].sum()], dtype=np.float64)
    f_norm = float(np.linalg.norm(f_vec))
    u_f = f_vec / max(f_norm, 1e-9)

    c_sup = sup_pts.mean(axis=0)
    c_load = load_pts.mean(axis=0)
    span_vec = c_load - c_sup
    span_norm = float(np.linalg.norm(span_vec))

    gx, gy, gz = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )

    if span_norm > 1e-3:
        u_span = span_vec / span_norm
        w = u_f - float(np.dot(u_f, u_span)) * u_span
        w_norm = float(np.linalg.norm(w))
        if w_norm > 0.25:
            u_perp = w / w_norm
        else:
            u_perp = u_f if f_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        u_perp = u_f if f_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if u_perp[int(np.argmax(np.abs(u_perp)))] < 0.0:
        u_perp = -u_perp

    perp_coord = gx * u_perp[0] + gy * u_perp[1] + gz * u_perp[2]
    p_min = float(perp_coord[valid].min())
    p_max = float(perp_coord[valid].max())
    p_mid = 0.5 * (p_min + p_max)

    is_bridge = False
    if n_sup >= 2:
        sup_centroids = [np.argwhere(sup_lbl == k).mean(axis=0) for k in range(1, n_sup + 1)]
        sep_ortho = [
            float(
                np.linalg.norm(
                    (sup_centroids[i] - sup_centroids[j])
                    - float(np.dot(sup_centroids[i] - sup_centroids[j], u_perp)) * u_perp
                )
            )
            for i in range(n_sup)
            for j in range(i + 1, n_sup)
        ]
        if sep_ortho and max(sep_ortho) > 0.45 * float(max(nx, ny)):
            is_bridge = True

    skel = np.zeros(shape, dtype=bool)
    z_load_mid = float(load_pts[:, 2].mean())

    def _pick_extreme_anchor(pts: np.ndarray, want_high: bool, z_pref: float) -> Tuple[int, int, int]:
        p_vals = pts[:, 0] * u_perp[0] + pts[:, 1] * u_perp[1] + pts[:, 2] * u_perp[2]
        target_p = float(p_vals.max()) if want_high else float(p_vals.min())
        cand = pts[np.abs(p_vals - target_p) <= 1.5]
        z_d = np.abs(cand[:, 2] - z_pref)
        best = cand[int(np.argmin(z_d))]
        return (int(best[0]), int(best[1]), int(best[2]))

    if is_bridge:
        sup_anchors: List[Tuple[int, int, int]] = []
        for k in range(1, n_sup + 1):
            pts_k = np.argwhere(sup_lbl == k)
            z_d = np.abs(pts_k[:, 2] - z_load_mid) + 0.1 * np.abs(pts_k[:, 0] - pts_k[:, 0].mean())
            a = pts_k[int(np.argmin(z_d))]
            sup_anchors.append((int(a[0]), int(a[1]), int(a[2])))
        arch_side = (-u_f) if f_norm > 1e-6 else u_perp
        arch_c = gx * arch_side[0] + gy * arch_side[1] + gz * arch_side[2]
        a_max = float(arch_c[valid].max())
        for a in sup_anchors:
            a_arr = np.array(a, dtype=np.float64)
            for lk in range(1, n_load + 1):
                l_mask_k = load_lbl == lk
                c_lk = np.argwhere(l_mask_k).mean(axis=0)
                span_d = float(np.linalg.norm(c_lk - a_arr))
                if span_d > 1e-3:
                    u_s = (c_lk - a_arr) / span_d
                    s_proj = np.clip(
                        ((gx - a[0]) * u_s[0] + (gy - a[1]) * u_s[1] + (gz - a[2]) * u_s[2]) / span_d,
                        0.0,
                        1.0,
                    )
                    a_start = float(np.dot(a_arr, arch_side))
                    a_end = float(np.dot(c_lk, arch_side))
                    a_env = (
                        a_start
                        + (a_end - a_start) * (s_proj ** 0.65)
                        + 0.5 * (a_max - max(a_start, a_end)) * (4.0 * s_proj * (1.0 - s_proj))
                    )
                    a_env = np.minimum(a_max - 1.0, a_env)
                    cost = 1.0 + 0.55 * np.abs(arch_c - a_env) + 0.30 * np.abs(gz - float(c_lk[2]))
                    for v in _dijkstra_3d_path(cost, valid, a, l_mask_k):
                        skel[v] = True
        if len(sup_anchors) >= 2:
            a0, a1 = sup_anchors[0], sup_anchors[-1]
            p_a0 = float(np.dot(np.array(a0, dtype=np.float64), arch_side))
            p_a1 = float(np.dot(np.array(a1, dtype=np.float64), arch_side))
            p_tie = 0.5 * (p_a0 + p_a1)
            c_all_loads = load_pts.mean(axis=0)
            p_top = max(float(np.dot(c_all_loads, arch_side)), p_tie + 4.0)
            # Repel interior core between compression arch and bottom tension tie (v5.7 hollow bridge)
            a_mid = 0.5 * (p_tie + p_top)
            a_half = max(2.0, 0.22 * (p_top - p_tie))
            span_x_min = min(float(a0[0]), float(a1[0]))
            span_x_max = max(float(a0[0]), float(a1[0]))
            x_center = 0.5 * (span_x_min + span_x_max)
            x_half = max(4.0, 0.35 * (span_x_max - span_x_min))
            bridge_core_void = (
                np.exp(-0.5 * ((arch_c - a_mid) / a_half) ** 2)
                * np.exp(-0.5 * ((gx - x_center) / x_half) ** 2)
            )
            # Rebuild arch legs with core repulsion so arch stays cleanly arched above the tie
            skel[:] = False
            for a in sup_anchors:
                a_arr = np.array(a, dtype=np.float64)
                for lk in range(1, n_load + 1):
                    l_mask_k = load_lbl == lk
                    c_lk = np.argwhere(l_mask_k).mean(axis=0)
                    span_d = float(np.linalg.norm(c_lk - a_arr))
                    if span_d > 1e-3:
                        u_s = (c_lk - a_arr) / span_d
                        s_proj = np.clip(
                            ((gx - a[0]) * u_s[0] + (gy - a[1]) * u_s[1] + (gz - a[2]) * u_s[2]) / span_d,
                            0.0,
                            1.0,
                        )
                        a_start = float(np.dot(a_arr, arch_side))
                        a_end = float(np.dot(c_lk, arch_side))
                        a_env = (
                            a_start
                            + (a_end - a_start) * (s_proj ** 0.65)
                            + 0.5 * (a_max - max(a_start, a_end)) * (4.0 * s_proj * (1.0 - s_proj))
                        )
                        a_env = np.minimum(a_max - 1.0, a_env)
                        cost_arch = (
                            1.0
                            + 0.65 * np.abs(arch_c - a_env)
                            + 0.30 * np.abs(gz - float(c_lk[2]))
                            + 3.5 * bridge_core_void
                        )
                        for v in _dijkstra_3d_path(cost_arch, valid, a, l_mask_k):
                            skel[v] = True
            goal_a1 = np.zeros(shape, dtype=bool)
            goal_a1[a1] = True
            p_a = 0.5 * (float(np.dot(a0, u_perp)) + float(np.dot(a1, u_perp)))
            cost_tie = (
                1.0
                + 0.70 * np.abs(perp_coord - p_a)
                + 0.30 * np.abs(gz - z_load_mid)
                + 3.5 * bridge_core_void
            )
            for v in _dijkstra_3d_path(cost_tie, valid, a0, goal_a1):
                skel[v] = True
    else:
        a_top = _pick_extreme_anchor(sup_pts, True, z_load_mid)
        a_bot = _pick_extreme_anchor(sup_pts, False, z_load_mid)
        anchor_sep = abs(float(np.dot(np.array(a_top) - np.array(a_bot), u_perp)))
        for lk in range(1, n_load + 1):
            l_mask_k = load_lbl == lk
            c_lk = np.argwhere(l_mask_k).mean(axis=0)
            p_lk = float(np.dot(c_lk, u_perp))
            z_lk = float(c_lk[2])
            for anchor, is_top in ((a_top, True), (a_bot, False)):
                a_vec = np.array(anchor, dtype=np.float64)
                p_a = float(np.dot(a_vec, u_perp))
                d_vec = c_lk - a_vec
                d_ortho = d_vec - float(np.dot(d_vec, u_perp)) * u_perp
                l_span = float(np.linalg.norm(d_ortho))
                if l_span < 1.0:
                    l_span = max(1.0, float(np.linalg.norm(d_vec)))
                    u_s = d_vec / l_span
                else:
                    u_s = d_ortho / l_span
                s_proj = np.clip(
                    ((gx - a_vec[0]) * u_s[0] + (gy - a_vec[1]) * u_s[1] + (gz - a_vec[2]) * u_s[2]) / l_span,
                    0.0,
                    1.0,
                )
                taper = 1.0 - (s_proj ** 1.35)
                p_env = p_lk + (p_a - p_lk) * taper
                if anchor_sep < 0.35 * (p_max - p_min):
                    bulge = 0.35 * (p_max - p_min) * np.sin(np.pi * s_proj)
                    p_env = np.clip(p_env + (bulge if is_top else -bulge), p_min + 1.0, p_max - 1.0)
                z_env = a_vec[2] + (z_lk - a_vec[2]) * s_proj
                p_neutral = p_mid + (p_lk - p_mid) * s_proj
                neutral_band = (
                    np.exp(-0.5 * ((perp_coord - p_neutral) / max(2.0, 0.14 * (p_max - p_min))) ** 2)
                    * (1.0 - s_proj * s_proj)
                )
                cost = 1.0 + 0.65 * np.abs(perp_coord - p_env) + 0.35 * np.abs(gz - z_env) + 4.0 * neutral_band
                for v in _dijkstra_3d_path(cost, valid, anchor, l_mask_k):
                    skel[v] = True

    skel = skel | load_mask
    dist_skel = ndimage.distance_transform_edt(~skel)
    bp_prob = np.clip(1.0 - np.maximum(0.0, dist_skel - 1.1) / 1.4, 0.0, 1.0).astype(np.float32)
    bp_prob[~valid] = 0.0
    return bp_prob
