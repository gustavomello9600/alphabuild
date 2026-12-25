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
