#!/usr/bin/env python3
"""
Empirical Audit of BESO 3D Vulnerabilities, Constructive Optimality Gap (dolfinx),
and AlphaBuilder Phase-2 Policy Masking across S1..S6 (Canonical) + G1..G4 (OOD).

Read-only with respect to project DBs; writes only:
  - data/analysis/beso_optimality_gap_audit.json
  - data/analysis/beso_super_geometries.npz
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import zlib

import numpy as np
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def _compute_geom_summary(
    density: np.ndarray,
    load_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute volume, normalized inertia, XY hollow ratio, and overshoot."""
    nx, ny, _ = density.shape
    solid = density > 0.5
    solid_voxels = int(solid.sum())
    if solid_voxels == 0:
        return {
            "solid_voxels": 0,
            "volume_fraction": 0.0,
            "inertia_y_norm": 0.0,
            "hollow_ratio_xy": 0.0,
            "overshoot_frac": 0.0,
            "z_centroid": None,
        }
    xs, ys, zs = np.nonzero(solid)
    lx = int(load_config.get("x", nx - 1))
    y_mean = float(ys.mean())
    inertia_y_norm = float(np.mean(((ys - y_mean) / (ny / 2.0)) ** 2))
    proj_xy = np.any(solid, axis=2)
    occ, env = 0, 0
    for x in range(nx):
        col = np.flatnonzero(proj_xy[x])
        if col.size > 0:
            occ += int(col.size)
            env += int(col.max() - col.min() + 1)
    hollow_ratio_xy = float(1.0 - occ / env) if env > 0 else 0.0
    overshoot_frac = float(np.sum(xs > lx + 2) / solid_voxels)
    return {
        "solid_voxels": solid_voxels,
        "volume_fraction": float(solid.mean()),
        "inertia_y_norm": inertia_y_norm,
        "hollow_ratio_xy": hollow_ratio_xy,
        "overshoot_frac": overshoot_frac,
        "z_centroid": float(zs.mean()),
    }


from alphabuilder.src.logic.mcts.legal_moves import (
    STRUCTURE_3D,
    get_legal_add_moves,
    get_legal_remove_moves,
)
from alphabuilder.src.logic.selfplay.evaluator import evaluate_main_island
from alphabuilder.src.logic.selfplay.reward import (
    analyze_structure_islands,
    calculate_island_penalty,
    calculate_reward,
)
from alphabuilder.src.logic.storage import deserialize_array, deserialize_sparse

BESO_DB = REPO_ROOT / "data" / "beso3d_benchmarks.db"
BESO_JSON = REPO_ROOT / "data" / "analysis" / "beso3d_benchmark_results.json"
V42_AUDIT_JSON = REPO_ROOT / "data" / "kaggle_stage" / "stage6_v42_full_audit.json"
EVAL7_EXT_DB = (
    REPO_ROOT
    / "data"
    / "kaggle_stage"
    / "stage6_v42_full_out"
    / "stage6_v42_full_work"
    / "eval"
    / "eval_gen7_ext.db"
)
EVAL5_OOD_DB = (
    REPO_ROOT
    / "data"
    / "kaggle_stage"
    / "stage6_v42_full_out"
    / "stage6_v42_full_work"
    / "eval"
    / "eval_gen5_ood.db"
)

OUT_JSON = REPO_ROOT / "data" / "analysis" / "beso_optimality_gap_audit.json"
OUT_NPZ = REPO_ROOT / "data" / "analysis" / "beso_super_geometries.npz"


def _ro_conn(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)


def _decode_sparse_or_dense(blob: bytes, shape: Tuple[int, int, int]) -> np.ndarray:
    """Decode COO1 sparse blob (stored by record_step) or dense `.npy`/pickle array."""
    raw = zlib.decompress(blob)
    if raw[:4] == b"COO1":
        idx, vals = deserialize_sparse(blob)
        flat = np.zeros(int(np.prod(shape)), dtype=np.float32)
        if len(idx) > 0:
            flat[idx] = vals
        return flat.reshape(shape)
    return deserialize_array(blob).astype(np.float32)


def _eval_cand_single_island(
    cand: np.ndarray,
    load_cfg: Dict[str, Any],
    bc_type: str,
    bc_arr: np.ndarray,
    f_arr: np.ndarray,
    dm_arr: Optional[np.ndarray],
    target_vox: Optional[int] = None,
    sed_ref: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, float, float, np.ndarray, Dict[str, Any]]]:
    """Prune to single connected main island; optionally top-up to `target_vox`, then run DOLFINx."""
    bc_t = (bc_arr[0], bc_arr[1], bc_arr[2])
    f_t = (f_arr[0], f_arr[1], f_arr[2])
    isl = analyze_structure_islands(cand, load_cfg, bc_masks=bc_t, forces=f_t)
    if not isl["is_connected"]:
        return None

    clean = cand.copy()
    if int(isl["n_islands"]) > 1:
        clean = np.where(isl["main_island_mask"] > 0.5, 1.0, 0.0).astype(np.float32)
        if target_vox is not None and sed_ref is not None:
            cur_vox = int((clean > 0.5).sum())
            need = int(target_vox) - cur_vox
            if need > 0:
                va = get_legal_add_moves(clean, 0.5, bc_masks=bc_t, domain_mask=dm_arr) > 0.5
                ac = np.argwhere(va)
                if ac.size > 0:
                    nbr = ndimage.uniform_filter(sed_ref.astype(np.float64), size=3)
                    sc = nbr[ac[:, 0], ac[:, 1], ac[:, 2]]
                    take = np.argsort(sc)[::-1][:need]
                    for i in take:
                        clean[ac[i, 0], ac[i, 1], ac[i, 2]] = 1.0
        isl = analyze_structure_islands(clean, load_cfg, bc_masks=bc_t, forces=f_t)
        if (not isl["is_connected"]) or int(isl["n_islands"]) > 1:
            return None

    res = evaluate_main_island(
        clean,
        load_cfg,
        isl["main_island_mask"],
        bc_type=bc_type,
        backend="dolfinx",
        bc_masks=bc_arr,
        forces=f_arr,
        compute_sed=True,
    )
    if not res.valid or res.sed_map is None:
        return None
    vol = float(np.mean(clean > 0.5))
    fem_r = float(calculate_reward(float(res.compliance), vol, True, float(res.max_displacement)))
    if fem_r <= -0.999:
        return None
    ip = float(calculate_island_penalty(int(isl["n_islands"]), int(isl["loose_voxels"]), int((clean > 0.5).sum())))
    tot_r = float(np.clip(fem_r - ip, -1.0, 1.0))
    return clean, float(res.compliance), tot_r, res.sed_map.astype(np.float32), isl


def _propose_iso_v_swap(
    dens: np.ndarray,
    sed: np.ndarray,
    bc_t: Tuple[np.ndarray, np.ndarray, np.ndarray],
    f_t: Tuple[np.ndarray, np.ndarray, np.ndarray],
    dm_arr: Optional[np.ndarray],
    k_swap: int,
) -> np.ndarray:
    vr = get_legal_remove_moves(dens, 0.5, bc_masks=bc_t, forces=f_t, surface_only=False) > 0.5
    va = get_legal_add_moves(dens, 0.5, bc_masks=bc_t, domain_mask=dm_arr) > 0.5
    rc = np.argwhere(vr)
    ac = np.argwhere(va)
    cand = dens.copy()
    if rc.size == 0 or ac.size == 0:
        return cand
    k_eff = min(int(k_swap), len(rc), len(ac))
    rem_idx = np.argsort(sed[rc[:, 0], rc[:, 1], rc[:, 2]])[:k_eff]
    nbr = ndimage.uniform_filter(sed.astype(np.float64), size=3)
    add_idx = np.argsort(nbr[ac[:, 0], ac[:, 1], ac[:, 2]])[::-1][:k_eff]
    for i in rem_idx:
        cand[rc[i, 0], rc[i, 1], rc[i, 2]] = 0.0
    for i in add_idx:
        cand[ac[i, 0], ac[i, 1], ac[i, 2]] = 1.0
    return cand


def _propose_prune(
    dens: np.ndarray,
    sed: np.ndarray,
    bc_t: Tuple[np.ndarray, np.ndarray, np.ndarray],
    f_t: Tuple[np.ndarray, np.ndarray, np.ndarray],
    k_rem: int,
) -> np.ndarray:
    vr = get_legal_remove_moves(dens, 0.5, bc_masks=bc_t, forces=f_t, surface_only=False) > 0.5
    rc = np.argwhere(vr)
    cand = dens.copy()
    if rc.size == 0:
        return cand
    k_eff = min(int(k_rem), len(rc))
    rem_idx = np.argsort(sed[rc[:, 0], rc[:, 1], rc[:, 2]])[:k_eff]
    for i in rem_idx:
        cand[rc[i, 0], rc[i, 1], rc[i, 2]] = 0.0
    return cand


def _propose_carve_swap(
    dens: np.ndarray,
    sed: np.ndarray,
    bc_t: Tuple[np.ndarray, np.ndarray, np.ndarray],
    f_t: Tuple[np.ndarray, np.ndarray, np.ndarray],
    dm_arr: Optional[np.ndarray],
    k_rem: int,
    k_add: int,
) -> np.ndarray:
    vr = get_legal_remove_moves(dens, 0.5, bc_masks=bc_t, forces=f_t, surface_only=False) > 0.5
    va = get_legal_add_moves(dens, 0.5, bc_masks=bc_t, domain_mask=dm_arr) > 0.5
    rc = np.argwhere(vr)
    ac = np.argwhere(va)
    cand = dens.copy()
    if rc.size == 0:
        return cand
    kr = min(int(k_rem), len(rc))
    ka = min(int(k_add), len(ac))
    rem_idx = np.argsort(sed[rc[:, 0], rc[:, 1], rc[:, 2]])[:kr]
    for i in rem_idx:
        cand[rc[i, 0], rc[i, 1], rc[i, 2]] = 0.0
    if ka > 0:
        nbr = ndimage.uniform_filter(sed.astype(np.float64), size=3)
        add_idx = np.argsort(nbr[ac[:, 0], ac[:, 1], ac[:, 2]])[::-1][:ka]
        for i in add_idx:
            cand[ac[i, 0], ac[i, 1], ac[i, 2]] = 1.0
    return cand


def _run_scenario_gap(task: Tuple[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any], Dict[str, np.ndarray]]:
    sid, beso_rec = task
    t0 = time.perf_counter()
    con = _ro_conn(BESO_DB)
    try:
        row = con.execute(
            """
            SELECT g.bc_type, g.load_config, g.bc_masks_blob, g.forces_blob, g.domain_mask_blob,
                   g.final_score, g.final_compliance, g.final_volume, s.density_blob, s.sed_map_blob
            FROM games g JOIN game_steps s ON g.game_id = s.game_id
            WHERE g.game_id = ?
            """,
            (f"beso3d_pareto__{sid}",),
        ).fetchone()
    finally:
        con.close()

    bc_type, lcfg_s, bc_b, f_b, dm_b, r0, c0, v0, d_b, sed_b = row
    lcfg = json.loads(lcfg_s)
    bc_arr = deserialize_array(bc_b).astype(np.float32)
    f_arr = deserialize_array(f_b).astype(np.float32)
    dm_arr = deserialize_array(dm_b).astype(np.float32) if dm_b is not None else None
    bc_t = (bc_arr[0], bc_arr[1], bc_arr[2])
    f_t = (f_arr[0], f_arr[1], f_arr[2])
    d0 = (deserialize_array(d_b) > 0.5).astype(np.float32)
    sed0 = deserialize_array(sed_b).astype(np.float32)

    solid0 = d0 > 0.5
    xs0 = np.nonzero(solid0)[0]
    x_min0, x_max0 = int(xs0.min()), int(xs0.max())
    x_mid0 = int(round(0.5 * (x_min0 + x_max0)))
    sed_solid = sed0[solid0]
    mean_sed = float(sed_solid.mean())
    sed_stats = {
        "mean": mean_sed,
        "std": float(sed_solid.std()),
        "cv": float(sed_solid.std() / max(mean_sed, 1e-12)),
        "frac_lt_010_mean": float(np.mean(sed_solid < 0.10 * mean_sed)),
        "frac_lt_025_mean": float(np.mean(sed_solid < 0.25 * mean_sed)),
        "frac_lt_050_mean": float(np.mean(sed_solid < 0.50 * mean_sed)),
        "x_min": x_min0,
        "x_max": x_max0,
        "x_mid": x_mid0,
    }

    # BESO scaling exponent p = -d ln C / d ln V over sweep around Pareto
    hist = beso_rec.get("history", [])
    pb = beso_rec["pareto_best"]
    p_idx = int(pb["iteration"])
    p_local = None
    lo_i = max(0, p_idx - 4)
    hi_i = min(len(hist) - 1, p_idx + 2)
    if hist and hist[lo_i]["vol_frac"] > hist[hi_i]["vol_frac"] and hist[lo_i]["compliance"] > 0 and hist[hi_i]["compliance"] > 0:
        dv = math.log(hist[hi_i]["vol_frac"] / hist[lo_i]["vol_frac"])
        if abs(dv) > 1e-6:
            p_local = float(-math.log(hist[hi_i]["compliance"] / hist[lo_i]["compliance"]) / dv)

    # Track A: Iso-V Swap (exact volume V = V_BESO, minimize Compliance C)
    target_vox = int((d0 > 0.5).sum())
    cur_d_a, cur_sed_a = d0.copy(), sed0.copy()
    best_c_a, best_r_a = float(c0), float(r0)
    fem_calls_a = 0
    steps_a = 0
    for _step in range(5):
        improved = False
        for k_try in (80, 48, 32, 16):
            cand = _propose_iso_v_swap(cur_d_a, cur_sed_a, bc_t, f_t, dm_arr, k_try)
            ev = _eval_cand_single_island(
                cand, lcfg, bc_type, bc_arr, f_arr, dm_arr, target_vox=target_vox, sed_ref=cur_sed_a
            )
            if ev is not None:
                fem_calls_a += 1
                clean_d, c_new, r_new, sed_new, _ = ev
                if c_new < best_c_a - 1e-4:
                    cur_d_a, cur_sed_a = clean_d, sed_new
                    best_c_a, best_r_a = c_new, r_new
                    steps_a += 1
                    improved = True
                    break
        if not improved:
            break

    # Track B: Direct-R KKT Prune + Carve-Swap (maximize v3.3 Reward R, isl == 1)
    if best_r_a > float(r0):
        cur_d_b, cur_sed_b = cur_d_a.copy(), cur_sed_a.copy()
        best_c_b, best_r_b = best_c_a, best_r_a
    else:
        cur_d_b, cur_sed_b = d0.copy(), sed0.copy()
        best_c_b, best_r_b = float(c0), float(r0)
    fem_calls_b = 0
    steps_b = 0
    for _step in range(6):
        cands = [
            _propose_prune(cur_d_b, cur_sed_b, bc_t, f_t, 80),
            _propose_prune(cur_d_b, cur_sed_b, bc_t, f_t, 40),
            _propose_prune(cur_d_b, cur_sed_b, bc_t, f_t, 24),
            _propose_carve_swap(cur_d_b, cur_sed_b, bc_t, f_t, dm_arr, 72, 36),
            _propose_carve_swap(cur_d_b, cur_sed_b, bc_t, f_t, dm_arr, 40, 20),
            _propose_iso_v_swap(cur_d_b, cur_sed_b, bc_t, f_t, dm_arr, 32),
        ]
        step_best = None
        for cand in cands:
            ev = _eval_cand_single_island(cand, lcfg, bc_type, bc_arr, f_arr, dm_arr)
            if ev is None:
                continue
            fem_calls_b += 1
            clean_d, c_new, r_new, sed_new, _ = ev
            if step_best is None or r_new > step_best[2]:
                step_best = (clean_d, c_new, r_new, sed_new)
        if step_best is not None and step_best[2] > best_r_b + 5e-4:
            cur_d_b, best_c_b, best_r_b, cur_sed_b = step_best
            steps_b += 1
        else:
            break

    g_a = _compute_geom_summary(cur_d_a, lcfg)
    g_b = _compute_geom_summary(cur_d_b, lcfg)
    v_a = float(np.mean(cur_d_a > 0.5))
    v_b = float(np.mean(cur_d_b > 0.5))

    # Pick final best overall C and R
    out_rec = {
        "scenario_id": sid,
        "suite": beso_rec["suite"],
        "beso_pareto": {
            "volume_fraction": float(v0),
            "compliance": float(c0),
            "score": float(r0),
            "hollow_xy": float(pb["geometry"]["hollow_ratio_xy"]),
            "inertia_y": float(pb["geometry"]["inertia_y_norm"]),
            "iterations_run": int(beso_rec["iterations_run"]),
            "local_p": p_local,
            "sed_stats": sed_stats,
        },
        "track_a_iso_v": {
            "volume_fraction": v_a,
            "compliance": best_c_a,
            "dC_pct": float((best_c_a - float(c0)) / float(c0) * 100.0),
            "score": best_r_a,
            "dR": float(best_r_a - float(r0)),
            "hollow_xy": float(g_a["hollow_ratio_xy"]),
            "inertia_y": float(g_a["inertia_y_norm"]),
            "steps_accepted": steps_a,
            "fem_calls": fem_calls_a,
            "n_islands": 1,
        },
        "track_b_direct_r": {
            "volume_fraction": v_b,
            "compliance": best_c_b,
            "dC_pct": float((best_c_b - float(c0)) / float(c0) * 100.0),
            "score": best_r_b,
            "dR": float(best_r_b - float(r0)),
            "hollow_xy": float(g_b["hollow_ratio_xy"]),
            "inertia_y": float(g_b["inertia_y_norm"]),
            "steps_accepted": steps_b,
            "fem_calls": fem_calls_b,
            "n_islands": 1,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    dens_map = {
        f"{sid}__iso_v_swap": (cur_d_a > 0.5).astype(np.uint8),
        f"{sid}__direct_r": (cur_d_b > 0.5).astype(np.uint8),
    }
    return sid, out_rec, dens_map


def _audit_policy_interior_masking() -> Dict[str, Any]:
    """Audit how much top policy_remove mass in v4.2 Gen 7 / Gen 5 OOD is masked by surface_only_remove."""
    v42 = json.loads(V42_AUDIT_JSON.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"scenarios": {}, "action_totals_v42_gen7_ext": {}, "selfplay_v42_p2_mix": {}}

    con_ext = _ro_conn(EVAL7_EXT_DB)
    con_ood = _ro_conn(EVAL5_OOD_DB)
    try:
        pairs = []
        for row in con_ext.execute("SELECT game_id, load_config, bc_masks_blob, forces_blob, final_score, final_compliance, final_volume FROM games ORDER BY game_id"):
            pairs.append((con_ext, "canonical_gen7_ext", *row))
        for row in con_ood.execute("SELECT game_id, load_config, bc_masks_blob, forces_blob, final_score, final_compliance, final_volume FROM games ORDER BY game_id"):
            pairs.append((con_ood, "ood_gen5", *row))

        for con, tag, gid, lcfg_s, bc_b, f_b, sc, comp, vol in pairs:
            sid = gid.split("__", 1)[1]
            step_rows = con.execute(
                "SELECT step, phase, density_blob, policy_remove_blob, selected_actions_json, "
                "mcts_visit_add_blob, mcts_visit_remove_blob "
                "FROM game_steps WHERE game_id=? ORDER BY step ASC",
                (gid,),
            ).fetchall()
            # Find last REFINEMENT step that has policy_remove_blob
            last_row = None
            for r in reversed(step_rows):
                if r[3] is not None:
                    last_row = r
                    break
            # Compute interior, softmax masking, web focus & MCTS visit funnel across ALL Phase-2 steps
            frac_solid_interior_list = []
            frac_top25_masked_list = []
            frac_top48_masked_list = []
            frac_all_rem_prob_masked_list = []
            frac_top24_web_list = []
            mcts_rem_share_list = []
            tot_exec_add, tot_exec_rem = 0, 0
            final_solid_interior_pct = 0.0
            final_top25_masked_pct = 0.0
            final_geom = {}

            bc_arr = deserialize_array(bc_b).astype(np.float32)
            f_arr = deserialize_array(f_b).astype(np.float32)
            bc_t = (bc_arr[0], bc_arr[1], bc_arr[2])
            f_t = (f_arr[0], f_arr[1], f_arr[2])
            lcfg = json.loads(lcfg_s)

            for st_idx, ph, d_b, pr_b, acts_j, vab, vrb in step_rows:
                if ph != "REFINEMENT" or pr_b is None:
                    continue
                if acts_j:
                    acts = json.loads(acts_j)
                    for a in acts:
                        ch = a.get("channel", a.get("ch")) if isinstance(a, dict) else a[0]
                        if ch == 0:
                            tot_exec_add += 1
                        elif ch == 1:
                            tot_exec_rem += 1
                d = (deserialize_array(d_b) > 0.5).astype(np.float32)
                pr = _decode_sparse_or_dense(pr_b, d.shape).astype(np.float64)
                solid = d > 0.5
                interior = ndimage.binary_erosion(solid, structure=STRUCTURE_3D, border_value=0)
                vr_free = get_legal_remove_moves(d, 0.5, bc_masks=bc_t, forces=f_t, surface_only=False) > 0.5
                vr_surf = get_legal_remove_moves(d, 0.5, bc_masks=bc_t, forces=f_t, surface_only=True) > 0.5
                masked_out = vr_free & (~vr_surf)

                solid_int_pct = float(interior[solid].mean() * 100.0) if solid.any() else 0.0
                frac_solid_interior_list.append(solid_int_pct)

                coords = np.argwhere(vr_free)
                if len(coords) > 0:
                    vals = pr[coords[:, 0], coords[:, 1], coords[:, 2]]
                    k25 = max(1, int(round(0.25 * len(vals))))
                    k48 = min(48, len(vals))
                    order = np.argsort(vals)[::-1]
                    top_coords = coords[order[:k25]]
                    top_masked = masked_out[top_coords[:, 0], top_coords[:, 1], top_coords[:, 2]]
                    frac_top25_masked_list.append(float(top_masked.mean() * 100.0))

                    top48_coords = coords[order[:k48]]
                    frac_top48_masked_list.append(float(masked_out[top48_coords[:, 0], top48_coords[:, 1], top48_coords[:, 2]].mean() * 100.0))

                    ex = np.exp(vals - vals.max())
                    probs = ex / max(float(ex.sum()), 1e-12)
                    msk_c = masked_out[coords[:, 0], coords[:, 1], coords[:, 2]]
                    frac_all_rem_prob_masked_list.append(float(probs[msk_c].sum() * 100.0))

                    # Fraction of top-24 solid REM proposals inside neutral web band
                    s_coords = np.argwhere(solid)
                    s_vals = pr[s_coords[:, 0], s_coords[:, 1], s_coords[:, 2]]
                    top24_s = s_coords[np.argsort(s_vals)[::-1][:min(24, len(s_vals))]]
                    ny = d.shape[1]
                    y_lo, y_hi = int(round(0.31 * ny)), int(round(0.66 * ny))
                    frac_top24_web_list.append(float(((top24_s[:, 1] >= y_lo) & (top24_s[:, 1] <= y_hi)).mean() * 100.0))

                if vab is not None and vrb is not None:
                    va_sum = float(_decode_sparse_or_dense(vab, d.shape).sum())
                    vr_sum = float(_decode_sparse_or_dense(vrb, d.shape).sum())
                    if va_sum + vr_sum > 0.0:
                        mcts_rem_share_list.append(float(vr_sum / (va_sum + vr_sum) * 100.0))

            if last_row is not None:
                d_last = (deserialize_array(last_row[2]) > 0.5).astype(np.float32)
                final_geom = _compute_geom_summary(d_last, lcfg)
                solid_l = d_last > 0.5
                int_l = ndimage.binary_erosion(solid_l, structure=STRUCTURE_3D, border_value=0)
                vr_free_l = get_legal_remove_moves(d_last, 0.5, bc_masks=bc_t, forces=f_t, surface_only=False) > 0.5
                vr_surf_l = get_legal_remove_moves(d_last, 0.5, bc_masks=bc_t, forces=f_t, surface_only=True) > 0.5
                masked_l = vr_free_l & (~vr_surf_l)
                final_solid_interior_pct = float(int_l[solid_l].mean() * 100.0) if solid_l.any() else 0.0
                coords_l = np.argwhere(vr_free_l)
                if len(coords_l) > 0:
                    pr_l = _decode_sparse_or_dense(last_row[3], d_last.shape).astype(np.float64)
                    vals_l = pr_l[coords_l[:, 0], coords_l[:, 1], coords_l[:, 2]]
                    k25_l = max(1, int(round(0.25 * len(vals_l))))
                    top_idx_l = np.argsort(vals_l)[::-1][:k25_l]
                    top_c_l = coords_l[top_idx_l]
                    final_top25_masked_pct = float(masked_l[top_c_l[:, 0], top_c_l[:, 1], top_c_l[:, 2]].mean() * 100.0)

            out["scenarios"][sid] = {
                "source_tag": tag,
                "final_score": float(sc),
                "final_compliance": float(comp),
                "final_volume": float(vol),
                "hollow_xy": float(final_geom.get("hollow_ratio_xy", 0.0)),
                "inertia_y": float(final_geom.get("inertia_y_norm", 0.0)),
                "x_mid": int(round(0.5 * (int(np.nonzero(deserialize_array(last_row[2]) > 0.5)[0].min()) + int(np.nonzero(deserialize_array(last_row[2]) > 0.5)[0].max())))) if last_row else 32,
                "p2_mean_solid_interior_pct": float(np.mean(frac_solid_interior_list)) if frac_solid_interior_list else 0.0,
                "p2_mean_top25_rem_masked_pct": float(np.mean(frac_top25_masked_list)) if frac_top25_masked_list else 0.0,
                "p2_mean_top48_rem_masked_pct": float(np.mean(frac_top48_masked_list)) if frac_top48_masked_list else 0.0,
                "p2_mean_rem_softmax_masked_pct": float(np.mean(frac_all_rem_prob_masked_list)) if frac_all_rem_prob_masked_list else 0.0,
                "p2_top24_web_pct": float(np.mean(frac_top24_web_list)) if frac_top24_web_list else 0.0,
                "p2_mcts_visit_rem_share_pct": float(np.mean(mcts_rem_share_list)) if mcts_rem_share_list else 0.0,
                "p2_exec_rem_share_pct": float(tot_exec_rem / max(1, tot_exec_add + tot_exec_rem) * 100.0),
                "final_solid_interior_pct": final_solid_interior_pct,
                "final_top25_rem_masked_pct": final_top25_masked_pct,
            }
    finally:
        con_ext.close()
        con_ood.close()

    # Exact Phase-2 action totals in eval_gen7_ext and eval_gen5_ood
    add_tot, rem_tot = 0, 0
    for sid, ep in v42["evals"]["gen7_ext"]["scenarios"].items():
        pa = int(ep.get("p2_add_actions_total", 0))
        pr = int(ep.get("p2_rem_actions_total", 0))
        add_tot += pa
        rem_tot += pr
        out["action_totals_v42_gen7_ext"][sid] = {
            "p2_steps": int(ep["phase2_steps_run"]),
            "end_reason": ep["end_reason"],
            "p2_add": pa,
            "p2_rem": pr,
            "rem_share_pct": float(pr / max(1, pa + pr) * 100.0),
            "hollow_xy": float(ep["hollow_ratio_xy"]),
            "inertia_y": float(ep["inertia_y_norm"]),
            "mean_max_depth": float(ep.get("mean_max_depth", 0.0)),
        }
    out["action_totals_v42_gen7_ext"]["_sum"] = {
        "p2_add": add_tot,
        "p2_rem": rem_tot,
        "rem_share_pct": float(rem_tot / max(1, add_tot + rem_tot) * 100.0),
    }

    for g in range(3, 8):
        k = f"selfplay_gen{g}.db"
        if k in v42.get("dbs", {}):
            dbi = v42["dbs"][k]
            p2m = dbi.get("p2_move_types", {})
            out["selfplay_v42_p2_mix"][f"gen{g}"] = {
                "p2_steps": int(p2m.get("p2_steps", 0)),
                "p2_mix": p2m,
                "probe_types": dbi.get("probe_types", {}),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-only", action="store_true", help="Refresh policy masking audit keeping existing DOLFINx gap results")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.policy_only and OUT_JSON.exists():
        existing = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        existing["policy_masking_audit"] = _audit_policy_interior_masking()
        OUT_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"Updated policy_masking_audit in {OUT_JSON}")
        return

    beso_data = json.loads(BESO_JSON.read_text(encoding="utf-8"))
    tasks = [(s["scenario_id"], s) for s in beso_data["scenarios"]]

    results: Dict[str, Dict[str, Any]] = {}
    dens_all: Dict[str, np.ndarray] = {}

    print(f"Running 10-scenario DOLFINx optimality-gap existence proof (workers=4)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_run_scenario_gap, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            sid, rec, dmap = fut.result()
            results[sid] = rec
            dens_all.update(dmap)
            ta = rec["track_a_iso_v"]
            tb = rec["track_b_direct_r"]
            bp = rec["beso_pareto"]
            print(
                f"  [{sid:26s}] BESO C={bp['compliance']:6.1f} R={bp['score']:+.4f} | "
                f"IsoV C={ta['compliance']:6.1f} ({ta['dC_pct']:+5.1f}%) R={ta['score']:+.4f} ({ta['dR']:+.4f}) | "
                f"DirectR V={tb['volume_fraction']*100:5.2f}% C={tb['compliance']:6.1f} R={tb['score']:+.4f} ({tb['dR']:+.4f}) "
                f"[{rec['elapsed_sec']:.1f}s]",
                flush=True,
            )

    ordered = [results[t[0]] for t in tasks]

    def _agg(suite_f: str) -> Dict[str, Any]:
        sub = [r for r in ordered if r["suite"] == suite_f]
        return {
            "n": len(sub),
            "beso_pareto_mean_score": float(np.mean([r["beso_pareto"]["score"] for r in sub])),
            "beso_pareto_mean_compliance": float(np.mean([r["beso_pareto"]["compliance"] for r in sub])),
            "beso_pareto_mean_volume": float(np.mean([r["beso_pareto"]["volume_fraction"] for r in sub])),
            "beso_pareto_mean_sed_lt_010_pct": float(np.mean([r["beso_pareto"]["sed_stats"]["frac_lt_010_mean"] * 100.0 for r in sub])),
            "beso_pareto_mean_sed_lt_025_pct": float(np.mean([r["beso_pareto"]["sed_stats"]["frac_lt_025_mean"] * 100.0 for r in sub])),
            "track_a_mean_compliance": float(np.mean([r["track_a_iso_v"]["compliance"] for r in sub])),
            "track_a_mean_dC_pct": float(np.mean([r["track_a_iso_v"]["dC_pct"] for r in sub])),
            "track_a_mean_score": float(np.mean([r["track_a_iso_v"]["score"] for r in sub])),
            "track_a_mean_fem_calls": float(np.mean([r["track_a_iso_v"]["fem_calls"] for r in sub])),
            "track_b_mean_score": float(np.mean([r["track_b_direct_r"]["score"] for r in sub])),
            "track_b_mean_dR": float(np.mean([r["track_b_direct_r"]["dR"] for r in sub])),
            "track_b_mean_compliance": float(np.mean([r["track_b_direct_r"]["compliance"] for r in sub])),
            "track_b_mean_volume": float(np.mean([r["track_b_direct_r"]["volume_fraction"] for r in sub])),
            "track_b_mean_fem_calls": float(np.mean([r["track_b_direct_r"]["fem_calls"] for r in sub])),
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **dens_all)
    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "summary": {
            "canonical": _agg("canonical"),
            "ood": _agg("ood"),
            "all10": {
                "n": len(ordered),
                "beso_pareto_mean_score": float(np.mean([r["beso_pareto"]["score"] for r in ordered])),
                "beso_pareto_mean_compliance": float(np.mean([r["beso_pareto"]["compliance"] for r in ordered])),
                "track_a_mean_compliance": float(np.mean([r["track_a_iso_v"]["compliance"] for r in ordered])),
                "track_a_mean_dC_pct": float(np.mean([r["track_a_iso_v"]["dC_pct"] for r in ordered])),
                "track_a_mean_score": float(np.mean([r["track_a_iso_v"]["score"] for r in ordered])),
                "track_b_mean_score": float(np.mean([r["track_b_direct_r"]["score"] for r in ordered])),
                "track_b_mean_dR": float(np.mean([r["track_b_direct_r"]["dR"] for r in ordered])),
                "track_b_mean_compliance": float(np.mean([r["track_b_direct_r"]["compliance"] for r in ordered])),
            },
        },
        "scenarios": ordered,
        "policy_masking_audit": {},
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Auditing AlphaBuilder Phase-2 policy interior masking...", flush=True)
    payload["policy_masking_audit"] = _audit_policy_interior_masking()
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} and {OUT_NPZ} in {payload['total_wall_sec']:.1f}s")
    print("SUMMARY:", json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
