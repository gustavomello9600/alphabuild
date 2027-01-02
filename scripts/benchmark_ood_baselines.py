#!/usr/bin/env python3
"""
Exact Same-Physics Multi-Baseline Benchmark for TCC OOD Generalization & Limits Analysis.

Evaluates two classical/weak baseline families under IDENTICAL 3D hexahedral FEM physics
(`fast_amg`, `E=100, nu=0.25, p=3.0, eps=1e-6`), identical `bc_masks`, `forces`,
`domain_mask`, identical CG1 load-halo protection (`protect_cg1_halo=True`, matching
BESO 3D), and exact `R_v3.3` reward across ALL 16 official scenarios (`T1-T6`, `G1-G4`,
`S1-S6`):

  1. **SIMP 3D (Sigmund Optimality Criteria, p=3.0, r_min=2.0, V_target=0.135):**
     - `continuous`: relaxed density field `rho in [1e-3, 1]` (upper reference, non-binary)
     - `bin_05`: naive hard threshold `rho > 0.5` without CG1 halo (replicates FEniTop drop)
     - `bin_topv`: fairest volume-matched binary projection (top `V_target=13.5%` voxels +
       exact 26-connected CG1 load halo + cleaned floaters) evaluated on discrete 0-1 mesh

  2. **Fair Weak Discrete Baselines (100% same discrete 0-1 rules, CG1 halo, zero strawman):**
     - `uniform_geodesic` (`UGH-13%`): deterministic 6-connected shortest geodesic skeleton
       connecting every support group to every load patch inside `domain_mask`, isotropically
       dilated to `V ~ 13.0%` + CG1 load halo (0 optimization steps).
     - `ea_hc_64` (`(1+1)-ES` / Legal Contiguous-Patch Hill-Climber): starts from `UGH-13%`
       and runs `max_fem_steps=64` exact FEM calls (>= AlphaBuild's 16-scenario mean of 62.0
       and blind T1-T6 mean of 56.8 Phase-2 calls), proposing 100% legal contiguous 3D surface
       patches (50% iso-volume SWAP `+k/-k`, 25% ADD `+k`, 25% REM `-k`, all protected by
       `get_legal_moves`, `filter_disconnect_safe_batch`, and CG1 load halo) with monotonic
       greedy acceptance under `R_v3.3` (zero gradients, zero SED, zero neural network).

Outputs compact reproducible JSON to `data/analysis/ood_baselines_benchmark.json`
and binary geometries to `data/analysis/ood_baselines_geometries.npz`.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.harvest.generators import generate_bc_masks, get_load_region_bounds
from alphabuilder.src.logic.mcts.legal_moves import filter_disconnect_safe_batch, get_legal_moves
from alphabuilder.src.logic.selfplay.evaluator import evaluate_fem, evaluate_main_island
from alphabuilder.src.logic.selfplay.p2_control import measure_blueprint_truss_quality
from alphabuilder.src.logic.selfplay.reward import (
    analyze_structure_islands,
    calculate_island_penalty,
    calculate_reward,
)
from alphabuilder.src.logic.selfplay.scenarios_stage6 import (
    build_blind_test_scenarios,
    build_ood_benchmark_scenarios,
)

# Exact copy of S1-S6 from scripts/evaluate_inference_scenarios.py (torch-free for CPU runs)
CANONICAL_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "S1_cantilever_long_center",
        "title": "Cantilever longa (x=63, carga centrada)",
        "bc_type": "FULL_CLAMP",
        "load_config": {"x": 63, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S2_cantilever_tip_bottom",
        "title": "Cantilever assimétrica inferior (x=63, y=6)",
        "bc_type": "FULL_CLAMP",
        "load_config": {"x": 63, "y": 6, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S3_cantilever_midspan_top",
        "title": "Cantilever intermediária superior (x=44, y=24)",
        "bc_type": "FULL_CLAMP",
        "load_config": {"x": 44, "y": 24, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
    {
        "id": "S4_rail_xy_center",
        "title": "Suporte RAIL_XY centrado (x=58, y=16)",
        "bc_type": "RAIL_XY",
        "load_config": {"x": 58, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "RAIL_XY"},
    },
    {
        "id": "S5_rail_xy_3d_eccentric",
        "title": "Suporte RAIL_XY excêntrico 3D (x=52, y=11, z=[1,3])",
        "bc_type": "RAIL_XY",
        "load_config": {"x": 52, "y": 11, "z_start": 1, "z_end": 3, "bc_type": "RAIL_XY"},
    },
    {
        "id": "S6_short_deep_clamp",
        "title": "Cantilever curta profunda (x=36, y=16)",
        "bc_type": "FULL_CLAMP",
        "load_config": {"x": 36, "y": 16, "z_start": 3, "z_end": 5, "bc_type": "FULL_CLAMP"},
    },
]


def _build_cone_kernel(r_min: float) -> np.ndarray:
    rad = int(np.floor(float(r_min)))
    grid = np.arange(-rad, rad + 1, dtype=np.float64)
    dx, dy, dz = np.meshgrid(grid, grid, grid, indexing="ij")
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    k = np.maximum(0.0, float(r_min) - dist)
    return k / max(float(k.sum()), 1e-12)


def _get_cg1_load_halo(sc: Dict[str, Any]) -> np.ndarray:
    """Exact 26-connected 1-voxel CG1 load halo matching fast_fem consistent mass support."""
    res = sc["resolution"]
    active = (sc["domain_mask"] > 0.5) if sc["domain_mask"] is not None else np.ones(res, dtype=bool)
    load_raw = (np.abs(sc["forces"][0]) + np.abs(sc["forces"][1]) + np.abs(sc["forces"][2])) > 1e-6
    halo = ndimage.binary_dilation(load_raw, structure=np.ones((3, 3, 3), dtype=bool)) & active
    return halo | load_raw


def _prepare_scenario(sc: Dict[str, Any], suite: str) -> Dict[str, Any]:
    res = tuple(int(v) for v in sc.get("resolution", (64, 32, 8)))
    bc_type = str(sc["bc_type"])
    lcfg = dict(sc["load_config"])
    lcfg.setdefault("bc_type", bc_type)
    if sc.get("bc_masks") is not None and sc.get("forces") is not None:
        bc_masks = np.asarray(sc["bc_masks"], dtype=np.float32)
        forces = np.asarray(sc["forces"], dtype=np.float32)
    else:
        mx, my, mz = generate_bc_masks(res, bc_type)
        bc_masks = np.stack([mx, my, mz], axis=0).astype(np.float32)
        fx = np.zeros(res, dtype=np.float32)
        fy = np.zeros(res, dtype=np.float32)
        fz = np.zeros(res, dtype=np.float32)
        lx, y0, y1, z0, z1 = get_load_region_bounds(res, lcfg)
        fy[lx, y0:y1, z0:z1] = -1.0
        forces = np.stack([fx, fy, fz], axis=0).astype(np.float32)
    dm = np.asarray(sc["domain_mask"], dtype=np.float32) if sc.get("domain_mask") is not None else None
    return {
        "id": str(sc["id"]),
        "suite": suite,
        "title": str(sc.get("title", sc["id"])),
        "resolution": res,
        "bc_type": bc_type,
        "load_config": lcfg,
        "bc_masks": bc_masks,
        "forces": forces,
        "domain_mask": dm,
    }


def _eval_binary_design(
    density: np.ndarray,
    sc: Dict[str, Any],
    backend: str = "fast_amg",
) -> Dict[str, Any]:
    bc_t = (sc["bc_masks"][0], sc["bc_masks"][1], sc["bc_masks"][2])
    f_t = (sc["forces"][0], sc["forces"][1], sc["forces"][2])
    b = (density > 0.5).astype(np.float32)
    vol = float(b.mean())
    isl = analyze_structure_islands(b, sc["load_config"], threshold=0.5, bc_masks=bc_t, forces=f_t)
    hol, iy = measure_blueprint_truss_quality(b > 0.5)
    if not isl["is_connected"]:
        return {
            "score": -1.0,
            "fem_reward": -1.0,
            "connected": False,
            "volume_pct": round(vol * 100.0, 2),
            "compliance": None,
            "max_displacement": None,
            "hollow_pct": round(float(hol) * 100.0, 2),
            "inertia_y": round(float(iy), 4),
            "n_islands": int(isl["n_islands"]),
            "loose_voxels": int(isl["loose_voxels"]),
        }
    fem = evaluate_main_island(
        b,
        sc["load_config"],
        isl["main_island_mask"],
        bc_type=sc["bc_type"],
        backend=backend,
        bc_masks=sc["bc_masks"],
        forces=sc["forces"],
        compute_sed=False,
    )
    if not fem.valid:
        return {
            "score": -1.0,
            "fem_reward": -1.0,
            "connected": True,
            "volume_pct": round(vol * 100.0, 2),
            "compliance": None,
            "max_displacement": None,
            "hollow_pct": round(float(hol) * 100.0, 2),
            "inertia_y": round(float(iy), 4),
            "n_islands": int(isl["n_islands"]),
            "loose_voxels": int(isl["loose_voxels"]),
        }
    fem_r = float(calculate_reward(float(fem.compliance), vol, True, float(fem.max_displacement)))
    ipen = calculate_island_penalty(isl["n_islands"], isl["loose_voxels"], int((b > 0.5).sum()))
    tot = float(np.clip(fem_r - ipen, -1.0, 1.0)) if fem_r > -1.0 else -1.0
    return {
        "score": round(tot, 6),
        "fem_reward": round(fem_r, 6),
        "connected": True,
        "volume_pct": round(vol * 100.0, 2),
        "compliance": round(float(fem.compliance), 2),
        "max_displacement": round(float(fem.max_displacement), 2),
        "hollow_pct": round(float(hol) * 100.0, 2),
        "inertia_y": round(float(iy), 4),
        "n_islands": int(isl["n_islands"]),
        "loose_voxels": int(isl["loose_voxels"]),
    }


def _build_geodesic_connected_skeleton(sc: Dict[str, Any]) -> np.ndarray:
    res = sc["resolution"]
    nx, ny, nz = res
    passable = np.ones(res, dtype=bool)
    if sc["domain_mask"] is not None:
        passable &= sc["domain_mask"] > 0.5

    sup_any = (sc["bc_masks"][0] > 0.5) | (sc["bc_masks"][1] > 0.5) | (sc["bc_masks"][2] > 0.5)
    fmag = np.abs(sc["forces"][0]) + np.abs(sc["forces"][1]) + np.abs(sc["forces"][2])
    load_mask = fmag > 1e-6
    passable |= sup_any | load_mask

    sup_lbl, n_sup = ndimage.label(sup_any, structure=np.ones((3, 3, 3), dtype=int))
    load_lbl, n_load = ndimage.label(load_mask, structure=np.ones((3, 3, 3), dtype=int))

    skel = np.zeros(res, dtype=bool)
    skel[load_mask] = True
    nbrs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

    for sk in range(1, n_sup + 1):
        s_mask = sup_lbl == sk
        s_pts = np.argwhere(s_mask)
        c_s = s_pts.mean(axis=0)
        anchor = tuple(int(v) for v in s_pts[int(np.argmin(np.linalg.norm(s_pts - c_s, axis=1)))])
        skel[anchor] = True
        for lk in range(1, n_load + 1):
            goal = load_lbl == lk
            visited = np.zeros(res, dtype=bool)
            parent: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]] = {}
            q: deque[Tuple[int, int, int]] = deque()
            visited[anchor] = True
            parent[anchor] = None
            q.append(anchor)
            hit: Optional[Tuple[int, int, int]] = None
            while q and hit is None:
                cx, cy, cz = q.popleft()
                if goal[cx, cy, cz]:
                    hit = (cx, cy, cz)
                    break
                for dx, dy, dz in nbrs:
                    xx, yy, zz = cx + dx, cy + dy, cz + dz
                    if 0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz and passable[xx, yy, zz] and not visited[xx, yy, zz]:
                        visited[xx, yy, zz] = True
                        parent[(xx, yy, zz)] = (cx, cy, cz)
                        q.append((xx, yy, zz))
            if hit is not None:
                cur = hit
                while cur is not None:
                    skel[cur] = True
                    cur = parent.get(cur)
    return skel


def _dilate_to_volume(skel: np.ndarray, sc: Dict[str, Any], target_vol: float) -> np.ndarray:
    res = sc["resolution"]
    passable = np.ones(res, dtype=bool)
    if sc["domain_mask"] is not None:
        passable &= sc["domain_mask"] > 0.5
    sup_any = (sc["bc_masks"][0] > 0.5) | (sc["bc_masks"][1] > 0.5) | (sc["bc_masks"][2] > 0.5)
    prot = _get_cg1_load_halo(sc)
    passable |= sup_any | prot

    seed_mask = skel | prot
    dist = ndimage.distance_transform_edt(~seed_mask)
    dist[~passable] = np.inf
    target_vox = max(int(seed_mask.sum()), int(round(target_vol * float(np.prod(res)))))
    flat = dist.ravel()
    order = np.argsort(flat, kind="mergesort")
    chosen = np.zeros(flat.shape, dtype=bool)
    chosen[order[:target_vox]] = True
    out = (chosen.reshape(res) | seed_mask) & passable
    return out.astype(np.float32)


def run_simp3d_oc(
    sc: Dict[str, Any],
    v_target: float = 0.135,
    r_min: float = 2.0,
    p_penal: float = 3.0,
    max_iter: int = 40,
    move: float = 0.20,
    rho_min: float = 1e-3,
    backend: str = "fast_amg",
    cached_simp: Optional[Tuple[Dict[str, Any], np.ndarray]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Standard 3D SIMP-OC (`p=3.0, r_min=2.0, V_target=0.135`) on exact same 3D FEM.
    Reports: `continuous`, naive `bin_05` (no halo), AND fair `bin_topv` (volume-matched
    + exact CG1 load halo matching BESO 3D).
    """
    prot = _get_cg1_load_halo(sc)
    if cached_simp is not None:
        old_rec, old_geom = cached_simp
        g_halo = ((old_geom > 0.5) | prot).astype(np.float32)
        bc_t = (sc["bc_masks"][0], sc["bc_masks"][1], sc["bc_masks"][2])
        f_t = (sc["forces"][0], sc["forces"][1], sc["forces"][2])
        isl_tv = analyze_structure_islands(g_halo, sc["load_config"], threshold=0.5, bc_masks=bc_t, forces=f_t)
        if isl_tv["is_connected"]:
            g_halo = np.where(isl_tv["main_island_mask"], 1.0, 0.0).astype(np.float32)
        res_topv = _eval_binary_design(g_halo, sc, backend=backend)
        out = dict(old_rec)
        out["bin_topv_no_halo"] = old_rec["bin_topv"]
        out["bin_topv"] = res_topv
        return out, (g_halo > 0.5).astype(np.uint8)

    t0 = time.perf_counter()
    res = sc["resolution"]
    dm = sc["domain_mask"]
    active = (dm > 0.5) if dm is not None else np.ones(res, dtype=bool)
    sup_any = (sc["bc_masks"][0] > 0.5) | (sc["bc_masks"][1] > 0.5) | (sc["bc_masks"][2] > 0.5)
    protected = (sup_any | prot) & (active | prot)

    n_tot = float(np.prod(res))
    n_act = max(1.0, float(active.sum()))
    v_target_act = min(0.95, float(v_target) * (n_tot / n_act))

    rho = np.where(active, v_target_act, rho_min).astype(np.float64)
    rho[protected] = 1.0

    kernel = _build_cone_kernel(r_min)
    k_norm = ndimage.convolve(active.astype(np.float64), kernel, mode="constant", cval=0.0)
    k_norm = np.maximum(k_norm, 1e-12)

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        fem = evaluate_fem(
            rho.astype(np.float32),
            sc["load_config"],
            bc_type=sc["bc_type"],
            backend=backend,
            bc_masks=sc["bc_masks"],
            forces=sc["forces"],
            compute_sed=True,
        )
        if not fem.valid or fem.sed_map is None:
            break
        eps = 1e-6
        rho_c = np.clip(rho, rho_min, 1.0)
        denom = eps + (1.0 - eps) * (rho_c ** p_penal)
        dc = -p_penal * (1.0 - eps) * (rho_c ** (p_penal - 1.0)) * (np.asarray(fem.sed_map, dtype=np.float64) / denom)
        dc[~active] = 0.0
        dc_filt = ndimage.convolve(rho_c * dc, kernel, mode="constant", cval=0.0) / np.maximum(rho_c * k_norm, 1e-12)
        dc_filt = np.minimum(dc_filt, -1e-12)
        dc_filt[~active] = 0.0

        l1, l2 = 1e-12, 1e9
        target_sum = float(v_target) * n_tot
        rho_new = rho.copy()
        while (l2 - l1) / max(l1 + l2, 1e-15) > 1e-4:
            lmid = 0.5 * (l1 + l2)
            cand = rho_c * np.sqrt(np.maximum(-dc_filt / lmid, 0.0))
            cand = np.clip(cand, np.maximum(rho_min, rho_c - move), np.minimum(1.0, rho_c + move))
            cand[~active] = rho_min
            cand[protected] = 1.0
            if float(cand.sum()) > target_sum:
                l1 = lmid
            else:
                l2 = lmid
            rho_new = cand
        change = float(np.max(np.abs(rho_new - rho)))
        rho = rho_new
        if it >= 25 and change < 0.015:
            break

    fem_cont = evaluate_fem(
        rho.astype(np.float32),
        sc["load_config"],
        bc_type=sc["bc_type"],
        backend=backend,
        bc_masks=sc["bc_masks"],
        forces=sc["forces"],
        compute_sed=False,
    )
    vol_cont = float(rho.mean())
    r_cont = (
        float(calculate_reward(float(fem_cont.compliance), vol_cont, True, float(fem_cont.max_displacement)))
        if fem_cont.valid
        else -1.0
    )

    # 1) Naive threshold rho > 0.5 (without forced halo)
    rho_bin05 = (rho > 0.5).astype(np.float32)
    res_bin05 = _eval_binary_design(rho_bin05, sc, backend=backend)

    # 2) Fairest volume-matched binary projection WITH CG1 load halo + cleaned floaters
    k_top = int(round(float(v_target) * n_tot))
    score_map = np.where(active, rho, -1.0)
    score_map[prot] = 2.0
    flat_idx = np.argpartition(score_map.ravel(), -k_top)[-k_top:]
    rho_topv = np.zeros(int(n_tot), dtype=np.float32)
    rho_topv[flat_idx] = 1.0
    rho_topv = rho_topv.reshape(res)
    rho_topv[prot] = 1.0
    bc_t = (sc["bc_masks"][0], sc["bc_masks"][1], sc["bc_masks"][2])
    f_t = (sc["forces"][0], sc["forces"][1], sc["forces"][2])
    isl_tv = analyze_structure_islands(rho_topv, sc["load_config"], threshold=0.5, bc_masks=bc_t, forces=f_t)
    if isl_tv["is_connected"]:
        rho_topv = np.where(isl_tv["main_island_mask"], 1.0, 0.0).astype(np.float32)
    res_topv = _eval_binary_design(rho_topv, sc, backend=backend)

    return {
        "iterations": iters,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "continuous": {
            "score": round(r_cont, 6),
            "volume_pct": round(vol_cont * 100.0, 2),
            "compliance": round(float(fem_cont.compliance), 2) if fem_cont.valid else None,
            "max_displacement": round(float(fem_cont.max_displacement), 2) if fem_cont.valid else None,
        },
        "bin_05": res_bin05,
        "bin_topv": res_topv,
    }, (rho_topv > 0.5).astype(np.uint8)


def _pick_contiguous_patch(coords: np.ndarray, rng: np.random.Generator, k: int) -> np.ndarray:
    seed_pt = coords[int(rng.integers(len(coords)))]
    d2 = np.sum((coords - seed_pt) ** 2, axis=1)
    k_pick = min(int(k), len(coords))
    idx = np.argpartition(d2, k_pick - 1)[:k_pick]
    return coords[idx]


def run_ea_hill_climber(
    sc: Dict[str, Any],
    max_fem_steps: int = 64,
    seed: int = 2026,
    backend: str = "fast_amg",
) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
    """
    Fair Equal-Budget Weak Discrete Baselines (identical 3D physics + CG1 load halo):
      1. `uniform_geodesic` (`UGH-13%`): 0-step connected geodesic hull at V~13.0%.
      2. `ea_hc_64` (`(1+1)-ES` Contiguous-Patch Hill-Climber): starts at `UGH-13%`
         and runs `max_fem_steps=64` exact FEM calls with 100% legal contiguous 3D surface
         patch mutations (50% iso-volume SWAP `+k/-k`, 25% ADD `+k`, 25% REM `-k`, all
         disconnect-safe under `filter_disconnect_safe_batch`), zero gradients/SED/NN.
    """
    rng = np.random.default_rng(int(seed))
    bc_t = (sc["bc_masks"][0], sc["bc_masks"][1], sc["bc_masks"][2])
    f_t = (sc["forces"][0], sc["forces"][1], sc["forces"][2])
    dm = sc["domain_mask"]
    prot = _get_cg1_load_halo(sc)

    skel = _build_geodesic_connected_skeleton(sc)
    ugh_dens = _dilate_to_volume(skel, sc, target_vol=0.130)
    ugh_dens[prot] = 1.0
    ugh_res = _eval_binary_design(ugh_dens, sc, backend=backend)

    t0 = time.perf_counter()
    cur_dens = ugh_dens.copy()
    cur_eval = dict(ugh_res)
    best_dens = cur_dens.copy()
    best_eval = dict(cur_eval)
    fem_calls = 1
    accepted = 0
    acc_by_op = {"SWAP": 0, "ADD": 0, "REM": 0}
    schedule = (48, 36, 28, 20, 16)
    milestones: Dict[str, float] = {"step_1": round(float(best_eval["score"]), 6)}

    for step in range(max_fem_steps - 1):
        b_idx = min(len(schedule) - 1, (step * len(schedule)) // max(1, max_fem_steps))
        k_batch = int(schedule[b_idx])

        va, vr = get_legal_moves(
            cur_dens,
            threshold=0.5,
            bc_masks=bc_t,
            forces=f_t,
            domain_mask=dm,
            surface_only_remove=True,
            include_load_seeds=False,
        )
        vr[prot] = 0.0
        ca = np.argwhere(va > 0)
        cr = np.argwhere(vr > 0)
        if len(ca) == 0 and len(cr) == 0:
            break

        u = float(rng.random())
        cand = cur_dens.copy()
        op_tag = "SWAP"
        if u < 0.50 and len(ca) > 0 and len(cr) > 0:
            op_tag = "SWAP"
            pts_a = _pick_contiguous_patch(ca, rng, k_batch)
            for p in pts_a:
                cand[int(p[0]), int(p[1]), int(p[2])] = 1.0
            pts_r = _pick_contiguous_patch(cr, rng, k_batch)
            acts_r = [(1, int(p[0]), int(p[1]), int(p[2])) for p in pts_r]
            acts_r = filter_disconnect_safe_batch(cand, acts_r, sc["load_config"], bc_masks=bc_t, forces=f_t)
            for _, x, y, z in acts_r:
                cand[x, y, z] = 0.0
        elif u < 0.75 and len(ca) > 0:
            op_tag = "ADD"
            pts_a = _pick_contiguous_patch(ca, rng, k_batch)
            for p in pts_a:
                cand[int(p[0]), int(p[1]), int(p[2])] = 1.0
        elif len(cr) > 0:
            op_tag = "REM"
            pts_r = _pick_contiguous_patch(cr, rng, k_batch)
            acts_r = [(1, int(p[0]), int(p[1]), int(p[2])) for p in pts_r]
            acts_r = filter_disconnect_safe_batch(cand, acts_r, sc["load_config"], bc_masks=bc_t, forces=f_t)
            if not acts_r:
                continue
            for _, x, y, z in acts_r:
                cand[x, y, z] = 0.0
        else:
            continue

        cand[prot] = 1.0
        ev = _eval_binary_design(cand, sc, backend=backend)
        fem_calls += 1

        if ev["connected"] and ev["score"] > cur_eval["score"] + 1e-6:
            cur_dens = cand
            cur_eval = ev
            accepted += 1
            acc_by_op[op_tag] += 1
            if ev["score"] > best_eval["score"]:
                best_dens = cand.copy()
                best_eval = dict(ev)

        if fem_calls in (16, 32, 48, 64, 96):
            milestones[f"step_{fem_calls}"] = round(float(best_eval["score"]), 6)

    best_eval["fem_calls"] = fem_calls
    best_eval["accepted_steps"] = accepted
    best_eval["accepted_by_op"] = acc_by_op
    best_eval["milestones"] = milestones
    best_eval["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return ugh_res, best_eval, (best_dens > 0.5).astype(np.uint8)


def _run_one_scenario(
    payload: Tuple[int, Dict[str, Any], int, int, int, str, Optional[Tuple[Dict[str, Any], np.ndarray]]]
) -> Tuple[int, Dict[str, Any], np.ndarray, np.ndarray]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    idx, sc, simp_iters, rhc_steps, seed, backend, cached_simp = payload
    simp_res, simp_g = run_simp3d_oc(sc, max_iter=simp_iters, backend=backend, cached_simp=cached_simp)
    ugh_res, ea_res, ea_g = run_ea_hill_climber(sc, max_fem_steps=rhc_steps, seed=seed + idx, backend=backend)
    rec = {
        "scenario_id": sc["id"],
        "suite": sc["suite"],
        "resolution": list(sc["resolution"]),
        "bc_type": sc["bc_type"],
        "simp3d": simp_res,
        "uniform_geodesic": ugh_res,
        "ea_hc_64": ea_res,
    }
    return idx, rec, simp_g, ea_g


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exact same-physics SIMP 3D and Fair Weak Baselines.")
    parser.add_argument("--suites", type=str, default="blind,ood,canonical")
    parser.add_argument("--backend", type=str, default="fast_amg", choices=["fast_amg", "dolfinx"])
    parser.add_argument("--simp-iters", type=int, default=40)
    parser.add_argument("--rhc-steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--simp-cache-json", type=Path, default=REPO_ROOT / "data/analysis/ood_simp_t1_t6_cache.json")
    parser.add_argument("--simp-cache-npz", type=Path, default=REPO_ROOT / "data/analysis/ood_simp_t1_t6_cache.npz")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "data/analysis/ood_baselines_benchmark.json")
    parser.add_argument("--out-npz", type=Path, default=REPO_ROOT / "data/analysis/ood_baselines_geometries.npz")
    args = parser.parse_args()

    wanted = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    specs: List[Dict[str, Any]] = []
    for w in wanted:
        if w == "blind":
            specs.extend(_prepare_scenario(sc, "blind") for sc in build_blind_test_scenarios())
        elif w == "ood":
            specs.extend(_prepare_scenario(sc, "ood") for sc in build_ood_benchmark_scenarios())
        elif w == "canonical":
            specs.extend(_prepare_scenario(sc, "canonical") for sc in CANONICAL_SCENARIOS)

    cache_map: Dict[str, Tuple[Dict[str, Any], np.ndarray]] = {}
    if args.simp_cache_json.exists() and args.simp_cache_npz.exists():
        cd = json.loads(args.simp_cache_json.read_text(encoding="utf-8"))
        cg = np.load(args.simp_cache_npz)
        for item in cd.get("scenarios", []):
            sid = item["scenario_id"]
            gk = f"{sid}__simp_topv"
            if gk in cg.files:
                cache_map[sid] = (item["simp3d"], np.asarray(cg[gk], dtype=np.uint8))

    t_all = time.perf_counter()
    results_by_idx: Dict[int, Dict[str, Any]] = {}
    geoms: Dict[str, np.ndarray] = {}

    def _flush_snapshot(final: bool = False) -> None:
        ordered = [results_by_idx[i] for i in sorted(results_by_idx.keys())]
        payload = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "complete": final,
            "completed_count": len(ordered),
            "expected_count": len(specs),
            "backend": args.backend,
            "cg1_load_halo_protected": True,
            "simp_params": {"v_target": 0.135, "r_min": 2.0, "p_penal": 3.0, "max_iter": args.simp_iters},
            "ea_hc_params": {
                "algorithm": "(1+1)-ES Legal Contiguous-Patch Hill-Climber",
                "max_fem_steps": args.rhc_steps,
                "seed_base": args.seed,
                "op_probs": {"SWAP": 0.50, "ADD": 0.25, "REM": 0.25},
                "schedule": [48, 36, 28, 20, 16],
            },
            "total_wall_sec": round(time.perf_counter() - t_all, 2),
            "scenarios": ordered,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if geoms:
            np.savez_compressed(args.out_npz, **geoms)

    jobs = [
        (idx, sc, args.simp_iters, args.rhc_steps, args.seed, args.backend, cache_map.get(sc["id"]))
        for idx, sc in enumerate(specs)
    ]
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_run_one_scenario, job) for job in jobs]
        for fut in as_completed(futs):
            idx, rec, simp_g, ea_g = fut.result()
            sid = rec["scenario_id"]
            results_by_idx[idx] = rec
            geoms[f"{sid}__simp_topv"] = simp_g
            geoms[f"{sid}__ea_hc_64"] = ea_g
            sr, ur, er = rec["simp3d"], rec["uniform_geodesic"], rec["ea_hc_64"]
            print(
                f"[{len(results_by_idx)}/{len(specs)}] {sid} ({rec['suite']}) | "
                f"SIMP cont={sr['continuous']['score']:+.4f} b05={sr['bin_05']['score']:+.4f} topV+H={sr['bin_topv']['score']:+.4f} | "
                f"UGH13={ur['score']:+.4f} | EA-HC-64={er['score']:+.4f} (acc={er['accepted_steps']}/{er['fem_calls']} {er['accepted_by_op']}, {er['elapsed_sec']:.1f}s)",
                flush=True,
            )
            _flush_snapshot(final=False)

    _flush_snapshot(final=True)
    print(f"Saved -> {args.out_json} & {args.out_npz} (wall={time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
