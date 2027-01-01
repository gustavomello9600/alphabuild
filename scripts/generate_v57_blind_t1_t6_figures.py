#!/usr/bin/env python3
"""
Generate all 5 publication-grade (300 DPI) figures and compact offline snapshots
for the AlphaBuild Stage 6 v5.7b Final Campaign & Frozen Blind Suite T1-T6 Report.

Figures written to `docs/figures/blind_t1_t6/`:
  1. fig01_campaign_lineage_and_gen16_selection.png
  2. fig02_dev_vs_blind_forest_and_deltas.png
  3. fig03_t5_self_demolition_and_ood_calibration.png
  4. fig04_blind_T1_T3_anatomical_plate.png
  5. fig05_blind_T4_T6_anatomical_plate.png

Compact reproducible snapshots written to `data/analysis/v57_blind_t1_t6/`:
  - alphabuild_blind_t1_t6_geometries.npz
  - blind_t1_t6_trajectories.json
  - gen16_final_promotion.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.ndimage import convolve, label as nd_label

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.selfplay.reward import (
    calculate_pbrs_potential,
    calculate_reward,
    compute_geodesic_load_distance_fields,
)
from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_blind_test_scenarios
from alphabuilder.src.logic.storage import deserialize_array
from scripts.study_viz_standard import compute_occupied_x_span, _front_depth_map_neg_x

FIG_DIR = REPO_ROOT / "docs" / "figures" / "blind_t1_t6"
SNAP_DIR = REPO_ROOT / "data" / "analysis" / "v57_blind_t1_t6"
DEV_SNAP = REPO_ROOT / "data" / "analysis" / "v57_gen16_best" / "compare_beso_v57_gen16_best.json"

DEFAULT_BLIND_DB = Path("/tmp/opencode/eval_blind_t1_t6_alphabuild.db")
DEFAULT_PROMO_JSON = Path("/tmp/opencode/v57_final_promotion.json")
DEFAULT_SWA_CMP = Path("/tmp/opencode/compare_beso_gen16_swa.json")
DEFAULT_LAST_CMP = Path("/tmp/opencode/compare_beso_gen16_last.json")

C_AB = "#1D4ED8"
C_AB_LIGHT = "#60A5FA"
C_BESO = "#334155"
C_BESO_LIGHT = "#94A3B8"
C_WIN = "#047857"
C_LOSS = "#B91C1C"
C_AMBER = "#B45309"
C_VIOLET = "#6D28D9"
C_TEAL = "#0F766E"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_SUB = "#334155"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.85,
    "grid.color": C_GRID,
    "grid.linewidth": 0.65,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

# Blind scenario visualization specs:
# (title, bc_kind, list of load_vecs (lx, ly, lz, fx, fy, fz), list of keepouts (x0, x1, y0, y1))
BLIND_META: Dict[str, Tuple[str, str, List[Tuple[float, float, float, float, float, float]], List[Tuple[int, int, int, int]]]] = {
    "T1_cantilever_asymmetric_top": (
        "T1: Balanço assimétrico superior 3D (64×32×8)",
        "full",
        [(54, 26, 5.5, 0.0, -1.0, 0.0)],
        [],
    ),
    "T2_multiload_3d_dual": (
        "T2: Multi-carga 3D simultânea ±Z (64×32×8)",
        "full",
        [(36, 24, 1.5, 0.0, -0.923, 0.385), (61, 8, 5.5, 0.0, -0.923, -0.385)],
        [],
    ),
    "T3_double_keepout_cantilever": (
        "T3: Dupla janela proibida multi-vão (64×32×8)",
        "full",
        [(61, 14, 3.5, 0.0, -1.0, 0.0)],
        [(14, 28, 10, 22), (36, 50, 10, 22)],
    ),
    "T4_unseen_res_56x28x8": (
        "T4: Resolução inédita 56×28×8 (RAIL_XY exc.)",
        "rail",
        [(53, 20, 1.5, 0.0, -1.0, 0.0)],
        [],
    ),
    "T5_bridge_mbb_asymmetric": (
        "T5: Ponte MBB assimétrica x=20 (64×32×8)",
        "mbb",
        [(20, 30, 3.5, 0.0, -1.0, 0.0)],
        [],
    ),
    "T6_corner_l_3d_angled": (
        "T6: Suporte em L + carga 3D inclinada (64×32×8)",
        "corner_l",
        [(56, 22, 5.5, 0.30, -0.90, -0.316)],
        [],
    ),
}

SHORT_BLIND = {
    "T1_cantilever_asymmetric_top": "T1",
    "T2_multiload_3d_dual": "T2",
    "T3_double_keepout_cantilever": "T3",
    "T4_unseen_res_56x28x8": "T4",
    "T5_bridge_mbb_asymmetric": "T5",
    "T6_corner_l_3d_angled": "T6",
}


def _pt_num(val: float, decimals: int = 4, signed: bool = False) -> str:
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(val).replace(".", ",")


def _cc6_and_cb3d(arr: np.ndarray) -> Tuple[int, int]:
    b = (arr > 0.5).astype(np.uint8)
    s6 = np.array([
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    ])
    _, n6 = nd_label(b, structure=s6)
    c000, c001 = b[:-1, :-1, :-1], b[:-1, :-1, 1:]
    c010, c011 = b[:-1, 1:, :-1], b[:-1, 1:, 1:]
    c100, c101 = b[1:, :-1, :-1], b[1:, :-1, 1:]
    c110, c111 = b[1:, 1:, :-1], b[1:, 1:, 1:]
    cb3 = (
        ((c000 == 1) & (c011 == 1) & (c101 == 1) & (c110 == 1)
         & (c001 == 0) & (c010 == 0) & (c100 == 0) & (c111 == 0))
        | ((c000 == 0) & (c011 == 0) & (c101 == 0) & (c110 == 0)
           & (c001 == 1) & (c010 == 1) & (c100 == 1) & (c111 == 1))
    )
    return int(n6), int(cb3.sum())


def load_or_extract_blind_snapshots(
    blind_db: Path,
    promo_json: Path,
    swa_cmp: Path,
    last_cmp: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    verdict = json.loads((SNAP_DIR / "blind_t1_t6_verdict.json").read_text(encoding="utf-8"))
    ab_eval = json.loads((SNAP_DIR / "eval_blind_t1_t6_alphabuild.json").read_text(encoding="utf-8"))
    beso_eval = json.loads((SNAP_DIR / "beso3d_blind_t1_t6.json").read_text(encoding="utf-8"))
    beso_npz = np.load(SNAP_DIR / "beso3d_blind_t1_t6_geometries.npz")
    beso_geoms = {k.replace("__pareto", ""): (beso_npz[k] > 0.5).astype(np.uint8) for k in beso_npz.files if k.endswith("__pareto")}

    snap_ab_npz = SNAP_DIR / "alphabuild_blind_t1_t6_geometries.npz"
    snap_traj = SNAP_DIR / "blind_t1_t6_trajectories.json"
    snap_promo = SNAP_DIR / "gen16_final_promotion.json"

    # Consolidate Gen 16 promotion snapshot if live files exist
    if promo_json.exists() and DEV_SNAP.exists() and swa_cmp.exists() and last_cmp.exists():
        promo_raw = json.loads(promo_json.read_text(encoding="utf-8"))
        cands = {}
        for tag, fp in [("best", DEV_SNAP), ("swa", swa_cmp), ("last", last_cmp)]:
            d = json.loads(fp.read_text(encoding="utf-8"))
            cands[tag] = {
                "ab_combo": d["ab_combo"],
                "beso_combo": d["beso_combo"],
                "combo_delta": d["combo_delta"],
                "conn_ext": d["conn_ext"],
                "conn_ood": d["conn_ood"],
                "ext_mean": d["ext_bootstrap"]["mean_a"],
                "ood_mean": d["ood_bootstrap"]["mean_a"],
                "all10_delta": d["all10_bootstrap"]["mean_delta"],
                "all10_ci95": [d["all10_bootstrap"]["ci95_low"], d["all10_bootstrap"]["ci95_high"]],
                "all10_wtl": [d["all10_bootstrap"]["wins"], d["all10_bootstrap"]["ties"], d["all10_bootstrap"]["losses"]],
                "robust_ready": d["gates"]["robust_ready_for_blind_t1_t6"],
            }
        promo_payload = {
            "promotion": promo_raw,
            "candidates": cands,
        }
        snap_promo.write_text(json.dumps(promo_payload, indent=2), encoding="utf-8")
    promo_data = json.loads(snap_promo.read_text(encoding="utf-8"))

    if blind_db.exists():
        ab_geoms_save: Dict[str, np.ndarray] = {}
        traj_out: Dict[str, Any] = {"scenarios": {}, "t5_trace": []}
        specs = {s["id"]: s for s in build_blind_test_scenarios()}
        con = sqlite3.connect(f"file:{blind_db}?mode=ro", uri=True)
        ab_ep_by_id = {ep["scenario_id"]: ep for ep in ab_eval["episodes"]}
        beso_by_id = {sc["scenario_id"]: sc for sc in beso_eval["scenarios"]}

        for sid in BLIND_META:
            gid = f"blind_t1_t6__{sid}"
            row = con.execute(
                "SELECT step, density_blob FROM game_steps WHERE game_id=? ORDER BY step DESC LIMIT 1",
                (gid,),
            ).fetchone()
            arr = (deserialize_array(row[1]) > 0.5).astype(np.uint8)
            ab_geoms_save[sid] = arr
            bs = beso_geoms[sid]
            inter = int(np.logical_and(arr, bs).sum())
            union = int(np.logical_or(arr, bs).sum())
            iou = float(inter / union) if union > 0 else 0.0
            cc6_ab, cb3_ab = _cc6_and_cb3d(arr)
            cc6_bs, cb3_bs = _cc6_and_cb3d(bs)
            ep = ab_ep_by_id[sid]
            traj_out["scenarios"][sid] = {
                "last_step": int(row[0]),
                "p1_steps": ep["phase1_steps_to_connect"],
                "p2_steps": int(ep["phase2_steps_run"]),
                "beso_iter": int(beso_by_id[sid]["iterations_run"]),
                "beso_iso_v_score": float(beso_by_id[sid]["iso_v"]["total_score"]),
                "cc6_ab": cc6_ab,
                "cb3d_ab": cb3_ab,
                "cc6_beso": cc6_bs,
                "cb3d_beso": cb3_bs,
                "iou_vs_beso": round(iou, 4),
                "value_mae": ep["value_calibration_p2"]["mae"],
                "value_bias": ep["value_calibration_p2"]["bias_net_minus_fem"],
                "log_c_bias": ep["physics_aux_diagnostics"]["log_c_bias_pred_minus_true"],
                "p1_conn_prob_mean": ep["physics_aux_diagnostics"]["p1_conn_prob_mean"],
                "final_conn_prob": ep["physics_aux_diagnostics"]["final_conn_prob"],
            }

        # Extract exact step-by-step T5 self-demolition trace
        t5 = specs["T5_bridge_mbb_asymmetric"]
        bc5 = tuple(t5["bc_masks"])
        f5 = tuple(t5["forces"])
        dfs5 = compute_geodesic_load_distance_fields((64, 32, 8), f5)
        sup_left = (t5["bc_masks"].sum(axis=0) > 0.5) & (np.arange(64)[:, None, None] < 5)
        sup_right = (t5["bc_masks"].sum(axis=0) > 0.5) & (np.arange(64)[:, None, None] > 58)
        rows_t5 = con.execute(
            "SELECT step, density_blob, value, connected_load_fraction, selected_actions_json "
            "FROM game_steps WHERE game_id='blind_t1_t6__T5_bridge_mbb_asymmetric' ORDER BY step"
        ).fetchall()
        for step, dblob, vp, clf, aj in rows_t5:
            b = deserialize_array(dblob) > 0.5
            if int(step) == 26:
                ab_geoms_save["T5_step26_pre_demolition"] = b.astype(np.uint8)
            lbl, n_isl = nd_label(b)
            l_lbls = set(np.unique(lbl[sup_left])) - {0}
            r_lbls = set(np.unique(lbl[sup_right])) - {0}
            l_anc = np.isin(lbl, list(l_lbls)) if l_lbls else np.zeros_like(b)
            r_anc = np.isin(lbl, list(r_lbls)) if r_lbls else np.zeros_like(b)
            d_l = float(dfs5[0][l_anc].min()) if np.any(l_anc) else None
            d_r = float(dfs5[0][r_anc].min()) if np.any(r_anc) else None
            phi, _ = calculate_pbrs_potential(
                b.astype(np.float32), bc5, f5, t5["load_config"],
                bidirectional=False, dist_field=dfs5[0], dist_fields=dfs5,
            )
            acts = json.loads(aj) if aj else []
            n_add = sum(1 for a in acts if (a["channel"] if isinstance(a, dict) else a[0]) == 0)
            n_rem = sum(1 for a in acts if (a["channel"] if isinstance(a, dict) else a[0]) == 1)
            traj_out["t5_trace"].append({
                "step": int(step),
                "vol_pct": round(float(b.mean() * 100.0), 3),
                "pin_vox": int(b[:7].sum()),
                "gap_vox": int(b[7:14].sum()),
                "tip_vox": int(b[14:21].sum()),
                "right_vox": int(b[21:].sum()),
                "d_left": round(d_l, 2) if d_l is not None else None,
                "d_right": round(d_r, 2) if d_r is not None else None,
                "phi": round(float(phi), 4),
                "clf": round(float(clf), 4),
                "v_pred": round(float(vp), 4),
                "n_add": int(n_add),
                "n_rem": int(n_rem),
                "n_islands": int(n_isl),
            })
        con.close()
        np.savez_compressed(snap_ab_npz, **ab_geoms_save)
        snap_traj.write_text(json.dumps(traj_out, indent=2), encoding="utf-8")

    ab_npz = np.load(snap_ab_npz)
    ab_geoms = {k: (ab_npz[k] > 0.5).astype(np.uint8) for k in ab_npz.files}
    traj_data = json.loads(snap_traj.read_text(encoding="utf-8"))
    return verdict, ab_eval, beso_eval, ab_geoms, beso_geoms, traj_data, promo_data


# =============================================================================
# VECTORIZED 3D SHADED RENDERER + MULTI-LOAD / DOUBLE-KEEPOUT / CORNER-L 3-VIEW
# =============================================================================
def _extract_shaded_quads(solid: np.ndarray, base_hex: str) -> Tuple[np.ndarray, np.ndarray]:
    b = np.asarray(solid) > 0.5
    nx, ny, nz = b.shape
    kernel = np.ones((3, 3, 3), dtype=np.float32)
    kernel[1, 1, 1] = 0.0
    occ_nbr = convolve(b.astype(np.float32), kernel, mode="constant", cval=0.0) / 26.0
    p = np.pad(b, 1, mode="constant", constant_values=False)
    base_rgb = np.array(mcolors.to_rgb(base_hex), dtype=np.float32)

    l1 = np.array([0.45, 0.78, 0.43], dtype=np.float32)
    l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.55, 0.35, -0.75], dtype=np.float32)
    l2 /= np.linalg.norm(l2)

    face_specs = [
        (p[2:, 1:-1, 1:-1], (1, 0, 0),  [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        (p[:-2, 1:-1, 1:-1], (-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
        (p[1:-1, 2:, 1:-1], (0, 1, 0),  [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
        (p[1:-1, :-2, 1:-1], (0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        (p[1:-1, 1:-1, 2:], (0, 0, 1),  [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
        (p[1:-1, 1:-1, :-2], (0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
    ]
    all_quads: List[np.ndarray] = []
    all_cols: List[np.ndarray] = []
    for nbr_occ, norm_xyz, corners in face_specs:
        exposed = b & (~nbr_occ)
        if not np.any(exposed):
            continue
        xs, ys, zs = np.nonzero(exposed)
        n_f = len(xs)
        nvec = np.array(norm_xyz, dtype=np.float32)
        diff1 = max(0.0, float(np.dot(nvec, l1)))
        diff2 = max(0.0, float(np.dot(nvec, l2)))
        ao = 1.0 - 0.34 * occ_nbr[xs, ys, zs]
        height_lift = 0.92 + 0.14 * (ys.astype(np.float32) / max(1.0, float(ny - 1)))
        intensity = np.clip((0.40 + 0.50 * diff1 + 0.18 * diff2) * ao * height_lift, 0.25, 1.18)
        quads = np.empty((n_f, 4, 3), dtype=np.float32)
        for ci, (dx, dy, dz) in enumerate(corners):
            quads[:, ci, 0] = xs + dx
            quads[:, ci, 1] = zs + dz
            quads[:, ci, 2] = ys + dy
        cols = np.clip(base_rgb[None, :] * intensity[:, None], 0.0, 1.0)
        rgba = np.concatenate([cols, np.ones((n_f, 1), dtype=np.float32)], axis=1)
        all_quads.append(quads)
        all_cols.append(rgba)
    if not all_quads:
        return np.zeros((0, 4, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
    return np.concatenate(all_quads, axis=0), np.concatenate(all_cols, axis=0)


def _draw_box_3d(ax: Any, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
                 facecolor: str, edgecolor: str, alpha: float = 0.18, lw: float = 0.75, ls: str = "--") -> None:
    faces = [
        [(x0, z0, y0), (x1, z0, y0), (x1, z0, y1), (x0, z0, y1)],
        [(x0, z1, y0), (x1, z1, y0), (x1, z1, y1), (x0, z1, y1)],
        [(x0, z0, y0), (x0, z1, y0), (x0, z1, y1), (x0, z0, y1)],
        [(x1, z0, y0), (x1, z1, y0), (x1, z1, y1), (x1, z0, y1)],
        [(x0, z0, y0), (x1, z0, y0), (x1, z1, y0), (x0, z1, y0)],
        [(x0, z0, y1), (x1, z0, y1), (x1, z1, y1), (x0, z1, y1)],
    ]
    ax.add_collection3d(Poly3DCollection(faces, facecolors=facecolor, edgecolors=edgecolor, linewidths=lw, linestyles=ls, alpha=alpha))


def render_blind_3d_panel(
    ax: Any,
    density: np.ndarray,
    bc_kind: str,
    loads: List[Tuple[float, float, float, float, float, float]],
    base_hex: str,
    keepouts: List[Tuple[int, int, int, int]],
    elev: float = 19.0,
    azim: float = -62.0,
) -> None:
    nx, ny, nz = density.shape
    quads, cols = _extract_shaded_quads(density, base_hex=base_hex)
    _draw_box_3d(ax, 0, nx, 0, ny, 0, nz, facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.0, lw=0.55, ls=":")

    if bc_kind in ("full", "rail"):
        col_s = "#0F172A" if bc_kind == "full" else "#64748B"
        _draw_box_3d(ax, -0.6, 0.3, 0, ny, 0, nz, facecolor=col_s, edgecolor=col_s, alpha=0.22, lw=0.5, ls="-")
    elif bc_kind == "mbb":
        _draw_box_3d(ax, -0.6, 0.5, 0, 6, 0, nz, facecolor="#0F172A", edgecolor="#0F172A", alpha=0.40, lw=0.6, ls="-")
        _draw_box_3d(ax, nx - 0.5, nx + 0.6, 0, 6, 0, nz, facecolor=C_AMBER, edgecolor=C_AMBER, alpha=0.45, lw=0.6, ls="-")
    elif bc_kind == "corner_l":
        _draw_box_3d(ax, -0.6, 0.4, 0, 16, 0, nz, facecolor="#0F172A", edgecolor="#0F172A", alpha=0.35, lw=0.6, ls="-")
        _draw_box_3d(ax, 0, 16, -0.6, 0.4, 0, nz, facecolor="#0F172A", edgecolor="#0F172A", alpha=0.35, lw=0.6, ls="-")

    if len(quads) > 0:
        edge_rgba = mcolors.to_rgba("#0F172A", alpha=0.22)
        ax.add_collection3d(Poly3DCollection(quads, facecolors=cols, edgecolors=edge_rgba, linewidths=0.12))

    for x0, x1, y0, y1 in keepouts:
        _draw_box_3d(ax, x0, x1, y0, y1, 0, nz, facecolor="#FCA5A5", edgecolor=C_LOSS, alpha=0.22, lw=0.9, ls="--")

    arrow_len = 8.0 if ny >= 28 else 6.5
    max_ly = 0.0
    for lx, ly, lz, fx, fy, fz in loads:
        max_ly = max(max_ly, ly)
        sx, sy, sz = lx - fx * arrow_len, ly - fy * arrow_len, lz - fz * (arrow_len * 0.45)
        ax.quiver(sx, sz + 0.5, sy, fx * arrow_len, fz * (arrow_len * 0.45), fy * arrow_len,
                  color=C_LOSS, linewidth=1.7, arrow_length_ratio=0.34, zorder=20)
        ax.scatter([lx + 0.5], [lz + 0.5], [ly + 0.5], color=C_LOSS, s=16, depthshade=False, zorder=25)

    ax.set_xlim(-1.0, nx + 1.0)
    ax.set_ylim(-0.5, nz + 0.5)
    ax.set_zlim(-1.0, ny + (4.5 if max_ly > ny - 5 else 1.5))
    ax.set_box_aspect((nx, nz * 1.18, ny), zoom=1.18)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor("white")


def draw_blind_3view(
    fig: plt.Figure,
    subplot_spec: gridspec.SubplotSpec,
    density: np.ndarray,
    bc_kind: str,
    loads: List[Tuple[float, float, float, float, float, float]],
    keepouts: List[Tuple[int, int, int, int]],
    title_txt: str,
    sub_txt: str,
    show_axis_labels: bool = False,
    show_section_headers: bool = True,
    cmap_name: str = "Blues",
    title_color: str = "#0F172A",
) -> None:
    dens = np.asarray(density, dtype=np.float32)
    solid = dens > 0.5
    nx, ny, nz = dens.shape
    x_min, x_max, x_mid = compute_occupied_x_span(dens)

    inner = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=subplot_spec, width_ratios=[3.85, 1.15, 1.15], wspace=0.14)
    ax_xy = fig.add_subplot(inner[0])
    ax_yz = fig.add_subplot(inner[1])
    ax_cut = fig.add_subplot(inner[2])

    cmap_b = plt.get_cmap(cmap_name).copy()
    cmap_b.set_bad(color="#F8FAFC")

    xy_mean = dens.mean(axis=2).T
    xy_mask = np.ma.masked_where(dens.sum(axis=2).T <= 0.0, xy_mean)
    ax_xy.imshow(xy_mask, origin="lower", cmap=cmap_b, vmin=0.0, vmax=1.0, aspect="auto")

    if bc_kind == "full":
        ax_xy.add_patch(patches.Rectangle((-0.4, -0.4), 1.3, ny - 0.2, facecolor="#1E293B", edgecolor="none"))
    elif bc_kind == "rail":
        ax_xy.add_patch(patches.Rectangle((-0.4, -0.4), 1.3, ny - 0.2, facecolor="#475569", edgecolor="none"))
    elif bc_kind == "mbb":
        ax_xy.add_patch(patches.Rectangle((-0.4, -0.4), 1.5, 6.2, facecolor="#1E293B", edgecolor="none"))
        ax_xy.add_patch(patches.Rectangle((nx - 1.3, -0.4), 1.5, 6.2, facecolor="#B45309", edgecolor="none"))
    elif bc_kind == "corner_l":
        ax_xy.add_patch(patches.Rectangle((-0.4, -0.4), 1.4, 16.4, facecolor="#1E293B", edgecolor="none"))
        ax_xy.add_patch(patches.Rectangle((-0.4, -0.4), 16.4, 1.4, facecolor="#1E293B", edgecolor="none"))

    for x0, x1, y0, y1 in keepouts:
        ax_xy.add_patch(patches.Rectangle(
            (x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
            facecolor="#FEE2E2", edgecolor="#DC2626", hatch="////", linewidth=0.9, alpha=0.82,
        ))

    halo = [pe.Stroke(linewidth=2.2, foreground="white", alpha=0.88), pe.Normal()]
    ax_xy.axvline(x_mid, color="#0F172A", ls="--", lw=1.05, alpha=0.85, zorder=5, path_effects=halo)
    top_clash = any(abs(x_mid - lx) < 5 and ly > ny - 6 for lx, ly, *_ in loads)
    label_dx = -4.0 if top_clash else 1.2
    ha_lbl = "right" if label_dx < 0 else "left"
    y_top_a = ny - 6.8 if top_clash else ny - 2.3
    for y_arr, lbl in ((y_top_a, "A"), (1.8, "A'")):
        arr = ax_xy.annotate(
            "", xy=(max(0.5, x_mid - 3.8), y_arr), xytext=(x_mid, y_arr),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color="#0F172A", lw=1.15), zorder=6,
        )
        arr.arrow_patch.set_path_effects(halo)
        ax_xy.text(
            x_mid + label_dx, y_arr, lbl, fontsize=6.5, fontweight="bold", color="#0F172A",
            ha=ha_lbl, va="center",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="#CBD5E1", lw=0.4, alpha=0.92), zorder=7,
        )

    for lx, ly, lz, fx, fy, fz in loads:
        arrow_scale = 2.6 if (ly > ny - 4 and fy < -0.5) else 5.2
        y_src = min(ny - 0.6, ly - fy * arrow_scale) if (fy < -0.5 and ly > ny - 4) else (ly - fy * arrow_scale)
        ax_xy.annotate(
            "", xy=(lx, ly), xytext=(lx - fx * arrow_scale, y_src),
            arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.45", color="#DC2626", lw=1.6), zorder=7,
        )
        ax_xy.scatter([lx], [ly], color="#DC2626", s=15, zorder=8)

    ax_xy.set_xlim(-1.0, nx - 0.5)
    ax_xy.set_ylim(-0.5, ny - 0.5)
    ax_xy.grid(False)

    # Front YZ (-X)
    prox, occ = _front_depth_map_neg_x(solid, x_min, x_max)
    thick_yz = dens.mean(axis=0)
    yz_score = np.clip(0.22 + 0.74 * (0.82 * prox + 0.18 * thick_yz), 0.22, 0.96)
    ax_yz.imshow(np.ma.masked_where(~np.fliplr(occ), np.fliplr(yz_score)), origin="lower", cmap=cmap_b, vmin=0.0, vmax=1.0, aspect="auto")
    for lx, ly, lz, fx, fy, fz in loads:
        z_plot = float(nz - 1) - float(lz)
        ax_yz.scatter([z_plot], [ly], color="#DC2626", edgecolors="white", linewidths=0.6, s=22, zorder=7)
        if abs(fz) > 0.05:
            # In -X right-handed view, +Z is LEFT -> positive fz points LEFT (-dx_plot)
            dz_plot = -fz * 3.0
            ax_yz.annotate(
                "", xy=(z_plot, ly), xytext=(z_plot - dz_plot, ly - fy * 2.5),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color="#DC2626", lw=1.15), zorder=8,
            )
    ax_yz.grid(False)

    # Cut A-A'
    if x_mid > x_min:
        bg_solid = solid[:x_mid, :, :]
        prox_bg, occ_bg = _front_depth_map_neg_x(bg_solid, x_min, max(x_min + 1, x_mid - 1))
        bg_val = np.clip(0.14 + 0.24 * prox_bg, 0.14, 0.38)
    else:
        occ_bg = np.zeros((ny, nz), dtype=bool)
        bg_val = np.zeros((ny, nz), dtype=np.float32)
    ax_cut.imshow(np.ma.masked_where(~np.fliplr(occ_bg), np.fliplr(bg_val)), origin="lower", cmap=cmap_b, vmin=0.0, vmax=1.0, aspect="auto", zorder=2)
    cut_plane = np.fliplr(solid[x_mid, :, :])
    cut_rgba = np.zeros((ny, nz, 4), dtype=np.float32)
    cut_rgba[cut_plane] = mcolors.to_rgba("#0F172A", alpha=0.96)
    ax_cut.imshow(cut_rgba, origin="lower", aspect="auto", zorder=4)
    ax_cut.grid(False)

    for ax_box in (ax_xy, ax_yz, ax_cut):
        for sp in ("top", "right", "bottom", "left"):
            ax_box.spines[sp].set_visible(True)
            ax_box.spines[sp].set_color("#94A3B8" if ax_box is ax_xy else "#CBD5E1")
            ax_box.spines[sp].set_linewidth(0.75)
    for ax_side in (ax_yz, ax_cut):
        ax_side.set_xlim(-0.5, nz - 0.5)
        ax_side.set_ylim(-0.5, ny - 0.5)
        ax_side.set_yticks([])

    if show_axis_labels:
        ax_xy.set_xticks([0, nx // 2, nx - 1])
        ax_xy.set_yticks([0, ny - 1])
        ax_xy.tick_params(labelsize=6.8, length=2.0, pad=1.5)
        ax_yz.set_xticks([0, nz - 1])
        ax_yz.set_xticklabels([f"{nz - 1}", "0"])
        ax_yz.tick_params(labelsize=6.8, length=2.0, pad=1.5)
        ax_cut.set_xticks([0, nz - 1])
        ax_cut.set_xticklabels([f"{nz - 1}", "0"])
        ax_cut.tick_params(labelsize=6.8, length=2.0, pad=1.5)
        ax_xy.set_xlabel("X (apoio → carga)", fontsize=7.0, labelpad=1.5)
        ax_yz.set_xlabel("Z (−X)", fontsize=7.0, labelpad=1.5)
        ax_cut.set_xlabel("Z (−X)", fontsize=7.0, labelpad=1.5)
    else:
        ax_xy.set_xticks([])
        ax_xy.set_yticks([])
        ax_yz.set_xticks([])
        ax_cut.set_xticks([])

    if show_section_headers:
        ax_xy.text(0.5, 1.015, "XY", transform=ax_xy.transAxes, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#334155")
        ax_yz.text(0.5, 1.015, "YZ (−X)", transform=ax_yz.transAxes, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#334155")
        ax_cut.text(0.5, 1.015, f"A–A' ({x_mid})", transform=ax_cut.transAxes, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0F172A")
    elif not show_axis_labels:
        ax_yz.text(0.5, -0.05, "YZ", transform=ax_yz.transAxes, ha="center", va="top", fontsize=6.0, color="#64748B")
        ax_cut.text(0.5, -0.05, f"x={x_mid}", transform=ax_cut.transAxes, ha="center", va="top", fontsize=6.0, color="#334155")

    y_sub = 1.11 if show_section_headers else 1.015
    y_title = 1.21 if show_section_headers else 1.115
    ax_xy.text(0.0, y_title, title_txt, transform=ax_xy.transAxes, ha="left", va="bottom", fontsize=7.5, fontweight="bold", color=title_color)
    ax_xy.text(0.0, y_sub, sub_txt, transform=ax_xy.transAxes, ha="left", va="bottom", fontsize=5.8, color="#334155")


# =============================================================================
# FIG 1: CAMPAIGN LINEAGE, GEN 16 TRAINING, PROMOTION & PRE-BLIND vs BLIND GAP
# =============================================================================
def build_fig01_campaign_lineage(verdict: Dict[str, Any], promo_data: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.28, left=0.065, right=0.935, top=0.90, bottom=0.08)
    fig.suptitle(
        "Progressão da Campanha AlphaBuild (Gen 0 → Gen 16 best), Dinâmica de Treino e Quebra Pré-Cego vs. Cego (T1–T6)",
        fontsize=11.2, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # (A) Full Lineage S1-S6 / G1-G4 / Combo vs BESO + Blind T1-T6 point
    ax = axes[0, 0]
    gens = ["Gen 0\n(wu)", "Gen 9\nv5.4", "Gen 11\nv5.5", "Gen 12\nv5.5", "Gen 13\nv5.6", "Gen 14\nv5.6", "Gen 15\nswa", "Gen 16\nbest"]
    x = np.arange(len(gens))
    ext_s = [0.270, 0.562, 0.5948, 0.6062, 0.5493, 0.6320, 0.6227, 0.6519]
    ood_s = [-0.210, 0.525, 0.5653, 0.5623, -0.2200, 0.6121, 0.1863, 0.6500]
    cmb_s = [0.030, 0.5435, 0.5801, 0.5843, 0.1647, 0.6220, 0.4045, 0.6510]

    ax.axhline(0.6181, color=C_BESO, ls="--", lw=1.25, label="BESO 3D Pareto Combo (0,6181)")
    ax.plot(x, ext_s, "-o", color=C_AB, lw=1.75, ms=5.0, label="S1–S6 Canônica (EXT)")
    ax.plot(x, ood_s, "-s", color=C_TEAL, lw=1.55, ms=4.5, alpha=0.88, label="G1–G4 OOD")
    ax.plot(x, cmb_s, "-D", color=C_VIOLET, lw=2.1, ms=5.6, label="Combo 50/50 (S1–S6 + G1–G4)")
    # Mark blind T1-T6 at x=7
    ax.scatter([7.0], [verdict["bootstrap"]["mean_a"]], marker="X", s=95, color=C_LOSS, zorder=10,
               label=f"Blind T1–T6 (n=6): {verdict['bootstrap']['mean_a']:.4f}")
    ax.scatter([7.0], [verdict["bootstrap"]["mean_b"]], marker="P", s=75, color=C_AMBER, zorder=10,
               label=f"BESO Blind T1–T6: {verdict['bootstrap']['mean_b']:.4f}")
    ax.annotate("Gen 16 best\nCombo 0,6510", xy=(7, 0.6510), xytext=(5.15, 0.72),
                fontsize=7.2, fontweight="bold", color=C_VIOLET,
                arrowprops=dict(arrowstyle="->", color=C_VIOLET, lw=1.0))
    ax.annotate("Blind T1–T6\n0,1704 (5/6)", xy=(7, 0.1704), xytext=(5.1, 0.02),
                fontsize=7.2, fontweight="bold", color=C_LOSS,
                arrowprops=dict(arrowstyle="->", color=C_LOSS, lw=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(gens, fontsize=7.2)
    ax.set_ylim(-0.32, 0.84)
    ax.set_ylabel("Recompensa Média $R_{\\mathrm{v3.3}}$")
    ax.set_title("(A) Linhagem Gen 0 → Gen 16 best e Contraste com Suíte Cega T1–T6")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.4, ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    # (B) Gen 16 5-Epoch Training Dynamics (best = Epoch 1)
    ax = axes[0, 1]
    ep = np.array([1, 2, 3, 4, 5])
    tr_loss = np.array([1.4662, 1.4274, 1.3807, 1.3659, 1.3477])
    val_comb = np.array([0.7547, 0.7669, 0.7548, 0.7577, 0.7588])
    val_mae = np.array([0.0272, 0.0297, 0.0268, 0.0270, 0.0270])

    ax.plot(ep, val_comb, "-o", color=C_AB, lw=2.0, ms=6.0, label="Validação Combinada (val_loss)")
    ax.scatter([1], [val_comb[0]], s=110, facecolors="none", edgecolors=C_WIN, lw=2.2, zorder=8, label="best_model.pt (Época 1 — Campeão)")
    ax.axvspan(3.75, 5.25, color="#FEF3C7", alpha=0.55, label="Janela SWA (Épocas 4–5)")
    ax.set_xlabel("Época de Treino (Gen 16 v5.7b — lr = 9e-6)")
    ax.set_ylabel("Perda de Validação Combinada", color=C_AB)
    ax.set_xticks(ep)
    ax.set_ylim(0.745, 0.775)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_LOSS)
    ax2.plot(ep, tr_loss, "--s", color=C_LOSS, lw=1.6, ms=4.8, label="Perda de Treino (train_loss)")
    ax2.set_ylabel("Perda de Treino", color=C_LOSS)
    ax2.set_ylim(1.31, 1.50)
    ax2.tick_params(axis="y", colors=C_LOSS)
    ax.set_title("(B) Curvas de Treino da Gen 16 v5.7b (Melhor Generalização na Época 1)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.95)

    # (C) Gen 16 Candidate Promotion (best vs swa vs last on Proxy P1-P4 and Dev S1-S6/G1-G4)
    ax = axes[1, 0]
    cnames = ["best\n(Época 1)", "swa\n(Épocas 4+5)", "last\n(Época 5)"]
    cx = np.arange(3)
    p_scores = [0.5879, 0.1927, 0.1816]
    d_combos = [
        promo_data["candidates"]["best"]["ab_combo"],
        promo_data["candidates"]["swa"]["ab_combo"],
        promo_data["candidates"]["last"]["ab_combo"],
    ]
    w = 0.34
    ax.bar(cx - w / 2, p_scores, width=w, color=C_TEAL, alpha=0.88, label="Proxy Interno P1–P4 (sem vazar S1–S6/G1–G4)")
    ax.bar(cx + w / 2, d_combos, width=w, color=C_AB, alpha=0.92, label="Avaliação Completa v4.5 (Combo S1–S6/G1–G4)")
    ax.axhline(0.6181, color=C_BESO, ls="--", lw=1.15, label="BESO 3D Pareto Combo (0,6181)")
    for i, (ps, dc) in enumerate(zip(p_scores, d_combos)):
        y_ps = ps + 0.032 if i == 0 else ps + 0.015
        ax.text(cx[i] - w / 2, y_ps, f"{ps:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEAL)
        ax.text(cx[i] + w / 2, dc + 0.016, f"{dc:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_AB)
    ax.text(0 + w / 2, 0.715, "GATE ROBUSTO\nPASS", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_WIN)
    ax.set_xticks(cx)
    ax.set_xticklabels(cnames, fontsize=8.0, fontweight="bold")
    ax.set_ylim(0.0, 0.90)
    ax.set_ylabel("Score Médio")
    ax.set_title("(C) Seleção de Candidatos Gen 16: Proxy P1–P4 Alinhou 100% com Dev")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.96)

    # (D) Pre-Blind Gate vs Blind Outcome Summary (Mean AlphaBuild vs Mean BESO)
    ax = axes[1, 1]
    suites = ["S1–S6\nCanônica (n=6)", "G1–G4\nOOD Dev (n=4)", "ALL 10\nDev (n=10)", "T1–T6\nConect. (n=5)", "T1–T6\nOficial (n=6)"]
    sx = np.arange(len(suites))
    ab_m = [0.6519, 0.6500, 0.6512, 0.4045, 0.1704]
    bs_m = [0.6235, 0.6128, 0.6192, 0.5280, 0.5777]
    w = 0.35
    ax.bar(sx - w / 2, ab_m, width=w, color=[C_AB, C_AB, C_AB, C_AMBER, C_LOSS], label="AlphaBuild Gen 16 best")
    ax.bar(sx + w / 2, bs_m, width=w, color=C_BESO, alpha=0.82, label="BESO 3D Pareto")
    for i, (a, b) in enumerate(zip(ab_m, bs_m)):
        d = a - b
        col = C_WIN if d > 0 else C_LOSS
        ax.text(sx[i], max(a, b) + 0.025, f"Δ={_pt_num(d, 4, True)}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
    ax.axvline(2.5, color="#64748B", ls=":", lw=1.2)
    ax.text(1.0, 0.77, "Pré-Cego (Seleção Iterativa)", ha="center", fontsize=7.3, fontweight="bold", color=C_WIN)
    ax.text(3.5, 0.77, "Cego Congelado (Disparo Único)", ha="center", fontsize=7.3, fontweight="bold", color=C_LOSS)
    ax.set_xticks(sx)
    ax.set_xticklabels(suites, fontsize=7.4, fontweight="bold")
    ax.set_ylim(0.0, 0.84)
    ax.set_ylabel("Recompensa Média $R_{\\mathrm{v3.3}}$")
    ax.set_title("(D) Quebra de Generalização: Pré-Cego (+0,0320) vs. Cego (−0,4072)")
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.95)

    out = FIG_DIR / "fig01_campaign_lineage_and_gen16_selection.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 2: T1-T6 PAIRED SCORES, DELTAS & DEV-vs-BLIND BOOTSTRAP FOREST PLOT
# =============================================================================
def build_fig02_forest_and_deltas(verdict: Dict[str, Any], traj_data: Dict[str, Any]) -> Path:
    rows = verdict["per_scenario"]
    dev_cmp = json.loads(DEV_SNAP.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.3))
    fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.115, right=0.965, top=0.90, bottom=0.08)
    fig.suptitle(
        "Avaliação Oficial da Suíte Cega Congelada T1–T6 vs. BESO 3D (Veredito: DERROTA | 5/6 Conectados | 1W/0T/5L)",
        fontsize=11.2, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # (A) Paired scores AB vs BESO Pareto & Iso-V on T1-T6
    ax = axes[0, 0]
    tags = [SHORT_BLIND[r["scenario_id"]] for r in rows]
    x = np.arange(len(rows))
    ab_sc = [r["ab_score"] for r in rows]
    bs_par = [r["beso_score"] for r in rows]
    bs_iso = [traj_data["scenarios"][r["scenario_id"]]["beso_iso_v_score"] for r in rows]
    w = 0.27
    bars_ab = ax.bar(x - w, ab_sc, width=w, color=[C_WIN if r["delta"] > 0 else (C_LOSS if not r["ab_connected"] else C_AB) for r in rows],
                     label="AlphaBuild Gen 16 best")
    ax.bar(x, bs_par, width=w, color=C_BESO, alpha=0.88, label="BESO 3D Pareto")
    ax.bar(x + w, bs_iso, width=w, color=C_BESO_LIGHT, alpha=0.78, label="BESO 3D Iso-V (V≈13,5%)")
    ax.axhline(0.0, color="#334155", lw=0.9)
    for i, r in enumerate(rows):
        y_txt = r["ab_score"] + 0.035 if r["ab_score"] >= 0 else r["ab_score"] - 0.12
        ax.text(x[i] - w - 0.04, y_txt, f"{r['ab_score']:+.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold",
                color=C_WIN if r["delta"] > 0 else (C_LOSS if not r["ab_connected"] else C_AB))
        ax.text(x[i] + 0.03, r["beso_score"] + 0.03, f"{r['beso_score']:.2f}", ha="center", va="bottom", fontsize=6.2, color=C_BESO)
    ax.set_xticks(x)
    ax.set_xticklabels(tags, fontsize=8.3, fontweight="bold")
    ax.set_ylim(-1.18, 0.98)
    ax.set_ylabel("Recompensa $R_{\\mathrm{v3.3}}$")
    ax.set_title("(A) Scores Pareados em T1–T6 (AlphaBuild vs. BESO Pareto e Iso-V)")
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.95)

    # (B) Diverging Deltas per Blind Scenario
    ax = axes[0, 1]
    y = np.arange(len(rows))[::-1]
    deltas = [r["delta"] for r in rows]
    cols = [C_WIN if d > 0 else C_LOSS for d in deltas]
    ax.axvspan(-0.005, 0.005, color="#CBD5E1", alpha=0.65, label="Banda de empate (±0,005)")
    ax.axvline(0.0, color="#0F172A", lw=0.95)
    ax.barh(y, deltas, height=0.56, color=cols, alpha=0.88)
    for yi, r in zip(y, rows):
        d = r["delta"]
        if d >= 0:
            ax.text(d + 0.03, yi, f"{_pt_num(d, 4, True)}  (ÚNICA VITÓRIA)", va="center", ha="left", fontsize=7.2, fontweight="bold", color=C_WIN)
        elif d < -1.0:
            ax.text(d + 0.05, yi, f"{_pt_num(d, 4, True)} (DESCONECTADO)", va="center", ha="left", fontsize=7.1, fontweight="bold", color="white")
        else:
            ax.text(d - 0.03, yi, f"{_pt_num(d, 4, True)}", va="center", ha="right", fontsize=7.2, fontweight="bold", color=C_LOSS)
    end_short = {
        "REWARD_CONVERGENCE": "Converg.",
        "MCTS_STOP": "MCTS_STOP",
        "MAX_PHASE2_STEPS": "Max P2",
        "PHASE1_STAGNATION": "Stagn. P1",
    }
    ax.set_yticks(y)
    ax.set_yticklabels([f"{SHORT_BLIND[r['scenario_id']]} ({end_short.get(r['end_reason'], r['end_reason'])})" for r in rows], fontsize=7.5)
    ax.set_xlim(-1.95, 0.58)
    ax.set_xlabel("Diferença Pareada $\\Delta = R_{\\mathrm{AB}} - R_{\\mathrm{BESO}}$")
    ax.set_title("(B) Deltas Individuais em T1–T6 (1 Vitória em T4, 5 Derrotas)")
    ax.grid(True, axis="x")
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.95)

    # (C) Forest Plot comparing Dev vs Blind suites (CI 95% exact paired bootstrap)
    ax = axes[1, 0]
    c5_deltas = np.array([r["delta"] for r in rows if r["ab_connected"]], dtype=float)
    rng = np.random.default_rng(2026)
    bm5 = c5_deltas[rng.integers(0, len(c5_deltas), size=(10000, len(c5_deltas)))].mean(axis=1)
    c5_lo, c5_hi = float(np.percentile(bm5, 2.5)), float(np.percentile(bm5, 97.5))

    forest_items = [
        ("EXT S1–S6\n(Dev, n=6)", dev_cmp["ext_bootstrap"]["mean_delta"], dev_cmp["ext_bootstrap"]["ci95_low"], dev_cmp["ext_bootstrap"]["ci95_high"], "5W/0T/1L", C_WIN),
        ("OOD G1–G4\n(Dev, n=4)", dev_cmp["ood_bootstrap"]["mean_delta"], dev_cmp["ood_bootstrap"]["ci95_low"], dev_cmp["ood_bootstrap"]["ci95_high"], "3W/0T/1L", C_TEAL),
        ("ALL 10 Dev\n(Gate PASS)", dev_cmp["all10_bootstrap"]["mean_delta"], dev_cmp["all10_bootstrap"]["ci95_low"], dev_cmp["all10_bootstrap"]["ci95_high"], "8W/0T/2L", C_AB),
        ("Blind Conect.\n(n=5, sem T5)", float(c5_deltas.mean()), c5_lo, c5_hi, "1W/0T/4L", C_AMBER),
        ("Blind Oficial\nT1–T6 (n=6)", verdict["bootstrap"]["mean_delta"], verdict["bootstrap"]["ci95_low"], verdict["bootstrap"]["ci95_high"], "1W/0T/5L", C_LOSS),
    ]
    fy = np.arange(len(forest_items))[::-1]
    ax.axvline(0.0, color="#0F172A", ls="--", lw=1.1)
    ax.axhline(1.5, color="#94A3B8", ls=":", lw=1.0)
    for yi, (lbl, m, lo, hi, wtl, col) in zip(fy, forest_items):
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.6, solid_capstyle="round")
        ax.scatter([m], [yi], color=col, s=56, zorder=6)
        txt_x = hi + 0.03 if hi > -0.25 else hi + 0.03
        ax.text(txt_x, yi, f"{_pt_num(m, 4, True)} [{_pt_num(lo, 3, True)}; {_pt_num(hi, 3, True)}] ({wtl})",
                va="center", ha="left", fontsize=6.7, fontweight="bold", color=col)
    ax.set_yticks(fy)
    ax.set_yticklabels([f[0] for f in forest_items], fontsize=7.5, fontweight="bold")
    ax.set_xlim(-1.08, 0.56)
    ax.set_xlabel("Diferença Média Pareada $\\bar{\\Delta}$ e IC 95% (Bootstrap 10.000 reamostragens)")
    ax.set_title("(C) Forest Plot: Separação Estatística Pré-Cega vs. Derrota Cega")
    ax.grid(True, axis="x")

    # (D) Bootstrap Histogram Overlay: ALL 10 Dev vs Blind Conectados (n=5) vs Blind Oficial (n=6)
    ax = axes[1, 1]
    all10_d = np.array([r["delta"] for r in dev_cmp["per_scenario"]], dtype=float)
    b_dev = all10_d[rng.integers(0, len(all10_d), size=(10000, len(all10_d)))].mean(axis=1)
    all6_d = np.array([r["delta"] for r in rows], dtype=float)
    b_all6 = all6_d[rng.integers(0, len(all6_d), size=(10000, len(all6_d)))].mean(axis=1)

    ax.hist(b_all6, bins=38, density=True, color=C_LOSS, alpha=0.35, edgecolor=C_LOSS, lw=0.6, label=f"Blind Oficial T1–T6 (n=6, P(Δ>0)=0,1%)")
    ax.hist(bm5, bins=30, density=True, color=C_AMBER, alpha=0.45, edgecolor=C_AMBER, lw=0.6, label=f"Blind Conectados sem T5 (n=5, P(Δ>0)=0,6%)")
    ax.hist(b_dev, bins=24, density=True, color=C_WIN, alpha=0.55, edgecolor=C_WIN, lw=0.7, label=f"Dev ALL 10 S1–S6/G1–G4 (P(Δ>0)=99,8%)")
    ax.axvline(0.0, color="#0F172A", ls="--", lw=1.2)
    ax.set_xlim(-1.15, 0.14)
    ax.set_xlabel("Média Reamostrada $\\bar{\\Delta}^*$ (AlphaBuild − BESO 3D Pareto)")
    ax.set_ylabel("Densidade Bootstrap")
    ax.set_title("(D) Distribuições Bootstrap: Derrota Persiste Mesmo Excluindo T5")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95)

    out = FIG_DIR / "fig02_dev_vs_blind_forest_and_deltas.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 3: FORENSIC T5 SELF-DEMOLITION TRACE + OOD CALIBRATION + T1-T6 PARETO MAP
# =============================================================================
def build_fig03_forensic_t5_and_pareto(verdict: Dict[str, Any], traj_data: Dict[str, Any]) -> Path:
    t5 = traj_data["t5_trace"]
    steps = np.array([p["step"] for p in t5])
    d_l = np.array([p["d_left"] if p["d_left"] is not None else np.nan for p in t5])
    d_r = np.array([p["d_right"] if p["d_right"] is not None else np.nan for p in t5])
    gap = np.array([p["gap_vox"] for p in t5])
    phi = np.array([p["phi"] for p in t5])
    v_pred = np.array([p["v_pred"] for p in t5])
    n_rem = np.array([p["n_rem"] for p in t5])

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.subplots_adjust(hspace=0.38, wspace=0.26, left=0.065, right=0.955, top=0.90, bottom=0.08)
    fig.suptitle(
        "Dissecação Forense da Autodemolição em T5 (Passos 0–55), Viés Neural OOD sob Fz ≠ 0 e Mapa de Pareto T1–T6",
        fontsize=11.1, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # (A) T5 distance to load (dL, dR) + left gap voxel count collapsing 92 -> 0
    ax = axes[0, 0]
    ax.axvspan(26, 29, color="#FEE2E2", alpha=0.65, label="Chegada unilateral R (passos 26–28, clf=0,50)")
    ax.axvspan(29, 55, color="#FEF3C7", alpha=0.45, label="Janela de autodemolição + estagnação (25 passos)")
    ax.plot(steps, d_l, "-o", color=C_AB, lw=2.0, ms=3.2, label="Distância braço esq. à carga $d_L$ (voxels)")
    ax.plot(steps, d_r, "--s", color=C_TEAL, lw=1.7, ms=2.8, label="Distância braço dir. à carga $d_R$ (voxels)")
    ax.set_xlabel("Passo da Fase 1 em T5 (forbid_p1_remove = False)")
    ax.set_ylabel("Distância Geodésica à Carga (voxels)")
    ax.set_ylim(-2, 50)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_LOSS)
    ax2.fill_between(steps, 0, gap, color=C_LOSS, alpha=0.22, label="Voxels na faixa x∈[7..13] (92 → 0)")
    ax2.plot(steps, gap, color=C_LOSS, lw=1.6)
    ax2.set_ylabel("Voxels Sólidos na Faixa x∈[7..13]", color=C_LOSS)
    ax2.set_ylim(0, 115)
    ax2.tick_params(axis="y", colors=C_LOSS)
    ax.set_title("(A) T5: Braço Esquerdo Chegou a 13 Voxels e Foi Apagado (92 → 0)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.95)

    # (B) T5 phi_PBRS plateau vs hallucinated value_pred climb (+0.351) + REM burst
    ax = axes[0, 1]
    ax.axvline(28, color=C_LOSS, ls="--", lw=1.15)
    ax.axvline(29, color=C_AMBER, ls=":", lw=1.15)
    ax.plot(steps, phi, "-o", color=C_TEAL, lw=2.0, ms=3.0, label="Potencial PBRS $\\Phi(s)$ (pico 0,7758 no passo 29)")
    ax.plot(steps, v_pred, "-D", color=C_AB, lw=2.0, ms=3.0, label="Valor neural $v_{\\mathrm{net}}(s)$ (−0,002 → +0,349)")
    ax.annotate("Passo 28: R toca carga\nconn_prob≈1,0; v cai a −0,002", xy=(28, -0.002), xytext=(4.5, 0.08),
                fontsize=6.6, fontweight="bold", color=C_LOSS,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FCA5A5", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=C_LOSS, lw=1.0))
    ax.annotate("Apagando braço esq.:\nΔv=+0,351 >> α·ΔΦ=−0,048", xy=(48, 0.32), xytext=(29.5, 0.44),
                fontsize=6.7, fontweight="bold", color=C_AB,
                arrowprops=dict(arrowstyle="->", color=C_AB, lw=1.0))
    ax.set_xlabel("Passo da Fase 1 em T5")
    ax.set_ylabel("Potencial $\\Phi(s)$ e Valor Neural $v_{\\mathrm{net}}(s)$")
    ax.set_ylim(-0.32, 0.88)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_AMBER)
    ax2.bar(steps, n_rem, width=0.75, color=C_AMBER, alpha=0.28, label="Ações REMOVE executadas/passo")
    ax2.set_ylabel("Voxels REMOVIDOS / passo", color=C_AMBER)
    ax2.set_ylim(0, 28)
    ax2.tick_params(axis="y", colors=C_AMBER)
    ax.set_title("(B) Mecanismo da Falha: Alucinação de Valor Superou o PBRS em 7,4×")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.95)

    # (C) Value MAE & log10(C) Bias across connected T1-T4, T6 (showing Fz != 0 spike)
    ax = axes[1, 0]
    conn_ids = ["T1_cantilever_asymmetric_top", "T2_multiload_3d_dual", "T3_double_keepout_cantilever",
                "T4_unseen_res_56x28x8", "T6_corner_l_3d_angled"]
    clabels = ["T1\n(balanço 3D)", "T2\n(multi ±Fz)", "T3\n(2 janelas)", "T4\n(56×28×8)", "T6\n(L + Fz)"]
    cx = np.arange(len(conn_ids))
    vmaes = [traj_data["scenarios"][sid]["value_mae"] for sid in conn_ids]
    lcb = [abs(traj_data["scenarios"][sid]["log_c_bias"]) for sid in conn_ids]
    w = 0.35
    ax.bar(cx - w / 2, vmaes, width=w, color=[C_LOSS if v > 0.12 else (C_WIN if v < 0.03 else C_AB) for v in vmaes],
           label="Value Head MAE ($|v - R_{\\mathrm{FEM}}|$)")
    ax.bar(cx + w / 2, lcb, width=w, color=C_AMBER, alpha=0.80, label="$|\\mathrm{Viés}\\;\\log_{10}(C)|$ (subestima C)")
    for i, (vm, lb) in enumerate(zip(vmaes, lcb)):
        ax.text(cx[i] - w / 2, vm + 0.012, f"{vm:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold",
                color=C_LOSS if vm > 0.12 else C_TEXT)
        ax.text(cx[i] + w / 2, lb + 0.012, f"{lb:.2f}", ha="center", va="bottom", fontsize=6.9, color=C_AMBER)
    ax.axhline(0.0445, color=C_TEAL, ls="--", lw=1.0, label="MAE médio no Dev S1–S6/G1–G4 (0,0445)")
    ax.set_xticks(cx)
    ax.set_xticklabels(clabels, fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("Erro de Calibração Neural na Fase 2")
    ax.set_title("(C) Calibração OOD: Precisa em T4 (0,025), Colapso sob Fz ≠ 0 (T2, T6)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95)

    # (D) Pareto C vs V Map on T1-T6 with exact R_v3.3 isolines
    ax = axes[1, 1]
    vv = np.linspace(6.0, 19.0, 160)
    cc = np.logspace(1.35, 3.65, 180)
    VV, CC = np.meshgrid(vv, cc)
    RR = np.clip(0.90 / (1.0 + (CC / 25.0) ** 0.65) + 0.55 * (1.0 - 1.50 * (VV / 100.0)), -1.0, 1.0)
    cs = ax.contour(VV, CC, RR, levels=[0.20, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85], colors="#CBD5E1", linewidths=0.85)
    ax.clabel(cs, fmt="R=%.2f", fontsize=6.3, colors="#64748B")

    rows_by_id = {r["scenario_id"]: r for r in verdict["per_scenario"]}
    offsets = {
        "T1_cantilever_asymmetric_top": (-1.3, 1.18),
        "T2_multiload_3d_dual": (0.35, 1.15),
        "T3_double_keepout_cantilever": (-1.4, 1.05),
        "T4_unseen_res_56x28x8": (-1.6, 0.82),
        "T6_corner_l_3d_angled": (0.35, 1.10),
    }
    for sid in conn_ids:
        r = rows_by_id[sid]
        va, ca = r["ab_volume_pct"], r["ab_compliance"]
        vb, cb = r["beso_volume_pct"], r["beso_compliance"]
        col = C_WIN if r["delta"] > 0 else C_LOSS
        ax.annotate("", xy=(va, ca), xytext=(vb, cb),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.35, alpha=0.80))
        ax.scatter([vb], [cb], color=C_BESO, marker="s", s=44, zorder=6)
        ax.scatter([va], [ca], color=col, marker="o", s=54, zorder=7)
        dx, dy_m = offsets[sid]
        ax.text(va + dx, ca * dy_m, SHORT_BLIND[sid], fontsize=7.6, fontweight="bold", color=col)
    # Also mark BESO T5
    r5 = rows_by_id["T5_bridge_mbb_asymmetric"]
    ax.scatter([r5["beso_volume_pct"]], [r5["beso_compliance"]], color=C_BESO, marker="s", s=44, zorder=6)
    ax.text(r5["beso_volume_pct"] - 0.35, r5["beso_compliance"] * 1.02, "T5 (só BESO; AB desc.)", ha="right", va="center", fontsize=6.7, fontweight="bold", color=C_BESO)

    # Legend proxies
    ax.scatter([], [], color=C_WIN, marker="o", s=48, label="AlphaBuild (Vitória: T4)")
    ax.scatter([], [], color=C_LOSS, marker="o", s=48, label="AlphaBuild (Derrota: T1,T2,T3,T6)")
    ax.scatter([], [], color=C_BESO, marker="s", s=44, label="BESO 3D Pareto (Baseline)")
    ax.set_yscale("log")
    ax.set_xlim(7.5, 18.5)
    ax.set_ylim(24, 4200)
    ax.set_xlabel("Fração Volumétrica $V$ (%) — MENOR é mais leve")
    ax.set_ylabel("Compliance MEF $C$ (J, log) — MENOR é mais rígido")
    ax.set_title("(D) Mapa de Pareto (V vs. C) sobre Isolinhas Exatas de $R_{\\mathrm{v3.3}}$")
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95)

    out = FIG_DIR / "fig03_t5_self_demolition_and_ood_calibration.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGS 4 & 5: CANONICAL 4-VIEW ANATOMICAL PLATES (3D ISOMETRIC FIRST -> XY/YZ/CUT)
# =============================================================================
def build_blind_anatomical_plate(
    scenario_ids: Sequence[str],
    plate_title: str,
    out_filename: str,
    verdict: Dict[str, Any],
    ab_geoms: Dict[str, np.ndarray],
    beso_geoms: Dict[str, np.ndarray],
    traj_data: Dict[str, Any],
) -> Path:
    by_id = {r["scenario_id"]: r for r in verdict["per_scenario"]}
    n_sc = len(scenario_ids)
    fig = plt.figure(figsize=(13.6, 15.2))
    fig.patch.set_facecolor("white")
    fig.suptitle(plate_title, fontsize=11.4, fontweight="bold", color=C_TEXT, y=0.985)

    outer = gridspec.GridSpec(n_sc, 1, hspace=0.36, left=0.02, right=0.985, top=0.912, bottom=0.032)

    for s_idx, sid in enumerate(scenario_ids):
        r = by_id[sid]
        td = traj_data["scenarios"][sid]
        title_full, bc_kind, loads, keepouts = BLIND_META[sid]
        win = r["delta"] > 0
        tcol = C_WIN if win else C_LOSS
        ab_hex = C_WIN if win else (C_LOSS if not r["ab_connected"] else C_AB)
        ab_cmap = "Greens" if win else ("Reds" if not r["ab_connected"] else "Blues")

        pair_gs = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=outer[s_idx],
            width_ratios=[1.05, 1.85], height_ratios=[1.0, 1.0],
            wspace=0.10, hspace=0.34,
        )

        ax3d_ab = fig.add_subplot(pair_gs[0, 0], projection="3d")
        ax3d_bs = fig.add_subplot(pair_gs[1, 0], projection="3d")
        render_blind_3d_panel(ax3d_ab, ab_geoms[sid], bc_kind, loads, base_hex=ab_hex, keepouts=keepouts)
        render_blind_3d_panel(ax3d_bs, beso_geoms[sid], bc_kind, loads, base_hex=C_BESO, keepouts=keepouts)

        tag_v = "VITÓRIA" if win else ("DESCONECTADO" if not r["ab_connected"] else "DERROTA")
        ax3d_ab.set_title(
            f"{SHORT_BLIND[sid]} — 3D AlphaBuild Gen 16 best (Δ = {_pt_num(r['delta'], 4, True)} | {tag_v})",
            fontsize=8.0, fontweight="bold", color=ab_hex, pad=1,
        )
        ax3d_bs.set_title(
            f"{SHORT_BLIND[sid]} — 3D BESO 3D Pareto (IoU = {td['iou_vs_beso']:.3f})",
            fontsize=7.9, fontweight="bold", color=C_BESO, pad=1,
        )

        c_ab_str = f"{r['ab_compliance']:.1f} J" if r["ab_compliance"] is not None else "N/A (desc.)"
        p1_str = str(td["p1_steps"]) if td["p1_steps"] is not None else "falhou (56)"
        ab_sub = (
            f"R = {_pt_num(r['ab_score'])} | V = {r['ab_volume_pct']:.2f}% | "
            f"C = {c_ab_str} | Hol = {r['ab_hollow_pct']:.1f}% | "
            f"P1={p1_str}, P2={td['p2_steps']} | cc6={td['cc6_ab']}, cb3d={td['cb3d_ab']} | {r['end_reason']}"
        )
        bs_sub = (
            f"R = {_pt_num(r['beso_score'])} | V = {r['beso_volume_pct']:.2f}% | "
            f"C = {r['beso_compliance']:.1f} J | Hol = {r['beso_hollow_pct']:.1f}% | "
            f"iter = {td['beso_iter']} | cc6={td['cc6_beso']}, cb3d={td['cb3d_beso']}"
        )
        draw_blind_3view(
            fig, pair_gs[0, 1], ab_geoms[sid].astype(np.float32), bc_kind, loads, keepouts,
            title_txt=f"[CIMA] {title_full} — AlphaBuild Gen 16 best",
            sub_txt=ab_sub,
            show_axis_labels=False, show_section_headers=True,
            cmap_name=ab_cmap, title_color=tcol,
        )
        draw_blind_3view(
            fig, pair_gs[1, 1], beso_geoms[sid].astype(np.float32), bc_kind, loads, keepouts,
            title_txt=f"[BAIXO] {title_full} — BESO 3D Pareto (Baseline)",
            sub_txt=bs_sub,
            show_axis_labels=(s_idx == n_sc - 1), show_section_headers=False,
            cmap_name="Greys", title_color=C_BESO,
        )

    out = FIG_DIR / out_filename
    fig.savefig(out, dpi=260)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI figures for Blind T1-T6 Final Campaign Report.")
    parser.add_argument("--blind-db", type=Path, default=DEFAULT_BLIND_DB)
    parser.add_argument("--promo-json", type=Path, default=DEFAULT_PROMO_JSON)
    parser.add_argument("--swa-cmp", type=Path, default=DEFAULT_SWA_CMP)
    parser.add_argument("--last-cmp", type=Path, default=DEFAULT_LAST_CMP)
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    verdict, _, _, ab_geoms, beso_geoms, traj_data, promo_data = load_or_extract_blind_snapshots(
        args.blind_db, args.promo_json, args.swa_cmp, args.last_cmp
    )

    built = [
        build_fig01_campaign_lineage(verdict, promo_data),
        build_fig02_forest_and_deltas(verdict, traj_data),
        build_fig03_forensic_t5_and_pareto(verdict, traj_data),
        build_blind_anatomical_plate(
            ["T1_cantilever_asymmetric_top", "T2_multiload_3d_dual", "T3_double_keepout_cantilever"],
            "Prancha Anatômica Cega (T1–T3): 3D Isométrica → XY / YZ (−X) / Corte A–A' (Cima: AlphaBuild | Baixo: BESO 3D)",
            "fig04_blind_T1_T3_anatomical_plate.png",
            verdict, ab_geoms, beso_geoms, traj_data,
        ),
        build_blind_anatomical_plate(
            ["T4_unseen_res_56x28x8", "T5_bridge_mbb_asymmetric", "T6_corner_l_3d_angled"],
            "Prancha Anatômica Cega (T4–T6): 3D Isométrica → XY / YZ (−X) / Corte A–A' (Cima: AlphaBuild | Baixo: BESO 3D)",
            "fig05_blind_T4_T6_anatomical_plate.png",
            verdict, ab_geoms, beso_geoms, traj_data,
        ),
    ]
    total_kb = sum(p.stat().st_size for p in built) / 1024.0
    print(f"Generated {len(built)} figures in {FIG_DIR} ({total_kb:.1f} KB total):")
    for p in built:
        print(f"  {p.name:50s} {p.stat().st_size / 1024.0:7.1f} KB")


if __name__ == "__main__":
    main()
