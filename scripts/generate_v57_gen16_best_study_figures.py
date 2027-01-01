#!/usr/bin/env python3
"""
Generate all 11 publication-grade (300 DPI) figures and compact reproducible snapshots
for the AlphaBuild Stage 6 v5.7b (Gen 16 best) Pre-Blind Technical Study (TCC-grade).

Figures produced in `docs/figures/gen16_best/`:
  1. fig01_lineage_evolution.png                  (2x2 lineage Gen 0 -> Gen 16 best + deficits + Gen 16 training)
  2. fig02_paired_scores_and_deltas.png           (Paired score bars + diverging deltas with +-0.005 tie band)
  3. fig03_bootstrap_distributions_forest.png     (2x2 bootstrap histograms EXT/OOD/ALL10 + Forest plot vs Gen 14)
  4. fig04_tradeoff_pareto_compliance_volume.png  (C vs V with v3.3 reward contours + Score vs V Pareto map)
  5. fig05_dumbbell_metrics_and_structural_bars.png (Volume, Compliance [lower=stiffer], Hollowness paired comparisons)
  6. fig06_phase_dynamics_and_calibration.png     (Phase-2 R(t), V(t), P1/P2 step budget, Value MAE & 3D IoU vs BESO)
  7. fig07_3d_gallery_5x2_overview.png            (5x2 paired 3D isometric shaded voxel gallery of ALL 10 scenarios)
  8. fig08_3d_canonical_S1_S3_detail.png          (Large plate: 3D isometric + 3-view orthographic S1, S2, S3)
  9. fig09_3d_canonical_S4_S6_detail.png          (Large plate: 3D isometric + 3-view orthographic S4, S5, S6)
 10. fig10_3d_ood_G1_G2_detail.png                (Large plate: 3D isometric + 3-view orthographic G1, G2)
 11. fig11_3d_ood_G3_G4_detail.png                (Large plate: 3D isometric + 3-view orthographic G3, G4)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.ndimage import convolve, label as nd_label

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.selfplay.p2_control import measure_blueprint_truss_quality
from alphabuilder.src.logic.selfplay.reward import calculate_reward
from alphabuilder.src.logic.selfplay.v57_training import paired_bootstrap_ci
from alphabuilder.src.logic.storage import deserialize_array
from scripts.study_viz_standard import draw_structure_3view

FIG_DIR = REPO_ROOT / "docs" / "figures" / "gen16_best"
SNAP_DIR = REPO_ROOT / "data" / "analysis" / "v57_gen16_best"
DATA_DIR = REPO_ROOT / "data" / "analysis"

DEFAULT_CAN_DB = Path("/tmp/opencode/eval_v57_gen16_best_canonical.db")
DEFAULT_OOD_DB = Path("/tmp/opencode/eval_v57_gen16_best_ood.db")
DEFAULT_CMP_JSON = Path("/tmp/opencode/compare_beso_gen16_best.json")

# Colorblind-safe, high-contrast scientific palette (consistent across every chart & 3D render)
C_AB = "#1D4ED8"        # AlphaBuild Gen 16 best — royal blue
C_AB_LIGHT = "#60A5FA"  # Accent highlight
C_BESO = "#334155"      # BESO 3D Pareto — dark graphite charcoal
C_BESO_LIGHT = "#94A3B8"
C_WIN = "#047857"       # Statistically/operationally positive — deep emerald
C_LOSS = "#B91C1C"      # Negative delta / load / keepout — deep crimson
C_AMBER = "#B45309"     # Roller support / secondary series — warm amber
C_VIOLET = "#6D28D9"    # Combo 50/50 series
C_TEAL = "#0F766E"      # OOD series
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
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.85,
    "grid.color": C_GRID,
    "grid.linewidth": 0.65,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

SCENARIO_META: Dict[str, Tuple[str, str, Tuple[float, float, float, float, float], Optional[Tuple[int, int, int, int]]]] = {
    "S1_cantilever_long_center":  ("S1: Balanço longo centrado (64×32×8)",      "full", (63, 16, 3.5, 0.0, -1.0),   None),
    "S2_cantilever_tip_bottom":   ("S2: Balanço assimétrico inf. (64×32×8)",    "full", (63, 6,  3.5, 0.0, -1.0),   None),
    "S3_cantilever_midspan_top":  ("S3: Balanço médio superior (64×32×8)",      "full", (44, 24, 3.5, 0.0, -1.0),   None),
    "S4_rail_xy_center":          ("S4: Trilho RAIL_XY centrado (64×32×8)",     "rail", (58, 16, 3.5, 0.0, -1.0),   None),
    "S5_rail_xy_3d_eccentric":    ("S5: RAIL_XY 3D excêntrico (64×32×8)",       "rail", (52, 11, 1.5, 0.0, -1.0),   None),
    "S6_short_deep_clamp":        ("S6: Balanço curto profundo (64×32×8)",      "full", (36, 16, 3.5, 0.0, -1.0),   None),
    "G1_dual_pad_angled":         ("G1: Dupla aba + carga 30° (64×32×8)",       "dual", (58, 16, 3.5, 0.50, -0.866), None),
    "G2_bridge_mbb":              ("G2: Ponte bi-apoiada MBB (64×32×8)",        "mbb",  (32, 30, 3.5, 0.0, -1.0),   None),
    "G3_keepout_window":          ("G3: Janela proibida central (64×32×8)",     "full", (60, 16, 3.5, 0.0, -1.0),   (18, 38, 10, 22)),
    "G4_thick_3d_48x24x12":       ("G4: Bloco 3D espesso (48×24×12, Z exc.)",   "full", (47, 14, 1.5, 0.0, -1.0),   None),
}

SHORT_NAME = {
    "S1_cantilever_long_center": "S1",
    "S2_cantilever_tip_bottom":  "S2",
    "S3_cantilever_midspan_top": "S3",
    "S4_rail_xy_center":         "S4",
    "S5_rail_xy_3d_eccentric":   "S5",
    "S6_short_deep_clamp":       "S6",
    "G1_dual_pad_angled":        "G1",
    "G2_bridge_mbb":             "G2",
    "G3_keepout_window":         "G3",
    "G4_thick_3d_48x24x12":      "G4",
}

ALL_IDS = list(SCENARIO_META.keys())


def _pt_num(val: float, decimals: int = 4, signed: bool = False) -> str:
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(val).replace(".", ",")


def _cc6_and_cb3d(arr: np.ndarray) -> Tuple[int, int]:
    b = (arr > 0.5).astype(np.uint8)
    s6 = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                   [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                   [[0, 0, 0], [0, 1, 0], [0, 0, 0]]])
    _, n6 = nd_label(b, structure=s6)
    c000, c001 = b[:-1, :-1, :-1], b[:-1, :-1, 1:]
    c010, c011 = b[:-1, 1:, :-1],  b[:-1, 1:, 1:]
    c100, c101 = b[1:, :-1, :-1],  b[1:, :-1, 1:]
    c110, c111 = b[1:, 1:, :-1],   b[1:, 1:, 1:]
    cb3 = (
        ((c000 == 1) & (c011 == 1) & (c101 == 1) & (c110 == 1)
         & (c001 == 0) & (c010 == 0) & (c100 == 0) & (c111 == 0))
        | ((c000 == 0) & (c011 == 0) & (c101 == 0) & (c110 == 0)
           & (c001 == 1) & (c010 == 1) & (c100 == 1) & (c111 == 1))
    )
    return int(n6), int(cb3.sum())


def load_or_extract_snapshots(
    can_db: Path,
    ood_db: Path,
    cmp_json: Path,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Sync/verify compact reproducible snapshots in `data/analysis/v57_gen16_best/`
    from the live official SQLite eval DBs and JSON, or reload them directly when running offline.
    """
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    snap_cmp = SNAP_DIR / "compare_beso_v57_gen16_best.json"
    snap_npz = SNAP_DIR / "alphabuild_gen16_best_geometries.npz"
    snap_traj = SNAP_DIR / "gen16_best_trajectories.json"

    if cmp_json.exists():
        shutil.copy2(cmp_json, snap_cmp)
    if not snap_cmp.exists():
        raise FileNotFoundError(f"Missing comparison JSON: {cmp_json} and {snap_cmp}")
    cmp_data = json.loads(snap_cmp.read_text(encoding="utf-8"))

    beso_raw = json.loads((DATA_DIR / "beso3d_benchmark_results.json").read_text(encoding="utf-8"))
    beso_by_id = {s["scenario_id"]: s for s in beso_raw["scenarios"]}
    beso_npz_file = np.load(DATA_DIR / "beso3d_geometries.npz")
    beso_geoms = {sid: (beso_npz_file[f"{sid}__pareto"] > 0.5).astype(np.uint8) for sid in ALL_IDS}

    if can_db.exists() and ood_db.exists():
        ab_geoms: Dict[str, np.ndarray] = {}
        traj_data: Dict[str, Any] = {}
        for row in cmp_data["per_scenario"]:
            sid = row["scenario_id"]
            dbp = can_db if row["suite"] == "canonical" else ood_db
            conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
            try:
                gid_row = conn.execute(
                    "SELECT game_id, resolution FROM games WHERE game_id LIKE ? LIMIT 1",
                    (f"%__{sid}",),
                ).fetchone()
                assert gid_row is not None, f"{sid} not found in {dbp}"
                gid, res_j = gid_row[0], gid_row[1]
                rows = conn.execute(
                    """
                    SELECT step, phase, density_blob, volume_fraction, compliance_fem,
                           max_displacement, fem_reward, value, is_connected
                    FROM game_steps WHERE game_id=? ORDER BY step ASC
                    """,
                    (gid,),
                ).fetchall()
            finally:
                conn.close()

            last_dens = (deserialize_array(rows[-1][2]) > 0.5).astype(np.uint8)
            ab_geoms[sid] = last_dens
            bs_d = beso_geoms[sid] > 0
            ab_d = last_dens > 0
            inter = float(np.logical_and(ab_d, bs_d).sum())
            union = float(np.logical_or(ab_d, bs_d).sum())
            iou = inter / max(union, 1.0)
            dice = 2.0 * inter / max(float(ab_d.sum() + bs_d.sum()), 1.0)
            n6, cb3 = _cc6_and_cb3d(ab_d)
            _, iy_ab = measure_blueprint_truss_quality(ab_d)
            _, iy_bs = measure_blueprint_truss_quality(bs_d)

            p1_steps = sum(1 for r in rows if r[1] == "GROWTH")
            p2_steps = sum(1 for r in rows if r[1] == "REFINEMENT")
            p2_series = []
            v_errs = []
            for st, ph, _db, vf, cf, dm, fr, val, ic in rows:
                if ph == "REFINEMENT" and ic and fr is not None and float(fr) > -0.99:
                    v_errs.append(abs(float(val) - float(fr)))
                    p2_series.append({
                        "step": int(st),
                        "p2_idx": int(st) - p1_steps + 1,
                        "V_pct": round(100.0 * float(vf), 3),
                        "C": round(float(cf), 2) if cf is not None else None,
                        "R": round(float(fr), 5),
                        "val": round(float(val), 5),
                        "dmax": round(float(dm), 2) if dm is not None else None,
                    })
            traj_data[sid] = {
                "game_id": gid,
                "resolution": json.loads(res_j),
                "p1_steps": p1_steps,
                "p2_steps": p2_steps,
                "total_steps": len(rows),
                "dmax_ab": round(float(rows[-1][5]), 2) if rows[-1][5] is not None else None,
                "dmax_beso": round(float(beso_by_id[sid]["pareto_best"]["max_displacement"]), 2),
                "beso_iter": int(beso_by_id[sid]["pareto_best"]["iteration"]),
                "iou_vs_beso": round(iou, 4),
                "dice_vs_beso": round(dice, 4),
                "cc6": n6,
                "cb3d": cb3,
                "inertia_y_ab": round(float(iy_ab), 4),
                "inertia_y_beso": round(float(iy_bs), 4),
                "value_mae": round(float(np.mean(v_errs)), 5) if v_errs else None,
                "p2_series": p2_series,
            }
        np.savez_compressed(snap_npz, **ab_geoms)
        snap_traj.write_text(json.dumps(traj_data, indent=2), encoding="utf-8")
    else:
        if not (snap_npz.exists() and snap_traj.exists()):
            raise FileNotFoundError("Missing both live SQLite DBs and saved snapshots!")
        npz_loaded = np.load(snap_npz)
        ab_geoms = {sid: npz_loaded[sid].astype(np.uint8) for sid in ALL_IDS}
        traj_data = json.loads(snap_traj.read_text(encoding="utf-8"))

    return cmp_data, ab_geoms, traj_data, beso_geoms, beso_by_id


# =============================================================================
# VECTORIZED SHADED 3D VOXEL RENDERER (EXPOSED FACES + LIGHTING + AO + BC/LOAD)
# =============================================================================
def _extract_shaded_quads(
    solid: np.ndarray,
    base_hex: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build exposed exterior voxel faces in matplotlib 3D coordinates `(X=x, Y=z, Z=y)`
    so structural height `y` points strictly UP, with Lambertian 2-light shading + AO.
    """
    b = np.asarray(solid) > 0.5
    nx, ny, nz = b.shape
    # 26-neighbor local occupancy for subtle ambient occlusion
    kernel = np.ones((3, 3, 3), dtype=np.float32)
    kernel[1, 1, 1] = 0.0
    occ_nbr = convolve(b.astype(np.float32), kernel, mode="constant", cval=0.0) / 26.0

    # Pad binary occupancy by 1 voxel of False on all sides
    p = np.pad(b, 1, mode="constant", constant_values=False)
    base_rgb = np.array(mcolors.to_rgb(base_hex), dtype=np.float32)

    # Light directions in (x, y, z) domain space (Y=up, X=span, Z=depth)
    l1 = np.array([0.45, 0.78, 0.43], dtype=np.float32)
    l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.55, 0.35, -0.75], dtype=np.float32)
    l2 /= np.linalg.norm(l2)

    # 6 face definitions: (axis_shift_slice, normal_xyz, 4 corner offsets in (x, y, z))
    face_specs = [
        # +X face
        (p[2:, 1:-1, 1:-1], (1, 0, 0),  [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        # -X face
        (p[:-2, 1:-1, 1:-1], (-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
        # +Y face (top)
        (p[1:-1, 2:, 1:-1], (0, 1, 0),  [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
        # -Y face (bottom)
        (p[1:-1, :-2, 1:-1], (0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        # +Z face
        (p[1:-1, 1:-1, 2:], (0, 0, 1),  [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
        # -Z face (front toward viewer at azim=-62)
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
        # Slight vertical gradient so upper flanges read crisper than underside
        height_lift = 0.92 + 0.14 * (ys.astype(np.float32) / max(1.0, float(ny - 1)))
        intensity = np.clip((0.40 + 0.50 * diff1 + 0.18 * diff2) * ao * height_lift, 0.25, 1.18)

        quads = np.empty((n_f, 4, 3), dtype=np.float32)
        for ci, (dx, dy, dz) in enumerate(corners):
            # Map (x, y, z) -> matplotlib 3D (X=x, Y=z, Z=y) so height Y is strictly UP!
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


def _draw_box_wireframe_3d(
    ax: Any,
    x0: float, x1: float,
    y0: float, y1: float,
    z0: float, z1: float,
    facecolor: str,
    edgecolor: str,
    alpha: float = 0.18,
    lw: float = 0.75,
    ls: str = "--",
) -> None:
    """Draw a 3D box in matplotlib coords (X=x, Y=z, Z=y)."""
    faces = [
        [(x0, z0, y0), (x1, z0, y0), (x1, z0, y1), (x0, z0, y1)],
        [(x0, z1, y0), (x1, z1, y0), (x1, z1, y1), (x0, z1, y1)],
        [(x0, z0, y0), (x0, z1, y0), (x0, z1, y1), (x0, z0, y1)],
        [(x1, z0, y0), (x1, z1, y0), (x1, z1, y1), (x1, z0, y1)],
        [(x0, z0, y0), (x1, z0, y0), (x1, z1, y0), (x0, z1, y0)],
        [(x0, z0, y1), (x1, z0, y1), (x1, z1, y1), (x0, z1, y1)],
    ]
    poly = Poly3DCollection(faces, facecolors=facecolor, edgecolors=edgecolor, linewidths=lw, linestyles=ls, alpha=alpha)
    ax.add_collection3d(poly)


def render_voxel_3d_panel(
    ax: Any,
    density: np.ndarray,
    bc_kind: str,
    load_vec: Tuple[float, float, float, float, float],
    base_hex: str,
    keepout: Optional[Tuple[int, int, int, int]] = None,
    elev: float = 19.0,
    azim: float = -62.0,
    edge_lw: float = 0.12,
    show_domain_box: bool = True,
) -> None:
    """Render a real shaded 3D isometric voxel model into an Axes3D subplot."""
    nx, ny, nz = density.shape
    quads, cols = _extract_shaded_quads(density, base_hex=base_hex)

    # Subtle outer bounding domain wireframe
    if show_domain_box:
        _draw_box_wireframe_3d(ax, 0, nx, 0, ny, 0, nz, facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.0, lw=0.55, ls=":")

    # Support boundary plates
    if bc_kind in ("full", "rail"):
        col_s = "#0F172A" if bc_kind == "full" else "#64748B"
        _draw_box_wireframe_3d(ax, -0.6, 0.3, 0, ny, 0, nz, facecolor=col_s, edgecolor=col_s, alpha=0.22, lw=0.5, ls="-")
    elif bc_kind == "dual":
        _draw_box_wireframe_3d(ax, -0.6, 0.4, 0, 8, 0, nz, facecolor="#0F172A", edgecolor="#0F172A", alpha=0.35, lw=0.6, ls="-")
        _draw_box_wireframe_3d(ax, -0.6, 0.4, ny - 8, ny, 0, nz, facecolor="#0F172A", edgecolor="#0F172A", alpha=0.35, lw=0.6, ls="-")
    elif bc_kind == "mbb":
        _draw_box_wireframe_3d(ax, -0.6, 0.5, 0, 6, 0, nz, facecolor="#0F172A", edgecolor="#0F172A", alpha=0.40, lw=0.6, ls="-")
        _draw_box_wireframe_3d(ax, nx - 0.5, nx + 0.6, 0, 6, 0, nz, facecolor=C_AMBER, edgecolor=C_AMBER, alpha=0.45, lw=0.6, ls="-")

    # Voxel surface mesh
    if len(quads) > 0:
        edge_rgba = mcolors.to_rgba("#0F172A", alpha=0.22)
        mesh = Poly3DCollection(quads, facecolors=cols, edgecolors=edge_rgba, linewidths=edge_lw)
        ax.add_collection3d(mesh)

    # Keepout window wireframe (G3)
    if keepout is not None:
        x0, x1, y0, y1 = keepout
        _draw_box_wireframe_3d(ax, x0, x1, y0, y1, 0, nz, facecolor="#FCA5A5", edgecolor=C_LOSS, alpha=0.20, lw=0.9, ls="--")

    # 3D Load arrow in (X=x, Y=z, Z=y)
    lx, ly, lz, fx, fy = load_vec
    arrow_len = 8.5 if ny >= 28 else 6.5
    sx = lx - fx * arrow_len
    sy = ly - fy * arrow_len
    ax.quiver(
        sx, lz + 0.5, sy,
        fx * arrow_len, 0.0, fy * arrow_len,
        color=C_LOSS, linewidth=1.8, arrow_length_ratio=0.34, zorder=20,
    )
    ax.scatter([lx + 0.5], [lz + 0.5], [ly + 0.5], color=C_LOSS, s=16, depthshade=False, zorder=25)

    ax.set_xlim(-1.0, nx + 1.0)
    ax.set_ylim(-0.5, nz + 0.5)
    ax.set_zlim(-1.0, ny + (4.5 if ly > ny - 5 else 1.5))
    ax.set_box_aspect((nx, nz * 1.18, ny), zoom=1.18)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor("white")


# =============================================================================
# FIG 1: 2x2 FULL LINEAGE PROGRESSION (Gen 0 -> Gen 16 best) + DEFICITS + TRAIN
# =============================================================================
def build_fig01_lineage(cmp_data: Dict[str, Any]) -> Path:
    def _summ(ext_p: Path, ood_p: Optional[Path]) -> Tuple[float, Optional[float], Optional[float], float, float]:
        ee = json.loads(ext_p.read_text(encoding="utf-8"))["episodes"]
        s16 = float(np.mean([e["final_score"] for e in ee]))
        v16 = 100.0 * float(np.mean([e["final_volume"] for e in ee]))
        h16 = 100.0 * float(np.mean([e["geometry"]["hollow_ratio_xy"] for e in ee]))
        if ood_p is not None and ood_p.exists():
            eo = json.loads(ood_p.read_text(encoding="utf-8"))["episodes"]
            ood = float(np.mean([e["final_score"] for e in eo]))
            return s16, ood, 0.5 * (s16 + ood), v16, h16
        return s16, None, None, v16, h16

    # Historical milestones (audited from repo JSONs + documented Colab/Kaggle milestones)
    # (label, s16, ood, combo, vol_pct, hol_pct)
    g0  = _summ(DATA_DIR / "eval_stage5_phys_uvit_results.json", None)
    g5  = _summ(DATA_DIR / "v44_part2/eval_gen5_extended.json", DATA_DIR / "v44_part2/eval_gen5_ood.json")
    g7  = _summ(DATA_DIR / "v45_gen6_7/eval_gen7_extended.json", DATA_DIR / "v45_gen6_7/eval_gen7_ood.json")
    g8  = _summ(DATA_DIR / "v50_poc/eval_v50_poc_extended.json", DATA_DIR / "v50_poc/eval_v50_poc_ood.json")
    g9  = _summ(DATA_DIR / "v54_gen9_10/eval_v54_gen9_extended.json", DATA_DIR / "v54_gen9_10/eval_v54_gen9_ood.json")
    g11 = _summ(DATA_DIR / "v55_gen11_12/eval_v55_gen11_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen11_ood.json")
    g12 = _summ(DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_ood.json")

    ext_rows = [r for r in cmp_data["per_scenario"] if r["suite"] == "canonical"]
    g16_v = float(np.mean([r["ab_volume_pct"] for r in ext_rows]))
    g16_h = float(np.mean([r["ab_hollow_pct"] for r in ext_rows]))

    milestones = [
        ("G0\nStg5",   g0[0],  g0[1],  g0[2],  g0[3],  g0[4]),
        ("G5\nv4.4",   g5[0],  g5[1],  g5[2],  g5[3],  g5[4]),
        ("G7\nv4.5",   g7[0],  g7[1],  g7[2],  g7[3],  g7[4]),
        ("G8\nv5.0",   g8[0],  g8[1],  g8[2],  g8[3],  g8[4]),
        ("G9\nv5.4",   g9[0],  g9[1],  g9[2],  g9[3],  g9[4]),
        ("G11\nv5.5",  g11[0], g11[1], g11[2], g11[3], g11[4]),
        ("G12\nv5.5",  g12[0], g12[1], g12[2], g12[3], g12[4]),
        ("G14\nv5.6",  0.6320, 0.6121, 0.6220, 10.28,  46.42),
        ("G15\nswa",   0.6227, 0.1863, 0.4045,  9.56,  43.60),
        ("G16\nbest",  cmp_data["ext_bootstrap"]["mean_a"], cmp_data["ood_bootstrap"]["mean_a"],
                       cmp_data["ab_combo"], g16_v, g16_h),
    ]
    labels = [m[0] for m in milestones]
    xs = np.arange(len(labels))
    beso_s16 = cmp_data["ext_bootstrap"]["mean_b"]
    beso_ood = cmp_data["ood_bootstrap"]["mean_b"]
    beso_cmb = cmp_data["beso_combo"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.subplots_adjust(hspace=0.38, wspace=0.25, left=0.06, right=0.96, top=0.90, bottom=0.08)
    fig.suptitle(
        "Evolução da Linhagem AlphaBuild 100% BESO-Free (Gen 0 → Gen 16 best v5.7b) em Inferência Pura v4.5",
        fontsize=11.6, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # (A) Scores vs BESO 3D Pareto
    ax = axes[0, 0]
    ax.axvspan(3.5, 6.5, color="#FEF3C7", alpha=0.40, zorder=0)
    ax.axvspan(6.5, 9.5, color="#DBEAFE", alpha=0.45, zorder=0)
    ax.text(1.5, 0.725, "Viga maciça\n(v4.4–v5.0)", fontsize=6.8, color="#64748B", ha="center", va="top")
    ax.text(5.0, 0.725, "Euler-Bernoulli\n(v5.4–v5.5)", fontsize=6.8, color="#92400E", ha="center", va="top")
    ax.text(8.0, 0.725, "Multi-suporte + v5.7b\n(Gen 14–16)", fontsize=6.8, color="#1E40AF", ha="center", va="top", fontweight="bold")

    s16_v = [m[1] for m in milestones]
    ood_x = [i for i, m in enumerate(milestones) if m[2] is not None]
    ood_v = [milestones[i][2] for i in ood_x]
    cmb_v = [milestones[i][3] for i in ood_x]

    ax.axhline(beso_s16, color=C_BESO, ls="--", lw=1.25, label=f"BESO 3D Pareto S1–S6 ({_pt_num(beso_s16)})")
    ax.axhline(beso_cmb, color=C_BESO_LIGHT, ls=":", lw=1.15, label=f"BESO 3D Pareto Combo ({_pt_num(beso_cmb)})")
    ax.plot(xs, s16_v, "-o", color=C_AB, lw=2.0, ms=5.2, label="AlphaBuild S1–S6 (canônica)")
    ax.plot(ood_x, ood_v, "-s", color=C_TEAL, lw=1.55, ms=4.5, alpha=0.92, label="AlphaBuild G1–G4 (OOD)")
    ax.plot(ood_x, cmb_v, "-^", color=C_VIOLET, lw=1.7, ms=4.8, alpha=0.92, label="AlphaBuild Combo (50/50)")

    ax.annotate(f"Gen 16 best\nCombo {_pt_num(cmb_v[-1])}\n(Δ +0,0328)",
                xy=(9, cmb_v[-1]), xytext=(6.2, 0.25),
                fontsize=7.0, fontweight="bold", color=C_WIN,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_WIN, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_WIN, lw=1.1))
    ax.annotate("G15 swa: G2=−1,0\n(gen13.db no replay)", xy=(8, ood_v[-2]), xytext=(5.1, 0.11),
                fontsize=6.6, color=C_LOSS,
                arrowprops=dict(arrowstyle="->", color=C_LOSS, lw=0.8))

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(0.02, 0.76)
    ax.set_ylabel("Recompensa Média (Score)")
    ax.set_title("(A) Trajetória de Score em Inferência Pura vs. BESO 3D Pareto")
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.5)

    # (B) Hollowness vs Volume progression on S1-S6
    ax = axes[0, 1]
    hols = [m[5] for m in milestones]
    vols = [m[4] for m in milestones]
    ax.bar(xs - 0.16, hols, width=0.38, color=C_AB, alpha=0.84, label="Vacuidade média S1–S6 (%)")
    ax.axhline(60.76, color=C_BESO, ls="--", lw=1.1, label="BESO 3D Pareto Vacuidade (60,8%)")
    ax.set_ylabel("Vacuidade Lateral XY (%)", color=C_AB)
    ax.set_ylim(0, 74)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.grid(True, axis="y")
    for idx_b in (3, 4, 6, 7, 9):
        ax.text(xs[idx_b] - 0.16, hols[idx_b] + 1.5, f"{hols[idx_b]:.1f}%", ha="center", va="bottom",
                fontsize=6.7, fontweight="bold", color=C_AB)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_AMBER)
    ax2.plot(xs + 0.12, vols, "-D", color=C_AMBER, lw=1.9, ms=4.6, label="Volume médio S1–S6 (%)")
    ax2.axhline(11.03, color=C_AMBER, ls=":", lw=1.1, label="BESO 3D Pareto V (11,03%)")
    ax2.annotate(f"V = {g16_v:.2f}%", xy=(9.12, g16_v), xytext=(6.65, 6.7),
                 fontsize=6.9, fontweight="bold", color=C_AMBER,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_AMBER, lw=0.6, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.9))
    ax2.set_ylabel("Fração Volumétrica V (%)", color=C_AMBER)
    ax2.set_ylim(6.0, 20.5)
    ax2.tick_params(axis="y", colors=C_AMBER)
    ax.set_title("(B) Ruptura da Barreira de Inércia: Vacuidade Sobe, Massa Cai")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5)

    # (C) Resolution of the 3 historical chronic deficits (S2, G2, G4)
    ax = axes[1, 0]
    stages = ["Gen 14\n(v5.6)", "Gen 15\nSWA", "Gen 15\nbest", "Gen 16\nbest (v5.7b)"]
    sx = np.arange(len(stages))
    s2_s = [0.4788, 0.3860, 0.5242, 0.5903]
    g4_s = [0.5660, 0.6068, 0.2322, 0.6792]
    g2_s = [0.7812, -0.05,  -0.05,  0.7861]  # clipped visual indicator for -1.0 stall with explicit label
    w = 0.25
    b_s2 = ax.bar(sx - w, s2_s, width=w, color=C_AB, label="S2 (balanço inf.) — BESO 0,5210")
    b_g4 = ax.bar(sx,     g4_s, width=w, color=C_TEAL, label="G4 (48×24×12) — BESO 0,6616")
    b_g2 = ax.bar(sx + w, g2_s, width=w, color=C_AMBER, label="G2 (ponte MBB) — BESO 0,8192")

    ax.axhline(0.5210, color=C_AB, ls="--", lw=0.9, alpha=0.7)
    ax.axhline(0.6616, color=C_TEAL, ls="--", lw=0.9, alpha=0.7)
    ax.axhline(0.8192, color=C_AMBER, ls="--", lw=0.9, alpha=0.7)
    ax.axhline(0.0, color="#475569", lw=0.8)

    for i, val in enumerate(s2_s):
        ax.text(sx[i] - w, val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_AB)
    for i, val in enumerate(g4_s):
        ax.text(sx[i], val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_TEAL)
    for i, val in enumerate([0.7812, -1.0, -1.0, 0.7861]):
        if val < 0:
            ax.text(sx[i] + w, -0.07, "−1,0\n(falha P1)", ha="center", va="top", fontsize=6.1, fontweight="bold", color=C_LOSS)
        else:
            ax.text(sx[i] + w, val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_AMBER)

    ax.set_xticks(sx)
    ax.set_xticklabels(stages, fontsize=7.6)
    ax.set_ylim(-0.24, 1.08)
    ax.set_ylabel("Score em Inferência Pura v4.5")
    ax.set_title("(C) Evolução dos Três Gargalos Crônicos (S2, G4 e G2)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4, ncol=2)

    # (D) Gen 16 v5.7b 5-Epoch Training Curve (Clean Window gen14+gen15+gen16)
    ax = axes[1, 1]
    eps = np.array([1, 2, 3, 4, 5])
    tr_loss = np.array([1.4662, 1.4274, 1.3807, 1.3659, 1.3477])
    cval = np.array([0.7547, 0.7669, 0.7548, 0.7577, 0.7588])
    vmae = np.array([0.0272, 0.0297, 0.0268, 0.0270, 0.0270])

    ax.plot(eps, tr_loss, "-o", color=C_AB, lw=1.9, ms=5.0, label="Train Loss (total)")
    ax.plot(eps, cval, "-s", color=C_VIOLET, lw=1.9, ms=5.0, label="Combined Val Loss (mín. Ép. 1 = 0,7547)")
    ax.scatter([1], [cval[0]], color=C_WIN, s=90, zorder=8, edgecolors="white", linewidths=1.0)
    ax.annotate("best_model.pt (Ép. 1)\nProxy P1–P4: 4/4 (+0,5879)",
                xy=(1, cval[0]), xytext=(1.55, 0.93),
                fontsize=6.9, fontweight="bold", color=C_WIN,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_WIN, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_WIN, lw=1.0))
    ax.set_xlabel("Época de Treino (Gen 16 v5.7b, janela limpa gen14+15+16)")
    ax.set_ylabel("Perda (Loss)")
    ax.set_xticks(eps)
    ax.set_ylim(0.66, 1.56)
    ax.grid(True, axis="y")

    ax2d = ax.twinx()
    ax2d.spines["top"].set_visible(False)
    ax2d.spines["right"].set_color(C_AMBER)
    ax2d.plot(eps, vmae, ":D", color=C_AMBER, lw=1.8, ms=4.8, label="ValSP Value MAE (~0,027)")
    ax2d.axhline(0.0594, color=C_LOSS, ls="--", lw=1.0, alpha=0.75, label="Gen 15 Val MAE (0,0594 c/ gen13.db)")
    ax2d.set_ylabel("Value MAE (Validação)", color=C_AMBER)
    ax2d.set_ylim(0.015, 0.075)
    ax2d.tick_params(axis="y", colors=C_AMBER)
    ax.set_title("(D) Convergência Gen 16 v5.7b: Queda >50% no Value MAE")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2d.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.4)

    out = FIG_DIR / "fig01_lineage_evolution.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 2: PAIRED SCORES BY SCENARIO + DIVERGING DELTAS WITH +-0.005 TIE BAND
# =============================================================================
def build_fig02_scores_and_deltas(cmp_data: Dict[str, Any]) -> Path:
    rows = cmp_data["per_scenario"]
    y = np.arange(len(rows))[::-1]
    labels = [f"{SHORT_NAME[r['scenario_id']]} — {SCENARIO_META[r['scenario_id']][0].split(': ')[1].split(' (')[0]}" for r in rows]
    ab_sc = np.array([r["ab_score"] for r in rows])
    bs_sc = np.array([r["beso_score"] for r in rows])
    deltas = np.array([r["delta"] for r in rows])

    fig = plt.figure(figsize=(13.6, 6.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.05], wspace=0.14, left=0.20, right=0.97, top=0.83, bottom=0.11)
    d_ext = cmp_data["ext_bootstrap"]["mean_delta"]
    d_ood = cmp_data["ood_bootstrap"]["mean_delta"]
    d_all = cmp_data["all10_bootstrap"]["mean_delta"]
    fig.suptitle(
        "AlphaBuild Gen 16 best (v5.7b) vs. BESO 3D Pareto — Comparação Pareada em Todos os 10 Cenários (S1–S6 e G1–G4)",
        fontsize=11.3, fontweight="bold", color=C_TEXT, y=0.965,
    )
    fig.text(
        0.52, 0.915,
        f"Margens médias (Δ = AB − BESO):  Canônica S1–S6: {_pt_num(d_ext, 4, True)} (5W/0T/1L)  |  "
        f"OOD G1–G4: {_pt_num(d_ood, 4, True)} (3W/0T/1L)  |  Combo 50/50: {_pt_num(cmp_data['combo_delta'], 4, True)}  |  "
        f"ALL 10: {_pt_num(d_all, 4, True)} (8W/0T/2L)",
        ha="center", va="center", fontsize=7.6, color=C_SUB,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
    )

    # Panel A: Paired horizontal bars
    ax1 = fig.add_subplot(gs[0])
    h = 0.36
    ax1.barh(y + h / 2, ab_sc, height=h, color=C_AB, label="AlphaBuild Gen 16 best (v4.5 pura, 160 sims)")
    ax1.barh(y - h / 2, bs_sc, height=h, color=C_BESO, alpha=0.82, label="BESO 3D Pareto (Huang & Xie 2010)")
    ax1.axhline(3.5, color="#64748B", ls="--", lw=0.9)
    ax1.text(0.97, 3.24, "↓ Suíte OOD (G1–G4)", fontsize=6.9, fontweight="bold", color=C_TEAL, ha="right",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    for yi, a, b in zip(y, ab_sc, bs_sc):
        ax1.text(a + 0.008, yi + h / 2, _pt_num(a), va="center", ha="left", fontsize=7.0, fontweight="bold", color=C_AB)
        ax1.text(b + 0.008, yi - h / 2, _pt_num(b), va="center", ha="left", fontsize=6.8, color=C_BESO)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.8)
    ax1.set_xlim(0.0, 0.99)
    ax1.set_ylim(-1.45, 9.6)
    ax1.set_xlabel("Recompensa Composta Final ($R_{\\mathrm{v3.3}}$)")
    ax1.set_title("(A) Score Final por Cenário (10/10 Conectados)")
    ax1.grid(True, axis="x")
    ax1.legend(loc="lower center", ncol=1, frameon=True, facecolor="white", framealpha=0.96, fontsize=7.0)

    # Panel B: Diverging delta bars with +-0.005 tie band
    ax2 = fig.add_subplot(gs[1])
    ax2.axvspan(-0.005, 0.005, color="#FEF3C7", alpha=0.85, zorder=0, label="Faixa de empate técnico (±0,005)")
    ax2.axvline(0.0, color="#0F172A", lw=1.0, zorder=2)
    ax2.axhline(3.5, color="#64748B", ls="--", lw=0.9)

    colors = [C_WIN if d > 0.005 else (C_LOSS if d < -0.005 else C_AMBER) for d in deltas]
    ax2.barh(y, deltas, height=0.56, color=colors, alpha=0.90, zorder=3)
    for yi, d in zip(y, deltas):
        off = 0.003 if d >= 0 else -0.003
        ha = "left" if d >= 0 else "right"
        col = C_WIN if d > 0 else C_LOSS
        ax2.text(d + off, yi, _pt_num(d, 4, signed=True), va="center", ha=ha, fontsize=7.3, fontweight="bold", color=col)

    ax2.axvline(d_all, color=C_AB, ls=":", lw=1.35, zorder=4, label=f"Média ALL 10: {_pt_num(d_all, 4, signed=True)} (8W/0T/2L)")

    ax2.set_yticks(y)
    ax2.set_yticklabels([SHORT_NAME[r["scenario_id"]] for r in rows], fontsize=7.8, fontweight="bold")
    ax2.set_xlim(-0.064, 0.114)
    ax2.set_ylim(-1.45, 9.6)
    ax2.set_xlabel("Diferença Pareada $\\Delta = R_{\\mathrm{AlphaBuild}} - R_{\\mathrm{BESO}}$")
    ax2.set_title("(B) Margem Pareada vs. BESO 3D Pareto (8 Vitórias, 2 Derrotas)")
    ax2.grid(True, axis="x")
    ax2.legend(loc="lower center", ncol=1, frameon=True, facecolor="white", framealpha=0.96, fontsize=6.9)

    out = FIG_DIR / "fig02_paired_scores_and_deltas.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 3: BOOTSTRAP DISTRIBUTIONS + FOREST PLOT (EXT / OOD / ALL10 / GEN14 REF)
# =============================================================================
def build_fig03_bootstrap_forest(cmp_data: Dict[str, Any]) -> Path:
    rows = cmp_data["per_scenario"]
    ext_d = np.array([r["ab_score"] - r["beso_score"] for r in rows if r["suite"] == "canonical"])
    ood_d = np.array([r["ab_score"] - r["beso_score"] for r in rows if r["suite"] == "ood"])
    all_d = np.array([r["ab_score"] - r["beso_score"] for r in rows])

    # Gen 14 champion baseline deltas (audited in docs/alphabuilder_stage6_v56_gen14_colab_estudo_tecnico.md)
    g14_ext_ab = np.array([0.6017, 0.4788, 0.7200, 0.5361, 0.6233, 0.8321])
    g14_ood_ab = np.array([0.5831, 0.7812, 0.5181, 0.5660])
    bs_ext = np.array([r["beso_score"] for r in rows if r["suite"] == "canonical"])
    bs_ood = np.array([r["beso_score"] for r in rows if r["suite"] == "ood"])
    g14_all_boot = paired_bootstrap_ci(
        np.concatenate([g14_ext_ab, g14_ood_ab]).tolist(),
        np.concatenate([bs_ext, bs_ood]).tolist(),
        n_resamples=10000, seed=2028, tie_band=0.005,
    )

    def _boot_means(d: np.ndarray, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(d), size=(10000, len(d)))
        return d[idx].mean(axis=1)

    m_ext = _boot_means(ext_d, 2026)
    m_ood = _boot_means(ood_d, 2027)
    m_all = _boot_means(all_d, 2028)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0))
    fig.subplots_adjust(hspace=0.38, wspace=0.25, left=0.07, right=0.96, top=0.90, bottom=0.08)
    fig.suptitle(
        "Inferência Estatística por Bootstrap Pareado (10.000 Reamostragens, Banda ±0,005) — Gen 16 best vs. BESO 3D",
        fontsize=11.4, fontweight="bold", color=C_TEXT, y=0.965,
    )

    panels = [
        (axes[0, 0], m_ext, cmp_data["ext_bootstrap"], "(A) Canônica S1–S6 (n = 6)", C_AB),
        (axes[0, 1], m_ood, cmp_data["ood_bootstrap"], "(B) OOD G1–G4 (n = 4 — Amostra Finita)", C_TEAL),
        (axes[1, 0], m_all, cmp_data["all10_bootstrap"], "(C) Conjunto Completo ALL 10 (n = 10)", C_WIN),
    ]
    for ax, means, binfo, title, col in panels:
        lo, hi, mu = binfo["ci95_low"], binfo["ci95_high"], binfo["mean_delta"]
        p_pos = 100.0 * float((means > 0.0).mean())
        ax.hist(means, bins=38, density=True, color=col, alpha=0.68, edgecolor="white", linewidth=0.4)
        ax.axvspan(lo, hi, color=col, alpha=0.14, label=f"IC 95%: [{_pt_num(lo, 4, True)}, {_pt_num(hi, 4, True)}]")
        ax.axvline(0.0, color=C_LOSS, ls="--", lw=1.3, label="Nulo (Δ = 0)")
        ax.axvline(mu, color=C_TEXT, lw=1.6, label=f"Média: {_pt_num(mu, 4, True)}")
        ax.axvline(lo, color=col, ls=":", lw=1.1)
        ax.axvline(hi, color=col, ls=":", lw=1.1)
        ax.text(0.97, 0.94, f"P(Δ > 0) = {p_pos:.2f}%\nW/T/L = {binfo['wins']}/{binfo['ties']}/{binfo['losses']}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.4, fontweight="bold",
                color=C_WIN if lo > 0 else C_AMBER,
                bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=col, lw=0.75))
        ax.set_xlabel("Média Reamostrada $\\bar{\\Delta}$")
        ax.set_ylabel("Densidade Empírica")
        ax.set_title(title)
        ax.grid(True, axis="y")
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # (D) Forest Plot comparing Gen 16 best vs Gen 14 technical tie
    ax = axes[1, 1]
    forest_items = [
        ("Gen 14 last\nALL 10 (ref.)", g14_all_boot["mean_delta"], g14_all_boot["ci95_low"], g14_all_boot["ci95_high"], C_BESO_LIGHT),
        ("Gen 16 best\nOOD (n = 4)",   cmp_data["ood_bootstrap"]["mean_delta"], cmp_data["ood_bootstrap"]["ci95_low"], cmp_data["ood_bootstrap"]["ci95_high"], C_TEAL),
        ("Gen 16 best\nEXT (n = 6)",   cmp_data["ext_bootstrap"]["mean_delta"], cmp_data["ext_bootstrap"]["ci95_low"], cmp_data["ext_bootstrap"]["ci95_high"], C_AB),
        ("Gen 16 best\nALL 10 (n=10)", cmp_data["all10_bootstrap"]["mean_delta"], cmp_data["all10_bootstrap"]["ci95_low"], cmp_data["all10_bootstrap"]["ci95_high"], C_WIN),
    ]
    fy = np.arange(len(forest_items))
    ax.axvspan(-0.005, 0.005, color="#FEF3C7", alpha=0.80, zorder=0, label="Faixa empate ±0,005")
    ax.axvline(0.0, color=C_LOSS, ls="--", lw=1.25, zorder=1, label="Δ = 0 (paridade)")
    for yi, (lbl, mu, lo, hi, col) in enumerate(forest_items):
        ax.errorbar(mu, yi, xerr=[[mu - lo], [hi - mu]], fmt="o", color=col, ecolor=col,
                    elinewidth=2.4, capsize=5, markersize=7, zorder=4)
        ax.text(hi + 0.003, yi, f"{_pt_num(mu, 4, True)} [{_pt_num(lo, 3, True)}, {_pt_num(hi, 3, True)}]",
                va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)
    ax.set_yticks(fy)
    ax.set_yticklabels([f[0] for f in forest_items], fontsize=7.8)
    ax.set_xlim(-0.045, 0.145)
    ax.set_ylim(-0.6, len(forest_items) - 0.35)
    ax.set_xlabel("Diferença Média Pareada $\\Delta$ com IC 95% (Bootstrap)")
    ax.set_title("(D) Forest Plot: Salto do Empate Técnico (Gen 14) à Separação (Gen 16)")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    out = FIG_DIR / "fig03_bootstrap_distributions_forest.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 4: PARETO TRADE-OFF COMPLIANCE x VOLUME (WITH v3.3 CONTOURS) + SCORE x VOL
# =============================================================================
def build_fig04_tradeoff_pareto(cmp_data: Dict[str, Any]) -> Path:
    rows = cmp_data["per_scenario"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.9))
    fig.subplots_adjust(wspace=0.22, left=0.065, right=0.97, top=0.87, bottom=0.12)
    fig.suptitle(
        "Regimes de Operação na Fronteira de Pareto: Rigidez (Compliance C), Fração Volumétrica (V) e Recompensa v3.3",
        fontsize=11.3, fontweight="bold", color=C_TEXT, y=0.955,
    )

    # Panel A: Compliance (log) vs Volume (%) with exact v3.3 reward isolines
    vg = np.linspace(5.5, 19.0, 120)
    cg = np.logspace(np.log10(35.0), np.log10(1100.0), 120)
    VV, CC = np.meshgrid(vg, cg)
    RR = np.vectorize(lambda c, v: calculate_reward(float(c), float(v) / 100.0, True, 50.0))(CC, VV)
    cs = ax1.contour(VV, CC, RR, levels=[0.35, 0.45, 0.55, 0.65, 0.75, 0.85], colors="#CBD5E1", linewidths=0.85, linestyles="--")
    ax1.clabel(cs, fmt="R=%.2f", fontsize=6.6, colors="#64748B", inline=True)

    # Custom label offsets to eliminate any collision
    offsets_a = {
        "S1": (0.28, 22), "S2": (-0.65, 55), "S3": (0.28, 14), "S4": (-0.65, 55),
        "S5": (-0.75, -26), "S6": (-0.75, -14), "G1": (0.28, 42), "G2": (0.30, 8),
        "G3": (-0.60, 85), "G4": (0.28, -22),
    }
    for idx, r in enumerate(rows):
        tag = SHORT_NAME[r["scenario_id"]]
        v_ab, c_ab = r["ab_volume_pct"], r["ab_compliance"]
        v_bs, c_bs = r["beso_volume_pct"], r["beso_compliance"]
        win = r["delta"] > 0
        arr_col = C_WIN if win else C_LOSS
        ax1.annotate(
            "", xy=(v_ab, c_ab), xytext=(v_bs, c_bs),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=arr_col, lw=1.25, alpha=0.82),
            zorder=4,
        )
        ax1.scatter([v_bs], [c_bs], marker="s", s=38, color=C_BESO, zorder=5, label="BESO 3D Pareto" if idx == 0 else None)
        ax1.scatter([v_ab], [c_ab], marker="o", s=46, color=C_AB, edgecolors="white", linewidths=0.6, zorder=6, label="AlphaBuild Gen 16 best" if idx == 0 else None)
        dx, dy = offsets_a[tag]
        ax1.text(v_ab + dx, c_ab + dy, tag, fontsize=7.2, fontweight="bold", color=arr_col, zorder=7)

    ax1.set_yscale("log")
    ax1.set_xlim(5.8, 18.2)
    ax1.set_ylim(38.0, 1080.0)
    ax1.set_xlabel("Fração Volumétrica V (%) — menor é mais leve")
    ax1.set_ylabel("Compliance FEM C (J, escala log) — menor é mais rígido")
    ax1.set_title("(A) Deslocamento Vetorial BESO → AlphaBuild sobre Isolinhas $R_{\\mathrm{v3.3}}(C,V)$")
    ax1.grid(True, which="major")
    # Explanatory callout box
    ax1.text(0.02, 0.03,
             "Seta verde = ganho de score | Seta vermelha = perda (S3, G2)\n"
             "• S6 e G4: dominância estrita em rigidez (C menor a V ≈ igual)\n"
             "• S1, S2, S4, S5, G1, G3: regime ultra-leve (V muito menor)",
             transform=ax1.transAxes, fontsize=6.6, color=C_TEXT, va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#94A3B8", lw=0.7, alpha=0.95))
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)

    # Panel B: Score vs Volume paired scatter (connected by scenario segments)
    ax2.axvspan(7.3, 12.4, color="#DBEAFE", alpha=0.32, zorder=0, label="Faixa operacional AlphaBuild (7,5%–12,2%)")
    offsets_b = {
        "S1": (0.20, 0.012), "S2": (-0.65, 0.015), "S3": (0.22, 0.008), "S4": (0.20, -0.020),
        "S5": (0.20, 0.012), "S6": (-0.65, 0.010), "G1": (-0.65, -0.022), "G2": (-0.75, -0.025),
        "G3": (-0.65, -0.022), "G4": (0.22, -0.016),
    }
    for idx, r in enumerate(rows):
        tag = SHORT_NAME[r["scenario_id"]]
        v_ab, s_ab = r["ab_volume_pct"], r["ab_score"]
        v_bs, s_bs = r["beso_volume_pct"], r["beso_score"]
        col = C_WIN if r["delta"] > 0 else C_LOSS
        ax2.plot([v_bs, v_ab], [s_bs, s_ab], color=col, lw=1.25, alpha=0.78, zorder=3)
        ax2.scatter([v_bs], [s_bs], marker="s", s=38, color=C_BESO, zorder=5, label="BESO 3D Pareto" if idx == 0 else None)
        ax2.scatter([v_ab], [s_ab], marker="o", s=46, color=C_AB, edgecolors="white", linewidths=0.6, zorder=6, label="AlphaBuild Gen 16 best" if idx == 0 else None)
        dx, dy = offsets_b[tag]
        ax2.text(v_ab + dx, s_ab + dy, tag, fontsize=7.2, fontweight="bold", color=col, zorder=7)

    ax2.set_xlim(6.0, 18.2)
    ax2.set_ylim(0.42, 0.88)
    ax2.set_xlabel("Fração Volumétrica V (%)")
    ax2.set_ylabel("Recompensa Composta Final ($R_{\\mathrm{v3.3}}$)")
    ax2.set_title("(B) Eficiência de Massa: Score Final em Função do Volume V (%)")
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.1)

    out = FIG_DIR / "fig04_tradeoff_pareto_compliance_volume.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 5: 3-PANEL DUMBBELLS / BARS (VOLUME, COMPLIANCE, HOLLOWNESS)
# =============================================================================
def build_fig05_structural_metrics(cmp_data: Dict[str, Any]) -> Path:
    rows = cmp_data["per_scenario"]
    y = np.arange(len(rows))[::-1]
    tags = [SHORT_NAME[r["scenario_id"]] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 6.0), sharey=True)
    fig.subplots_adjust(wspace=0.14, left=0.06, right=0.975, top=0.81, bottom=0.11)
    fig.suptitle(
        "Decomposição Física por Cenário: Volume V (%), Compliance FEM C (J) e Vacuidade Lateral XY (%)",
        fontsize=11.4, fontweight="bold", color=C_TEXT, y=0.96,
    )

    # Panel A: Volume dumbbell (lower is lighter)
    ax = axes[0]
    for yi, r in zip(y, rows):
        va, vb = r["ab_volume_pct"], r["beso_volume_pct"]
        col = C_WIN if va <= vb else C_AMBER
        ax.plot([vb, va], [yi, yi], color=col, lw=2.0, alpha=0.85, zorder=2)
        ax.scatter([vb], [yi], marker="s", s=42, color=C_BESO, zorder=4)
        ax.scatter([va], [yi], marker="o", s=48, color=C_AB, edgecolors="white", lw=0.6, zorder=5)
        ax.text(min(va, vb) - 0.35, yi, f"{va:.1f}%", va="center", ha="right", fontsize=6.8, fontweight="bold", color=C_AB)
    ax.axhline(3.5, color="#94A3B8", ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(tags, fontsize=8.2, fontweight="bold")
    ax.set_xlim(4.0, 18.8)
    ax.set_xlabel("Fração Volumétrica V (%) — menor é mais leve")
    ax.set_title("(A) Volume Final (Média AB 9,22% vs. BESO 11,98%)")
    ax.grid(True, axis="x")

    # Panel B: Compliance dumbbell (log scale, LOWER IS STIFFER!)
    ax = axes[1]
    for yi, r in zip(y, rows):
        ca, cb = r["ab_compliance"], r["beso_compliance"]
        col = C_WIN if ca <= cb else C_LOSS
        ax.plot([cb, ca], [yi, yi], color=col, lw=2.0, alpha=0.82, zorder=2)
        ax.scatter([cb], [yi], marker="s", s=42, color=C_BESO, zorder=4, label="BESO 3D Pareto" if yi == y[0] else None)
        ax.scatter([ca], [yi], marker="o", s=48, color=C_AB, edgecolors="white", lw=0.6, zorder=5, label="AlphaBuild Gen 16 best" if yi == y[0] else None)
        pos_x = max(ca, cb) * 1.07
        ax.text(pos_x, yi, f"{ca:.0f} / {cb:.0f}", va="center", ha="left", fontsize=6.6, color=col, fontweight="bold")
    ax.axhline(3.5, color="#94A3B8", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(38, 1750)
    ax.set_xlabel("Compliance FEM C (J, log) — MENOR é mais rígido")
    ax.set_title("(B) Rigidez (AB vence C em S6 e G4; perde em G2)")
    ax.grid(True, axis="x")
    handles, labels_l = ax.get_legend_handles_labels()
    fig.legend(handles, labels_l, loc="upper center", bbox_to_anchor=(0.51, 0.905), ncol=2,
               frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)

    # Panel C: Hollowness paired horizontal bars
    ax = axes[2]
    h = 0.36
    ha_v = [r["ab_hollow_pct"] for r in rows]
    hb_v = [r["beso_hollow_pct"] for r in rows]
    ax.barh(y + h / 2, ha_v, height=h, color=C_AB, label="AlphaBuild Gen 16 best")
    ax.barh(y - h / 2, hb_v, height=h, color=C_BESO, alpha=0.80, label="BESO 3D Pareto")
    for yi, a, b in zip(y, ha_v, hb_v):
        ax.text(a + 1.0, yi + h / 2, f"{a:.1f}%", va="center", ha="left", fontsize=6.6, fontweight="bold", color=C_AB)
        ax.text(b + 1.0, yi - h / 2, f"{b:.1f}%", va="center", ha="left", fontsize=6.4, color=C_BESO)
    ax.axhline(3.5, color="#94A3B8", ls="--", lw=0.8)
    ax.set_xlim(0, 79)
    ax.set_xlabel("Vacuidade Lateral XY — Hollowness (%)")
    ax.set_title("(C) Vacuidade (Gargalo Remanescente em G2: 6,4%)")
    ax.grid(True, axis="x")

    out = FIG_DIR / "fig05_dumbbell_metrics_and_structural_bars.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 6: PHASE-2 TRAJECTORIES, STEP BUDGETS, VALUE CALIBRATION & 3D IoU vs BESO
# =============================================================================
def build_fig06_dynamics_and_calibration(
    cmp_data: Dict[str, Any],
    traj_data: Dict[str, Any],
) -> Path:
    rows = cmp_data["per_scenario"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0))
    fig.subplots_adjust(hspace=0.38, wspace=0.25, left=0.065, right=0.96, top=0.90, bottom=0.08)
    fig.suptitle(
        "Dinâmica de Construção em Inferência Pura v4.5, Orçamento de Passos, Calibração Neural e Distinção Geométrica",
        fontsize=11.3, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # (A) Phase-2 Reward R(t) trajectories for key canonical + all OOD
    ax = axes[0, 0]
    key_plot = [
        ("S2_cantilever_tip_bottom",  "S2 (balanço inf.)",  "#2563EB", "-"),
        ("S6_short_deep_clamp",       "S6 (balanço curto)", "#1D4ED8", "--"),
        ("G1_dual_pad_angled",        "G1 (dupla aba 30°)", "#0F766E", "-"),
        ("G2_bridge_mbb",             "G2 (ponte MBB)",     "#B45309", "-"),
        ("G3_keepout_window",         "G3 (janela proib.)", "#7C3AED", "-"),
        ("G4_thick_3d_48x24x12",      "G4 (48×24×12)",      "#047857", "-"),
    ]
    for sid, lbl, col, ls in key_plot:
        ser = traj_data[sid]["p2_series"]
        px = [p["p2_idx"] for p in ser]
        pr = [p["R"] for p in ser]
        ax.plot(px, pr, ls=ls, color=col, lw=1.75, label=lbl)
        ax.scatter([px[-1]], [pr[-1]], color=col, s=26, zorder=5)
    ax.set_xlabel("Passo na Fase 2 (Refinamento com MEF)")
    ax.set_ylabel("Recompensa FEM $R_{\\mathrm{FEM}}(t)$")
    ax.set_title("(A) Evolução da Recompensa na Fase 2 (Cenários-Chave e OOD)")
    ax.set_ylim(-0.05, 0.90)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.7, ncol=2)

    # (B) Phase-2 Volume V(t) trajectories
    ax = axes[0, 1]
    for sid, lbl, col, ls in key_plot:
        ser = traj_data[sid]["p2_series"]
        px = [p["p2_idx"] for p in ser]
        pv = [p["V_pct"] for p in ser]
        ax.plot(px, pv, ls=ls, color=col, lw=1.75, label=lbl)
        ax.scatter([px[-1]], [pv[-1]], color=col, s=26, zorder=5)
    ax.axhspan(7.5, 12.5, color="#DBEAFE", alpha=0.35, zorder=0, label="Faixa-alvo eficiente (7,5–12,5%)")
    ax.set_xlabel("Passo na Fase 2 (Refinamento com MEF)")
    ax.set_ylabel("Fração Volumétrica $V(t)$ (%)")
    ax.set_title("(B) Convergência Volumétrica na Fase 2 (Crescimento → Escavação)")
    ax.set_ylim(3.5, 17.5)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.5, ncol=2)

    # (C) Step budget P1 vs P2 vs BESO iterations
    ax = axes[1, 0]
    sx = np.arange(len(rows))
    tags = [SHORT_NAME[r["scenario_id"]] for r in rows]
    p1s = np.array([traj_data[r["scenario_id"]]["p1_steps"] for r in rows])
    p2s = np.array([traj_data[r["scenario_id"]]["p2_steps"] for r in rows])
    bits = np.array([traj_data[r["scenario_id"]]["beso_iter"] for r in rows])
    w = 0.38
    ax.bar(sx - w / 2, p1s, width=w, color=C_AB_LIGHT, label="AlphaBuild Fase 1 (sem MEF)")
    ax.bar(sx - w / 2, p2s, width=w, bottom=p1s, color=C_AB, label="AlphaBuild Fase 2 (1 MEF/passo)")
    ax.bar(sx + w / 2, bits, width=w, color=C_BESO, alpha=0.80, label="BESO 3D iterações até Pareto (1 MEF/iter)")
    for i in range(len(rows)):
        ax.text(sx[i] - w / 2, p1s[i] + p2s[i] + 1.8, f"{p2s[i]}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_AB)
        ax.text(sx[i] + w / 2, bits[i] + 1.8, f"{bits[i]}", ha="center", va="bottom", fontsize=6.5, color=C_BESO)
    ax.axvline(5.5, color="#94A3B8", ls="--", lw=0.9)
    ax.set_xticks(sx)
    ax.set_xticklabels(tags, fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, 145)
    ax.set_ylabel("Número de Passos / Iterações")
    ax.set_title("(C) Orçamento de Passos (Média MEF: AB 62,3 vs. BESO 84,8)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.6)

    # (D) 3D IoU vs BESO + Value MAE (independent topologies, zero copying)
    ax = axes[1, 1]
    ious = np.array([traj_data[r["scenario_id"]]["iou_vs_beso"] for r in rows])
    vmaes = np.array([traj_data[r["scenario_id"]]["value_mae"] for r in rows])
    ax.bar(sx - 0.16, ious, width=0.36, color=C_TEAL, alpha=0.86, label=f"IoU 3D vs. BESO (média {ious.mean():.3f})")
    for i, val in enumerate(ious):
        y_off = 0.032 if i == 0 else 0.015
        ax.text(sx[i] - 0.16, val + y_off, f"{val:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_TEAL)
    ax.set_ylabel("Sobreposição Volumétrica 3D (IoU vs. BESO)", color=C_TEAL)
    ax.set_ylim(0, 0.65)
    ax.set_xticks(sx)
    ax.set_xticklabels(tags, fontsize=8.0, fontweight="bold")
    ax.axvline(5.5, color="#94A3B8", ls="--", lw=0.9)
    ax.grid(True, axis="y")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_AMBER)
    ax2.plot(sx + 0.14, vmaes, "-D", color=C_AMBER, lw=1.8, ms=4.8, label=f"Value MAE na Fase 2 (média {vmaes.mean():.4f})")
    ax2.set_ylabel("Value Head MAE ($|v - R_{\\mathrm{FEM}}|$)", color=C_AMBER)
    ax2.set_ylim(0, 0.18)
    ax2.tick_params(axis="y", colors=C_AMBER)
    ax.set_title("(D) Independência Morfológica (IoU 3D) e Calibração de Valor")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.6)

    out = FIG_DIR / "fig06_phase_dynamics_and_calibration.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 7: FULL 5x2 SUMMARY GALLERY OF ALL 10 SCENARIOS (REAL 3D VOXEL PAIRS)
# =============================================================================
def build_fig07_3d_gallery_5x2(
    cmp_data: Dict[str, Any],
    ab_geoms: Dict[str, np.ndarray],
    beso_geoms: Dict[str, np.ndarray],
) -> Path:
    rows = cmp_data["per_scenario"]
    fig = plt.figure(figsize=(13.6, 17.5))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Galeria 3D Completa dos 10 Cenários (S1–S6 e G1–G4): AlphaBuild Gen 16 best (Esq., Azul) vs. BESO 3D Pareto (Dir., Grafite)",
        fontsize=11.6, fontweight="bold", color=C_TEXT, y=0.986,
    )
    fig.text(
        0.5, 0.967,
        "Renderizações isométricas 3D reais extraídas diretamente dos tensores binários finais (density_blob e beso3d_geometries.npz), mesma escala, ângulo (elev=19°, azim=−62°) e proporção física (G4 em 48×24×12; G3 com janela proibida).",
        ha="center", va="top", fontsize=7.7, color=C_SUB,
    )

    outer = gridspec.GridSpec(5, 2, hspace=0.28, wspace=0.07, left=0.015, right=0.985, top=0.918, bottom=0.012)

    for idx, r in enumerate(rows):
        sid = r["scenario_id"]
        title_full, bc_kind, load_vec, keepout = SCENARIO_META[sid]
        cell = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[idx // 2, idx % 2], wspace=0.02)

        ax_l = fig.add_subplot(cell[0], projection="3d")
        ax_r = fig.add_subplot(cell[1], projection="3d")

        render_voxel_3d_panel(ax_l, ab_geoms[sid], bc_kind, load_vec, base_hex=C_AB, keepout=keepout, edge_lw=0.09)
        render_voxel_3d_panel(ax_r, beso_geoms[sid], bc_kind, load_vec, base_hex=C_BESO, keepout=keepout, edge_lw=0.09)

        # Clean paired scenario banner centered over both 3D subplots
        pos_l = ax_l.get_position()
        pos_r = ax_r.get_position()
        x_mid = 0.5 * (pos_l.x0 + pos_r.x1)
        y_top = max(pos_l.y1, pos_r.y1)

        win = r["delta"] > 0
        badge_col = C_WIN if win else C_LOSS
        verdict_tag = "VITÓRIA" if win else "DERROTA"
        fig.text(
            x_mid, y_top + 0.014,
            f"{title_full}   |   Δ = {_pt_num(r['delta'], 4, True)} ({verdict_tag})",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=badge_col,
        )
        fig.text(
            0.5 * (pos_l.x0 + pos_l.x1), pos_l.y0 + 0.002,
            f"AlphaBuild: R={_pt_num(r['ab_score'], 3)} | V={r['ab_volume_pct']:.2f}% | C={r['ab_compliance']:.1f}",
            ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_AB,
        )
        fig.text(
            0.5 * (pos_r.x0 + pos_r.x1), pos_r.y0 + 0.002,
            f"BESO 3D: R={_pt_num(r['beso_score'], 3)} | V={r['beso_volume_pct']:.2f}% | C={r['beso_compliance']:.1f}",
            ha="center", va="bottom", fontsize=6.7, color=C_BESO,
        )
        # Discreet border around each scenario pair
        rect = patches.FancyBboxPatch(
            (pos_l.x0 - 0.003, pos_l.y0 - 0.004),
            (pos_r.x1 - pos_l.x0) + 0.006,
            (y_top - pos_l.y0) + 0.031,
            boxstyle="round,pad=0.003",
            transform=fig.transFigure,
            facecolor="none",
            edgecolor="#CBD5E1",
            linewidth=0.75,
        )
        fig.patches.append(rect)

    out = FIG_DIR / "fig07_3d_gallery_5x2_overview.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


# =============================================================================
# FIGS 8-11: DETAILED MANUSCRIPT PLATES (3D ISOMETRIC PAIR + 3-VIEW ORTHO TOP/BOT)
# =============================================================================
def build_detailed_plate(
    scenario_ids: Sequence[str],
    plate_title: str,
    out_filename: str,
    cmp_data: Dict[str, Any],
    ab_geoms: Dict[str, np.ndarray],
    beso_geoms: Dict[str, np.ndarray],
    traj_data: Dict[str, Any],
) -> Path:
    by_id = {r["scenario_id"]: r for r in cmp_data["per_scenario"]}
    n_sc = len(scenario_ids)
    fig_h = 15.2 if n_sc == 3 else 11.2
    fig = plt.figure(figsize=(13.6, fig_h))
    fig.patch.set_facecolor("white")
    fig.suptitle(plate_title, fontsize=11.6, fontweight="bold", color=C_TEXT, y=0.985)

    outer = gridspec.GridSpec(
        n_sc, 1, hspace=0.36 if n_sc == 3 else 0.34,
        left=0.02, right=0.985, top=0.912 if n_sc == 3 else 0.888, bottom=0.032,
    )

    for s_idx, sid in enumerate(scenario_ids):
        r = by_id[sid]
        td = traj_data[sid]
        title_full, bc_kind, load_vec, keepout = SCENARIO_META[sid]
        win = r["delta"] > 0
        tcol = C_WIN if win else C_LOSS

        # Left column: 3D isometric pair (TOP = AlphaBuild, BOTTOM = BESO 3D)
        # Right column: Standardized 3-view orthographic (TOP = AlphaBuild, BOTTOM = BESO 3D)
        pair_gs = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=outer[s_idx],
            width_ratios=[1.05, 1.85], height_ratios=[1.0, 1.0],
            wspace=0.10, hspace=0.34,
        )

        ax3d_ab = fig.add_subplot(pair_gs[0, 0], projection="3d")
        ax3d_bs = fig.add_subplot(pair_gs[1, 0], projection="3d")
        render_voxel_3d_panel(ax3d_ab, ab_geoms[sid], bc_kind, load_vec, base_hex=C_AB, keepout=keepout, edge_lw=0.13)
        render_voxel_3d_panel(ax3d_bs, beso_geoms[sid], bc_kind, load_vec, base_hex=C_BESO, keepout=keepout, edge_lw=0.13)

        ax3d_ab.set_title(
            f"{SHORT_NAME[sid]} — 3D AlphaBuild Gen 16 best (Δ = {_pt_num(r['delta'], 4, True)})",
            fontsize=8.2, fontweight="bold", color=C_AB, pad=1,
        )
        ax3d_bs.set_title(
            f"{SHORT_NAME[sid]} — 3D BESO 3D Pareto (IoU = {td['iou_vs_beso']:.3f})",
            fontsize=8.0, fontweight="bold", color=C_BESO, pad=1,
        )

        ab_sub = (
            f"R = {_pt_num(r['ab_score'])} | V = {r['ab_volume_pct']:.2f}% | "
            f"C = {r['ab_compliance']:.1f} J | Hol = {r['ab_hollow_pct']:.1f}% | "
            f"P1={td['p1_steps']}, P2={td['p2_steps']} | {r['end_reason']}"
        )
        bs_sub = (
            f"R = {_pt_num(r['beso_score'])} | V = {r['beso_volume_pct']:.2f}% | "
            f"C = {r['beso_compliance']:.1f} J | Hol = {r['beso_hollow_pct']:.1f}% | "
            f"iter = {td['beso_iter']} | cc6={td['cc6']}, cb3d={td['cb3d']}"
        )
        draw_structure_3view(
            fig, pair_gs[0, 1], ab_geoms[sid].astype(np.float32), bc_kind, load_vec,
            title_txt=f"[CIMA] {title_full} — AlphaBuild Gen 16 best",
            sub_txt=ab_sub, keepout=keepout,
            show_axis_labels=False, show_section_headers=True,
            cmap_name="Blues", title_color=tcol,
        )
        draw_structure_3view(
            fig, pair_gs[1, 1], beso_geoms[sid].astype(np.float32), bc_kind, load_vec,
            title_txt=f"[BAIXO] {title_full} — BESO 3D Pareto (Baseline)",
            sub_txt=bs_sub, keepout=keepout,
            show_axis_labels=(s_idx == n_sc - 1), show_section_headers=False,
            cmap_name="Greys", title_color=C_BESO,
        )

    out = FIG_DIR / out_filename
    fig.savefig(out, dpi=260)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 11 publication figures for Gen 16 best study.")
    parser.add_argument("--canonical-db", type=Path, default=DEFAULT_CAN_DB)
    parser.add_argument("--ood-db", type=Path, default=DEFAULT_OOD_DB)
    parser.add_argument("--compare-json", type=Path, default=DEFAULT_CMP_JSON)
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cmp_data, ab_geoms, traj_data, beso_geoms, _ = load_or_extract_snapshots(
        args.canonical_db, args.ood_db, args.compare_json
    )

    built = [
        build_fig01_lineage(cmp_data),
        build_fig02_scores_and_deltas(cmp_data),
        build_fig03_bootstrap_forest(cmp_data),
        build_fig04_tradeoff_pareto(cmp_data),
        build_fig05_structural_metrics(cmp_data),
        build_fig06_dynamics_and_calibration(cmp_data, traj_data),
        build_fig07_3d_gallery_5x2(cmp_data, ab_geoms, beso_geoms),
        build_detailed_plate(
            ["S1_cantilever_long_center", "S2_cantilever_tip_bottom", "S3_cantilever_midspan_top"],
            "Prancha Anatômica Canônica (S1–S3): Vistas 3D Isométricas e Ortográficas (Cima: AlphaBuild Gen 16 best | Baixo: BESO 3D Pareto)",
            "fig08_3d_canonical_S1_S3_detail.png",
            cmp_data, ab_geoms, beso_geoms, traj_data,
        ),
        build_detailed_plate(
            ["S4_rail_xy_center", "S5_rail_xy_3d_eccentric", "S6_short_deep_clamp"],
            "Prancha Anatômica Canônica (S4–S6): Vistas 3D Isométricas e Ortográficas (Cima: AlphaBuild Gen 16 best | Baixo: BESO 3D Pareto)",
            "fig09_3d_canonical_S4_S6_detail.png",
            cmp_data, ab_geoms, beso_geoms, traj_data,
        ),
        build_detailed_plate(
            ["G1_dual_pad_angled", "G2_bridge_mbb"],
            "Prancha Anatômica OOD Multi-Suporte (G1–G2): Vistas 3D Isométricas e Ortográficas (Cima: AlphaBuild Gen 16 best | Baixo: BESO 3D Pareto)",
            "fig10_3d_ood_G1_G2_detail.png",
            cmp_data, ab_geoms, beso_geoms, traj_data,
        ),
        build_detailed_plate(
            ["G3_keepout_window", "G4_thick_3d_48x24x12"],
            "Prancha Anatômica OOD Obstáculo e Multirresolução 3D (G3–G4): Vistas 3D e Ortográficas (Cima: AlphaBuild | Baixo: BESO 3D)",
            "fig11_3d_ood_G3_G4_detail.png",
            cmp_data, ab_geoms, beso_geoms, traj_data,
        ),
    ]
    total_kb = sum(p.stat().st_size for p in built) / 1024.0
    print(f"Generated {len(built)} figures in {FIG_DIR} ({total_kb:.1f} KB total):")
    for p in built:
        print(f"  {p.name:48s} {p.stat().st_size / 1024.0:7.1f} KB")


if __name__ == "__main__":
    main()
