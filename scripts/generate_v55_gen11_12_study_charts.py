#!/usr/bin/env python3
"""Generate the 8 publication-grade 300-DPI figures for the Stage 6 v5.5 (Gen 11 -> Gen 12)
technical study, emphasizing visual progression, Pareto C(V) dominance, step-by-step
construction dynamics, and paired Top=AlphaBuild / Bottom=BESO 3D Pareto 3-view anatomy.
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label as nd_label

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.selfplay.p2_control import measure_blueprint_truss_quality
from alphabuilder.src.logic.storage import deserialize_array
from scripts.study_viz_standard import draw_structure_3view

FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = REPO_ROOT / "data" / "analysis"
OUT_STAGE = REPO_ROOT / "data" / "kaggle_stage" / "stage6_v55_gen11_12_out"

# Global publication styling (crisp, restrained, colorblind-aware)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.85,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.65,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

C_AB_PRIM = "#1D4ED8"   # Gen 12 Primary (last.pt) - royal blue
C_AB_ALT = "#0D9488"    # Gen 12 Alt (best.pt) - teal
C_GEN11 = "#6366F1"     # Gen 11 - indigo
C_GEN10 = "#D97706"     # Gen 10 - amber
C_BESO = "#1E293B"      # BESO 3D Pareto - dark charcoal
C_BESO_LINE = "#475569" # BESO trajectory - slate
C_WIN = "#059669"       # Confirmed win - emerald
C_RISK = "#DC2626"      # Collapse / load / keepout - crimson
C_MUTED = "#94A3B8"

SCENARIO_META: Dict[str, Tuple[str, str, Tuple[float, ...], Optional[Tuple[int, int, int, int]]]] = {
    "S1_cantilever_long_center":  ("S1: Balanço longo (x=63, y=16)",      "full", (63, 16, 3.5, 0.0, -1.0), None),
    "S2_cantilever_tip_bottom":   ("S2: Balanço inf. (x=63, y=6)",        "full", (63, 6,  3.5, 0.0, -1.0), None),
    "S3_cantilever_midspan_top":  ("S3: Balanço sup. (x=44, y=24)",       "full", (44, 24, 3.5, 0.0, -1.0), None),
    "S4_rail_xy_center":          ("S4: Trilho RAIL_XY (x=58, y=16)",     "rail", (58, 16, 3.5, 0.0, -1.0), None),
    "S5_rail_xy_3d_eccentric":    ("S5: RAIL_XY 3D exc. (x=52, y=11)",    "rail", (52, 11, 1.5, 0.0, -1.0), None),
    "S6_short_deep_clamp":        ("S6: Balanço curto (x=36, y=16)",      "full", (36, 16, 3.5, 0.0, -1.0), None),
    "G1_dual_pad_angled":         ("G1: Dupla aba 30° (x=58, y=16)",      "dual", (58, 16, 3.5, 0.50, -0.866), None),
    "G2_bridge_mbb":              ("G2: Ponte MBB (x=32, y=30)",          "mbb",  (32, 30, 3.5, 0.0, -1.0), None),
    "G3_keepout_window":          ("G3: Janela proibida (x=60, y=16)",    "full", (60, 16, 3.5, 0.0, -1.0), (18, 38, 10, 22)),
    "G4_thick_3d_48x24x12":       ("G4: Bloco 3D 48×24×12 (x=47, y=14)",  "full", (47, 14, 1.5, 0.0, -1.0), None),
}

SHORT_LABELS = {
    "S1_cantilever_long_center": "S1",
    "S2_cantilever_tip_bottom": "S2",
    "S3_cantilever_midspan_top": "S3",
    "S4_rail_xy_center": "S4",
    "S5_rail_xy_3d_eccentric": "S5",
    "S6_short_deep_clamp": "S6",
    "G1_dual_pad_angled": "G1",
    "G2_bridge_mbb": "G2",
    "G3_keepout_window": "G3",
    "G4_thick_3d_48x24x12": "G4",
}

ALL_IDS = list(SCENARIO_META.keys())
S16_IDS = ALL_IDS[:6]
OOD_IDS = ALL_IDS[6:]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_map(ext_path: Path, ood_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    eps = list(_load_json(ext_path)["episodes"])
    if ood_path is not None and ood_path.exists():
        eps.extend(_load_json(ood_path)["episodes"])
    return {e["scenario_id"]: e for e in eps}


def _load_final_density(db_path: Path, scenario_id: str) -> np.ndarray:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    row = conn.execute(
        """
        SELECT s.density_blob
        FROM game_steps s
        JOIN (SELECT game_id, MAX(step) AS ms FROM game_steps GROUP BY game_id) m
          ON s.game_id = m.game_id AND s.step = m.ms
        WHERE s.game_id LIKE ?
        LIMIT 1
        """,
        (f"%__{scenario_id}",),
    ).fetchone()
    conn.close()
    assert row is not None, f"{scenario_id} not found in {db_path}"
    return deserialize_array(row[0]).astype(np.float32)


def _load_step_trajectory(db_path: Path, scenario_id: str) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT step, phase, density_blob, volume_fraction, compliance_fem, fem_reward, is_connected
        FROM game_steps
        WHERE game_id LIKE ?
        ORDER BY step ASC
        """,
        (f"%__{scenario_id}",),
    ).fetchall()
    conn.close()
    out = []
    for step, phase, blob, vf, cf, fr, ic in rows:
        arr = deserialize_array(blob).astype(np.float32)
        hol, iy = measure_blueprint_truss_quality(arr > 0.5)
        out.append({
            "step": int(step),
            "phase": str(phase),
            "density": arr,
            "V": 100.0 * float(vf),
            "C": float(cf) if cf is not None else None,
            "R": float(fr) if fr is not None else None,
            "conn": bool(ic),
            "Hol": 100.0 * float(hol),
            "Iy": float(iy),
        })
    return out


def _cc6_and_cb3d(arr: np.ndarray) -> Tuple[int, int]:
    b = (arr > 0.5).astype(np.uint8)
    s6 = np.array([[[0,0,0],[0,1,0],[0,0,0]],[[0,1,0],[1,1,1],[0,1,0]],[[0,0,0],[0,1,0],[0,0,0]]])
    _, n6 = nd_label(b, structure=s6)
    c000, c001 = b[:-1, :-1, :-1], b[:-1, :-1, 1:]
    c010, c011 = b[:-1, 1:, :-1],  b[:-1, 1:, 1:]
    c100, c101 = b[1:, :-1, :-1],  b[1:, :-1, 1:]
    c110, c111 = b[1:, 1:, :-1],   b[1:, 1:, 1:]
    cb3 = ((c000==1)&(c011==1)&(c101==1)&(c110==1)&(c001==0)&(c010==0)&(c100==0)&(c111==0)) | \
          ((c000==0)&(c011==0)&(c101==0)&(c110==0)&(c001==1)&(c010==1)&(c100==1)&(c111==1))
    return int(n6), int(cb3.sum())


def _summ_eval(ext_path: Path, ood_path: Optional[Path]) -> Dict[str, Any]:
    e_ext = _load_json(ext_path)["episodes"]
    s16 = float(np.mean([e["final_score"] for e in e_ext]))
    v16 = 100.0 * float(np.mean([e["final_volume"] for e in e_ext]))
    h16 = 100.0 * float(np.mean([e["geometry"]["hollow_ratio_xy"] for e in e_ext]))
    iy16 = float(np.mean([e["geometry"]["inertia_y_norm"] for e in e_ext]))
    ood = None
    combo = None
    if ood_path is not None and ood_path.exists():
        e_ood = _load_json(ood_path)["episodes"]
        ood = float(np.mean([e["final_score"] for e in e_ood]))
        combo = 0.5 * (s16 + ood)
    return {"s16": s16, "ood": ood, "combo": combo, "V": v16, "Hol": h16, "Iy": iy16}


# =============================================================================
# FIG 1: 2x2 FULL LINEAGE PROGRESSION DASHBOARD (Gen 0 -> Gen 12)
# =============================================================================
def build_fig1_lineage_progression() -> Path:
    milestones = [
        ("G0\nStg5",   DATA_DIR / "eval_stage5_phys_uvit_results.json", None),
        ("G2\nv4.4",   DATA_DIR / "v44_part1/eval_gen2_extended.json", DATA_DIR / "v44_part1/eval_gen2_ood.json"),
        ("G5\nv4.4",   DATA_DIR / "v44_part2/eval_gen5_extended.json", DATA_DIR / "v44_part2/eval_gen5_ood.json"),
        ("G7\nv4.5",   DATA_DIR / "v45_gen6_7/eval_gen7_extended.json", DATA_DIR / "v45_gen6_7/eval_gen7_ood.json"),
        ("G8\nv5.0",   DATA_DIR / "v50_poc/eval_v50_poc_extended.json", DATA_DIR / "v50_poc/eval_v50_poc_ood.json"),
        ("v5.3\nPoC",  DATA_DIR / "v53_path_a_poc/eval_v53_path_a_best_extended.json", DATA_DIR / "v53_path_a_poc/eval_v53_path_a_best_ood.json"),
        ("G9\nv5.4",   DATA_DIR / "v54_gen9_10/eval_v54_gen9_extended.json", DATA_DIR / "v54_gen9_10/eval_v54_gen9_ood.json"),
        ("G10\nv5.4",  DATA_DIR / "v54_gen9_10/eval_v54_gen10_primary_extended.json", DATA_DIR / "v54_gen9_10/eval_v54_gen10_primary_ood.json"),
        ("G11\nv5.5",  DATA_DIR / "v55_gen11_12/eval_v55_gen11_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen11_ood.json"),
        ("G12\nlast",  DATA_DIR / "v55_gen11_12/eval_v55_gen12_primary_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_primary_ood.json"),
        ("G12\nbest",  DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_ood.json"),
    ]
    labels = [m[0] for m in milestones]
    stats = [_summ_eval(m[1], m[2]) for m in milestones]
    xs = np.arange(len(labels))

    beso = _load_json(DATA_DIR / "beso3d_benchmark_results.json")["scenarios"]
    beso_s16 = float(np.mean([s["pareto_best"]["total_score"] for s in beso[:6]]))
    beso_ood = float(np.mean([s["pareto_best"]["total_score"] for s in beso[6:]]))
    beso_combo = 0.5 * (beso_s16 + beso_ood)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.subplots_adjust(hspace=0.36, wspace=0.26, left=0.06, right=0.96, top=0.91, bottom=0.08)
    fig.suptitle(
        "Progressão Completa da Linhagem 100% BESO-Free (Gen 0 → Gen 12 v5.5) em Inferência Pura",
        fontsize=12.0, fontweight="bold", color="#0F172A", y=0.97,
    )

    # Panel A: Score evolution vs BESO 3D Pareto
    ax = axes[0, 0]
    ax.axvspan(4.5, 7.5, color="#FEF3C7", alpha=0.45, zorder=0)
    ax.axvspan(7.5, 10.5, color="#DBEAFE", alpha=0.45, zorder=0)
    ax.text(2.0, 0.705, "Regime viga maciça\n(v4.4–v5.0)", fontsize=6.9, color="#64748B", ha="center", va="top")
    ax.text(6.0, 0.705, "Ruptura Euler-\nBernoulli (v5.3–5.4)", fontsize=6.9, color="#92400E", ha="center", va="top")
    ax.text(9.0, 0.705, "Sincronia + Higiene\n(v5.5 Gen 11–12)", fontsize=6.9, color="#1E40AF", ha="center", va="top", fontweight="bold")

    s16_vals = [s["s16"] for s in stats]
    ood_xs = [i for i, s in enumerate(stats) if s["ood"] is not None]
    ood_vals = [stats[i]["ood"] for i in ood_xs]
    cmb_vals = [stats[i]["combo"] for i in ood_xs]

    ax.axhline(beso_s16, color=C_BESO, ls="--", lw=1.35, label=f"BESO 3D Pareto S1–S6 ({beso_s16:+.4f})")
    ax.axhline(beso_combo, color="#64748B", ls=":", lw=1.15, label=f"BESO 3D Pareto Combo ({beso_combo:+.4f})")
    ax.plot(xs, s16_vals, "-o", color=C_AB_PRIM, lw=2.0, ms=5.5, label="AlphaBuild S1–S6 (canônica)")
    ax.plot(ood_xs, ood_vals, "-s", color=C_AB_ALT, lw=1.6, ms=4.8, alpha=0.9, label="AlphaBuild G1–G4 (OOD)")
    ax.plot(ood_xs, cmb_vals, "-^", color="#7C3AED", lw=1.7, ms=5.0, alpha=0.9, label="AlphaBuild Combo (50/50)")

    # Annotate key records cleanly without colliding with headers or legend
    ax.annotate("+0,5710\n(recorde S1–S6)", xy=(9, s16_vals[9]), xytext=(5.8, 0.568),
                fontsize=7.0, fontweight="bold", color=C_AB_PRIM,
                arrowprops=dict(arrowstyle="->", color=C_AB_PRIM, lw=0.9))
    ax.annotate("+0,5403\n(recorde Combo)", xy=(10, cmb_vals[-1]), xytext=(8.0, 0.345),
                fontsize=7.0, fontweight="bold", color="#7C3AED",
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=0.9))
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(0.02, 0.74)
    ax.set_ylabel("Recompensa Média (Score)")
    ax.set_title("(A) Evolução do Score em Inferência Pura vs. BESO 3D Pareto")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.7)

    # Panel B: Escaping the Inertia Barrier (Hollowness up, Volume down)
    ax = axes[0, 1]
    hols = [s["Hol"] for s in stats]
    vols = [s["V"] for s in stats]
    bars = ax.bar(xs - 0.18, hols, width=0.38, color=C_AB_PRIM, alpha=0.84, label="Vacuidade média S1–S6 (%)")
    ax.axhline(60.8, color=C_BESO, ls="--", lw=1.1, label="BESO 3D Pareto Hol (60,8%)")
    ax.set_ylabel("Vacuidade XY — Hollowness (%)", color=C_AB_PRIM)
    ax.set_ylim(0, 72)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.grid(True, axis="y")
    for idx_b in (4, 6, 7, 8, 9):
        ax.text(xs[idx_b] - 0.18, hols[idx_b] + 1.4, f"{hols[idx_b]:.1f}%", ha="center", va="bottom",
                fontsize=6.8, fontweight="bold", color=C_AB_PRIM)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_GEN10)
    ax2.plot(xs + 0.12, vols, "-D", color=C_GEN10, lw=1.9, ms=4.8, label="Volume médio S1–S6 (%)")
    ax2.axhline(11.03, color=C_GEN10, ls=":", lw=1.1, label="BESO 3D Pareto V (11,03%)")
    ax2.set_ylabel("Fração Volumétrica V (%)", color=C_GEN10)
    ax2.set_ylim(6, 20)
    ax2.tick_params(axis="y", colors=C_GEN10)
    ax.set_title("(B) Ruptura da Barreira de Inércia: Vacuidade Sobe, Massa Cai")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)

    # Panel C: Option-2 Neural Autonomy Takeover (Self-Fading)
    ax = axes[1, 0]
    g_names = ["v5.3\n(Boot)", "Gen 9\n(v5.4)", "Gen 10\n(v5.4)", "Gen 11\n(v5.5)", "Gen 12\n(v5.5)"]
    gx = np.arange(len(g_names))
    neural_coll_pct = [0.0, 0.0, 12.5, 25.0, 54.2]  # 0/24, 0/36, 3/24, 9/36, 13/24
    ready_pct = [20.0, 20.0, 20.0, 40.0, 70.0]      # 2/10, 2/10, 2/10, 4/10, 7/10 (best.pt)
    b1 = ax.bar(gx - 0.18, neural_coll_pct, width=0.35, color=C_AB_PRIM, label="Coleta guiada por BP Neural (%)")
    b2 = ax.bar(gx + 0.18, ready_pct, width=0.35, color=C_AB_ALT, label="Cenários Step-0 handoff_ready (%/10)")
    ax.axhline(50.0, color=C_WIN, ls="--", lw=1.15, label="Limiar de maioria neural (50%)")
    for rect, val in zip(b1, neural_coll_pct):
        ax.text(rect.get_x() + rect.get_width()/2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_AB_PRIM)
    for rect, val, lbl_r in zip(b2, ready_pct, ["2/10", "2/10", "2/10", "4/10", "7/10"]):
        ax.text(rect.get_x() + rect.get_width()/2, val + 1.5, lbl_r, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_AB_ALT)
    ax.set_xticks(gx)
    ax.set_xticklabels(g_names, fontsize=8.0)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Autonomia Neural (%)")
    ax.set_title("(C) Autonomia Progressiva da Blueprint Head (Opção 2 — Self-Fading)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # Panel D: Gen 11 -> Gen 12 DDP Training Metrics
    ax = axes[1, 1]
    h11 = _load_json(DATA_DIR / "v55_gen11_12/v55_gen11_train_metrics.json")
    h12 = _load_json(DATA_DIR / "v55_gen11_12/v55_gen12_train_metrics.json")
    ep_x = np.arange(1, 13)
    pair_acc = [r["val_pair"]["pair_rank_acc"] * 100 for r in h11] + [r["val_pair"]["pair_rank_acc"] * 100 for r in h12]
    sib_acc = [r["val_pair"]["pair_sibling_rank_acc"] * 100 for r in h11] + [r["val_pair"]["pair_sibling_rank_acc"] * 100 for r in h12]
    bp0_dice = [r["val_selfplay"]["bp0_dice"] * 100 for r in h11] + [r["val_selfplay"]["bp0_dice"] * 100 for r in h12]
    val_mae = [r["val_selfplay"]["value_mae"] for r in h11] + [r["val_selfplay"]["value_mae"] for r in h12]

    ax.axvline(6.5, color="#64748B", ls="--", lw=1.0)
    ax.text(3.5, 99.8, "Treino DDP Gen 11 (best = Ep 5)", ha="center", va="top", fontsize=7.1, color="#475569")
    ax.text(9.5, 99.8, "Treino DDP Gen 12 (best = Ep 1)", ha="center", va="top", fontsize=7.1, color="#1E40AF", fontweight="bold")
    ax.plot(ep_x, sib_acc, "-o", color=C_AB_PRIM, lw=1.9, ms=4.5, label="Acurácia Irmãos (Sibling %)")
    ax.plot(ep_x, pair_acc, "--s", color=C_GEN11, lw=1.5, ms=4.0, label="Acurácia Par-a-Par (ValPair %)")
    ax.plot(ep_x, bp0_dice, "-^", color=C_AB_ALT, lw=1.8, ms=4.5, label="Blueprint Passo-0 (SP_BP0 Dice ×100)")
    ax.annotate("93,3%", xy=(7, sib_acc[6]), xytext=(7.2, 95.3), fontsize=7.1, fontweight="bold", color=C_AB_PRIM)
    ax.annotate("84,7", xy=(7, bp0_dice[6]), xytext=(7.4, 86.2), fontsize=7.1, fontweight="bold", color=C_AB_ALT)
    ax.set_xticks(ep_x)
    ax.set_xticklabels([f"G11\nE{i}" for i in range(1, 7)] + [f"G12\nE{i}" for i in range(1, 7)], fontsize=6.8)
    ax.set_ylim(64, 102)
    ax.set_ylabel("Acurácia / Dice (%)")
    ax.grid(True, axis="y")

    ax2d = ax.twinx()
    ax2d.spines["top"].set_visible(False)
    ax2d.spines["right"].set_color(C_GEN10)
    ax2d.plot(ep_x, val_mae, ":D", color=C_GEN10, lw=1.6, ms=4.2, label="ValSP Value MAE")
    ax2d.set_ylabel("Value MAE (Validação)", color=C_GEN10)
    ax2d.set_ylim(0.0, 0.12)
    ax2d.tick_params(axis="y", colors=C_GEN10)
    ax.set_title("(D) Convergência DDP: Ranqueamento Par-a-Par, BP Passo-0 e MAE")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2d.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6)

    out = FIG_DIR / "v55_fig1_lineage_progression.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 2: SCENARIO HEAD-TO-HEAD BARS + GAP-VS-HOLLOWNESS DIAGNOSTIC
# =============================================================================
def build_fig2_scenario_head2head() -> Path:
    beso = {s["scenario_id"]: s["pareto_best"] for s in _load_json(DATA_DIR / "beso3d_benchmark_results.json")["scenarios"]}
    m_g10 = _eval_map(DATA_DIR / "v54_gen9_10/eval_v54_gen10_primary_extended.json", DATA_DIR / "v54_gen9_10/eval_v54_gen10_primary_ood.json")
    m_g11 = _eval_map(DATA_DIR / "v55_gen11_12/eval_v55_gen11_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen11_ood.json")
    m_g12p = _eval_map(DATA_DIR / "v55_gen11_12/eval_v55_gen12_primary_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_primary_ood.json")
    m_g12a = _eval_map(DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_ood.json")

    fig = plt.figure(figsize=(13.8, 6.3))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.30, 1.05], wspace=0.24, left=0.148, right=0.975, top=0.88, bottom=0.11)
    fig.suptitle(
        "Comparação Cenário a Cenário (S1–S6 e G1–G4) e Diagnóstico Estrutural do Gap Residual",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.96,
    )

    # Panel A: Horizontal grouped bars
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(ALL_IDS))[::-1]
    h = 0.17
    ax.barh(y + 1.5*h, [beso[k]["total_score"] for k in ALL_IDS], height=h, color=C_BESO, label="BESO 3D Pareto (referência)")
    ax.barh(y + 0.5*h, [m_g12p[k]["final_score"] for k in ALL_IDS], height=h, color=C_AB_PRIM, label="Gen 12 Primary (last.pt) — 4/10 vitórias")
    ax.barh(y - 0.5*h, [m_g12a[k]["final_score"] for k in ALL_IDS], height=h, color=C_AB_ALT, label="Gen 12 Alt (best.pt) — 3/10 vitórias")
    ax.barh(y - 1.5*h, [m_g10[k]["final_score"] for k in ALL_IDS], height=h, color="#CBD5E1", edgecolor="#94A3B8", lw=0.6, label="Gen 10 (v5.4 anterior)")

    ax.axhline(3.5, color="#94A3B8", ls="--", lw=0.9)
    ax.text(0.86, 3.65, "Suíte Canônica (S1–S6)", fontsize=7.2, color="#475569", ha="right")
    ax.text(0.86, 3.20, "Suíte OOD (G1–G4)", fontsize=7.2, color="#475569", ha="right")

    for idx, k in enumerate(ALL_IDS):
        b_sc = beso[k]["total_score"]
        p_sc = m_g12p[k]["final_score"]
        a_sc = m_g12a[k]["final_score"]
        best_sc = max(p_sc, a_sc)
        if best_sc > b_sc:
            tag = "WIN" if p_sc > b_sc else "WIN (best)"
            ax.text(best_sc + 0.012, y[idx] + (0.5*h if p_sc >= a_sc else -0.5*h),
                    f"{tag} {best_sc - b_sc:+.3f}", va="center", ha="left",
                    fontsize=7.0, fontweight="bold", color=C_WIN)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{SHORT_LABELS[k]} — {SCENARIO_META[k][0].split(': ')[1].split(' (')[0]}" for k in ALL_IDS], fontsize=7.6)
    ax.set_xlim(0.0, 0.96)
    ax.set_xlabel("Recompensa Final (Score em Inferência Pura)")
    ax.set_title("(A) Evolução por Cenário: Gen 10 → Gen 12 vs. BESO 3D Pareto")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.0)

    # Panel B: Gap vs Hollowness scatter (showing exact structural mechanism!)
    ax2 = fig.add_subplot(gs[1])
    ax2.axhline(0.0, color=C_BESO, ls="--", lw=1.2)
    ax2.axhspan(0.0, 0.125, color="#ECFDF5", alpha=0.65, zorder=0)
    ax2.axvspan(0.0, 15.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax2.text(1.5, 0.112, "Zona crítica:\nbanzo único / meia-ponte\n(Hol < 15%)", fontsize=6.9, color="#991B1B", va="top")
    ax2.text(35.0, 0.114, "ZONA DE VITÓRIA (supera BESO 3D Pareto)", fontsize=7.2, fontweight="bold", color=C_WIN, ha="center", va="top")

    # Non-overlapping explicit label placements with leader lines where dense
    label_specs = {
        "S1": (57.5,  0.018, "center"),
        "S2": ( 6.5, -0.105, "left"),
        "S3": (15.5, -0.165, "left"),
        "S4": (55.0, -0.025, "center"),
        "S5": (24.5, -0.112, "left"),
        "S6": (41.0, -0.026, "center"),
        "G1": (31.5,  0.048, "center"),
        "G2": ( 4.8, -0.298, "left"),
        "G3": (43.0,  0.072, "center"),
        "G4": (50.5, -0.088, "left"),
    }
    for k in ALL_IDS:
        e_p, e_a = m_g12p[k], m_g12a[k]
        use_alt = (k == "G1_dual_pad_angled")
        e = e_a if use_alt else e_p
        hol = 100.0 * e["geometry"]["hollow_ratio_xy"]
        delta = e["final_score"] - beso[k]["total_score"]
        isl = e["geometry"]["n_islands"]
        col = C_WIN if delta > 0 else (C_RISK if hol < 15.0 else C_GEN10)
        marker = "o" if isl == 1 else "X"
        ax2.scatter([hol], [delta], s=82, c=col, marker=marker, edgecolors="#0F172A", linewidths=0.75, zorder=5)
        lbl = f"{SHORT_LABELS[k]}" + ("*" if use_alt else "")
        tx, ty, ha_a = label_specs[SHORT_LABELS[k]]
        ax2.annotate(
            f"{lbl} ({delta:+.3f})",
            xy=(hol, delta),
            xytext=(tx, ty),
            ha=ha_a,
            va="center",
            fontsize=7.1,
            fontweight="bold",
            color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=1, shrinkB=4),
        )

    # Show dashed arrow for G1 jump from last.pt (1 pad, Hol=2.6%, -0.181) -> best.pt (2 pads, Hol=37.6%, +0.024)!
    g1_p_h = 100.0 * m_g12p["G1_dual_pad_angled"]["geometry"]["hollow_ratio_xy"]
    g1_p_d = m_g12p["G1_dual_pad_angled"]["final_score"] - beso["G1_dual_pad_angled"]["total_score"]
    g1_a_h = 100.0 * m_g12a["G1_dual_pad_angled"]["geometry"]["hollow_ratio_xy"]
    g1_a_d = m_g12a["G1_dual_pad_angled"]["final_score"] - beso["G1_dual_pad_angled"]["total_score"]
    ax2.scatter([g1_p_h], [g1_p_d], s=55, c="white", marker="X", edgecolors=C_RISK, linewidths=1.2, zorder=4)
    ax2.annotate("", xy=(g1_a_h - 1.2, g1_a_d - 0.008), xytext=(g1_p_h + 1.2, g1_p_d + 0.008),
                 arrowprops=dict(arrowstyle="->", color=C_AB_ALT, lw=1.4, ls="--"))
    ax2.text(20.0, -0.042, "G1: 1→2 apoios\n(+0,205)", fontsize=6.9, color=C_AB_ALT, fontweight="bold", ha="center", rotation=22)

    # Custom legend for markers
    leg_el = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_WIN, markeredgecolor="#0F172A", ms=7.2, label="Vence BESO (corpo único cc6=1)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GEN10, markeredgecolor="#0F172A", ms=7.2, label="Vazado cc6=1 (ajuste fino)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor=C_RISK, markeredgecolor="#0F172A", ms=7.2, label="Ilhas / 2º apoio desconectado (cc6≥2)"),
    ]
    ax2.legend(handles=leg_el, loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.8)
    ax2.set_xlim(-3, 68)
    ax2.set_ylim(-0.34, 0.125)
    ax2.set_xlabel("Vacuidade XY Final — Hollowness (%)")
    ax2.set_ylabel("ΔScore = AlphaBuild Gen 12 − BESO 3D Pareto")
    ax2.set_title("(B) Causalidade: Vacuidade × Ilhas × Margem vs. BESO", fontsize=9.4)
    ax2.grid(True)

    out = FIG_DIR / "v55_fig2_scenario_head2head_and_gap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 3: 2x5 COMPLETE BESO 3D PARETO C(V) CURVES FOR ALL 10 SCENARIOS
# =============================================================================
def build_fig3_pareto_cv_curves() -> Path:
    beso_list = _load_json(DATA_DIR / "beso3d_benchmark_results.json")["scenarios"]
    m_g10 = _eval_map(DATA_DIR / "v54_gen9_10/eval_v54_gen10_primary_extended.json", DATA_DIR / "v54_gen9_10/eval_v54_gen10_primary_ood.json")
    m_g11 = _eval_map(DATA_DIR / "v55_gen11_12/eval_v55_gen11_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen11_ood.json")
    m_g12p = _eval_map(DATA_DIR / "v55_gen11_12/eval_v55_gen12_primary_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_primary_ood.json")
    m_g12a = _eval_map(DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_ood.json")

    fig, axes = plt.subplots(2, 5, figsize=(15.0, 6.4))
    fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.05, right=0.985, top=0.86, bottom=0.10)
    fig.suptitle(
        "Curvas Completas de Pareto C(V) do BESO 3D vs. Trajetória Gen 10 → Gen 12 (Regime Ultra-Leve e Iso-Volume)",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.96,
    )

    for idx, sc in enumerate(beso_list):
        ax = axes[idx // 5, idx % 5]
        sid = sc["scenario_id"]
        pb = sc["pareto_best"]
        hist = [pt for pt in sc["history"] if pt.get("is_connected") and pt.get("compliance") is not None and pt["vol_frac"] <= 0.34]
        hist_sorted = sorted(hist, key=lambda p: p["vol_frac"], reverse=True)
        vs = [100.0 * p["vol_frac"] for p in hist_sorted]
        cs = [p["compliance"] for p in hist_sorted]

        ax.plot(vs, cs, "-", color=C_BESO_LINE, lw=1.6, alpha=0.85, label="Curva BESO 3D C(V)", zorder=2)
        if vs:
            # Mark BESO lowest surviving connected point (collapse boundary)
            ax.scatter([vs[-1]], [cs[-1]], color=C_RISK, marker="x", s=42, lw=1.6, zorder=4, label="Limite colapso BESO")
        ax.scatter([100.0 * pb["volume_fraction"]], [pb["compliance"]], color=C_BESO, marker="D", s=46, zorder=5, label="BESO 3D Pareto")

        # Plot Gen 10, Gen 11, Gen 12 Primary, Gen 12 Alt
        for m_d, col, mk, sz, lbl in [
            (m_g10, C_GEN10, "s", 26, "Gen 10 (v5.4)"),
            (m_g11, C_GEN11, "^", 30, "Gen 11 (v5.5)"),
            (m_g12p, C_AB_PRIM, "o", 52, "Gen 12 Primary (last)"),
            (m_g12a, C_AB_ALT, "*", 72, "Gen 12 Alt (best)"),
        ]:
            e = m_d[sid]
            if e.get("final_compliance") is not None:
                ax.scatter([100.0 * e["final_volume"]], [e["final_compliance"]],
                           color=col, marker=mk, s=sz, edgecolors="white", linewidths=0.45, zorder=6, label=lbl)

        # Highlight winning scenarios with subtle green border & badge
        best_ab = max(m_g12p[sid]["final_score"], m_g12a[sid]["final_score"])
        is_win = best_ab > pb["total_score"]
        if is_win:
            ax.set_facecolor("#F0FDF4")
            for sp in ("bottom", "left"):
                ax.spines[sp].set_color(C_WIN)
                ax.spines[sp].set_linewidth(1.2)
            ax.text(0.96, 0.94, "WIN", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.2, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=C_WIN, edgecolor="none"))

        ax.set_yscale("log")
        # Keep clean y-limits so spikes to 250k don't squash the lower range
        c_refs = [pb["compliance"], m_g12p[sid]["final_compliance"], m_g12a[sid]["final_compliance"]]
        c_lo = max(25.0, min(c_refs) * 0.55)
        c_hi = max(max(c_refs) * 3.8, pb["compliance"] * 6.0)
        c_hi = min(c_hi, 15000.0)
        ax.set_ylim(c_lo, c_hi)
        ax.set_xlim(5.0, 22.0)
        ax.set_title(f"{SHORT_LABELS[sid]}: {SCENARIO_META[sid][0].split(': ')[1].split(' (')[0]}", fontsize=8.4)
        if idx // 5 == 1:
            ax.set_xlabel("Volume V (%)", fontsize=7.8)
        if idx % 5 == 0:
            ax.set_ylabel("Compliance C (escala log)", fontsize=7.8)
        ax.grid(True, which="major", alpha=0.7)

    # Single shared legend at top
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               ncol=7, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)

    out = FIG_DIR / "v55_fig3_pareto_cv_curves.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# PAIRED 3-VIEW HELPER (Top = AlphaBuild Gen 12, Bottom = BESO 3D Pareto)
# =============================================================================
def _build_paired_3view_grid(
    items: List[Tuple[str, Path, Dict[str, Any], str]],
    beso_npz: Any,
    beso_map: Dict[str, Dict[str, Any]],
    suptitle: str,
    subtitle: str,
    out_path: Path,
) -> Path:
    n = len(items)
    # 5 items -> 5 stacked wide rows? Better: 2-column grid for 4 items, or 5 clean single-column stacked pairs?
    # Wait: for 5 items on A4 portrait, 5 stacked pairs (each pair = 2 rows: Top=AlphaBuild, Bottom=BESO)
    # with width=11.5 in and height=14.6 in makes EVERY single 3-view HUGE, ultra-crisp, and super readable!
    fig = plt.figure(figsize=(11.6, 2.95 * n + 1.25))
    outer = gridspec.GridSpec(
        n, 1, hspace=0.46, left=0.04, right=0.985, top=0.892, bottom=0.035
    )
    fig.suptitle(suptitle, fontsize=12.0, fontweight="bold", color="#0F172A", y=0.976)
    fig.text(0.5, 0.948, subtitle, ha="center", va="top", fontsize=8.5, color="#475569")

    for idx, (sid, db_path, ep_dict, ckpt_tag) in enumerate(items):
        pair_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[idx], hspace=0.52)
        title_base, bc_kind, load_vec, keepout = SCENARIO_META[sid]
        ab_dens = _load_final_density(db_path, sid)
        beso_dens = beso_npz[f"{sid}__pareto"].astype(np.float32)
        b = beso_map[sid]
        cc6_ab, cb3_ab = _cc6_and_cb3d(ab_dens)
        cc6_b, cb3_b = _cc6_and_cb3d(beso_dens)

        d_sc = ep_dict["final_score"] - b["total_score"]
        verdict = f"VENCE BESO ({d_sc:+.4f})" if d_sc > 0 else f"Δ vs BESO = {d_sc:+.4f}"
        ab_title = f"AlphaBuild Gen 12 ({ckpt_tag}) — {title_base}   [{verdict}]"
        ab_sub = (
            f"Score={ep_dict['final_score']:+.4f} | C={ep_dict['final_compliance']:.1f} | "
            f"V={100*ep_dict['final_volume']:.2f}% | Hol={100*ep_dict['geometry']['hollow_ratio_xy']:.1f}% | "
            f"Iy={ep_dict['geometry']['inertia_y_norm']:.3f} | cc6={cc6_ab} | cb3D={cb3_ab}"
        )
        b_title = f"BESO 3D Pareto (referência) — {SHORT_LABELS[sid]}"
        b_sub = (
            f"Score={b['total_score']:+.4f} | C={b['compliance']:.1f} | "
            f"V={100*b['volume_fraction']:.2f}% | Hol={100*b['geometry']['hollow_ratio_xy']:.1f}% | "
            f"Iy={b['geometry']['inertia_y_norm']:.3f} | cc6={cc6_b} | cb3D={cb3_b}"
        )

        draw_structure_3view(
            fig, pair_gs[0], ab_dens, bc_kind, load_vec, ab_title, ab_sub,
            keepout=keepout, show_axis_labels=False, show_section_headers=True,
            cmap_name="Blues", title_color=(C_WIN if d_sc > 0 else C_AB_PRIM),
        )
        draw_structure_3view(
            fig, pair_gs[1], beso_dens, bc_kind, load_vec, b_title, b_sub,
            keepout=keepout, show_axis_labels=(idx == n - 1), show_section_headers=False,
            cmap_name="Greys", title_color="#334155",
        )

    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def build_fig4_and_fig7_3views() -> Tuple[Path, Path]:
    beso_npz = np.load(DATA_DIR / "beso3d_geometries.npz")
    beso_map = {s["scenario_id"]: s["pareto_best"] for s in _load_json(DATA_DIR / "beso3d_benchmark_results.json")["scenarios"]}
    m_g12p = _eval_map(DATA_DIR / "v55_gen11_12/eval_v55_gen12_primary_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_primary_ood.json")
    m_g12a = _eval_map(DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_extended.json", DATA_DIR / "v55_gen11_12/eval_v55_gen12_alt_ood.json")

    winners = [
        ("S1_cantilever_long_center", OUT_STAGE / "eval_v55_gen12_primary_ext.db", m_g12p["S1_cantilever_long_center"], "last.pt"),
        ("S4_rail_xy_center",         OUT_STAGE / "eval_v55_gen12_primary_ext.db", m_g12p["S4_rail_xy_center"],         "last.pt"),
        ("S6_short_deep_clamp",       OUT_STAGE / "eval_v55_gen12_primary_ext.db", m_g12p["S6_short_deep_clamp"],       "last.pt"),
        ("G1_dual_pad_angled",        OUT_STAGE / "eval_v55_gen12_alt_ood.db",     m_g12a["G1_dual_pad_angled"],        "best.pt"),
        ("G3_keepout_window",         OUT_STAGE / "eval_v55_gen12_primary_ood.db", m_g12p["G3_keepout_window"],         "last.pt"),
    ]
    gaps = [
        ("S2_cantilever_tip_bottom",  OUT_STAGE / "eval_v55_gen12_primary_ext.db", m_g12p["S2_cantilever_tip_bottom"],  "last.pt"),
        ("S3_cantilever_midspan_top", OUT_STAGE / "eval_v55_gen12_primary_ext.db", m_g12p["S3_cantilever_midspan_top"], "last.pt"),
        ("S5_rail_xy_3d_eccentric",   OUT_STAGE / "eval_v55_gen12_primary_ext.db", m_g12p["S5_rail_xy_3d_eccentric"],   "last.pt"),
        ("G2_bridge_mbb",             OUT_STAGE / "eval_v55_gen12_primary_ood.db", m_g12p["G2_bridge_mbb"],             "last.pt"),
        ("G4_thick_3d_48x24x12",      OUT_STAGE / "eval_v55_gen12_primary_ood.db", m_g12p["G4_thick_3d_48x24x12"],      "last.pt"),
    ]

    p4 = _build_paired_3view_grid(
        winners, beso_npz, beso_map,
        "Anatomia Ortográfica 3-Vistas dos 5 Designs Vencedores da Gen 12 vs. BESO 3D Pareto",
        "Em cima (azul): AlphaBuild Gen 12 (100% BESO-Free, cc6=1, cb3D=0)  |  Embaixo (cinza): BESO 3D Pareto  |  Vistas: XY, YZ (−X) e Corte A–A' (−X)",
        FIG_DIR / "v55_fig4_winners_3view_anatomy.png",
    )
    p7 = _build_paired_3view_grid(
        gaps, beso_npz, beso_map,
        "Diagnóstico Ortográfico 3-Vistas dos 5 Cenários de Gap Residual (Gen 12 vs. BESO 3D Pareto)",
        "Em cima (azul): AlphaBuild Gen 12 (last.pt)  |  Embaixo (cinza): BESO 3D Pareto  |  Evidência visual direta de S2/S3 (banzo único) e G2 (meia-ponte)",
        FIG_DIR / "v55_fig7_gap_scenarios_3view_diagnosis.png",
    )
    return p4, p7


# =============================================================================
# FIG 5: STEP-BY-STEP CONSTRUCTION TRAJECTORIES OF ALL 5 WINNING DESIGNS
# =============================================================================
def build_fig5_winners_trajectories() -> Path:
    beso_map = {s["scenario_id"]: s["pareto_best"] for s in _load_json(DATA_DIR / "beso3d_benchmark_results.json")["scenarios"]}
    winners = [
        ("S1_cantilever_long_center", OUT_STAGE / "eval_v55_gen12_primary_ext.db", "S1 (last.pt)"),
        ("S4_rail_xy_center",         OUT_STAGE / "eval_v55_gen12_primary_ext.db", "S4 (last.pt)"),
        ("S6_short_deep_clamp",       OUT_STAGE / "eval_v55_gen12_primary_ext.db", "S6 (last.pt)"),
        ("G1_dual_pad_angled",        OUT_STAGE / "eval_v55_gen12_alt_ood.db",     "G1 (best.pt)"),
        ("G3_keepout_window",         OUT_STAGE / "eval_v55_gen12_primary_ood.db", "G3 (last.pt)"),
    ]

    fig, axes = plt.subplots(3, 5, figsize=(15.0, 7.8))
    fig.subplots_adjust(hspace=0.35, wspace=0.28, left=0.055, right=0.985, top=0.845, bottom=0.08)
    fig.suptitle(
        "Dinâmica Passo a Passo da Construção dos 5 Designs Vencedores (Fase 1 Crescimento → Fase 2 Refinamento)",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.965,
    )

    for col, (sid, db_path, short_t) in enumerate(winners):
        traj = _load_step_trajectory(db_path, sid)
        b = beso_map[sid]
        steps = [t["step"] for t in traj]
        vols = [t["V"] for t in traj]
        hols = [t["Hol"] for t in traj]
        p2_steps = [t["step"] for t in traj if t["phase"] == "REFINEMENT" and t["C"] is not None]
        p2_cs = [t["C"] for t in traj if t["phase"] == "REFINEMENT" and t["C"] is not None]
        p2_rs = [t["R"] for t in traj if t["phase"] == "REFINEMENT" and t["R"] is not None]
        t_conn = p2_steps[0] if p2_steps else 0

        # Row 0: Volume & Hollowness
        ax0 = axes[0, col]
        ax0.axvspan(0, t_conn, color="#EFF6FF", alpha=0.85, zorder=0)
        ax0.axvline(t_conn, color="#475569", ls="--", lw=0.9)
        ax0.plot(steps, vols, "-", color=C_GEN10, lw=1.8, label="Volume V (%)")
        ax0.axhline(100.0 * b["volume_fraction"], color=C_GEN10, ls=":", lw=1.0, label="BESO V")
        ax0.set_ylim(0, 19.0)
        ax0.set_title(f"{short_t}  (P1={t_conn}, Total={steps[-1]})", fontsize=8.6, color=C_WIN)
        ax0.grid(True, axis="y")
        if col == 0:
            ax0.set_ylabel("Volume V (%)", color=C_GEN10)

        ax0r = ax0.twinx()
        ax0r.spines["top"].set_visible(False)
        ax0r.spines["right"].set_color(C_AB_PRIM)
        ax0r.plot(steps, hols, "-", color=C_AB_PRIM, lw=1.7, alpha=0.9, label="Vacuidade (%)")
        ax0r.set_ylim(0, 82)
        ax0r.tick_params(axis="y", colors=C_AB_PRIM, labelsize=7.2)
        if col == 4:
            ax0r.set_ylabel("Vacuidade Hol (%)", color=C_AB_PRIM)

        # Row 1: Compliance C(t) (log scale)
        ax1 = axes[1, col]
        ax1.axvspan(0, t_conn, color="#EFF6FF", alpha=0.85, zorder=0)
        ax1.axvline(t_conn, color="#475569", ls="--", lw=0.9)
        ax1.plot(p2_steps, p2_cs, "-", color="#0F172A", lw=1.8, label="Compliance C(t)")
        ax1.axhline(b["compliance"], color=C_RISK, ls="--", lw=1.1, label="BESO Pareto C")
        ax1.set_yscale("log")
        ax1.set_xlim(0, max(steps) + 2)
        ax1.set_ylim(max(50.0, min(min(p2_cs), b["compliance"]) * 0.55), max(max(p2_cs) * 1.8, 5000.0))
        ax1.grid(True, axis="y")
        ax1.text(t_conn + 1.5, ax1.get_ylim()[1] * 0.52, f"C₀={p2_cs[0]:.0f}\n→ Cf={p2_cs[-1]:.0f}",
                 fontsize=6.8, color="#0F172A", va="top")
        if col == 0:
            ax1.set_ylabel("Compliance C (log)")

        # Row 2: FEM Reward R(t) vs BESO Pareto
        ax2 = axes[2, col]
        ax2.axvspan(0, t_conn, color="#EFF6FF", alpha=0.85, zorder=0)
        ax2.axvline(t_conn, color="#475569", ls="--", lw=0.9)
        ax2.plot(p2_steps, p2_rs, "-", color=C_WIN, lw=2.0, label="Recompensa FEM R(t)")
        ax2.axhline(b["total_score"], color=C_BESO, ls="--", lw=1.2, label="BESO 3D Pareto")
        ax2.scatter([p2_steps[-1]], [p2_rs[-1]], color=C_WIN, s=34, zorder=5)
        ax2.set_xlim(0, max(steps) + 2)
        ax2.set_ylim(min(-0.25, min(p2_rs) - 0.08), max(0.88, max(p2_rs) + 0.08))
        ax2.set_xlabel("Passo do Episódio (t)", fontsize=7.8)
        ax2.grid(True, axis="y")
        if col == 0:
            ax2.set_ylabel("Recompensa R(t)")

    # Compact legend banner
    leg = [
        patches.Patch(facecolor="#EFF6FF", edgecolor="#CBD5E1", label="Fase 1 (Crescimento sem MEF)"),
        plt.Line2D([0], [0], color=C_AB_PRIM, lw=1.8, label="Vacuidade XY — Hol(t)"),
        plt.Line2D([0], [0], color=C_GEN10, lw=1.8, label="Volume V(t)"),
        plt.Line2D([0], [0], color="#0F172A", lw=1.8, label="Compliance C(t)"),
        plt.Line2D([0], [0], color=C_WIN, lw=2.0, label="Recompensa R(t)"),
        plt.Line2D([0], [0], color=C_BESO, ls="--", lw=1.2, label="Referência BESO 3D Pareto"),
    ]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               ncol=6, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)

    out = FIG_DIR / "v55_fig5_winners_phase_trajectories.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 6: VISUAL CONSTRUCTION FILMSTRIP FOR FLAGSHIP WINNERS (S1, S6, G3)
# =============================================================================
def build_fig6_winning_filmstrip() -> Path:
    beso_npz = np.load(DATA_DIR / "beso3d_geometries.npz")
    beso_map = {s["scenario_id"]: s["pareto_best"] for s in _load_json(DATA_DIR / "beso3d_benchmark_results.json")["scenarios"]}
    specs = [
        ("S1_cantilever_long_center", OUT_STAGE / "eval_v55_gen12_primary_ext.db", "S1 — Recorde ultra-leve (+0,6102 | V=7,21%)"),
        ("S6_short_deep_clamp",       OUT_STAGE / "eval_v55_gen12_primary_ext.db", "S6 — Vitória tripla (+0,8234 | C=121,4 | V=7,89%)"),
        ("G3_keepout_window",         OUT_STAGE / "eval_v55_gen12_primary_ood.db", "G3 — Desvio de janela proibida (+0,5194 | +0,066 vs BESO)"),
    ]

    fig, axes = plt.subplots(3, 6, figsize=(15.0, 6.7))
    fig.subplots_adjust(hspace=0.46, wspace=0.10, left=0.03, right=0.985, top=0.825, bottom=0.04)
    fig.suptitle(
        "Sequência Visual de Construção dos 3 Designs Emblemáticos (Projeção XY: Passo 0 → Refinamento → Final vs. BESO)",
        fontsize=11.6, fontweight="bold", color="#0F172A", y=0.968,
    )

    col_headers = ["25% Fase 1", "75% Fase 1", "Conexão (P1→P2)", "Meio Fase 2", "Final AlphaBuild", "BESO 3D Pareto"]
    cmap_b = plt.get_cmap("Blues").copy(); cmap_b.set_bad(color="#F8FAFC")
    cmap_g = plt.get_cmap("Greys").copy(); cmap_g.set_bad(color="#F8FAFC")

    for r_i, (sid, db_path, row_lbl) in enumerate(specs):
        traj = _load_step_trajectory(db_path, sid)
        _, bc_kind, load_vec, keepout = SCENARIO_META[sid]
        lx, ly = load_vec[0], load_vec[1]
        p2_idxs = [i for i, t in enumerate(traj) if t["phase"] == "REFINEMENT"]
        i_conn = p2_idxs[0] if p2_idxs else len(traj) // 2
        picks = [
            max(1, int(round(0.28 * i_conn))),
            max(2, int(round(0.75 * i_conn))),
            i_conn,
            min(len(traj) - 2, (i_conn + len(traj) - 1) // 2),
            len(traj) - 1,
        ]
        beso_d = beso_npz[f"{sid}__pareto"].astype(np.float32)
        b_info = beso_map[sid]

        for c_i in range(6):
            ax = axes[r_i, c_i]
            if c_i < 5:
                t = traj[picks[c_i]]
                dens = t["density"]
                cmap = cmap_b
                if t["C"] is not None:
                    sub = f"t={t['step']} | V={t['V']:.1f}% | C={t['C']:.0f}"
                else:
                    sub = f"t={t['step']} | V={t['V']:.1f}% | Hol={t['Hol']:.0f}%"
                ec = C_WIN if c_i == 4 else "#CBD5E1"
                lw_b = 1.4 if c_i == 4 else 0.75
            else:
                dens = beso_d
                cmap = cmap_g
                sub = f"V={100*b_info['volume_fraction']:.1f}% | C={b_info['compliance']:.0f}"
                ec = "#475569"
                lw_b = 1.1

            nx, ny, _ = dens.shape
            xy_m = np.ma.masked_where(dens.sum(axis=2).T <= 0.0, dens.mean(axis=2).T)
            ax.imshow(xy_m, origin="lower", cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
            ax.add_patch(patches.Rectangle((-0.4, -0.4), 1.3, ny - 0.2, facecolor="#1E293B", edgecolor="none"))
            if keepout is not None:
                x0, x1, y0, y1 = keepout
                ax.add_patch(patches.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                                               facecolor="#FEE2E2", edgecolor=C_RISK, hatch="////", lw=0.7, alpha=0.82))
            ax.scatter([lx], [ly], color=C_RISK, s=16, zorder=6)
            ax.set_xlim(-1.0, nx - 0.5)
            ax.set_ylim(-0.5, ny - 0.5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ("top", "right", "bottom", "left"):
                ax.spines[sp].set_visible(True)
                ax.spines[sp].set_color(ec)
                ax.spines[sp].set_linewidth(lw_b)
            if r_i == 0:
                ax.set_title(f"{col_headers[c_i]}\n{sub}", fontsize=7.6, color=(C_WIN if c_i == 4 else "#0F172A"))
            else:
                ax.set_title(sub, fontsize=7.3, color=(C_WIN if c_i == 4 else "#334155"))
            if c_i == 0:
                ax.text(0.0, 1.24 if r_i == 0 else 1.16, row_lbl, transform=ax.transAxes,
                        fontsize=8.3, fontweight="bold", color="#0F172A", ha="left", va="bottom")

    out = FIG_DIR / "v55_fig6_winning_filmstrip_s1_s6_g3.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIG 8: SELF-PLAY COLLECTION TELEMETRY + STEP-0 NEURAL BP READINESS HEATMAP
# =============================================================================
def build_fig8_collection_and_neural_bp() -> Path:
    aud11 = _load_json(DATA_DIR / "v55_gen11_12/gen11_collection_audit.json")
    aud12 = _load_json(DATA_DIR / "v55_gen11_12/gen12_collection_audit.json")
    bp10 = _load_json(DATA_DIR / "v54_gen9_10/gen10_post_neural_bp_diagnostic.json")["best"]
    bp11 = _load_json(DATA_DIR / "v55_gen11_12/gen11_post_neural_bp_diagnostic.json")["best"]
    bp12 = _load_json(DATA_DIR / "v55_gen11_12/gen12_post_neural_bp_diagnostic.json")["best"]

    fig = plt.figure(figsize=(13.2, 5.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28, left=0.06, right=0.97, top=0.86, bottom=0.12)
    fig.suptitle(
        "Telemetria de Coleta em Autojogo (60 Episódios v5.5) e Evolução do Blueprint Neural Passo-0",
        fontsize=11.6, fontweight="bold", color="#0F172A", y=0.955,
    )

    # Panel A: 60 collected episodes (Volume vs Final Score, colored by BP Source & Gen)
    ax = fig.add_subplot(gs[0])
    all_eps = [(11, e) for e in aud11["episodes"]] + [(12, e) for e in aud12["episodes"]]
    conn_eps = [(g, e) for g, e in all_eps if e.get("connected_final")]
    for gen, col, mk, sz, lbl_pref in [(11, C_GEN11, "o", 42, "Gen 11"), (12, C_AB_PRIM, "s", 52, "Gen 12")]:
        neu = [e for g, e in conn_eps if g == gen and e.get("bp_p1_source_used") == "neural"]
        phy = [e for g, e in conn_eps if g == gen and e.get("bp_p1_source_used") != "neural"]
        if neu:
            ax.scatter([100*e["final_volume"] for e in neu], [e["final_score"] for e in neu],
                       color=col, marker=mk, s=sz+16, edgecolors="#0F172A", lw=0.8, zorder=5,
                       label=f"{lbl_pref} — BP Neural (n={len(neu)})")
        if phy:
            ax.scatter([100*e["final_volume"] for e in phy], [e["final_score"] for e in phy],
                       color="white", marker=mk, s=sz, edgecolors=col, lw=1.35, zorder=4,
                       label=f"{lbl_pref} — BP Físico (n={len(phy)})")

    ax.axhline(0.6235, color=C_BESO, ls="--", lw=1.2, label="BESO 3D Pareto S1–S6 (+0,6235)")
    ax.axvline(11.03, color="#64748B", ls=":", lw=1.0)
    ax.axvspan(6.4, 11.4, ymin=(0.6235 - 0.14) / (0.94 - 0.14), ymax=0.97, color="#ECFDF5", alpha=0.55, zorder=0)
    ax.text(6.6, 0.922, "Região-alvo elite (V ≤ 11%, Score > +0,62)", fontsize=7.2, color=C_WIN, fontweight="bold", va="top")

    # Summary annotation box placed cleanly in lower-right whitespace below all scatter points
    txt_box = (
        f"Gen 11 (n=36): conn=88,9% | neural=25,0%\n"
        f"  Score={aud11['final_mean_score_connected']:+.4f} | V={aud11['final_mean_volume_connected_pct']:.2f}% | Hol≥25%={100*aud11['final_hollow_ge25_rate']:.1f}%\n"
        f"Gen 12 (n=24): conn=91,7% | neural=54,2%\n"
        f"  Score={aud12['final_mean_score_connected']:+.4f} | V={aud12['final_mean_volume_connected_pct']:.2f}% | Hol≥25%={100*aud12['final_hollow_ge25_rate']:.1f}%"
    )
    ax.text(0.98, 0.03, txt_box, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.7,
            family="DejaVu Sans Mono", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD5E1", lw=0.8, alpha=0.96))

    ax.set_xlim(6.0, 19.0)
    ax.set_ylim(0.14, 0.94)
    ax.set_xlabel("Volume Final do Episódio de Autojogo V (%)")
    ax.set_ylabel("Recompensa Final do Episódio (Score)")
    ax.set_title("(A) Episódios Conectados no Autojogo (54/60): Ascensão do BP Neural")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.8)

    # Panel B: Step-0 Neural BP Readiness Heatmap across Gen 10 -> Gen 11 -> Gen 12
    ax2 = fig.add_subplot(gs[1])
    bp_gens = [bp10, bp11, bp12]
    mat_hol = np.zeros((10, 3), dtype=np.float32)
    mat_ready = np.zeros((10, 3), dtype=bool)
    for col_i, bpd in enumerate(bp_gens):
        sc_m = {r["scenario_id"]: r for r in bpd["scenarios"]}
        for row_i, sid in enumerate(ALL_IDS):
            r = sc_m[sid]
            mat_hol[row_i, col_i] = float(r["bp_hollow_pct"])
            mat_ready[row_i, col_i] = bool(r["handoff_ready"])

    im = ax2.imshow(mat_hol, cmap="YlGnBu", vmin=0.0, vmax=60.0, aspect="auto")
    for r_i in range(10):
        for c_i in range(3):
            hol_v = mat_hol[r_i, c_i]
            rdy = mat_ready[r_i, c_i]
            tc = "white" if hol_v >= 36.0 else "#0F172A"
            mark = "✓ PRONTO" if rdy else "pendente"
            ax2.text(c_i, r_i, f"{hol_v:.1f}%\n{mark}", ha="center", va="center",
                     fontsize=7.0, fontweight=("bold" if rdy else "normal"), color=tc)
            if rdy:
                ax2.add_patch(patches.Rectangle((c_i - 0.47, r_i - 0.45), 0.94, 0.90,
                                                fill=False, edgecolor=C_WIN, lw=1.4))

    ax2.axhline(5.5, color="#0F172A", lw=1.4)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Pós-Gen 10\n(2/10 prontos)", "Pós-Gen 11\n(4/10 prontos)", "Pós-Gen 12 best\n(7/10; 6/6 S1–S6)"], fontsize=8.0, fontweight="bold")
    ax2.set_yticks(np.arange(10))
    ax2.set_yticklabels([f"{SHORT_LABELS[k]}" for k in ALL_IDS], fontsize=8.2, fontweight="bold")
    ax2.set_title("(B) Maturidade do Blueprint Neural no Passo 0 (Vacuidade % e Status)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("Vacuidade XY do BP Passo-0 (%)", fontsize=7.6)

    out = FIG_DIR / "v55_fig8_selfplay_collection_and_neural_bp.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    paths = [
        build_fig1_lineage_progression(),
        build_fig2_scenario_head2head(),
        build_fig3_pareto_cv_curves(),
        *build_fig4_and_fig7_3views(),
        build_fig5_winners_trajectories(),
        build_fig6_winning_filmstrip(),
        build_fig8_collection_and_neural_bp(),
    ]
    for p in paths:
        print(f"Generated {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
