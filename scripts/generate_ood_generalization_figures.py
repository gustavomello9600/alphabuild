#!/usr/bin/env python3
"""
Generate 300-DPI publication figures for the TCC OOD Generalization & Limits
Analysis (4-way same-physics comparison: AlphaBuild vs BESO 3D Pareto vs SIMP 3D
Top-V+Halo vs Fair Equal-Budget Weak Discrete Baseline EA-HC-64 + UGH-13%).

Outputs in `docs/figures/ood_generalization/`:
  1. `fig01_ood_4way_scores_and_regimes.png`
     - Panel A: Per-scenario 4-way R_v3.3 scores across blind T1-T6 + aggregates
     - Panel B: Curriculum-distance regime curve (S1-S6 -> G1-G4 -> T1-T6 conn -> T1-T6 all)
  2. `fig02_ood_learning_gain_and_pareto.png`
     - Panel A: Quadrant map (Learning Gain R_AB - R_EAHC64 vs Gradient Gap R_AB - R_BESO) across all 16 scenarios
     - Panel B: Compliance vs Volume Pareto map on T1-T6 over exact R_v3.3 isolines for all 4 solvers
  3. `fig03_ood_4way_morphology_T1_T3_T4.png`
     - Fast AO-shaded 3D isometric morphology matrix across all 4 methods on T4, T1, T3
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.selfplay.reward import calculate_reward
from scripts.generate_v57_blind_t1_t6_figures import BLIND_META, render_blind_3d_panel

OUT_DIR = REPO_ROOT / "docs/figures/ood_generalization"

# Cohesive scientific palette (accessible, print-safe, distinct in grayscale)
C_AB = "#1D4ED8"     # Cobalt blue (AlphaBuild)
C_BESO = "#334155"   # Slate graphite (BESO 3D Pareto)
C_SIMP = "#D97706"   # Amber ochre (SIMP 3D Top-V + CG1 Halo)
C_RHC = "#B91C1C"    # Crimson (EA-HC-64 equal-budget (1+1)-ES)
C_UGH = "#94A3B8"    # Cool gray (UGH-13% 0-step geodesic hull)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})


def _pt_num(val: float, decimals: int = 3, signed: bool = True) -> str:
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(val).replace(".", ",").replace("-", "−")


def load_all_data() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    c16 = json.load(open(REPO_ROOT / "data/analysis/v57_gen16_best/compare_beso_v57_gen16_best.json"))
    bv = json.load(open(REPO_ROOT / "data/analysis/v57_blind_t1_t6/blind_t1_t6_verdict.json"))
    ob = json.load(open(REPO_ROOT / "data/analysis/ood_baselines_benchmark.json"))

    ob_map = {r["scenario_id"]: r for r in ob["scenarios"]}
    can_map: Dict[str, Dict[str, Any]] = {}
    ood_map: Dict[str, Dict[str, Any]] = {}
    blind_map: Dict[str, Dict[str, Any]] = {}

    for row in c16["per_scenario"]:
        sid = row["scenario_id"]
        o = ob_map[sid]
        rec = {
            "id": sid,
            "short": sid.split("_")[0],
            "ab_score": float(row["ab_score"]),
            "ab_comp": row["ab_compliance"],
            "ab_vol": float(row["ab_volume_pct"]),
            "ab_conn": bool(row["ab_connected"]),
            "beso_score": float(row["beso_score"]),
            "beso_comp": float(row["beso_compliance"]),
            "beso_vol": float(row["beso_volume_pct"]),
            "simp_cont": float(o["simp3d"]["continuous"]["score"]),
            "simp_bin05": float(o["simp3d"]["bin_05"]["score"]),
            "simp_topv": float(o["simp3d"]["bin_topv"]["score"]),
            "simp_topv_comp": o["simp3d"]["bin_topv"]["compliance"],
            "simp_topv_vol": o["simp3d"]["bin_topv"]["volume_pct"],
            "simp_topv_conn": bool(o["simp3d"]["bin_topv"]["connected"]),
            "ugh_score": float(o["uniform_geodesic"]["score"]),
            "ugh_comp": o["uniform_geodesic"]["compliance"],
            "ugh_vol": o["uniform_geodesic"]["volume_pct"],
            "rhc_score": float(o["ea_hc_64"]["score"]),
            "rhc_comp": o["ea_hc_64"]["compliance"],
            "rhc_vol": o["ea_hc_64"]["volume_pct"],
            "rhc_conn": bool(o["ea_hc_64"]["connected"]),
        }
        if row["suite"] == "canonical":
            can_map[sid] = rec
        else:
            ood_map[sid] = rec

    for row in bv["per_scenario"]:
        sid = row["scenario_id"]
        o = ob_map[sid]
        blind_map[sid] = {
            "id": sid,
            "short": sid.split("_")[0],
            "ab_score": float(row["ab_score"]),
            "ab_comp": row["ab_compliance"],
            "ab_vol": float(row["ab_volume_pct"]),
            "ab_conn": bool(row["ab_connected"]),
            "beso_score": float(row["beso_score"]),
            "beso_comp": float(row["beso_compliance"]),
            "beso_vol": float(row["beso_volume_pct"]),
            "simp_cont": float(o["simp3d"]["continuous"]["score"]),
            "simp_bin05": float(o["simp3d"]["bin_05"]["score"]),
            "simp_topv": float(o["simp3d"]["bin_topv"]["score"]),
            "simp_topv_comp": o["simp3d"]["bin_topv"]["compliance"],
            "simp_topv_vol": o["simp3d"]["bin_topv"]["volume_pct"],
            "simp_topv_conn": bool(o["simp3d"]["bin_topv"]["connected"]),
            "ugh_score": float(o["uniform_geodesic"]["score"]),
            "ugh_comp": o["uniform_geodesic"]["compliance"],
            "ugh_vol": o["uniform_geodesic"]["volume_pct"],
            "rhc_score": float(o["ea_hc_64"]["score"]),
            "rhc_comp": o["ea_hc_64"]["compliance"],
            "rhc_vol": o["ea_hc_64"]["volume_pct"],
            "rhc_conn": bool(o["ea_hc_64"]["connected"]),
        }
    return can_map, ood_map, blind_map


def make_fig01(can_map: Dict, ood_map: Dict, blind_map: Dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.42, 1.0]})

    # --- Panel A: T1-T6 per scenario + connected-5 + all-6 ---
    b_list = list(blind_map.values())
    conn5 = [r for r in b_list if r["ab_conn"]]

    labels = [
        "T1\nAsym. Top",
        "T2\nDual 3D",
        "T3\n2×Keepout",
        "T4\n56×28×8*",
        "T5\nMBB Asym.",
        "T6\nCorner-L",
        "Média 5\nConect.",
        "Média\nT1–T6",
    ]

    def _vals(key: str) -> List[float]:
        arr = [float(r[key]) for r in b_list]
        arr.append(float(np.mean([r[key] for r in conn5])))
        arr.append(float(np.mean([r[key] for r in b_list])))
        return arr

    v_ab = _vals("ab_score")
    v_beso = _vals("beso_score")
    v_simp = _vals("simp_topv")
    v_rhc = _vals("rhc_score")
    v_ugh = _vals("ugh_score")
    v_scont = _vals("simp_cont")

    x = np.arange(len(labels))
    w = 0.19
    ax1.bar(x - 1.5 * w, v_ab, width=w, color=C_AB, label="AlphaBuild (Gen 16 best)", edgecolor="white", linewidth=0.5, zorder=3)
    ax1.bar(x - 0.5 * w, v_beso, width=w, color=C_BESO, label="BESO 3D Pareto", edgecolor="white", linewidth=0.5, zorder=3)
    ax1.bar(x + 0.5 * w, v_simp, width=w, color=C_SIMP, label="SIMP 3D (Top-V + Halo CG1)", edgecolor="white", linewidth=0.5, zorder=3)
    ax1.bar(x + 1.5 * w, v_rhc, width=w, color=C_RHC, label="EA-HC-64 ((1+1)-ES, 64 MEFs)", edgecolor="white", linewidth=0.5, zorder=3)

    ax1.scatter(x + 1.5 * w, v_ugh, marker="_", s=55, linewidths=2.0, color="#1E293B", zorder=5, label="UGH-13% (geodésica, 0 MEFs)")
    ax1.scatter(x + 0.5 * w, v_scont, marker="D", s=20, facecolor="white", edgecolor="#92400E", linewidths=1.1, zorder=5, label="SIMP 3D contínuo (relaxado)")

    ax1.axhline(0.0, color="#334155", linewidth=0.9, zorder=2)
    ax1.axvline(5.5, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    # Clean non-overlapping callouts
    ax1.annotate("Vitória estrita (#1)\n+0,058 vs BESO\n+0,031 vs SIMP+Halo", xy=(3 - 1.5 * w, v_ab[3] + 0.015), xytext=(2.15, 0.72),
                 fontsize=7.3, fontweight="bold", color=C_AB, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_AB, lw=1.0))
    ax1.annotate("Desconectado\n(−1,00)", xy=(4 - 1.5 * w - 0.08, -0.78), xytext=(2.55, -0.62),
                 fontsize=7.4, fontweight="bold", color="#991B1B", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0))

    # Aggregate numeric callouts
    for idx in (6, 7):
        for off, val, col in [
            (-1.5 * w, v_ab[idx], C_AB),
            (-0.5 * w, v_beso[idx], C_BESO),
            (0.5 * w, v_simp[idx], "#B45309"),
            (1.5 * w, v_rhc[idx], C_RHC),
        ]:
            ax1.text(idx + off, val + 0.025, _pt_num(val, 2), ha="center", va="bottom",
                     fontsize=6.8, fontweight="bold", color=col, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.9)
    ax1.set_ylim(-1.08, 0.98)
    ax1.set_ylabel("Recompensa física $R_{\\mathrm{v3.3}}$ (binária 0–1)")
    ax1.set_title("A. Confronto justo de 4 métodos na Suíte Cega T1–T6 (mesma física MEF)")
    # Place legend cleanly in empty lower-right quadrant (under T6 / Média 5 / Média T1-T6)
    ax1.legend(loc="lower right", ncol=1, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.3)

    # --- Panel B: Regime Curve across Curriculum Distance ---
    can_l = list(can_map.values())
    ood_l = list(ood_map.values())
    regimes = [
        ("S1–S6\n(No currículo)", can_l),
        ("G1–G4\n(OOD moderado)", ood_l),
        ("T1–T4, T6\n(OOD severo\nconectado)", conn5),
        ("T1–T6\n(OOD severo\nintegral)", b_list),
    ]
    rx = np.arange(len(regimes))

    def _reg_mean(key: str) -> List[float]:
        return [float(np.mean([r[key] for r in grp])) for _, grp in regimes]

    m_ab = _reg_mean("ab_score")
    m_beso = _reg_mean("beso_score")
    m_simp = _reg_mean("simp_topv")
    m_rhc = _reg_mean("rhc_score")
    m_ugh = _reg_mean("ugh_score")

    ax2.axvspan(-0.28, 1.35, color="#EFF6FF", alpha=0.65, zorder=0)
    ax2.axvspan(1.65, 3.28, color="#FEF2F2", alpha=0.55, zorder=0)
    ax2.plot(rx, m_beso, "-s", color=C_BESO, lw=2.1, ms=6.2, label="BESO 3D Pareto (gradiente/SED)", zorder=3)
    ax2.plot(rx, m_simp, "--^", color=C_SIMP, lw=1.9, ms=5.8, label="SIMP 3D (Top-V + Halo CG1)", zorder=3)
    ax2.plot(rx, m_ab, "-o", color=C_AB, lw=2.7, ms=7.2, label="AlphaBuild (Gen 16 best)", zorder=4)
    ax2.plot(rx, m_rhc, "-v", color=C_RHC, lw=1.9, ms=5.8, label="EA-HC-64 ((1+1)-ES, 64 MEFs)", zorder=3)
    ax2.plot(rx, m_ugh, ":d", color=C_UGH, lw=1.5, ms=4.8, label="UGH-13% (geodésica, 0 MEFs)", zorder=2)

    ax2.text(0.52, 0.80, "Regime de desenvolvimento\n(alvo do TCC: AB lidera)", ha="center", va="top",
             fontsize=7.7, color="#1E3A8A", fontweight="bold")
    ax2.text(2.47, 0.80, "Fronteira OOD severa\n(motivação AlphaBuild Zero)", ha="center", va="top",
             fontsize=7.7, color="#991B1B", fontweight="bold")

    # Carefully placed non-overlapping data labels
    ab_dy = [0.036, 0.036, -0.070, 0.042]
    beso_dy = [-0.068, -0.068, -0.068, -0.068]
    simp_dy = [0.0, 0.0, 0.036, 0.036]
    rhc_dy = [0.032, 0.032, 0.032, -0.072]

    for i in range(len(rx)):
        ax2.text(rx[i], m_ab[i] + ab_dy[i], _pt_num(m_ab[i], 3), ha="center", fontsize=7.6, fontweight="bold", color=C_AB)
        ax2.text(rx[i], m_beso[i] + beso_dy[i], _pt_num(m_beso[i], 3), ha="center", fontsize=7.1, color=C_BESO)
        if i >= 2:
            ax2.text(rx[i], m_simp[i] + simp_dy[i], _pt_num(m_simp[i], 3), ha="center", fontsize=7.0, color="#B45309")
        ax2.text(rx[i] + (0.04 if i == 3 else 0.0), m_rhc[i] + rhc_dy[i], _pt_num(m_rhc[i], 3), ha="center", fontsize=7.1, color=C_RHC)

    ax2.axhline(0.0, color="#64748B", lw=0.8, ls="-")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.set_xticks(rx)
    ax2.set_xticklabels([r[0] for r in regimes], fontsize=7.9)
    ax2.set_xlim(-0.28, 3.28)
    ax2.set_ylim(-0.36, 0.86)
    ax2.set_ylabel("Recompensa média $R_{\\mathrm{v3.3}}$ por regime")
    ax2.set_title("B. Efeito da distância curricular sobre os 4 paradigmas")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.2)

    fig.tight_layout(pad=1.4)
    out = OUT_DIR / "fig01_ood_4way_scores_and_regimes.png"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig02(can_map: Dict, ood_map: Dict, blind_map: Dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel A: Quadrant Map across ALL 16 scenarios ---
    ax1.fill_between([0.0, 0.14], 0.0, 0.76, color="#EFF6FF", alpha=0.60, zorder=0)
    ax1.axhline(0.0, color="#64748B", lw=1.0, ls="--", zorder=1)
    ax1.axvline(0.0, color="#64748B", lw=1.0, ls="--", zorder=1)

    groups = [
        ("S1–S6 (No currículo)", list(can_map.values()), C_AB, "o", 62),
        ("G1–G4 (OOD moderado)", list(ood_map.values()), "#0F766E", "s", 62),
        ("T1–T6 (OOD severo cego)", list(blind_map.values()), C_RHC, "D", 66),
    ]
    label_offsets = {
        "S1": (-16, 7), "S2": (7, -3), "S3": (-20, 4), "S4": (-20, 4), "S5": (7, -11), "S6": (-21, -3),
        "G1": (7, 4), "G2": (-22, -4), "G3": (-22, -4), "G4": (7, -6),
        "T1": (-22, 4), "T2": (-22, 4), "T3": (7, 4), "T4": (7, 6), "T6": (7, -4),
    }
    t5_rec = None
    for gname, rows, col, mk, sz in groups:
        xs, ys = [], []
        for r in rows:
            if r["short"] == "T5":
                t5_rec = r
                continue
            dx = r["ab_score"] - r["beso_score"]
            dy = r["ab_score"] - r["rhc_score"]
            xs.append(dx)
            ys.append(dy)
            ox, oy = label_offsets.get(r["short"], (6, 4))
            ax1.annotate(r["short"], (dx, dy), xytext=(ox, oy), textcoords="offset points",
                         fontsize=7.8, fontweight="bold", color=col)
        ax1.scatter(xs, ys, c=col, marker=mk, s=sz, edgecolor="white", linewidth=0.7, label=gname, zorder=4)

    if t5_rec is not None:
        dx5 = t5_rec["ab_score"] - t5_rec["beso_score"]
        dy5 = t5_rec["ab_score"] - t5_rec["rhc_score"]
        ax1.text(
            0.02, 0.03,
            f"Fora de escala (desconectado): T5\nΔ vs BESO = {_pt_num(dx5, 2)} | Δ vs EA-HC-64 = {_pt_num(dy5, 2)}",
            transform=ax1.transAxes, fontsize=7.4, color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.9),
        )

    ax1.text(0.98, 0.97, "Supera BESO 3D e\nEA-HC-64 (9/16 casos)", transform=ax1.transAxes,
             ha="right", va="top", fontsize=7.6, fontweight="bold", color="#1E3A8A")
    ax1.text(0.02, 0.97, "Física aprendida > EA-HC-64,\nporém abaixo do gradiente BESO", transform=ax1.transAxes,
             ha="left", va="top", fontsize=7.5, color="#334155")
    ax1.set_xlim(-0.33, 0.13)
    ax1.set_ylim(-0.08, 0.75)
    ax1.set_xlabel("Diferença frente ao gradiente discreto ($R_{\\mathrm{AB}} - R_{\\mathrm{BESO}}$)")
    ax1.set_ylabel("Ganho líquido de aprendizado ($R_{\\mathrm{AB}} - R_{\\mathrm{EA\\text{-}HC\\text{-}64}}$)")
    ax1.set_title("A. Separação entre física aprendida e cobertura curricular (16 cenários)")
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.6)

    # --- Panel B: Compliance vs Volume Pareto map on T1-T6 over exact R_v3.3 isolines ---
    vg = np.linspace(0.055, 0.22, 160)
    cg = np.geomspace(20.0, 40000.0, 160)
    VV, CC = np.meshgrid(vg, cg)
    RR = np.zeros_like(VV)
    for i in range(VV.shape[0]):
        for j in range(VV.shape[1]):
            RR[i, j] = calculate_reward(float(CC[i, j]), float(VV[i, j]), True, 50.0)

    levels = [-0.15, 0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85]
    cs = ax2.contour(VV * 100.0, CC, RR, levels=levels, colors="#CBD5E1", linewidths=0.85, zorder=1)
    ax2.clabel(cs, inline=True, fmt="R=%.2f", fontsize=6.9, colors="#64748B")

    ab_off = {"T1": (6, -4), "T2": (6, 3), "T3": (6, -3), "T4": (-20, 4), "T6": (6, 3)}
    be_off = {"T1": (-19, -4), "T2": (5, -10), "T3": (6, -10), "T4": (-19, -9), "T5": (6, -4), "T6": (-19, 4)}
    b_list = list(blind_map.values())
    for r in b_list:
        sh = r["short"]
        if r["ab_conn"] and r["ab_comp"]:
            ax2.scatter(r["ab_vol"], r["ab_comp"], color=C_AB, marker="o", s=60, edgecolor="white", lw=0.7, zorder=5)
            ox, oy = ab_off.get(sh, (5, 3))
            ax2.annotate(sh, (r["ab_vol"], r["ab_comp"]), xytext=(ox, oy), textcoords="offset points",
                         fontsize=7.6, fontweight="bold", color=C_AB)
        if r["beso_comp"]:
            ax2.scatter(r["beso_vol"], r["beso_comp"], color=C_BESO, marker="s", s=52, edgecolor="white", lw=0.7, zorder=4)
            ox, oy = be_off.get(sh, (5, -8))
            ax2.annotate(sh, (r["beso_vol"], r["beso_comp"]), xytext=(ox, oy), textcoords="offset points",
                         fontsize=7.2, color=C_BESO)
            if r["ab_conn"] and r["ab_comp"]:
                ax2.plot([r["ab_vol"], r["beso_vol"]], [r["ab_comp"], r["beso_comp"]], color="#94A3B8", lw=0.9, ls=":", zorder=2)
        if r["simp_topv_conn"] and r["simp_topv_comp"]:
            ax2.scatter(r["simp_topv_vol"], r["simp_topv_comp"], color=C_SIMP, marker="^", s=48, edgecolor="white", lw=0.6, zorder=4)
        if r["rhc_conn"] and r["rhc_comp"]:
            ax2.scatter(r["rhc_vol"], r["rhc_comp"], color=C_RHC, marker="v", s=48, edgecolor="white", lw=0.6, zorder=4)

    handles = [
        plt.Line2D([], [], color=C_AB, marker="o", ls="None", ms=6.8, label="AlphaBuild (Gen 16 best)"),
        plt.Line2D([], [], color=C_BESO, marker="s", ls="None", ms=6.3, label="BESO 3D Pareto"),
        plt.Line2D([], [], color=C_SIMP, marker="^", ls="None", ms=6.3, label="SIMP 3D (Top-V + Halo CG1)"),
        plt.Line2D([], [], color=C_RHC, marker="v", ls="None", ms=6.3, label="EA-HC-64 ((1+1)-ES legal)"),
    ]
    ax2.set_yscale("log")
    ax2.set_xlim(6.5, 21.5)
    ax2.set_ylim(20.0, 38000.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Fração volumétrica $V$ (%)  [mais leve $\\leftarrow$]")
    ax2.set_ylabel("Conformidade elástica $C$ (escala log, $\\uparrow$ mais rígido)")
    ax2.set_title("B. Posição física $(C, V)$ na Suíte Cega T1–T6 sobre isolinhas de $R_{\\mathrm{v3.3}}$")
    ax2.grid(which="major", linestyle=":", alpha=0.45)
    ax2.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.5)

    fig.tight_layout(pad=1.4)
    out = OUT_DIR / "fig02_ood_learning_gain_and_pareto.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig03(blind_map: Dict) -> Path:
    ab_g = np.load(REPO_ROOT / "data/analysis/v57_blind_t1_t6/alphabuild_blind_t1_t6_geometries.npz")
    be_g = np.load(REPO_ROOT / "data/analysis/v57_blind_t1_t6/beso3d_blind_t1_t6_geometries.npz")
    ob_g = np.load(REPO_ROOT / "data/analysis/ood_baselines_geometries.npz")

    chosen = [
        ("T4_unseen_res_56x28x8", "T4 — Resolução\ninédita 56×28×8\n(Vitória estrita #1)"),
        ("T1_cantilever_asymmetric_top", "T1 — Balanço\nassimétrico sup.\n(Paridade em C)"),
        ("T3_double_keepout_cantilever", "T3 — Dupla\njanela proibida\n(Limite curricular)"),
    ]
    methods = [
        ("AlphaBuild (Gen 16 best)", C_AB, "ab"),
        ("BESO 3D Pareto", C_BESO, "beso"),
        ("SIMP 3D (Top-V + Halo)", C_SIMP, "simp"),
        ("EA-HC-64 ((1+1)-ES legal)", C_RHC, "rhc"),
    ]

    fig = plt.figure(figsize=(14.6, 8.6))
    gs = fig.add_gridspec(len(chosen), len(methods), left=0.12, right=0.99, top=0.90, bottom=0.02, wspace=0.03, hspace=0.22)

    for r_idx, (sid, row_label) in enumerate(chosen):
        rec = blind_map[sid]
        _, bc_kind, loads, keepouts = BLIND_META[sid]
        for c_idx, (m_label, col, m_key) in enumerate(methods):
            ax = fig.add_subplot(gs[r_idx, c_idx], projection="3d")
            if m_key == "ab":
                vol = ab_g[sid]
                sc_val, c_val, v_val = rec["ab_score"], rec["ab_comp"], rec["ab_vol"]
            elif m_key == "beso":
                vol = be_g[f"{sid}__pareto"]
                sc_val, c_val, v_val = rec["beso_score"], rec["beso_comp"], rec["beso_vol"]
            elif m_key == "simp":
                vol = ob_g[f"{sid}__simp_topv"]
                sc_val, c_val, v_val = rec["simp_topv"], rec["simp_topv_comp"], rec["simp_topv_vol"]
            else:
                vol = ob_g[f"{sid}__ea_hc_64"]
                sc_val, c_val, v_val = rec["rhc_score"], rec["rhc_comp"], rec["rhc_vol"]

            render_blind_3d_panel(ax, vol, bc_kind=bc_kind, loads=loads, base_hex=col, keepouts=keepouts)
            c_txt = f"C={c_val:.0f}" if c_val is not None else "descon."
            sub = f"R={_pt_num(sc_val, 3)} | {c_txt} | V={_pt_num(v_val, 1, signed=False)}%"
            if r_idx == 0:
                ax.set_title(f"{m_label}\n{sub}", fontsize=8.4, fontweight="bold", color=col, pad=2)
            else:
                ax.set_title(sub, fontsize=8.0, fontweight="bold", color=col, pad=1)
            if c_idx == 0:
                ax.text2D(-0.04, 0.50, row_label, transform=ax.transAxes, ha="right", va="center",
                          fontsize=8.2, fontweight="bold", color="#0F172A")

    fig.suptitle(
        "Morfologia 3D isométrica sob idêntica física MEF: AlphaBuild vs. BESO 3D Pareto vs. SIMP 3D (Top-V+Halo) vs. EA-HC-64",
        fontsize=10.8, fontweight="bold", y=0.97,
    )
    out = OUT_DIR / "fig03_ood_4way_morphology_T1_T3_T4.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    can_map, ood_map, blind_map = load_all_data()
    p1 = make_fig01(can_map, ood_map, blind_map)
    p2 = make_fig02(can_map, ood_map, blind_map)
    p3 = make_fig03(blind_map)
    print(f"Generated 300-DPI figures:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
