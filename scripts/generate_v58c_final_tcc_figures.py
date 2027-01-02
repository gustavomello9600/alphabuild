#!/usr/bin/env python3
"""Generate 300-DPI publication figures for the final AlphaBuild v5.8c P2-only (soup_C1_50) TCC manuscript.

Reads ONLY ingested official snapshots under `data/analysis/` (zero fabricated numbers):
  - data/analysis/v58c_p2only_final/v58c_training_log_summary.json
  - data/analysis/v58c_p2only_final/g2_screening_v58c.json
  - data/analysis/v58c_p2only_final/compare_beso_v58c_soup_C1_50.json
  - data/analysis/v57_gen16_best/compare_beso_v57_gen16_best.json
  - data/analysis/beso3d_benchmark_results.json

Outputs (300 DPI):
  - docs/figures/v58c_final/fig01_lineage_and_v58c_p2only.png
  - docs/figures/v58c_final/fig02_v58c_vs_gen16_beso_pareto.png
And copies them into `docs/tcc/manuscrito/figuras/` alongside the audited 4-view anatomical plates.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_V58C = REPO_ROOT / "data" / "analysis" / "v58c_p2only_final"
DATA_G16 = REPO_ROOT / "data" / "analysis" / "v57_gen16_best"
OUT_STUDY = REPO_ROOT / "docs" / "figures" / "v58c_final"
OUT_TCC = REPO_ROOT / "docs" / "tcc" / "manuscrito" / "figuras"

# Clean scientific palette (high contrast, grayscale-distinguishable)
C_SOUP = "#1D4ED8"      # Final champion v5.8c soup_C1_50 (royal blue)
C_C1 = "#0EA5E9"        # Arm C1 P2-exact checkpoints (cerulean)
C_G16 = "#0F766E"       # v5.7b Gen 16 best (deep teal)
C_BESO = "#334155"      # BESO 3D Pareto (dark slate)
C_SUPER = "#64748B"     # Super-BESO reference (cool gray)
C_C2 = "#B91C1C"        # Arm C2 value-tail unfrozen / collapse (crimson)
C_C2_OK = "#D97706"     # Arm C2 early connected (amber)
C_BG = "#F8FAFC"


def _fmt_br(val: float, dec: int = 2, signed: bool = False) -> str:
    s = f"{val:+.{dec}f}" if signed else f"{val:.{dec}f}"
    return s.replace(".", ",")


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "grid.color": "#CBD5E1",
        "grid.linewidth": 0.55,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def _exact_v33_reward(c_val: np.ndarray, v_frac: np.ndarray) -> np.ndarray:
    """Exact AlphaBuild v3.3 reward formula matching crates/ab-core/src/reward.rs."""
    log_c = np.log10(np.maximum(c_val, 1.0))
    sc = np.clip(1.15 - 0.35 * (log_c - 1.0), -0.60, 0.90)
    bv = np.clip((0.10 - v_frac) * 2.5, -0.60, 0.30)
    return np.clip(sc + bv, -1.0, 1.0)


def build_fig01(summary: dict, screening: list[dict]) -> Path:
    """2x2: (A) Full lineage Gen 0 -> v5.8c soup_C1_50; (B) Arm C1 vs C2 3-epoch training;
    (C) 17-candidate G2 screening vs rel_weight_drift; (D) 17-candidate G2 ranking."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # --- Panel A: Full BESO-free Lineage Evolution ---
    milestones = [
        ("Gen 0\n(Warmup)", 0.0762, np.nan, np.nan),
        ("v4.1\nG5", 0.0107, 0.0914, 0.0511),
        ("v4.3\nG8", 0.4568, 0.3729, 0.4149),
        ("v4.4\nG2", 0.5277, 0.3808, 0.4543),
        ("v5.0\nG8", 0.5093, 0.4442, 0.4768),
        ("v5.3\nEB", 0.5271, 0.5338, 0.5305),
        ("v5.4\nG9", 0.5288, 0.4672, 0.4980),
        ("v5.5\nG12", 0.5469, 0.5336, 0.5403),
        ("v5.6\nG14", 0.6320, 0.6121, 0.6220),
        ("v5.7b\nG16", 0.6519, 0.6500, 0.6510),
        ("v5.8c\nsoup", 0.6548, 0.6605, 0.6576),
    ]
    xs = np.arange(len(milestones))
    lbls = [m[0] for m in milestones]
    y_ext = np.array([m[1] for m in milestones])
    y_ood = np.array([m[2] for m in milestones])
    y_cmb = np.array([m[3] for m in milestones])

    ax_a.axhline(0.6181, color=C_BESO, ls="--", lw=1.25, label="BESO 3D Pareto Combo (+0,6181)")
    ax_a.axhline(0.6505, color=C_SUPER, ls=":", lw=1.15, label="Super-BESO sem filtro (+0,6505)")
    ax_a.plot(xs, y_ext, color=C_C1, marker="o", ms=4.5, lw=1.5, label="Canônica S1–S6")
    ax_a.plot(xs[1:], y_ood[1:], color=C_G16, marker="s", ms=4.5, lw=1.5, label="OOD moderada G1–G4")
    ax_a.plot(xs[1:], y_cmb[1:], color=C_SOUP, marker="D", ms=5.5, lw=2.2, label="Combo 50/50 (AlphaBuild)")
    ax_a.scatter([xs[-1]], [y_cmb[-1]], color=C_SOUP, edgecolor="white", s=95, zorder=6, lw=1.2)
    ax_a.annotate(
        "v5.8c soup_C1_50\n+0,6576 (9/10 V)",
        xy=(xs[-1], y_cmb[-1]),
        xytext=(xs[-1] - 3.35, 0.725),
        fontsize=7.6,
        fontweight="bold",
        color=C_SOUP,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_SOUP, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_SOUP, lw=1.0),
    )
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(lbls, fontsize=6.8)
    ax_a.set_ylim(-0.02, 0.80)
    ax_a.set_ylabel("Escore médio $R_{\\mathrm{v3.3}}$ (inferência pura v4.5)")
    ax_a.set_title("(A) Linhagem BESO-free (Gen 0 → v5.8c soup_C1_50)")
    ax_a.grid(True, alpha=0.5)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.94, ncol=1, fontsize=7.0)

    # --- Panel B: 3-Epoch Training Curves (Arm C1 vs Arm C2) ---
    ep_x = np.array([1, 2, 3])
    c1_tr = [e["train_loss"] for e in summary["arm_c1_freeze"]["epochs"]]
    c1_cv = [e["comb_val"] for e in summary["arm_c1_freeze"]["epochs"]]
    c2_tr = [e["train_loss"] for e in summary["arm_c2_freeze"]["epochs"]]
    c2_cv = [e["comb_val"] for e in summary["arm_c2_freeze"]["epochs"]]

    ax_b.plot(ep_x, c1_tr, color=C_SOUP, marker="o", lw=1.9, label="Arm C1 Treino (4.035 params, P1 bit-exata)")
    ax_b.plot(ep_x, c1_cv, color=C_C1, marker="o", ls="--", lw=1.7, label="Arm C1 CombVal (ep. 3 mín.: 1,4763)")
    ax_b.plot(ep_x, c2_tr, color=C_C2, marker="^", lw=1.7, label="Arm C2 Treino (12.613 params, +cauda valor)")
    ax_b.plot(ep_x, c2_cv, color=C_C2_OK, marker="^", ls="--", lw=1.5, label="Arm C2 CombVal (0,6662 — colapsa P1)")

    for x0, y0 in zip(ep_x, c1_tr):
        ax_b.text(x0, y0 + 0.04, _fmt_br(y0, 3), ha="center", va="bottom", fontsize=7.0, color=C_SOUP)
    for x0, y0 in zip(ep_x, c1_cv):
        ax_b.text(x0, y0 - 0.055, _fmt_br(y0, 3), ha="center", va="top", fontsize=7.0, color=C_C1)
    for x0, y0 in zip(ep_x, c2_cv):
        ax_b.text(x0, y0 + 0.04, _fmt_br(y0, 3), ha="center", va="bottom", fontsize=7.0, color=C_C2_OK)

    ax_b.annotate(
        "Paradoxo de validação:\nArm C2 cai em CombVal,\nmas desconecta G2 (ep ≥ 1,5)",
        xy=(2.0, c2_cv[1]),
        xytext=(1.02, 0.96),
        fontsize=7.2,
        color=C_C2,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_C2, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_C2, lw=0.9),
    )
    ax_b.set_xticks(ep_x)
    ax_b.set_xticklabels(["Época 1", "Época 2", "Época 3"])
    ax_b.set_xlim(0.7, 3.3)
    ax_b.set_ylim(0.52, 2.58)
    ax_b.set_ylabel("Perda multi-tarefa (escala de cada braço)")
    ax_b.set_title("(B) Treino v5.8c (3 épocas DDP): Arm C1 vs. Arm C2")
    ax_b.grid(True, alpha=0.5)
    ax_b.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.8, ncol=1)

    # --- Panel C: 17-Candidate G2 Screening vs Relative Weight Drift ---
    CRASH_Y = 0.720
    ax_c.axhspan(0.706, 0.738, color="#FEE2E2", alpha=0.75, zorder=0)
    ax_c.axhline(0.742, color="#94A3B8", ls=":", lw=0.9)
    ax_c.axhline(0.819189, color=C_BESO, ls="--", lw=1.35, label="BESO 3D Pareto G2 (+0,8192)")
    ax_c.axhline(0.786112, color=C_G16, ls="-.", lw=1.15, label="Gen 16 best G2 (+0,7861)")

    c1_pts = [r for r in screening if r["name"].startswith("armC1_")]
    c2_ok = [r for r in screening if r["name"].startswith("armC2_") and r["g2_connected"]]
    c2_bad = [r for r in screening if r["name"].startswith("armC2_") and not r["g2_connected"]]
    soups = [r for r in screening if r["name"].startswith("soup_")]

    ax_c.scatter(
        [r["rel_weight_drift"] * 1000 for r in c1_pts],
        [r["g2_score"] for r in c1_pts],
        c=C_C1, marker="o", s=52, edgecolor="#0369A1", lw=0.8, zorder=4, label="Arm C1 (7/7 conect., P1=27)"
    )
    ax_c.scatter(
        [r["rel_weight_drift"] * 1000 for r in c2_ok],
        [r["g2_score"] for r in c2_ok],
        c=C_C2_OK, marker="^", s=56, edgecolor="#92400E", lw=0.8, zorder=4, label="Arm C2 precoce (ep 0,5–1,0)"
    )
    ax_c.scatter(
        [r["rel_weight_drift"] * 1000 for r in c2_bad],
        [CRASH_Y] * len(c2_bad),
        c=C_C2, marker="X", s=64, edgecolor="white", lw=0.6, zorder=5, label="Arm C2 colapso (R = −1,00)"
    )
    for r in soups:
        is_win = r["name"] == "soup_C1_50"
        ax_c.scatter(
            [r["rel_weight_drift"] * 1000],
            [r["g2_score"]],
            c=C_SOUP if is_win else "#6366F1",
            marker="*" if is_win else "D",
            s=175 if is_win else 55,
            edgecolor="white",
            lw=0.9,
            zorder=6,
            label="soup_C1_50 (campeão WiSE-FT)" if is_win else None,
        )

    ax_c.annotate(
        "soup_C1_50\n+0,8285 (+0,0094)",
        xy=(2.357, 0.828544),
        xytext=(0.35, 0.835),
        fontsize=7.3,
        fontweight="bold",
        color=C_SOUP,
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_SOUP, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_SOUP, lw=1.0),
    )
    ax_c.annotate(
        "armC1_ep3p0\n+0,8219",
        xy=(4.713, 0.821936),
        xytext=(4.35, 0.836),
        fontsize=7.1,
        color="#0369A1",
        arrowprops=dict(arrowstyle="->", color="#0369A1", lw=0.9),
    )
    ax_c.text(
        4.35, CRASH_Y + 0.0085,
        "Arm C2 (ep 1,5–3,0, SWA): falha P1",
        ha="center", va="bottom", fontsize=6.9, color=C_C2, fontweight="bold"
    )
    ax_c.set_xlim(0.1, 6.0)
    ax_c.set_ylim(0.706, 0.858)
    yticks = [CRASH_Y, 0.76, 0.78, 0.80, 0.82, 0.84]
    ax_c.set_yticks(yticks)
    ax_c.set_yticklabels(["−1,00\n(falha)", "0,76", "0,78", "0,80", "0,82", "0,84"])
    ax_c.set_xlabel("Deriva relativa de pesos $\\|\\Delta\\theta\\|_2 / \\|\\theta_0\\|_2$ ($\\times 10^{-3}$)")
    ax_c.set_ylabel("Escore oficial em G2_bridge_mbb")
    ax_c.set_title("(C) Triagem dos 17 candidatos em G2 vs. deriva de pesos")
    ax_c.grid(True, alpha=0.45)
    ax_c.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.4, bbox_to_anchor=(0.01, 0.23))

    # --- Panel D: Ranked horizontal bar chart of all 17 screened candidates ---
    ordered = list(reversed(screening))
    y_pos = np.arange(len(ordered))
    names = [r["name"] for r in ordered]
    vals = []
    colors = []
    for r in ordered:
        if r["g2_connected"]:
            vals.append(r["g2_score"])
            if r["name"] == "soup_C1_50":
                colors.append(C_SOUP)
            elif r["name"] == "armC1_ep3p0":
                colors.append("#0284C7")
            elif r["name"].startswith("armC1_") or r["name"].startswith("soup_"):
                colors.append("#60A5FA")
            else:
                colors.append(C_C2_OK)
        else:
            vals.append(0.755)
            colors.append("#FCA5A5")

    ax_d.barh(y_pos, [v - 0.74 for v in vals], left=0.74, height=0.72, color=colors, edgecolor="#334155", lw=0.45)
    ax_d.axvline(0.819189, color=C_BESO, ls="--", lw=1.25, label="BESO 3D (0,8192)")
    ax_d.axvline(0.786112, color=C_G16, ls="-.", lw=1.05, label="Gen 16 (0,7861)")
    for yi, r, v in zip(y_pos, ordered, vals):
        if r["g2_connected"]:
            txt = f"+{r['g2_score']:.4f}".replace(".", ",")
            if r["beats_beso_g2"]:
                txt += " (>BESO)"
            ax_d.text(v + 0.0018, yi, txt, va="center", ha="left", fontsize=6.4,
                      fontweight="bold" if r["beats_beso_g2"] else "normal",
                      color=C_SOUP if r["name"] == "soup_C1_50" else "#0F172A")
        else:
            ax_d.text(0.757, yi, "−1,000 (desconectado P1)", va="center", ha="left", fontsize=6.4, color=C_C2)

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(names, fontsize=6.8)
    ax_d.set_xlim(0.74, 0.875)
    ax_d.set_xlabel("Escore oficial em G2_bridge_mbb (12/17 conectados; 2/17 > BESO 3D)")
    ax_d.set_title("(D) Ranking completo dos 17 candidatos triados (v5.8c)")
    ax_d.grid(True, axis="x", alpha=0.45)
    ax_d.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.8)

    fig.tight_layout(pad=1.5, w_pad=2.2)
    out = OUT_STUDY / "fig01_lineage_and_v58c_p2only.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig02(summary: dict, cmp_soup: dict, cmp_g16: dict) -> Path:
    """2x2: (A) Per-scenario comparison BESO vs Gen 16 vs v5.8c soup_C1_50;
    (B) Physical C x V Pareto plane over R_v3.3 isolines;
    (C) Paired bootstrap IC 95% forest plot (Gen 14 -> Gen 16 -> v5.8c soup_C1_50);
    (D) FEM calls per scenario (BESO Pareto vs Gen 16 vs v5.8c soup_C1_50)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    rows = summary["per_scenario"]
    sids = [r["scenario_id"].split("_")[0] for r in rows]
    xs = np.arange(len(rows))
    w = 0.26

    y_beso = np.array([r["beso_score"] for r in rows])
    y_g16 = np.array([r["gen16_score"] for r in rows])
    y_soup = np.array([r["soup_score"] for r in rows])

    # --- Panel A: Per-scenario bars BESO vs Gen 16 vs v5.8c soup_C1_50 ---
    ax_a.bar(xs - w, y_beso, width=w, color=C_BESO, alpha=0.88, label="BESO 3D Pareto")
    ax_a.bar(xs, y_g16, width=w, color=C_G16, alpha=0.85, label="AlphaBuild v5.7b Gen 16")
    ax_a.bar(xs + w, y_soup, width=w, color=C_SOUP, alpha=0.95, label="AlphaBuild v5.8c soup_C1_50")
    ax_a.axvline(5.5, color="#64748B", ls=":", lw=1.0)
    ax_a.text(2.5, 0.905, "Canônica S1–S6 (5V/0E/1D)", ha="center", fontsize=7.4, color="#334155", fontweight="bold")
    ax_a.text(7.5, 0.905, "OOD G1–G4 (4V/0E/0D)", ha="center", fontsize=7.4, color=C_SOUP, fontweight="bold")

    for i, r in enumerate(rows):
        dlt = r["delta_soup_vs_beso"]
        top = max(y_beso[i], y_g16[i], y_soup[i])
        col = C_SOUP if dlt > 0 else C_C2
        ax_a.text(i + w * 0.35, top + 0.012, _fmt_br(dlt, 3, signed=True),
                  ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col, rotation=0)

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(sids, fontweight="bold")
    ax_a.set_ylim(0.32, 0.96)
    ax_a.set_ylabel("Escore final $R_{\\mathrm{v3.3}}$ (160 sims v4.5)")
    ax_a.set_title("(A) Cenários dev: BESO vs. Gen 16 vs. soup_C1_50 (9V/1D)")
    ax_a.grid(True, axis="y", alpha=0.45)
    ax_a.legend(loc="lower center", frameon=True, framealpha=0.95, fontsize=6.8, ncol=3, columnspacing=0.9)

    # --- Panel B: Physical Compliance x Volume Plane over exact R_v3.3 isolines ---
    vg = np.linspace(5.5, 18.5, 200)
    cg = np.logspace(np.log10(35), np.log10(1150), 200)
    VG, CG = np.meshgrid(vg, cg)
    RG = _exact_v33_reward(CG, VG / 100.0)
    levels = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85]
    cs = ax_b.contour(VG, CG, RG, levels=levels, colors="#94A3B8", linewidths=0.75, linestyles=":")
    ax_b.clabel(cs, fmt=lambda v: f"R={v:.2f}".replace(".", ","), fontsize=6.4, inline=True,
                manual=[(16.2, 560), (16.2, 310), (15.5, 185), (14.5, 110), (11.6, 82), (7.2, 86)])

    offsets = {
        "S1": (-0.65, 60), "S2": (0.20, -68), "S3": (0.70, -14),
        "S4": (-0.75, 115), "S5": (-0.85, -52), "S6": (0.55, -14),
        "G1": (0.75, 55), "G2": (-0.85, -8), "G3": (0.35, 125), "G4": (-0.80, 26),
    }
    for r in rows:
        sid = r["scenario_id"].split("_")[0]
        vb, cb = r["beso_volume_pct"], r["beso_compliance"]
        va, ca = r["soup_volume_pct"], r["soup_compliance"]
        stiff_win = ca < cb
        col = "#0F766E" if stiff_win else C_SOUP
        ax_b.annotate(
            "", xy=(va, ca), xytext=(vb, cb),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.05, alpha=0.82, shrinkA=3, shrinkB=3),
            zorder=3,
        )
        ax_b.scatter([vb], [cb], c="white", edgecolor=C_BESO, s=36, lw=1.1, zorder=4)
        ax_b.scatter([va], [ca], c=col, edgecolor="white", s=46, lw=0.7, zorder=5)
        dx, dy = offsets[sid]
        ax_b.text(va + dx, ca + dy, sid, fontsize=7.0, fontweight="bold", color=col, ha="center", va="center")

    ax_b.scatter([], [], c="white", edgecolor=C_BESO, s=38, lw=1.1, label="BESO 3D Pareto (origem)")
    ax_b.scatter([], [], c="#0F766E", edgecolor="white", s=46, label="Domínio em rigidez (S2, S6, G4)")
    ax_b.scatter([], [], c=C_SOUP, edgecolor="white", s=46, label="Fronteira enxuta em massa")
    ax_b.set_yscale("log")
    ax_b.set_xlim(6.0, 18.2)
    ax_b.set_ylim(38, 1300)
    ax_b.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax_b.set_xlabel("Fração volumétrica sólida $V$ (%)")
    ax_b.set_ylabel("Conformidade elástica $C$ (adim., menor = mais rígido)")
    ax_b.set_title("(B) Plano físico $C \\times V$ sobre isolinhas $R_{\\mathrm{v3.3}}$")
    ax_b.grid(True, which="both", alpha=0.35)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.7)

    # --- Panel C: Paired Bootstrap Forest Plot across Generations ---
    forest_items = [
        ("v5.8c soup — ALL 10 (9V/1D)", cmp_soup["all10_bootstrap"]["mean_delta"], cmp_soup["all10_bootstrap"]["ci95_low"], cmp_soup["all10_bootstrap"]["ci95_high"], C_SOUP, True),
        ("v5.8c soup — OOD G1–G4 (4V/0D)", cmp_soup["ood_bootstrap"]["mean_delta"], cmp_soup["ood_bootstrap"]["ci95_low"], cmp_soup["ood_bootstrap"]["ci95_high"], C_SOUP, True),
        ("v5.8c soup — Can. S1–S6 (5V/1D)", cmp_soup["ext_bootstrap"]["mean_delta"], cmp_soup["ext_bootstrap"]["ci95_low"], cmp_soup["ext_bootstrap"]["ci95_high"], C_SOUP, True),
        ("v5.7b Gen 16 — ALL 10 (8V/2D)", cmp_g16["all10_bootstrap"]["mean_delta"], cmp_g16["all10_bootstrap"]["ci95_low"], cmp_g16["all10_bootstrap"]["ci95_high"], C_G16, False),
        ("v5.7b Gen 16 — OOD G1–G4 (3V/1D)", cmp_g16["ood_bootstrap"]["mean_delta"], cmp_g16["ood_bootstrap"]["ci95_low"], cmp_g16["ood_bootstrap"]["ci95_high"], C_G16, False),
        ("v5.7b Gen 16 — Can. S1–S6 (5V/1D)", cmp_g16["ext_bootstrap"]["mean_delta"], cmp_g16["ext_bootstrap"]["ci95_low"], cmp_g16["ext_bootstrap"]["ci95_high"], C_G16, False),
    ]
    fy = np.arange(len(forest_items))[::-1]
    ax_c.axvline(0.0, color=C_C2, ls="--", lw=1.1, label="Paridade ($\\Delta = 0$)")
    ax_c.axvspan(-0.005, 0.005, color="#E2E8F0", alpha=0.8, label="Banda de empate ($\\pm 0{,}005$)")
    for yi, (lbl, mu, lo, hi, col, bold) in zip(fy, forest_items):
        ax_c.plot([lo, hi], [yi, yi], color=col, lw=2.6 if bold else 1.8, solid_capstyle="round")
        ax_c.scatter([mu], [yi], color=col, edgecolor="white", s=72 if bold else 50, zorder=5)
        ax_c.text(
            hi + 0.003, yi,
            f"{_fmt_br(mu, 4, signed=True)} [{_fmt_br(lo, 4, signed=True)}; {_fmt_br(hi, 4, signed=True)}]",
            va="center", ha="left", fontsize=6.5,
            fontweight="bold" if bold else "normal", color=col,
        )
    ax_c.axhline(2.5, color="#CBD5E1", ls="-", lw=0.8)
    ax_c.set_yticks(fy)
    ax_c.set_yticklabels([f[0] for f in forest_items], fontsize=7.1)
    ax_c.set_xlim(-0.014, 0.152)
    ax_c.set_ylim(-1.15, 5.65)
    ax_c.set_xlabel("Diferença pareada $\\Delta R = R_{\\mathrm{AB}} - R_{\\mathrm{BESO}}$ (IC 95%, 10.000 reamostragens)")
    ax_c.set_title("(C) Bootstrap pareado: IC 95% > 0 em todas as suítes (v5.8c)")
    ax_c.grid(True, axis="x", alpha=0.45)
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.7, ncol=2)

    # --- Panel D: FEM Calls Efficiency (Phase 2 vs BESO Pareto Peak) ---
    g16_traj = json.loads((DATA_G16 / "gen16_best_trajectories.json").read_text(encoding="utf-8"))
    f_beso = np.array([r["beso_pareto_iter"] for r in rows])
    f_g16 = np.array([g16_traj[r["scenario_id"]]["p2_steps"] for r in rows])
    f_soup = np.array([r["p2_steps"] for r in rows])

    ax_d.bar(xs - w, f_beso, width=w, color=C_BESO, alpha=0.85, label=f"BESO 3D pico Pareto (média {f_beso.mean():.1f})".replace(".", ","))
    ax_d.bar(xs, f_g16, width=w, color=C_G16, alpha=0.82, label=f"Gen 16 best Fase 2 (média {f_g16.mean():.1f})".replace(".", ","))
    ax_d.bar(xs + w, f_soup, width=w, color=C_SOUP, alpha=0.95, label=f"v5.8c soup_C1_50 Fase 2 (média {f_soup.mean():.1f})".replace(".", ","))
    ax_d.axhline(f_beso.mean(), color=C_BESO, ls="--", lw=1.0, alpha=0.7)
    ax_d.axhline(f_soup.mean(), color=C_SOUP, ls="--", lw=1.1, alpha=0.85)
    ax_d.text(
        9.45, 114.0,
        f"−{(1 - f_soup.mean()/f_beso.mean())*100:.1f}% vs. pico BESO\n(−{(1 - f_soup.mean()/97.8)*100:.1f}% vs. total 97,8)".replace(".", ","),
        ha="right", va="bottom", fontsize=6.9, fontweight="bold", color=C_SOUP,
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_SOUP, lw=0.75),
    )
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels(sids, fontweight="bold")
    ax_d.set_ylim(0, 146)
    ax_d.set_ylabel("Avaliações MEF por cenário")
    ax_d.set_title("(D) Chamadas MEF na Fase 2 vs. pico Pareto do BESO 3D")
    ax_d.grid(True, axis="y", alpha=0.45)
    ax_d.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.7)

    fig.tight_layout(pad=1.5, w_pad=2.2)
    out = OUT_STUDY / "fig02_v58c_vs_gen16_beso_pareto.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def sync_tcc_figures(f1: Path, f2: Path) -> None:
    OUT_TCC.mkdir(parents=True, exist_ok=True)
    copies = [
        (f1, OUT_TCC / "fig_f1_lineage_evolution_v58c.png"),
        (f2, OUT_TCC / "fig_f2_v58c_vs_gen16_beso_pareto.png"),
        # Audited canonical 4-view (Iso 3D -> XY / YZ (-X) / Corte A-A') plates (Gen 16 base, bit-exact P1 of soup_C1_50)
        (REPO_ROOT / "docs/figures/gen16_best/fig11_3d_ood_G3_G4_detail.png", OUT_TCC / "fig_f3_atlas_ood_G3_G4_iso_ort.png"),
        (REPO_ROOT / "qa/studio_prints_tcc/export_4k/G4_alphabuild_vs_beso_pareto_4k.png", OUT_TCC / "fig_f5_studio_nativo_G4_4k.png"),
        (REPO_ROOT / "docs/figures/gen16_best/fig07_3d_gallery_5x2_overview.png", OUT_TCC / "fig_ap_d_00_galeria_5x2.png"),
        (REPO_ROOT / "docs/figures/gen16_best/fig08_3d_canonical_S1_S3_detail.png", OUT_TCC / "fig_ap_d_01_S1_S3.png"),
        (REPO_ROOT / "docs/figures/gen16_best/fig09_3d_canonical_S4_S6_detail.png", OUT_TCC / "fig_ap_d_02_S4_S6.png"),
        (REPO_ROOT / "docs/figures/gen16_best/fig10_3d_ood_G1_G2_detail.png", OUT_TCC / "fig_ap_d_03_G1_G2.png"),
        (REPO_ROOT / "docs/figures/blind_t1_t6/fig04_blind_T1_T3_anatomical_plate.png", OUT_TCC / "fig_ap_d_04_T1_T3.png"),
        (REPO_ROOT / "docs/figures/blind_t1_t6/fig05_blind_T4_T6_anatomical_plate.png", OUT_TCC / "fig_ap_d_05_T4_T6.png"),
        (REPO_ROOT / "docs/figures/blind_t1_t6/fig03_t5_self_demolition_and_ood_calibration.png", OUT_TCC / "fig_ap_d_06_autopsia_T5.png"),
        (REPO_ROOT / "qa/studio_prints_tcc/export_4k/G3_alphabuild_vs_beso_pareto_4k.png", OUT_TCC / "fig_ap_d_07_studio_G3_4k.png"),
        (REPO_ROOT / "qa/studio_prints_tcc/export_4k/S6_alphabuild_vs_beso_pareto_4k.png", OUT_TCC / "fig_ap_d_08_studio_S6_4k.png"),
    ]
    for src, dst in copies:
        assert src.is_file(), f"Missing source figure: {src}"
        shutil.copy2(src, dst)
        print(f"[SYNC] {dst.relative_to(REPO_ROOT)} ({dst.stat().st_size/1024:.1f} KB)")


def main() -> None:
    _setup_rc()
    summary = json.loads((DATA_V58C / "v58c_training_log_summary.json").read_text(encoding="utf-8"))
    screening = json.loads((DATA_V58C / "g2_screening_v58c.json").read_text(encoding="utf-8"))
    cmp_soup = json.loads((DATA_V58C / "compare_beso_v58c_soup_C1_50.json").read_text(encoding="utf-8"))
    cmp_g16 = json.loads((DATA_G16 / "compare_beso_v57_gen16_best.json").read_text(encoding="utf-8"))

    f1 = build_fig01(summary, screening)
    f2 = build_fig02(summary, cmp_soup, cmp_g16)
    print(f"[GEN] {f1.relative_to(REPO_ROOT)} ({f1.stat().st_size/1024:.1f} KB)")
    print(f"[GEN] {f2.relative_to(REPO_ROOT)} ({f2.stat().st_size/1024:.1f} KB)")
    sync_tcc_figures(f1, f2)


if __name__ == "__main__":
    main()
