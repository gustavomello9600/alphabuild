#!/usr/bin/env python3
"""Quantitative and 3-View Orthographic Structural Audit of AlphaBuilder v4.4 Part 1 (Gen 1-2)."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.storage import deserialize_array
from scripts.study_viz_standard import draw_structure_3view

PART1_DIR = REPO_ROOT / "data" / "analysis" / "v44_part1"
STAGE_OUT_DIR = REPO_ROOT / "data" / "kaggle_stage" / "stage6_v44_full_out"
FIG_DIR = REPO_ROOT / "docs" / "figures"

HIST_JSON = PART1_DIR / "v44_full_selfplay_evolution_history.json"
GEN1_EXT_JSON = PART1_DIR / "eval_gen1_extended.json"
GEN2_CAN_JSON = PART1_DIR / "eval_gen2_canonical.json"
GEN2_EXT_JSON = PART1_DIR / "eval_gen2_extended.json"
GEN2_OOD_JSON = PART1_DIR / "eval_gen2_ood.json"

EXT_DB = STAGE_OUT_DIR / "eval_gen2_ext.db"
OOD_DB = STAGE_OUT_DIR / "eval_gen2_ood.db"

BESO_JSON = REPO_ROOT / "data" / "analysis" / "beso3d_benchmark_results.json"
BESO_NPZ = REPO_ROOT / "data" / "analysis" / "beso3d_geometries.npz"
GATE_A2_JSON = REPO_ROOT / "data" / "analysis" / "gate_a_v2" / "gate_a_local_summary.json"
V43_JSON = REPO_ROOT / "data" / "analysis" / "v43_campaign_metrics.json"

CANONICAL_VIZ_SPECS: Tuple[Tuple[str, str, str, Tuple[float, ...], Optional[Tuple[int, int, int, int]]], ...] = (
    ("S1_cantilever_long_center", "S1: Cantilever longa", "full", (63, 16, 3.5, 0.0, -1.0), None),
    ("S2_cantilever_tip_bottom", "S2: Ponta inferior", "full", (63, 6, 3.5, 0.0, -1.0), None),
    ("S3_cantilever_midspan_top", "S3: Meio-vão sup.", "full", (44, 24, 3.5, 0.0, -1.0), None),
    ("S4_rail_xy_center", "S4: RAIL_XY centro", "rail", (58, 16, 3.5, 0.0, -1.0), None),
    ("S5_rail_xy_3d_eccentric", "S5: RAIL_XY exc. Z", "rail", (52, 11, 1.5, 0.0, -1.0), None),
    ("S6_short_deep_clamp", "S6: Cantilever curta", "full", (36, 16, 3.5, 0.0, -1.0), None),
)

OOD_VIZ_SPECS: Tuple[Tuple[str, str, str, Tuple[float, ...], Optional[Tuple[int, int, int, int]]], ...] = (
    ("G1_dual_pad_angled", "G1 OOD: Dupla aba 30°", "dual", (58, 16, 3.5, 0.5, -0.866), None),
    ("G2_bridge_mbb", "G2 OOD: Ponte MBB", "mbb", (32, 30, 3.5, 0.0, -1.0), None),
    ("G3_keepout_window", "G3 OOD: Janela proibida", "full", (60, 16, 3.5, 0.0, -1.0), (18, 38, 10, 22)),
    ("G4_thick_3d_48x24x12", "G4 OOD: Bloco 48×24×12", "full", (47, 14, 1.5, 0.0, -1.0), None),
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "figure.titlesize": 12.2,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 240,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _ro_conn(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)


def _load_db_episodes(
    db_path: Path,
    eval_episodes: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[Dict[str, Any]]]]:
    """Load final density blobs and Phase-2 trajectories from read-only eval DB."""
    densities: Dict[str, np.ndarray] = {}
    trajectories: Dict[str, List[Dict[str, Any]]] = {}

    conn = _ro_conn(db_path)
    try:
        available_ids = {row[0] for row in conn.execute("SELECT DISTINCT game_id FROM games").fetchall()}
        for ep in eval_episodes:
            sid = ep["scenario_id"]
            gid = ep["game_id"]
            if gid not in available_ids:
                matches = [g for g in available_ids if g.endswith(f"__{sid}")]
                if not matches:
                    raise KeyError(f"Scenario {sid} (game_id={gid}) not found in {db_path}")
                gid = matches[0]

            last_row = conn.execute(
                "SELECT step, volume_fraction, density_blob FROM game_steps WHERE game_id=? ORDER BY step DESC LIMIT 1",
                (gid,),
            ).fetchone()
            if last_row is None:
                raise RuntimeError(f"No game_steps for {gid} in {db_path}")
            arr = deserialize_array(last_row[2]).astype(np.float32)
            blob_vol = float((arr > 0.5).mean())
            expected_vol = float(ep["final_volume"])
            if abs(blob_vol - expected_vol) > 2e-3:
                raise ValueError(
                    f"Volume mismatch for {sid} in {db_path}: blob={blob_vol:.4f} vs json={expected_vol:.4f}"
                )
            densities[sid] = arr

            rows = conn.execute(
                "SELECT step, volume_fraction, compliance_fem, fem_reward, island_penalty "
                "FROM game_steps WHERE game_id=? AND phase='REFINEMENT' ORDER BY step ASC",
                (gid,),
            ).fetchall()
            traj: List[Dict[str, Any]] = []
            for idx, (step_num, vol, comp, fem_r, isl_p) in enumerate(rows, start=1):
                sc = None
                if fem_r is not None:
                    pen = float(isl_p) if isl_p is not None else 0.0
                    sc = float(np.clip(float(fem_r) - pen, -1.0, 1.0))
                traj.append(
                    {
                        "step": int(step_num),
                        "p2_step": idx,
                        "volume": float(vol),
                        "compliance": float(comp) if comp is not None else None,
                        "score": sc,
                    }
                )
            trajectories[sid] = traj
    finally:
        conn.close()

    return densities, trajectories


def _summarize_gen(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(episodes)
    scores = [float(e["final_score"]) for e in episodes]
    comps = [float(e["final_compliance"]) for e in episodes if e.get("final_compliance") is not None]
    vols = [float(e["final_volume"]) for e in episodes]
    hols = [float(e["geometry"]["hollow_ratio_xy"]) for e in episodes]
    iys = [float(e["geometry"]["inertia_y_norm"]) for e in episodes]
    adds = sum(int(e["mcts_diagnostics"]["p2_add_actions_total"]) for e in episodes)
    rems = sum(int(e["mcts_diagnostics"]["p2_rem_actions_total"]) for e in episodes)
    return {
        "n_scenarios": n,
        "n_connected": sum(1 for e in episodes if e.get("connected_final")),
        "mean_score": float(np.mean(scores)),
        "mean_compliance": float(np.mean(comps)) if comps else None,
        "mean_volume_pct": float(np.mean(vols)) * 100.0,
        "mean_hollow_xy_pct": float(np.mean(hols)) * 100.0,
        "mean_inertia_y": float(np.mean(iys)),
        "total_p2_add": adds,
        "total_p2_rem": rems,
        "p2_rem_share_pct": float(rems / max(1, adds + rems)) * 100.0,
    }


def _render_3view_grid(
    specs: Sequence[Tuple[str, str, str, Tuple[float, ...], Optional[Tuple[int, int, int, int]]]],
    v44_map: Dict[str, Dict[str, Any]],
    v44_dens: Dict[str, np.ndarray],
    beso_map: Dict[str, Dict[str, Any]],
    beso_npz: Any,
    top_tag: str,
    title: str,
    out_path: Path,
    figsize: Tuple[float, float],
) -> None:
    ncols = len(specs)
    fig = plt.figure(figsize=figsize)
    outer = gridspec.GridSpec(2, ncols, hspace=0.72, wspace=0.18)

    for col_i, (sid, label, bc_kind, lvec, keepout) in enumerate(specs):
        ep = v44_map[sid]
        geom = ep["geometry"]
        sub_top = (
            f"V={ep['final_volume']*100:.1f}% | C={ep['final_compliance']:.0f}J | "
            f"Iy={geom['inertia_y_norm']:.2f} | oco={geom['hollow_ratio_xy']*100:.0f}% | R={ep['final_score']:+.3f}"
        )
        draw_structure_3view(
            fig,
            outer[0, col_i],
            v44_dens[sid],
            bc_kind,
            lvec,
            f"{top_tag} — {label}",
            sub_top,
            keepout=keepout,
            show_axis_labels=False,
            show_section_headers=True,
        )

        bp = beso_map[sid]
        bg = bp["geometry"]
        d_beso = beso_npz[f"{sid}__pareto"].astype(np.float32)
        sub_bot = (
            f"V={bp['volume_fraction']*100:.1f}% | C={bp['compliance']:.0f}J | "
            f"Iy={bg['inertia_y_norm']:.2f} | oco={bg['hollow_ratio_xy']*100:.0f}% | R={bp['total_score']:+.3f}"
        )
        draw_structure_3view(
            fig,
            outer[1, col_i],
            d_beso,
            bc_kind,
            lvec,
            f"BESO 3D Pareto — {label}",
            sub_bot,
            keepout=keepout,
            show_axis_labels=True,
            show_section_headers=True,
        )

    fig.text(
        0.5,
        0.005,
        "Padrão Ortográfico TCC: [Esq.] Fachada XY (média Z) com corte A–A' em x_mid = round((x_min+x_max)/2) olhando em −X  |  "
        "[Centro] Frontal YZ (−X: Z de nz−1 → 0; ponto vermelho = carga em 1º plano)  |  [Dir.] Corte A–A' (−X).",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )
    fig.suptitle(title, y=0.985)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def _render_evolution_and_trajectories(
    progression: List[Dict[str, Any]],
    beso_can: Dict[str, Any],
    ext_map: Dict[str, Dict[str, Any]],
    trajectories: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.6))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Score & Compliance progression across S1-S6 EXT
    labels = [r["label"] for r in progression]
    scores = [float(r["mean_score"]) for r in progression]
    comps = [float(r["mean_compliance"]) for r in progression]
    xs = np.arange(len(labels))

    bars = ax1.bar(xs - 0.16, scores, width=0.34, color="#1D4ED8", alpha=0.88, label="Score Médio S1–S6 (eixo esq.)")
    beso_sc = float(beso_can["mean_score"])
    beso_c = float(beso_can["mean_compliance"])
    ax1.axhline(beso_sc, color="#0F766E", ls="--", lw=1.5, label=f"BESO 3D Pareto Score ({beso_sc:+.4f})")

    for b, val in zip(bars, scores):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            val + 0.012,
            f"{val:+.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#1E3A8A",
        )

    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0.0, 0.72)
    ax1.set_ylabel("Score Composto Médio v3.3 (R)", color="#1E3A8A")
    ax1.tick_params(axis="y", colors="#1E3A8A")
    ax1.set_title("A. Evolução Canônica S1–S6: Score × Compliance Média")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.grid(False)
    ax1r.plot(xs + 0.16, comps, "D-", color="#B91C1C", lw=2.0, ms=6.2, label="Compliance Média [J] (eixo dir.)")
    ax1r.axhline(beso_c, color="#DC2626", ls=":", lw=1.4, label=f"BESO 3D Pareto C ({beso_c:.1f} J)")
    for xi, cval in zip(xs + 0.16, comps):
        ax1r.annotate(
            f"{cval:.0f} J",
            xy=(xi, cval),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#FECACA", lw=0.6, alpha=0.92),
        )
    ax1r.set_ylim(0.0, max(comps) * 1.18)
    ax1r.set_ylabel("Compliance Média C [J]", color="#991B1B")
    ax1r.tick_params(axis="y", colors="#991B1B")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", fontsize=6.9)

    # Panel B: Phase-2 Volume % vs Phase-2 Step trajectories (S1-S6)
    ax2.axhspan(10.5, 13.0, color="#CCFBF1", alpha=0.55, label="Banda BESO 3D Pareto (10,5%–13,0%)")
    palette = {
        "S1_cantilever_long_center": ("#DC2626", "-"),
        "S2_cantilever_tip_bottom": ("#D97706", "--"),
        "S3_cantilever_midspan_top": ("#0F766E", "-"),
        "S4_rail_xy_center": ("#7C3AED", "-."),
        "S5_rail_xy_3d_eccentric": ("#2563EB", "-"),
        "S6_short_deep_clamp": ("#059669", "--"),
    }
    end_tag_map = {"MCTS_STOP": "STOP", "MAX_PHASE2_STEPS": "P2=96", "REWARD_CONVERGENCE": "CONV"}
    label_y_offsets = {
        "S1_cantilever_long_center": (4, -10),
        "S2_cantilever_tip_bottom": (4, -2),
        "S3_cantilever_midspan_top": (4, 3),
        "S4_rail_xy_center": (4, 3),
        "S5_rail_xy_3d_eccentric": (4, 2),
        "S6_short_deep_clamp": (4, -4),
    }

    for sid, _, _, _, _ in CANONICAL_VIZ_SPECS:
        traj = trajectories[sid]
        ep = ext_map[sid]
        col, ls = palette[sid]
        p2x = [t["p2_step"] for t in traj]
        vols = [t["volume"] * 100.0 for t in traj]
        short = sid.split("_")[0]
        ax2.plot(p2x, vols, linestyle=ls, color=col, lw=1.9, label=f"{short} (fin V={vols[-1]:.1f}%, C={ep['final_compliance']:.0f}J)")
        ax2.scatter([p2x[-1]], [vols[-1]], color=col, s=34, zorder=6, edgecolors="white", linewidths=0.7)
        end_lbl = end_tag_map.get(ep["end_reason"], ep["end_reason"])
        dx, dy = label_y_offsets[sid]
        ax2.annotate(
            f"{short}: {vols[-1]:.1f}% ({ep['final_compliance']:.0f}J, {end_lbl})",
            xy=(p2x[-1], vols[-1]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.9,
            fontweight="bold",
            color=col,
            va="center",
        )

    ax2.set_xlim(0, 128)
    ax2.set_ylim(4.0, 21.0)
    ax2.set_xlabel("Passo na Fase 2 (P2 = 1 .. 96)")
    ax2.set_ylabel("Fração Volumétrica Sólida V (%)")
    ax2.set_title("B. Trajetórias de Volume na Fase 2 (v4.4 Gen 2 Ext)")
    ax2.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", fontsize=6.7)

    fig.suptitle("v4.4 Parte 1 (Gen 1–2): Salto Histórico de Rigidez (−63,5% C) e Diagnóstico de Sobrepeso em S1/S4", y=1.02)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def _build_report_md(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Auditoria Técnica — AlphaBuilder v4.4 Parte 1 (Gen 1–2)",
        "",
        "## 1. Progressão Histórica no Benchmark Canônico `S1–S6` (Estendido)",
        "",
        "| Versão | Conectados | Score Médio | Compliance Média | Volume Médio | Hollow XY | Inércia $I_y$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["campaign_progression"]:
        vol_s = f"{row['mean_volume_pct']:.2f}%" if row.get("mean_volume_pct") is not None else "—"
        hol_s = f"{row['mean_hollow_xy_pct']:.1f}%" if row.get("mean_hollow_xy_pct") is not None else "—"
        iy_s = f"{row['mean_inertia_y']:.4f}" if row.get("mean_inertia_y") is not None else "—"
        lines.append(
            f"| {row['label'].replace(chr(10), ' ')} | {row['n_connected']}/6 | "
            f"{row['mean_score']:+.4f} | {row['mean_compliance']:.1f} J | {vol_s} | {hol_s} | {iy_s} |"
        )

    beso = summary["beso_pareto_canonical"]
    lines.append(
        f"| **BESO 3D Pareto (alvo)** | **6/6** | **{beso['mean_score']:+.4f}** | "
        f"**{beso['mean_compliance']:.1f} J** | **{beso['mean_volume']*100:.2f}%** | "
        f"**{beso['mean_hollow_xy']*100:.1f}%** | **{beso['mean_inertia_y']:.4f}** |"
    )

    lines.extend(
        [
            "",
            "## 2. Comparação Cenário a Cenário — `v4.4 Gen 2` vs `BESO 3D Pareto`",
            "",
            "| Cenário | Suite | Score `v4.4 G2` | Score BESO | `C` `v4.4 G2` | `C` BESO | Vol `v4.4 G2` | Vol BESO | Hollow `v4.4 G2` | $I_y$ `v4.4 G2` | Término |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for sc in summary["per_scenario"]:
        c_win = " ✅" if sc["beats_beso_compliance"] else ""
        s_win = " ✅" if sc["beats_beso_score"] else ""
        lines.append(
            f"| `{sc['scenario_id']}` | {sc['suite']} | {sc['v44_score']:+.4f}{s_win} | {sc['beso_score']:+.4f} | "
            f"{sc['v44_compliance']:.1f} J{c_win} | {sc['beso_compliance']:.1f} J | "
            f"{sc['v44_volume_pct']:.2f}% | {sc['beso_volume_pct']:.2f}% | "
            f"{sc['v44_hollow_xy_pct']:.1f}% | {sc['v44_inertia_y']:.4f} | "
            f"`{sc['end_reason']}` (P1={sc['p1_steps']}, P2={sc['p2_steps']}) |"
        )

    ext = summary["gen2_extended_summary"]
    ood = summary["gen2_ood_summary"]
    beso_ood = summary["beso_pareto_ood"]
    lines.extend(
        [
            "",
            "## 3. Diagnóstico e Próxima Etapa (Parte 2: Gen 3 → Gen 5)",
            "",
            f"- **Vitórias já obtidas na Gen 2:** Compliance média caiu **-63,5%** vs `v4.3 Gen 8 EXT` (`964,1 J -> 351,8 J`), vencendo o BESO 3D em compliance em **3/6 cenários (`S4`, `S5`, `S6`)**. O oco médio dobrou de `5,8%` (Gate A.2) para **{ext['mean_hollow_xy_pct']:.1f}%** (atingindo `24,2%` em `S3` e `S6`), com $I_y$ subindo para **{ext['mean_inertia_y']:.4f}**.",
            f"- **OOD `G1–G4`:** Conectividade recuperada para **4/4** (`score={ood['mean_score']:+.4f}`, `C={ood['mean_compliance']:.1f} J` vs BESO `{beso_ood['mean_score']:+.4f}`, `C={beso_ood['mean_compliance']:.1f} J`). `G1` praticamente empatou com o BESO (`+0,5160` vs `+0,5176`).",
            "- **Gargalo remanescente para bater o BESO no score:** `S1` (`17,38%`, `hollow=4,9%`) e `S4` (`18,36%`, `hollow=0,9%`) ainda acionam `MCTS_STOP` cedo (`P2=67–69`) carregando sobrepeso de massa que penaliza o score v3.3 frente à banda ótima de `10,5%–13,0%`, e `Tier 3` (`48×24×12`, além de reforço em `T2` MBB/keepout) só entra a partir da **Gen 3** (`tier_weights = 0.25, 0.25, 0.25, 0.25`).",
            "- **Figuras 3-vistas e trajetórias:**",
            "  - `docs/figures/fig_v44_p1_01_geometry_3view_s1_s6.png`",
            "  - `docs/figures/fig_v44_p1_02_geometry_3view_ood_g1_g4.png`",
            "  - `docs/figures/fig_v44_p1_03_evolution_and_trajectories.png`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    hist = json.loads(HIST_JSON.read_text(encoding="utf-8"))
    gen1_ext = json.loads(GEN1_EXT_JSON.read_text(encoding="utf-8"))
    gen2_can = json.loads(GEN2_CAN_JSON.read_text(encoding="utf-8"))
    gen2_ext = json.loads(GEN2_EXT_JSON.read_text(encoding="utf-8"))
    gen2_ood = json.loads(GEN2_OOD_JSON.read_text(encoding="utf-8"))

    beso = json.loads(BESO_JSON.read_text(encoding="utf-8"))
    beso_npz = np.load(BESO_NPZ)
    ga2 = json.loads(GATE_A2_JSON.read_text(encoding="utf-8"))
    v43 = json.loads(V43_JSON.read_text(encoding="utf-8"))

    beso_map = {sc["scenario_id"]: sc["pareto_best"] for sc in beso["scenarios"]}
    ext_map = {ep["scenario_id"]: ep for ep in gen2_ext["episodes"]}
    ood_map = {ep["scenario_id"]: ep for ep in gen2_ood["episodes"]}

    ext_dens, ext_traj = _load_db_episodes(EXT_DB, gen2_ext["episodes"])
    ood_dens, ood_traj = _load_db_episodes(OOD_DB, gen2_ood["episodes"])

    v43_g8 = v43["eval_tags"]["SP_GEN8_EXT"]
    ga2_ns = ga2["variants"]["noswap"]["canonical"]
    gen1_sum = _summarize_gen(gen1_ext["episodes"])
    gen2_sum = _summarize_gen(gen2_ext["episodes"])
    gen2_can_sum = _summarize_gen(gen2_can["episodes"])
    gen2_ood_sum = _summarize_gen(gen2_ood["episodes"])

    progression = [
        {
            "label": "v4.3 Gen 8\n(Ext)",
            "n_connected": 6,
            "mean_score": float(v43_g8["mean_score"]),
            "mean_compliance": float(v43_g8["mean_compliance"]),
            "mean_volume_pct": float(v43_g8["mean_volume_pct"]),
            "mean_hollow_xy_pct": float(v43_g8["mean_hollow_xy_pct"]),
            "mean_inertia_y": None,
        },
        {
            "label": "Gate A.2\n(noswap)",
            "n_connected": int(ga2_ns["n_connected"]),
            "mean_score": float(ga2_ns["mean_score"]),
            "mean_compliance": float(ga2_ns["mean_compliance"]),
            "mean_volume_pct": float(ga2_ns["mean_volume_pct"]),
            "mean_hollow_xy_pct": float(ga2_ns["mean_hollow_xy_pct"]),
            "mean_inertia_y": float(ga2_ns["mean_inertia_y"]),
        },
        {
            "label": "v4.4 Gen 1\n(Ext)",
            "n_connected": gen1_sum["n_connected"],
            "mean_score": gen1_sum["mean_score"],
            "mean_compliance": gen1_sum["mean_compliance"],
            "mean_volume_pct": gen1_sum["mean_volume_pct"],
            "mean_hollow_xy_pct": gen1_sum["mean_hollow_xy_pct"],
            "mean_inertia_y": gen1_sum["mean_inertia_y"],
        },
        {
            "label": "v4.4 Gen 2\n(Ext)",
            "n_connected": gen2_sum["n_connected"],
            "mean_score": gen2_sum["mean_score"],
            "mean_compliance": gen2_sum["mean_compliance"],
            "mean_volume_pct": gen2_sum["mean_volume_pct"],
            "mean_hollow_xy_pct": gen2_sum["mean_hollow_xy_pct"],
            "mean_inertia_y": gen2_sum["mean_inertia_y"],
        },
    ]

    per_scenario: List[Dict[str, Any]] = []
    for suite_lbl, ep_list in (("canonical_ext", gen2_ext["episodes"]), ("ood", gen2_ood["episodes"])):
        for ep in ep_list:
            sid = ep["scenario_id"]
            bp = beso_map[sid]
            bg = bp["geometry"]
            g = ep["geometry"]
            md = ep["mcts_diagnostics"]
            per_scenario.append(
                {
                    "scenario_id": sid,
                    "suite": suite_lbl,
                    "v44_score": float(ep["final_score"]),
                    "beso_score": float(bp["total_score"]),
                    "v44_compliance": float(ep["final_compliance"]),
                    "beso_compliance": float(bp["compliance"]),
                    "v44_volume_pct": float(ep["final_volume"]) * 100.0,
                    "beso_volume_pct": float(bp["volume_fraction"]) * 100.0,
                    "v44_hollow_xy_pct": float(g["hollow_ratio_xy"]) * 100.0,
                    "beso_hollow_xy_pct": float(bg["hollow_ratio_xy"]) * 100.0,
                    "v44_inertia_y": float(g["inertia_y_norm"]),
                    "beso_inertia_y": float(bg["inertia_y_norm"]),
                    "p1_steps": int(ep["phase1_steps_to_connect"]),
                    "p2_steps": int(ep["phase2_steps_run"]),
                    "p2_add": int(md["p2_add_actions_total"]),
                    "p2_rem": int(md["p2_rem_actions_total"]),
                    "end_reason": str(ep["end_reason"]),
                    "beats_beso_score": bool(float(ep["final_score"]) > float(bp["total_score"])),
                    "beats_beso_compliance": bool(float(ep["final_compliance"]) < float(bp["compliance"])),
                }
            )

    summary = {
        "history_generations": len(hist),
        "campaign_progression": progression,
        "gen1_extended_summary": gen1_sum,
        "gen2_canonical_summary": gen2_can_sum,
        "gen2_extended_summary": gen2_sum,
        "gen2_ood_summary": gen2_ood_sum,
        "beso_pareto_canonical": beso["summary"]["canonical_pareto_best"],
        "beso_iso_v_canonical": beso["summary"]["canonical_iso_v"],
        "beso_pareto_ood": beso["summary"]["ood_pareto_best"],
        "per_scenario": per_scenario,
        "phase2_trajectories": {
            "canonical_ext": ext_traj,
            "ood": ood_traj,
        },
    }

    PART1_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = PART1_DIR / "v44_part1_audit_summary.json"
    report_path = PART1_DIR / "v44_part1_audit_report.md"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(_build_report_md(summary), encoding="utf-8")
    print(f"Saved {summary_path} and {report_path}")

    _render_3view_grid(
        CANONICAL_VIZ_SPECS,
        ext_map,
        ext_dens,
        beso_map,
        beso_npz,
        top_tag="v4.4 G2 Ext",
        title="Benchmark Canônico S1–S6 (Padrão 3-Vistas TCC): AlphaBuilder v4.4 Gen 2 Ext vs. BESO 3D Pareto",
        out_path=FIG_DIR / "fig_v44_p1_01_geometry_3view_s1_s6.png",
        figsize=(24.0, 9.2),
    )
    _render_3view_grid(
        OOD_VIZ_SPECS,
        ood_map,
        ood_dens,
        beso_map,
        beso_npz,
        top_tag="v4.4 G2 OOD",
        title="Suite OOD G1–G4 (Padrão 3-Vistas TCC): AlphaBuilder v4.4 Gen 2 OOD vs. BESO 3D Pareto",
        out_path=FIG_DIR / "fig_v44_p1_02_geometry_3view_ood_g1_g4.png",
        figsize=(16.8, 9.2),
    )
    _render_evolution_and_trajectories(
        progression,
        beso["summary"]["canonical_pareto_best"],
        ext_map,
        ext_traj,
        FIG_DIR / "fig_v44_p1_03_evolution_and_trajectories.png",
    )


if __name__ == "__main__":
    main()
