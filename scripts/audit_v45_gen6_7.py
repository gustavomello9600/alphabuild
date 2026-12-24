#!/usr/bin/env python3
"""Quantitative and 3-View Orthographic Structural Audit of AlphaBuilder v4.5 (Zero-Shot + Gen 6-7)."""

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
PART2_DIR = REPO_ROOT / "data" / "analysis" / "v44_part2"
V45_DIR = REPO_ROOT / "data" / "analysis" / "v45_gen6_7"
STAGE_V45_DIR = REPO_ROOT / "data" / "kaggle_stage" / "stage6_v45_out"
FIG_DIR = REPO_ROOT / "docs" / "figures"

HIST_JSON = V45_DIR / "v45_full_selfplay_evolution_history.json"
ZS_EXT_JSON = V45_DIR / "eval_gen5_v45_zeroshot_extended.json"
ZS_OOD_JSON = V45_DIR / "eval_gen5_v45_zeroshot_ood.json"
GEN6_EXT_JSON = V45_DIR / "eval_gen6_extended.json"
GEN6_OOD_JSON = V45_DIR / "eval_gen6_ood.json"
GEN7_EXT_JSON = V45_DIR / "eval_gen7_extended.json"
GEN7_OOD_JSON = V45_DIR / "eval_gen7_ood.json"

BESO_JSON = REPO_ROOT / "data" / "analysis" / "beso3d_benchmark_results.json"
BESO_NPZ = REPO_ROOT / "data" / "analysis" / "beso3d_geometries.npz"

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
        "legend.fontsize": 7.4,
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
            assert last_row is not None
            arr = deserialize_array(last_row[2]).astype(np.float32)
            densities[sid] = arr

            rows = conn.execute(
                "SELECT step, volume_fraction, compliance_fem, fem_reward, island_penalty, value, selected_actions_json "
                "FROM game_steps WHERE game_id=? AND phase='REFINEMENT' ORDER BY step ASC",
                (gid,),
            ).fetchall()
            traj: List[Dict[str, Any]] = []
            for idx, (step_num, vol, comp, fem_r, isl_p, v_pred, acts_raw) in enumerate(rows, start=1):
                sc = None
                if fem_r is not None:
                    pen = float(isl_p) if isl_p is not None else 0.0
                    sc = float(np.clip(float(fem_r) - pen, -1.0, 1.0))
                acts = json.loads(acts_raw) if acts_raw else []
                n_add = sum(1 for a in acts if (a.get("channel") == 0 if isinstance(a, dict) else a[0] == 0))
                n_rem = sum(1 for a in acts if (a.get("channel") == 1 if isinstance(a, dict) else a[0] == 1))
                traj.append(
                    {
                        "step": int(step_num),
                        "p2_step": idx,
                        "volume": float(vol),
                        "compliance": float(comp) if comp is not None else None,
                        "score": sc,
                        "value_pred": float(v_pred) if v_pred is not None else None,
                        "n_add": int(n_add),
                        "n_rem": int(n_rem),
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
    p2_steps = [int(e["phase2_steps_run"]) for e in episodes]
    adds = sum(int(e["mcts_diagnostics"]["p2_add_actions_total"]) for e in episodes)
    rems = sum(int(e["mcts_diagnostics"]["p2_rem_actions_total"]) for e in episodes)
    stops = sum(1 for e in episodes if e.get("end_reason") == "MCTS_STOP")
    maes = [
        float(e["value_calibration_p2"]["mae"])
        for e in episodes
        if (e.get("value_calibration_p2") or {}).get("mae") is not None
    ]
    biases = [
        float(e["value_calibration_p2"]["bias_net_minus_fem"])
        for e in episodes
        if (e.get("value_calibration_p2") or {}).get("bias_net_minus_fem") is not None
    ]
    pearsons = [
        float(e["value_calibration_p2"]["pearson_r"])
        for e in episodes
        if (e.get("value_calibration_p2") or {}).get("pearson_r") is not None
    ]
    return {
        "n_scenarios": n,
        "n_connected": sum(1 for e in episodes if e.get("connected_final")),
        "n_mcts_stop": stops,
        "mean_p2_steps": float(np.mean(p2_steps)),
        "mean_score": float(np.mean(scores)),
        "mean_compliance": float(np.mean(comps)) if comps else None,
        "mean_volume_pct": float(np.mean(vols)) * 100.0,
        "mean_hollow_xy_pct": float(np.mean(hols)) * 100.0,
        "mean_inertia_y": float(np.mean(iys)),
        "total_p2_add": adds,
        "total_p2_rem": rems,
        "p2_rem_share_pct": float(rems / max(1, adds + rems)) * 100.0,
        "mean_value_mae": float(np.mean(maes)) if maes else None,
        "mean_value_bias": float(np.mean(biases)) if biases else None,
        "mean_value_pearson_r": float(np.mean(pearsons)) if pearsons else None,
    }


def _render_3view_grid(
    specs: Sequence[Tuple[str, str, str, Tuple[float, ...], Optional[Tuple[int, int, int, int]]]],
    ep_map: Dict[str, Dict[str, Any]],
    dens_map: Dict[str, np.ndarray],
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
        ep = ep_map[sid]
        geom = ep["geometry"]
        sub_top = (
            f"V={ep['final_volume']*100:.1f}% | C={ep['final_compliance']:.0f}J | "
            f"Iy={geom['inertia_y_norm']:.2f} | oco={geom['hollow_ratio_xy']*100:.0f}% | R={ep['final_score']:+.3f}"
        )
        draw_structure_3view(
            fig,
            outer[0, col_i],
            dens_map[sid],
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


def _render_campaign_arc_and_noise_wall(
    stages: List[Dict[str, Any]],
    beso_can: Dict[str, Any],
    beso_ood: Dict[str, Any],
    g7_ext_eps: Sequence[Dict[str, Any]],
    zs_ext_eps: Sequence[Dict[str, Any]],
    beso_map: Dict[str, Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.8))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Full Gen 1 -> Gen 7 arc (Ext, OOD, Combo) + MCTS_STOP bars
    xs = np.arange(len(stages))
    labels = [s["short_label"] for s in stages]
    ext_sc = [s["ext"]["mean_score"] for s in stages]
    ood_sc = [s["ood"]["mean_score"] for s in stages]
    combo_sc = [0.5 * (e + o) for e, o in zip(ext_sc, ood_sc)]
    stops = [s["ext"]["n_mcts_stop"] for s in stages]

    ax1.plot(xs, ext_sc, "o-", color="#1D4ED8", lw=2.2, ms=6.2, label="S1–S6 Ext (P2 ≤ 96)")
    ax1.plot(xs, ood_sc, "s-", color="#0F766E", lw=2.2, ms=6.2, label="OOD G1–G4 (generalização)")
    ax1.plot(xs, combo_sc, "D--", color="#334155", lw=1.7, ms=5.4, label="Combo (0,5·Ext + 0,5·OOD)")
    ax1.axhline(float(beso_can["mean_score"]), color="#1D4ED8", ls=":", lw=1.3, alpha=0.8, label=f"BESO 3D Canônico ({beso_can['mean_score']:+.3f})")
    ax1.axhline(float(beso_ood["mean_score"]), color="#0F766E", ls=":", lw=1.3, alpha=0.8, label=f"BESO 3D OOD ({beso_ood['mean_score']:+.3f})")
    ax1.axvline(4.5, color="#64748B", ls="--", lw=1.1, alpha=0.8)
    ax1.text(4.58, 0.67, "Início v4.5\n(ZS + G6–7)", fontsize=7.3, color="#334155", fontweight="bold", va="top")

    for i, (e, o) in enumerate(zip(ext_sc, ood_sc)):
        ax1.annotate(f"{e:+.3f}", (i, e), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=6.9, fontweight="bold", color="#1E3A8A")
        dy_o = -14 if i != 0 else -13
        ax1.annotate(f"{o:+.3f}", (i, o), xytext=(0, dy_o), textcoords="offset points", ha="center", fontsize=6.9, fontweight="bold", color="#0F766E")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(-0.10, 0.72)
    ax1.set_ylabel("Score Composto Médio v3.3 (R)")
    ax1.set_title("A. Trajetória Completa Gen 1 → Gen 7: Escalada OOD vs. Teto em S1–S6")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.grid(False)
    ax1r.bar(xs + 0.25, stops, width=0.22, color="#DC2626", alpha=0.22, edgecolor="#B91C1C", lw=0.7, label="Paradas MCTS_STOP (n/6)")
    ax1r.set_ylim(0, 7.6)
    ax1r.set_ylabel("MCTS_STOP em S1–S6 (n/6)", color="#991B1B")
    ax1r.tick_params(axis="y", colors="#991B1B")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", fontsize=6.4, ncol=2)

    # Panel B: Compliance vs Volume trade-off per scenario (v4.5 ZS, v4.5 Gen 7, BESO 3D)
    sids = [e["scenario_id"] for e in g7_ext_eps]
    zs_map = {e["scenario_id"]: e for e in zs_ext_eps}
    g7_map = {e["scenario_id"]: e for e in g7_ext_eps}
    ax2.axvspan(8.0, 13.1, color="#CCFBF1", alpha=0.45, label="Banda Volumétrica BESO 3D Pareto (8,0%–13,0%)")

    for sid in sids:
        short = sid.split("_")[0]
        zs = zs_map[sid]
        g7 = g7_map[sid]
        bp = beso_map[sid]
        vx_zs, cy_zs = zs["final_volume"] * 100.0, zs["final_compliance"]
        vx_g7, cy_g7 = g7["final_volume"] * 100.0, g7["final_compliance"]
        vx_bp, cy_bp = bp["volume_fraction"] * 100.0, bp["compliance"]

        ax2.annotate(
            "",
            xy=(vx_bp, cy_bp),
            xytext=(vx_g7, cy_g7),
            arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.1, ls="--"),
        )
        ax2.scatter([vx_zs], [cy_zs], color="#F59E0B", marker="^", s=64, zorder=5, edgecolors="#78350F", lw=0.6)
        ax2.scatter([vx_g7], [cy_g7], color="#1D4ED8", marker="o", s=68, zorder=6, edgecolors="white", lw=0.7)
        ax2.scatter([vx_bp], [cy_bp], color="#0F766E", marker="s", s=68, zorder=6, edgecolors="white", lw=0.7)

        g7_off = {"S1": (7, -6), "S2": (7, -8), "S3": (7, 8), "S4": (7, 4), "S5": (7, 6), "S6": (7, 8)}[short]
        bp_off = {"S1": (-24, -10), "S2": (-28, 6), "S3": (-28, 6), "S4": (-28, 6), "S5": (-28, -10), "S6": (-26, 6)}[short]
        ax2.annotate(f"{short} G7", (vx_g7, cy_g7), xytext=g7_off, textcoords="offset points", fontsize=7.4, fontweight="bold", color="#1E3A8A")
        ax2.annotate(f"{short} BESO", (vx_bp, cy_bp), xytext=bp_off, textcoords="offset points", fontsize=7.1, fontweight="bold", color="#0F766E")

    # Legend proxies
    ax2.scatter([], [], color="#F59E0B", marker="^", s=58, edgecolors="#78350F", label="v4.5 Zero-Shot (C média = 317,7 J)")
    ax2.scatter([], [], color="#1D4ED8", marker="o", s=58, label="v4.5 Gen 7 Ext (V = 15,8%, oco = 3,2%)")
    ax2.scatter([], [], color="#0F766E", marker="s", s=58, label="BESO 3D Pareto (V = 11,0%, oco = 60,8%)")
    ax2.set_xlim(6.5, 20.5)
    ax2.set_ylim(40, 660)
    ax2.set_xlabel("Fração Volumétrica Sólida Final V (%)")
    ax2.set_ylabel("Compliance Final C [J] (menor = mais rígido)")
    ax2.set_title("B. Plano Rigidez × Massa (S1–S6): Rigidez Equivalente, Excesso de Massa")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=6.8)

    fig.suptitle("AlphaBuilder v4.5 (Zero-Shot + Gen 6–7): Recorde OOD (+0,450) e Diagnóstico do Teto de Escavação Interna", y=1.02)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    hist = json.loads(HIST_JSON.read_text(encoding="utf-8"))
    zs_ext = json.loads(ZS_EXT_JSON.read_text(encoding="utf-8"))
    zs_ood = json.loads(ZS_OOD_JSON.read_text(encoding="utf-8"))
    gen6_ext = json.loads(GEN6_EXT_JSON.read_text(encoding="utf-8"))
    gen6_ood = json.loads(GEN6_OOD_JSON.read_text(encoding="utf-8"))
    gen7_ext = json.loads(GEN7_EXT_JSON.read_text(encoding="utf-8"))
    gen7_ood = json.loads(GEN7_OOD_JSON.read_text(encoding="utf-8"))

    beso = json.loads(BESO_JSON.read_text(encoding="utf-8"))
    beso_npz = np.load(BESO_NPZ)
    beso_map = {sc["scenario_id"]: sc["pareto_best"] for sc in beso["scenarios"]}

    # Choose best promoted OOD / latest model (Gen 6 & Gen 7) for 3-view inspection:
    # We render Gen 7 Ext vs BESO on S1-S6 AND Gen 6/7 best OOD (whichever won higher OOD!)
    g6_ood_sum = _summarize_gen(gen6_ood["episodes"])
    g7_ood_sum = _summarize_gen(gen7_ood["episodes"])
    g7_ext_sum = _summarize_gen(gen7_ext["episodes"])
    g6_ext_sum = _summarize_gen(gen6_ext["episodes"])
    zs_ext_sum = _summarize_gen(zs_ext["episodes"])
    zs_ood_sum = _summarize_gen(zs_ood["episodes"])

    # Load densities from Gen 7 Ext and best OOD (Gen 6 if higher else Gen 7)
    g7_ext_dens, g7_ext_traj = _load_db_episodes(STAGE_V45_DIR / "eval_gen7_ext.db", gen7_ext["episodes"])
    if g7_ood_sum["mean_score"] >= g6_ood_sum["mean_score"]:
        best_ood_tag = "v4.5 G7 OOD"
        best_ood_eps = gen7_ood["episodes"]
        best_ood_db = STAGE_V45_DIR / "eval_gen7_ood.db"
    else:
        best_ood_tag = "v4.5 G6 OOD"
        best_ood_eps = gen6_ood["episodes"]
        best_ood_db = STAGE_V45_DIR / "eval_gen6_ood.db"
    best_ood_dens, best_ood_traj = _load_db_episodes(best_ood_db, best_ood_eps)

    stages: List[Dict[str, Any]] = []
    for entry in hist:
        g = int(entry["generation"])
        base = PART1_DIR if g <= 2 else (PART2_DIR if g <= 5 else V45_DIR)
        can_ep = json.loads((base / f"eval_gen{g}_canonical.json").read_text(encoding="utf-8"))["episodes"]
        ext_ep = json.loads((base / f"eval_gen{g}_extended.json").read_text(encoding="utf-8"))["episodes"]
        ood_ep = json.loads((base / f"eval_gen{g}_ood.json").read_text(encoding="utf-8"))["episodes"]
        stages.append(
            {
                "stage_id": f"gen{g}",
                "short_label": f"G{g}\n({'P' if entry.get('promoted', True) else 'R'})",
                "generation": g,
                "promoted": bool(entry.get("promoted", True)),
                "rollback_reason": entry.get("rollback_reason"),
                "cumulative_gpu_hours": float(entry.get("cumulative_gpu_hours") or 0.0),
                "generation_stats": entry.get("generation_stats") or {},
                "train_best": entry.get("train_best") or {},
                "can": _summarize_gen(can_ep),
                "ext": _summarize_gen(ext_ep),
                "ood": _summarize_gen(ood_ep),
            }
        )
        if g == 5:
            stages.append(
                {
                    "stage_id": "gen5_v45_zs",
                    "short_label": "G5+v4.5\n(ZS)",
                    "generation": 5,
                    "promoted": True,
                    "rollback_reason": None,
                    "cumulative_gpu_hours": float(entry.get("cumulative_gpu_hours") or 0.0),
                    "generation_stats": {},
                    "train_best": {},
                    "can": None,
                    "ext": zs_ext_sum,
                    "ood": zs_ood_sum,
                }
            )

    summary = {
        "stages": stages,
        "zs_ext": zs_ext_sum,
        "zs_ood": zs_ood_sum,
        "gen6_ext": g6_ext_sum,
        "gen6_ood": g6_ood_sum,
        "gen7_ext": g7_ext_sum,
        "gen7_ood": g7_ood_sum,
        "best_ood_tag": best_ood_tag,
        "beso_pareto_canonical": beso["summary"]["canonical_pareto_best"],
        "beso_pareto_ood": beso["summary"]["ood_pareto_best"],
    }
    out_summary = V45_DIR / "v45_gen6_7_audit_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_summary}")

    _render_3view_grid(
        CANONICAL_VIZ_SPECS,
        {e["scenario_id"]: e for e in gen7_ext["episodes"]},
        g7_ext_dens,
        beso_map,
        beso_npz,
        top_tag="v4.5 G7 Ext",
        title="Benchmark Canônico S1–S6 (Padrão 3-Vistas TCC): AlphaBuilder v4.5 Gen 7 Ext vs. BESO 3D Pareto",
        out_path=FIG_DIR / "fig_v45_01_geometry_3view_s1_s6.png",
        figsize=(24.0, 9.2),
    )
    _render_3view_grid(
        OOD_VIZ_SPECS,
        {e["scenario_id"]: e for e in best_ood_eps},
        best_ood_dens,
        beso_map,
        beso_npz,
        top_tag=best_ood_tag,
        title=f"Suite OOD G1–G4 (Padrão 3-Vistas TCC): AlphaBuilder {best_ood_tag} vs. BESO 3D Pareto",
        out_path=FIG_DIR / "fig_v45_02_geometry_3view_ood_g1_g4.png",
        figsize=(16.8, 9.2),
    )
    _render_campaign_arc_and_noise_wall(
        stages,
        beso["summary"]["canonical_pareto_best"],
        beso["summary"]["ood_pareto_best"],
        gen7_ext["episodes"],
        zs_ext["episodes"],
        beso_map,
        FIG_DIR / "fig_v45_03_gen1_to_gen7_and_rigidity_mass_plane.png",
    )


if __name__ == "__main__":
    main()
