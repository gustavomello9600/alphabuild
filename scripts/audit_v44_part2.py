#!/usr/bin/env python3
"""Quantitative and 3-View Orthographic Structural Audit of AlphaBuilder v4.4 Part 2 (Gen 1-5)."""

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
STAGE_OUT_DIR = REPO_ROOT / "data" / "kaggle_stage" / "stage6_v44_part2_out"
FIG_DIR = REPO_ROOT / "docs" / "figures"

HIST_JSON = PART2_DIR / "v44_full_selfplay_evolution_history.json"
GEN5_CAN_JSON = PART2_DIR / "eval_gen5_canonical.json"
GEN5_EXT_JSON = PART2_DIR / "eval_gen5_extended.json"
GEN5_OOD_JSON = PART2_DIR / "eval_gen5_ood.json"

EXT_DB = STAGE_OUT_DIR / "eval_gen5_ext.db"
OOD_DB = STAGE_OUT_DIR / "eval_gen5_ood.db"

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
        "legend.fontsize": 7.5,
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
        "mean_value_bias": float(np.mean(biases)) if biases else None,
        "mean_value_pearson_r": float(np.mean(pearsons)) if pearsons else None,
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


def _render_evolution_and_stop_diagnosis(
    gen_summaries: List[Dict[str, Any]],
    beso_can: Dict[str, Any],
    beso_ood: Dict[str, Any],
    ext_map: Dict[str, Dict[str, Any]],
    trajectories: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Gen 1 -> Gen 5 scores (Ext, OOD, Combo) + MCTS_STOP count on right axis
    gens = [r["generation"] for r in gen_summaries]
    ext_scores = [r["ext"]["mean_score"] for r in gen_summaries]
    ood_scores = [r["ood"]["mean_score"] for r in gen_summaries]
    combo_scores = [0.5 * (e + o) for e, o in zip(ext_scores, ood_scores)]
    stop_counts = [r["ext"]["n_mcts_stop"] for r in gen_summaries]

    ax1.plot(gens, ext_scores, "o-", color="#1D4ED8", lw=2.2, ms=6.8, label="S1–S6 Ext (P2 ≤ 96)")
    ax1.plot(gens, ood_scores, "s-", color="#0F766E", lw=2.2, ms=6.8, label="OOD G1–G4 (generalização)")
    ax1.plot(gens, combo_scores, "D--", color="#334155", lw=1.8, ms=6.0, label="Combo (0,5·Ext + 0,5·OOD)")

    ax1.axhline(float(beso_can["mean_score"]), color="#1D4ED8", ls=":", lw=1.3, alpha=0.75, label=f"BESO 3D Canônico ({beso_can['mean_score']:+.3f})")
    ax1.axhline(float(beso_ood["mean_score"]), color="#0F766E", ls=":", lw=1.3, alpha=0.75, label=f"BESO 3D OOD ({beso_ood['mean_score']:+.3f})")
    ax1.axhline(0.5092, color="#64748B", ls="-.", lw=1.2, alpha=0.8, label="SIMP Contínuo S1–S6 (+0.509)")

    for g, es, os_, cs in zip(gens, ext_scores, ood_scores, combo_scores):
        ax1.annotate(f"{es:+.3f}", (g, es), xytext=(-4, 9), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color="#1E3A8A")
        ood_offsets = {1: (-6, -15), 2: (-8, -14), 3: (-12, -14), 4: (-14, -14), 5: (-12, -14)}
        dx_o, dy_o = ood_offsets.get(g, (0, -14))
        ax1.annotate(f"{os_:+.3f}", (g, os_), xytext=(dx_o, dy_o), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color="#0F766E")

    ax1.set_xticks(gens)
    ax1.set_xticklabels([f"Gen {g}\n({'Prom.' if r['promoted'] else 'Rollb.'})" for g, r in zip(gens, gen_summaries)], fontsize=8.0)
    ax1.set_ylim(-0.10, 0.72)
    ax1.set_ylabel("Score Composto Médio v3.3 (R)")
    ax1.set_title("A. Evolução Gen 1 → Gen 5 (Ext, OOD, Combo) vs. Paradas MCTS_STOP")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.grid(False)
    ax1r.bar(np.array(gens) + 0.24, stop_counts, width=0.22, color="#DC2626", alpha=0.26, edgecolor="#B91C1C", lw=0.8, label="Episódios encerrados por MCTS_STOP (de 6)")
    for g, sc in zip(gens, stop_counts):
        ax1r.text(g + 0.24, sc + 0.14, f"{sc}/6", ha="center", va="bottom", fontsize=7.2, color="#991B1B", fontweight="bold")
    ax1r.set_ylim(0, 7.6)
    ax1r.set_ylabel("Términos por MCTS_STOP em S1–S6 (n/6)", color="#991B1B")
    ax1r.tick_params(axis="y", colors="#991B1B")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", fontsize=6.6, ncol=2)

    # Panel B: Gen 5 Ext Phase-2 volume trajectories showing 6/6 premature MCTS_STOP + overweight plateau
    ax2.axhspan(10.5, 13.0, color="#CCFBF1", alpha=0.55, label="Banda BESO 3D Pareto (10,5%–13,0%)")
    palette = {
        "S1_cantilever_long_center": ("#DC2626", "-"),
        "S2_cantilever_tip_bottom": ("#D97706", "--"),
        "S3_cantilever_midspan_top": ("#0F766E", "-"),
        "S4_rail_xy_center": ("#7C3AED", "-."),
        "S5_rail_xy_3d_eccentric": ("#2563EB", "-"),
        "S6_short_deep_clamp": ("#059669", "--"),
    }
    label_offsets = {
        "S1_cantilever_long_center": (6, -10),
        "S2_cantilever_tip_bottom": (6, 6),
        "S3_cantilever_midspan_top": (12, 10),
        "S4_rail_xy_center": (6, 0),
        "S5_rail_xy_3d_eccentric": (6, 4),
        "S6_short_deep_clamp": (6, -8),
    }
    for sid, _, _, _, _ in CANONICAL_VIZ_SPECS:
        traj = trajectories[sid]
        ep = ext_map[sid]
        col, ls = palette[sid]
        # Exclude trailing rollback/duplicate empty row so curve shows actual trajectory up to STOP
        p2x = [t["p2_step"] for t in traj]
        vols = [t["volume"] * 100.0 for t in traj]
        short = sid.split("_")[0]
        add_s = sum(1 for t in traj if t["n_add"] > 0)
        rem_s = sum(1 for t in traj if t["n_rem"] > 0)
        ax2.plot(p2x, vols, linestyle=ls, color=col, lw=1.9, label=f"{short} (ADD={add_s}, REM={rem_s} passos)")
        ax2.scatter([p2x[-1]], [vols[-1]], color=col, marker="X", s=54, zorder=6, edgecolors="white", linewidths=0.7)
        dx, dy = label_offsets[sid]
        ax2.annotate(
            f"{short}: {vols[-1]:.1f}% (P2={ep['phase2_steps_run']}, STOP)",
            xy=(p2x[-1], vols[-1]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.9,
            fontweight="bold",
            color=col,
            va="center",
        )

    ax2.axvline(96, color="#475569", ls=":", lw=1.2, label="Orçamento disponível (P2 = 96)")
    ax2.set_xlim(0, 118)
    ax2.set_ylim(3.5, 20.5)
    ax2.set_xlabel("Passo na Fase 2 (P2 = 1 .. 96)")
    ax2.set_ylabel("Fração Volumétrica Sólida V (%)")
    ax2.set_title("B. Trajetórias de Volume na Fase 2 (v4.4 Gen 5 Ext — 6/6 MCTS_STOP)")
    ax2.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", fontsize=6.6)

    fig.suptitle("v4.4 Campanha Completa (Gen 1–5): Salto OOD (+0,4293) vs. Gargalo de Parada Prematura MCTS_STOP em S1–S6", y=1.02)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    hist = json.loads(HIST_JSON.read_text(encoding="utf-8"))
    gen5_can = json.loads(GEN5_CAN_JSON.read_text(encoding="utf-8"))
    gen5_ext = json.loads(GEN5_EXT_JSON.read_text(encoding="utf-8"))
    gen5_ood = json.loads(GEN5_OOD_JSON.read_text(encoding="utf-8"))

    beso = json.loads(BESO_JSON.read_text(encoding="utf-8"))
    beso_npz = np.load(BESO_NPZ)
    ga2 = json.loads(GATE_A2_JSON.read_text(encoding="utf-8"))
    v43 = json.loads(V43_JSON.read_text(encoding="utf-8"))

    beso_map = {sc["scenario_id"]: sc["pareto_best"] for sc in beso["scenarios"]}
    ext_map = {ep["scenario_id"]: ep for ep in gen5_ext["episodes"]}
    ood_map = {ep["scenario_id"]: ep for ep in gen5_ood["episodes"]}

    ext_dens, ext_traj = _load_db_episodes(EXT_DB, gen5_ext["episodes"])
    ood_dens, ood_traj = _load_db_episodes(OOD_DB, gen5_ood["episodes"])

    gen_summaries: List[Dict[str, Any]] = []
    for entry in hist:
        g = int(entry["generation"])
        base = PART1_DIR if g <= 2 else PART2_DIR
        can_ep = json.loads((base / f"eval_gen{g}_canonical.json").read_text(encoding="utf-8"))["episodes"]
        ext_ep = json.loads((base / f"eval_gen{g}_extended.json").read_text(encoding="utf-8"))["episodes"]
        ood_ep = json.loads((base / f"eval_gen{g}_ood.json").read_text(encoding="utf-8"))["episodes"]
        gen_summaries.append(
            {
                "generation": g,
                "promoted": bool(entry.get("promoted", True)),
                "rollback_reason": entry.get("rollback_reason"),
                "elapsed_sec": float(entry.get("elapsed_sec") or 0.0),
                "gen_gpu_hours": float(entry.get("gen_gpu_hours") or 0.0),
                "cumulative_gpu_hours": float(entry.get("cumulative_gpu_hours") or 0.0),
                "generation_stats": entry.get("generation_stats") or {},
                "train_best": entry.get("train_best") or {},
                "can": _summarize_gen(can_ep),
                "ext": _summarize_gen(ext_ep),
                "ood": _summarize_gen(ood_ep),
            }
        )

    per_scenario: List[Dict[str, Any]] = []
    for suite_lbl, ep_list, traj_map in (
        ("canonical_ext", gen5_ext["episodes"], ext_traj),
        ("ood", gen5_ood["episodes"], ood_traj),
    ):
        for ep in ep_list:
            sid = ep["scenario_id"]
            bp = beso_map[sid]
            bg = bp["geometry"]
            g = ep["geometry"]
            md = ep["mcts_diagnostics"]
            vc = ep.get("value_calibration_p2") or {}
            tr = traj_map[sid]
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
                    "p2_add_steps": sum(1 for t in tr if t["n_add"] > 0),
                    "p2_rem_steps": sum(1 for t in tr if t["n_rem"] > 0),
                    "p2_add_voxels": int(md["p2_add_actions_total"]),
                    "p2_rem_voxels": int(md["p2_rem_actions_total"]),
                    "end_reason": str(ep["end_reason"]),
                    "value_bias": vc.get("bias_net_minus_fem"),
                    "value_pearson_r": vc.get("pearson_r"),
                    "beats_beso_score": bool(float(ep["final_score"]) > float(bp["total_score"])),
                    "beats_beso_compliance": bool(float(ep["final_compliance"]) < float(bp["compliance"])),
                }
            )

    summary = {
        "history_generations": len(hist),
        "v43_gen8_ext": v43["eval_tags"]["SP_GEN8_EXT"],
        "gate_a2_noswap_can": ga2["variants"]["noswap"]["canonical"],
        "gate_a2_noswap_ood": ga2["variants"]["noswap"]["ood"],
        "gate_a2_noswap_sed_can": ga2["variants"]["noswap_sed"]["canonical"],
        "gate_a2_noswap_sed_ood": ga2["variants"]["noswap_sed"]["ood"],
        "generations": gen_summaries,
        "gen5_canonical_summary": _summarize_gen(gen5_can["episodes"]),
        "gen5_extended_summary": _summarize_gen(gen5_ext["episodes"]),
        "gen5_ood_summary": _summarize_gen(gen5_ood["episodes"]),
        "beso_pareto_canonical": beso["summary"]["canonical_pareto_best"],
        "beso_pareto_ood": beso["summary"]["ood_pareto_best"],
        "per_scenario_gen5": per_scenario,
    }

    PART2_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = PART2_DIR / "v44_part2_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {summary_path}")

    _render_3view_grid(
        CANONICAL_VIZ_SPECS,
        ext_map,
        ext_dens,
        beso_map,
        beso_npz,
        top_tag="v4.4 G5 Ext",
        title="Benchmark Canônico S1–S6 (Padrão 3-Vistas TCC): AlphaBuilder v4.4 Gen 5 Ext vs. BESO 3D Pareto",
        out_path=FIG_DIR / "fig_v44_p2_01_geometry_3view_s1_s6.png",
        figsize=(24.0, 9.2),
    )
    _render_3view_grid(
        OOD_VIZ_SPECS,
        ood_map,
        ood_dens,
        beso_map,
        beso_npz,
        top_tag="v4.4 G5 OOD",
        title="Suite OOD G1–G4 (Padrão 3-Vistas TCC): AlphaBuilder v4.4 Gen 5 OOD vs. BESO 3D Pareto",
        out_path=FIG_DIR / "fig_v44_p2_02_geometry_3view_ood_g1_g4.png",
        figsize=(16.8, 9.2),
    )
    _render_evolution_and_stop_diagnosis(
        gen_summaries,
        beso["summary"]["canonical_pareto_best"],
        beso["summary"]["ood_pareto_best"],
        ext_map,
        ext_traj,
        FIG_DIR / "fig_v44_p2_03_gen1_to_gen5_and_stop_diagnosis.png",
    )


if __name__ == "__main__":
    main()
