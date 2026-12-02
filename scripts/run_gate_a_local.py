#!/usr/bin/env python3
"""Turnkey Local Gate A (v4.4 MCTS A/B/C) Benchmark Runner & Report Builder.

Evaluates an existing checkpoint (0 GPU-h retraining) across up to three Stage 6 v4.4
MCTS variants with fixed support->load Phase-1 rules and unlocked Phase-2 refinement:
  - `noswap`:   --v44-mcts --no-swap-macro        (pure ADD & pure REM batches only)
  - `swap`:     --v44-mcts                        (pure ADD/REM + mixed SWAP macro)
  - `swap_sed`: --v44-mcts --sed-guided-candidates (SWAP + root DOLFINx SED candidates)

Outputs Studio-compatible SQLite DBs in `--db-dir` (for side-by-side 3D inspection
against BESO 3D) and compact git-trackable reports in `--out-dir`:
  - `gate_a_local_summary.json` (100% snake_case metrics & Gate A pass/fail)
  - `gate_a_local_report.md`    (comparative tables vs BESO 3D Pareto & v4.3 Gen 8)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BESO_PATH = REPO_ROOT / "data" / "analysis" / "beso3d_benchmark_results.json"
DEFAULT_V43_PATH = REPO_ROOT / "data" / "analysis" / "v43_campaign_metrics.json"

VARIANT_FLAGS: Dict[str, List[str]] = {
    "noswap": ["--v44-mcts", "--no-swap-macro"],
    "swap": ["--v44-mcts"],
    "swap_sed": ["--v44-mcts", "--sed-guided-candidates"],
    "noswap_sed": ["--v44-mcts", "--no-swap-macro", "--sed-guided-candidates"],
    "v43_baseline": ["--v43-mcts"],
}

CHECKPOINT_SEARCH_CANDIDATES: Tuple[str, ...] = (
    "checkpoints/v43_gen8/v43_full_phys_uvit_selfplay_gen8.pt",
    "data/kaggle_stage/stage6_v43_full_out/v43_full_phys_uvit_selfplay_gen8.pt",
    "checkpoints/v42_gen7/v42_full_phys_uvit_selfplay_gen7.pt",
    "checkpoints/v42_gen6/v42_full_phys_uvit_selfplay_gen6.pt",
    "data/kaggle_stage/stage6_v42_full_out/v42_full_phys_uvit_selfplay_gen6.pt",
    "checkpoints/stage6_v42_full/v42_full_phys_uvit_selfplay_gen6.pt",
)


def resolve_checkpoint(path_arg: Optional[Path]) -> Path:
    """Locate neural checkpoint cleanly or raise actionable download instructions."""
    if path_arg is not None:
        p = path_arg if path_arg.is_absolute() else (REPO_ROOT / path_arg)
        if not p.exists():
            raise FileNotFoundError(
                f"Checkpoint nao encontrado em {p}.\n"
                "Baixe apenas o v4.3 Gen 8 (19.7 MB) com:\n"
                '  kaggle kernels output gustavomello9600/alphabuilder-v4-3-stage-6-full -p checkpoints/v43_gen8 --file-pattern "^v43_full_phys_uvit_selfplay_gen8\\.pt$"'
            )
        return p

    for rel in CHECKPOINT_SEARCH_CANDIDATES:
        cand = REPO_ROOT / rel
        if cand.exists():
            return cand

    searched = ", ".join(CHECKPOINT_SEARCH_CANDIDATES[:4])
    raise FileNotFoundError(
        f"Nenhum checkpoint encontrado automaticamente ({searched}).\n"
        "Baixe apenas o v4.3 Gen 8 (19.7 MB) com:\n"
        '  kaggle kernels output gustavomello9600/alphabuilder-v4-3-stage-6-full -p checkpoints/v43_gen8 --file-pattern "^v43_full_phys_uvit_selfplay_gen8\\.pt$"\n'
        "Ou passe --checkpoint <caminho/arquivo.pt>."
    )


def _safe_mean(vals: List[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return (sum(clean) / len(clean)) if clean else None


def _round_opt(val: Optional[float], ndigits: int = 4) -> Optional[float]:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), ndigits)


def _load_beso_reference(beso_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if beso_path is None or not beso_path.exists():
        return {}
    raw = json.loads(beso_path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for sc in raw.get("scenarios", []):
        sid = sc.get("scenario_id")
        if not sid:
            continue
        pb = sc.get("pareto_best") or {}
        iv = sc.get("iso_v") or {}
        pb_geom = pb.get("geometry") or {}
        out[sid] = {
            "suite": sc.get("suite", "canonical" if sid.startswith("S") else "ood"),
            "pareto_score": pb.get("total_score"),
            "pareto_compliance": pb.get("compliance"),
            "pareto_volume_pct": (float(pb["volume_fraction"]) * 100.0)
            if pb.get("volume_fraction") is not None
            else None,
            "pareto_hollow_xy_pct": (float(pb_geom["hollow_ratio_xy"]) * 100.0)
            if pb_geom.get("hollow_ratio_xy") is not None
            else None,
            "pareto_inertia_y": pb_geom.get("inertia_y_norm"),
            "iso_v_compliance": iv.get("compliance"),
        }
    return out


def _load_v43_reference(v43_path: Optional[Path]) -> Dict[str, Any]:
    if v43_path is None or not v43_path.exists():
        return {}
    raw = json.loads(v43_path.read_text(encoding="utf-8"))
    eval_tags = raw.get("eval_tags") or {}
    out: Dict[str, Any] = {}
    for tag_key, out_key in (("SP_GEN8_EXT", "sp_gen8_ext"), ("SP_GEN8_OOD", "sp_gen8_ood")):
        tag_data = eval_tags.get(tag_key)
        if not isinstance(tag_data, dict):
            continue
        sc_map = tag_data.get("scenarios") or {}
        out[out_key] = {
            "n": tag_data.get("n"),
            "mean_score": tag_data.get("mean_score"),
            "mean_compliance": tag_data.get("mean_compliance"),
            "mean_volume_pct": tag_data.get("mean_volume_pct"),
            "mean_hollow_xy_pct": tag_data.get("mean_hollow_xy_pct"),
            "scenarios": sc_map,
        }
    return out


def _summarize_episodes(
    episodes: List[Dict[str, Any]],
    beso_ref: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {
            "n_scenarios": 0,
            "n_connected": 0,
            "mean_score": None,
            "mean_best_score": None,
            "mean_compliance": None,
            "mean_best_compliance": None,
            "mean_volume_pct": None,
            "mean_hollow_xy_pct": None,
            "mean_inertia_y": None,
            "mean_p1_steps": None,
            "mean_p2_steps": None,
            "total_p2_add": 0,
            "total_p2_rem": 0,
            "total_tree_reuse_hits": 0,
            "total_trust_rejects": 0,
            "total_rollbacks_to_best": 0,
            "restored_best_final_count": 0,
            "beats_beso_score_count": 0,
            "beats_beso_compliance_count": 0,
            "mean_elapsed_sec": None,
            "end_reasons": {},
        }

    scores: List[float] = []
    best_scores: List[float] = []
    comps: List[float] = []
    best_comps: List[float] = []
    vols: List[float] = []
    hollows: List[float] = []
    inertias: List[float] = []
    p1_steps: List[float] = []
    p2_steps: List[float] = []
    elapseds: List[float] = []
    total_add = 0
    total_rem = 0
    total_reuse = 0
    total_rejects = 0
    total_rollbacks = 0
    restored_final_count = 0
    n_conn = 0
    beats_score = 0
    beats_comp = 0
    end_reasons: Dict[str, int] = {}

    for ep in episodes:
        sid = str(ep.get("scenario_id", ""))
        geom = ep.get("geometry") or {}
        mcts_diag = ep.get("mcts_diagnostics") or {}

        if ep.get("connected_final"):
            n_conn += 1
        if ep.get("final_score") is not None:
            scores.append(float(ep["final_score"]))
        if ep.get("best_score") is not None:
            best_scores.append(float(ep["best_score"]))
        elif ep.get("final_score") is not None:
            best_scores.append(float(ep["final_score"]))

        if ep.get("final_compliance") is not None:
            comps.append(float(ep["final_compliance"]))
        bc = ep.get("best_compliance") or ep.get("best_p2_compliance") or ep.get("final_compliance")
        if bc is not None:
            best_comps.append(float(bc))
        if ep.get("final_volume") is not None:
            vols.append(float(ep["final_volume"]) * 100.0)
        if geom.get("hollow_ratio_xy") is not None:
            hollows.append(float(geom["hollow_ratio_xy"]) * 100.0)
        if geom.get("inertia_y_norm") is not None:
            inertias.append(float(geom["inertia_y_norm"]))
        if ep.get("phase1_steps_to_connect") is not None:
            p1_steps.append(float(ep["phase1_steps_to_connect"]))
        if ep.get("phase2_steps_run") is not None:
            p2_steps.append(float(ep["phase2_steps_run"]))
        if ep.get("elapsed_sec") is not None:
            elapseds.append(float(ep["elapsed_sec"]))

        total_add += int(mcts_diag.get("p2_add_actions_total") or 0)
        total_rem += int(mcts_diag.get("p2_rem_actions_total") or 0)
        total_reuse += int(mcts_diag.get("tree_reuse_hits") or 0)
        total_rejects += int(mcts_diag.get("trust_rejects") or 0)
        total_rollbacks += int(mcts_diag.get("rollbacks_to_best") or 0)
        if mcts_diag.get("restored_best_final"):
            restored_final_count += 1

        er = str(ep.get("end_reason") or "UNKNOWN")
        end_reasons[er] = end_reasons.get(er, 0) + 1

        ref = beso_ref.get(sid)
        if ref and ep.get("connected_final"):
            fs = ep.get("final_score")
            fc = ep.get("final_compliance")
            if fs is not None and ref.get("pareto_score") is not None and float(fs) > float(ref["pareto_score"]):
                beats_score += 1
            if fc is not None and ref.get("pareto_compliance") is not None and float(fc) < float(ref["pareto_compliance"]):
                beats_comp += 1

    return {
        "n_scenarios": n,
        "n_connected": n_conn,
        "mean_score": _round_opt(_safe_mean(scores), 4),
        "mean_best_score": _round_opt(_safe_mean(best_scores), 4),
        "mean_compliance": _round_opt(_safe_mean(comps), 2),
        "mean_best_compliance": _round_opt(_safe_mean(best_comps), 2),
        "mean_volume_pct": _round_opt(_safe_mean(vols), 2),
        "mean_hollow_xy_pct": _round_opt(_safe_mean(hollows), 2),
        "mean_inertia_y": _round_opt(_safe_mean(inertias), 4),
        "mean_p1_steps": _round_opt(_safe_mean(p1_steps), 1),
        "mean_p2_steps": _round_opt(_safe_mean(p2_steps), 1),
        "total_p2_add": total_add,
        "total_p2_rem": total_rem,
        "total_tree_reuse_hits": total_reuse,
        "total_trust_rejects": total_rejects,
        "total_rollbacks_to_best": total_rollbacks,
        "restored_best_final_count": restored_final_count,
        "beats_beso_score_count": beats_score,
        "beats_beso_compliance_count": beats_comp,
        "mean_elapsed_sec": _round_opt(_safe_mean(elapseds), 1),
        "end_reasons": end_reasons,
    }


def _evaluate_gate_a(canonical_summary: Dict[str, Any]) -> Dict[str, Any]:
    n = int(canonical_summary.get("n_scenarios") or 0)
    n_conn = int(canonical_summary.get("n_connected") or 0)
    hollow = canonical_summary.get("mean_hollow_xy_pct")
    score = canonical_summary.get("mean_score")
    comp = canonical_summary.get("mean_compliance")
    beats_beso = int(canonical_summary.get("beats_beso_score_count") or 0)

    g_conn = n > 0 and n_conn == n
    g_hollow = hollow is not None and float(hollow) >= 15.0
    g_score = score is not None and float(score) >= 0.520
    g_beso_or_c = beats_beso >= 1 or (comp is not None and float(comp) <= 550.0)
    return {
        "gate_conn_100pct": g_conn,
        "gate_a1_hollow_ge_15pct": g_hollow,
        "gate_a2_score_ge_052": g_score,
        "gate_a3_beat_beso_or_comp_le_550": g_beso_or_c,
        "passed_gate_a": bool(g_conn and g_hollow and g_score and g_beso_or_c),
    }


def _compute_suite_delta(a_sum: Dict[str, Any], b_sum: Dict[str, Any]) -> Dict[str, Any]:
    """Compute metric delta (A minus B) cleanly."""
    def _d(k: str, nd: int = 4) -> Optional[float]:
        va, vb = a_sum.get(k), b_sum.get(k)
        if va is None or vb is None:
            return None
        return round(float(va) - float(vb), nd)

    return {
        "delta_mean_score": _d("mean_score", 4),
        "delta_mean_compliance": _d("mean_compliance", 2),
        "delta_mean_volume_pct": _d("mean_volume_pct", 2),
        "delta_mean_hollow_xy_pct": _d("mean_hollow_xy_pct", 2),
        "delta_mean_inertia_y": _d("mean_inertia_y", 4),
        "delta_mean_p2_steps": _d("mean_p2_steps", 1),
    }


def build_gate_a_report(
    variant_payloads: Dict[str, Dict[str, Any]],
    beso_path: Optional[Path] = DEFAULT_BESO_PATH,
    v43_path: Optional[Path] = DEFAULT_V43_PATH,
) -> Tuple[Dict[str, Any], str]:
    """Aggregate Gate A variant JSON payloads and build summary JSON + Markdown report."""
    beso_ref = _load_beso_reference(beso_path)
    v43_ref = _load_v43_reference(v43_path)

    variants_out: Dict[str, Any] = {}
    scenario_rows: Dict[str, Dict[str, Any]] = {}

    for vname, payload in variant_payloads.items():
        eps = list(payload.get("episodes") or [])
        can_eps = [e for e in eps if str(e.get("scenario_id", "")).startswith("S")]
        ood_eps = [e for e in eps if not str(e.get("scenario_id", "")).startswith("S")]

        can_sum = _summarize_episodes(can_eps, beso_ref)
        ood_sum = _summarize_episodes(ood_eps, beso_ref)
        all_sum = _summarize_episodes(eps, beso_ref)
        gate_target = can_sum if can_eps else all_sum
        gate_res = _evaluate_gate_a(gate_target)

        variants_out[vname] = {
            "checkpoint": payload.get("checkpoint"),
            "device": payload.get("device"),
            "num_simulations": payload.get("num_simulations"),
            "max_phase2_steps": payload.get("max_phase2_steps"),
            "v44_mcts": payload.get("v44_mcts"),
            "allow_swap_macro": payload.get("allow_swap_macro"),
            "sed_guided_candidates": payload.get("sed_guided_candidates"),
            "forbid_p1_remove": payload.get("forbid_p1_remove"),
            "canonical": can_sum,
            "ood": ood_sum,
            "all": all_sum,
            "gate_a": gate_res,
        }

        for ep in eps:
            sid = str(ep.get("scenario_id", ""))
            geom = ep.get("geometry") or {}
            md = ep.get("mcts_diagnostics") or {}
            scenario_rows.setdefault(sid, {})[vname] = {
                "connected": bool(ep.get("connected_final")),
                "final_score": _round_opt(ep.get("final_score"), 4),
                "best_score": _round_opt(ep.get("best_score"), 4),
                "final_compliance": _round_opt(ep.get("final_compliance"), 2),
                "best_compliance": _round_opt(ep.get("best_compliance") or ep.get("final_compliance"), 2),
                "volume_pct": _round_opt(float(ep["final_volume"]) * 100.0, 2)
                if ep.get("final_volume") is not None
                else None,
                "hollow_xy_pct": _round_opt(float(geom["hollow_ratio_xy"]) * 100.0, 1)
                if geom.get("hollow_ratio_xy") is not None
                else None,
                "inertia_y": _round_opt(geom.get("inertia_y_norm"), 4),
                "p1_steps": ep.get("phase1_steps_to_connect"),
                "p2_steps": ep.get("phase2_steps_run"),
                "p2_add": int(md.get("p2_add_actions_total") or 0),
                "p2_rem": int(md.get("p2_rem_actions_total") or 0),
                "tree_reuse_hits": int(md.get("tree_reuse_hits") or 0),
                "trust_rejects": int(md.get("trust_rejects") or 0),
                "rollbacks_to_best": int(md.get("rollbacks_to_best") or 0),
                "restored_best_final": bool(md.get("restored_best_final")),
                "end_reason": ep.get("end_reason"),
                "elapsed_sec": ep.get("elapsed_sec"),
            }

    pairwise: Dict[str, Any] = {}
    for pair_key, a_name, b_name in (
        ("noswap_sed_minus_noswap", "noswap_sed", "noswap"),
        ("swap_minus_noswap", "swap", "noswap"),
        ("swap_sed_minus_swap", "swap_sed", "swap"),
        ("swap_sed_minus_noswap", "swap_sed", "noswap"),
    ):
        if a_name in variants_out and b_name in variants_out:
            pairwise[pair_key] = {
                "canonical": _compute_suite_delta(
                    variants_out[a_name]["canonical"], variants_out[b_name]["canonical"]
                ),
                "ood": _compute_suite_delta(
                    variants_out[a_name]["ood"], variants_out[b_name]["ood"]
                ),
                "all": _compute_suite_delta(
                    variants_out[a_name]["all"], variants_out[b_name]["all"]
                ),
            }

    beso_can_list = [v for v in beso_ref.values() if v.get("suite") == "canonical"]
    beso_ood_list = [v for v in beso_ref.values() if v.get("suite") == "ood"]
    beso_baselines = {
        "canonical_pareto": {
            "n": len(beso_can_list),
            "mean_score": _round_opt(_safe_mean([x["pareto_score"] for x in beso_can_list if x.get("pareto_score") is not None]), 4),
            "mean_compliance": _round_opt(_safe_mean([x["pareto_compliance"] for x in beso_can_list if x.get("pareto_compliance") is not None]), 2),
            "mean_volume_pct": _round_opt(_safe_mean([x["pareto_volume_pct"] for x in beso_can_list if x.get("pareto_volume_pct") is not None]), 2),
            "mean_hollow_xy_pct": _round_opt(_safe_mean([x["pareto_hollow_xy_pct"] for x in beso_can_list if x.get("pareto_hollow_xy_pct") is not None]), 1),
        },
        "ood_pareto": {
            "n": len(beso_ood_list),
            "mean_score": _round_opt(_safe_mean([x["pareto_score"] for x in beso_ood_list if x.get("pareto_score") is not None]), 4),
            "mean_compliance": _round_opt(_safe_mean([x["pareto_compliance"] for x in beso_ood_list if x.get("pareto_compliance") is not None]), 2),
            "mean_volume_pct": _round_opt(_safe_mean([x["pareto_volume_pct"] for x in beso_ood_list if x.get("pareto_volume_pct") is not None]), 2),
            "mean_hollow_xy_pct": _round_opt(_safe_mean([x["pareto_hollow_xy_pct"] for x in beso_ood_list if x.get("pareto_hollow_xy_pct") is not None]), 1),
        },
    }

    best_variant: Optional[str] = None
    best_val = -float("inf")
    for vname, vdata in variants_out.items():
        cs = vdata["canonical"] if vdata["canonical"]["n_scenarios"] > 0 else vdata["all"]
        sc = cs.get("mean_score")
        if sc is not None and float(sc) > best_val:
            best_val = float(sc)
            best_variant = vname

    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "variants": variants_out,
        "pairwise_deltas": pairwise,
        "beso3d_reference": {
            "summary": beso_baselines,
            "per_scenario": beso_ref,
        },
        "v43_reference": {
            k: {kk: vv for kk, vv in v.items() if kk != "scenarios"}
            for k, v in v43_ref.items()
        },
        "per_scenario": scenario_rows,
        "best_variant": best_variant,
        "any_passed_gate_a": any(v["gate_a"]["passed_gate_a"] for v in variants_out.values()),
    }

    report_md = _format_markdown_report(summary, variants_out, pairwise, beso_baselines, beso_ref, v43_ref)
    return summary, report_md


def _fmt(val: Any, fmt_str: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "---"
    return f"{float(val):{fmt_str}}{suffix}"


def _format_markdown_report(
    summary: Dict[str, Any],
    variants_out: Dict[str, Any],
    pairwise: Dict[str, Any],
    beso_baselines: Dict[str, Any],
    beso_ref: Dict[str, Dict[str, Any]],
    v43_ref: Dict[str, Any],
) -> str:
    lines: List[str] = [
        "# Gate A Local — Relatorio A/B/C (AlphaBuilder v4.4 MCTS Desbloqueado)",
        "",
        f"Gerado em `{summary['generated_at_utc']}` | Melhor variante: **`{summary.get('best_variant') or '---'}`** | "
        f"Gate A aprovado por alguma variante: **{'SIM' if summary.get('any_passed_gate_a') else 'NAO'}**",
        "",
        "## 1. Resumo Agregado — Cenarios Canonicos (`S1–S6`)",
        "",
        "| Variante | Conn | Score (fin / best) | C medio (fin / best J) | V (%) | Hollow XY (%) | Iy | Passos P2 | P2 ADD/REM | Rollbacks | Vence BESO (Score / C) | Gate A |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    v43_ext = v43_ref.get("sp_gen8_ext") or {}
    if v43_ext:
        lines.append(
            f"| *Ref: v4.3 Gen 8 EXT* | {v43_ext.get('n', '---')}/{v43_ext.get('n', '---')} | "
            f"{_fmt(v43_ext.get('mean_score'), '.4f')} | {_fmt(v43_ext.get('mean_compliance'), '.1f')} | "
            f"{_fmt(v43_ext.get('mean_volume_pct'), '.2f')} | {_fmt(v43_ext.get('mean_hollow_xy_pct'), '.1f')} | "
            "--- | --- | --- | --- | --- | --- |"
        )
    bc = beso_baselines.get("canonical_pareto") or {}
    if bc.get("n"):
        lines.append(
            f"| *Ref: BESO 3D Pareto* | {bc['n']}/{bc['n']} | "
            f"{_fmt(bc.get('mean_score'), '.4f')} | {_fmt(bc.get('mean_compliance'), '.1f')} | "
            f"{_fmt(bc.get('mean_volume_pct'), '.2f')} | {_fmt(bc.get('mean_hollow_xy_pct'), '.1f')} | "
            "--- | --- | --- | --- | --- | *Alvo* |"
        )

    for vname, vdata in variants_out.items():
        cs = vdata["canonical"]
        g = vdata["gate_a"]
        gate_tag = "PASS" if g["passed_gate_a"] else "FAIL"
        lines.append(
            f"| `{vname}` | {cs['n_connected']}/{cs['n_scenarios']} | "
            f"{_fmt(cs.get('mean_score'), '.4f')} / {_fmt(cs.get('mean_best_score'), '.4f')} | "
            f"{_fmt(cs.get('mean_compliance'), '.1f')} / {_fmt(cs.get('mean_best_compliance'), '.1f')} | "
            f"{_fmt(cs.get('mean_volume_pct'), '.2f')} | {_fmt(cs.get('mean_hollow_xy_pct'), '.1f')} | "
            f"{_fmt(cs.get('mean_inertia_y'), '.4f')} | {_fmt(cs.get('mean_p2_steps'), '.1f')} | "
            f"{cs['total_p2_add']}/{cs['total_p2_rem']} | {cs.get('total_rollbacks_to_best', 0)} | "
            f"{cs['beats_beso_score_count']} / {cs['beats_beso_compliance_count']} | **{gate_tag}** |"
        )

    has_ood = any(v["ood"]["n_scenarios"] > 0 for v in variants_out.values())
    if has_ood:
        lines.extend([
            "",
            "## 2. Resumo Agregado — Generalizacao OOD (`G1–G4`)",
            "",
            "| Variante | Conn | Score (fin / best) | C medio (fin / best J) | V (%) | Hollow XY (%) | Iy | Passos P2 | P2 ADD/REM | Vence BESO (Score / C) |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        v43_ood = v43_ref.get("sp_gen8_ood") or {}
        if v43_ood:
            lines.append(
                f"| *Ref: v4.3 Gen 8 OOD* | --- | {_fmt(v43_ood.get('mean_score'), '.4f')} | "
                f"{_fmt(v43_ood.get('mean_compliance'), '.1f')} | {_fmt(v43_ood.get('mean_volume_pct'), '.2f')} | "
                f"{_fmt(v43_ood.get('mean_hollow_xy_pct'), '.1f')} | --- | --- | --- | --- |"
            )
        bo = beso_baselines.get("ood_pareto") or {}
        if bo.get("n"):
            lines.append(
                f"| *Ref: BESO 3D OOD* | {bo['n']}/{bo['n']} | {_fmt(bo.get('mean_score'), '.4f')} | "
                f"{_fmt(bo.get('mean_compliance'), '.1f')} | {_fmt(bo.get('mean_volume_pct'), '.2f')} | "
                f"{_fmt(bo.get('mean_hollow_xy_pct'), '.1f')} | --- | --- | --- | *Alvo* |"
            )
        for vname, vdata in variants_out.items():
            os_d = vdata["ood"]
            if os_d["n_scenarios"] == 0:
                continue
            lines.append(
                f"| `{vname}` | {os_d['n_connected']}/{os_d['n_scenarios']} | "
                f"{_fmt(os_d.get('mean_score'), '.4f')} / {_fmt(os_d.get('mean_best_score'), '.4f')} | "
                f"{_fmt(os_d.get('mean_compliance'), '.1f')} / {_fmt(os_d.get('mean_best_compliance'), '.1f')} | "
                f"{_fmt(os_d.get('mean_volume_pct'), '.2f')} | {_fmt(os_d.get('mean_hollow_xy_pct'), '.1f')} | "
                f"{_fmt(os_d.get('mean_inertia_y'), '.4f')} | {_fmt(os_d.get('mean_p2_steps'), '.1f')} | "
                f"{os_d['total_p2_add']}/{os_d['total_p2_rem']} | "
                f"{os_d['beats_beso_score_count']} / {os_d['beats_beso_compliance_count']} |"
            )

    if pairwise:
        lines.extend([
            "",
            "## 3. Deltas Diretos (SWAP vs NO-SWAP e +SED)",
            "",
            "| Comparacao | Suite | dScore | dCompliance (J) | dVolume (%) | dHollow XY (%) | dIy |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for pname, psuites in pairwise.items():
            for skey in ("canonical", "ood"):
                d = psuites.get(skey) or {}
                if d.get("delta_mean_score") is None:
                    continue
                lines.append(
                    f"| `{pname}` | `{skey}` | "
                    f"{_fmt(d.get('delta_mean_score'), '+.4f')} | "
                    f"{_fmt(d.get('delta_mean_compliance'), '+.2f')} | "
                    f"{_fmt(d.get('delta_mean_volume_pct'), '+.2f')} | "
                    f"{_fmt(d.get('delta_mean_hollow_xy_pct'), '+.1f')} | "
                    f"{_fmt(d.get('delta_mean_inertia_y'), '+.4f')} |"
                )

    vnames = list(variants_out.keys())
    lines.extend([
        "",
        "## 4. Quebra por Cenario",
        "",
        "| Cenario | Ref BESO (Score / C / Hol%) | " + " | ".join(f"`{v}` (Score / C / V% / Hol% / P2)" for v in vnames) + " |",
        "| --- | :---: | " + " | ".join(":---:" for _ in vnames) + " |",
    ])
    for sid in sorted(summary["per_scenario"].keys()):
        b = beso_ref.get(sid) or {}
        b_cell = f"{_fmt(b.get('pareto_score'), '.4f')} / {_fmt(b.get('pareto_compliance'), '.1f')} / {_fmt(b.get('pareto_hollow_xy_pct'), '.1f')}%"
        cells: List[str] = []
        for v in vnames:
            r = summary["per_scenario"][sid].get(v)
            if not r:
                cells.append("---")
            else:
                cells.append(
                    f"{_fmt(r.get('final_score'), '+.4f')} / {_fmt(r.get('final_compliance'), '.1f')} / "
                    f"{_fmt(r.get('volume_pct'), '.1f')}% / {_fmt(r.get('hollow_xy_pct'), '.1f')}% / {r.get('p2_steps', '---')}"
                )
        lines.append(f"| `{sid}` | {b_cell} | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local Gate A (v4.4 MCTS A/B/C) benchmark suite.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to checkpoint (.pt)")
    parser.add_argument(
        "--variants",
        type=str,
        default="noswap,swap,swap_sed",
        help="Comma-separated variants from {noswap,swap,swap_sed,noswap_sed,v43_baseline}",
    )
    parser.add_argument("--suite", type=str, default="both", choices=["canonical", "ood", "both"])
    parser.add_argument("--scenarios", type=str, default="", help="Optional comma-separated scenario IDs")
    parser.add_argument("--device", type=str, default="auto", help="Torch/XPU device (auto, xpu, cuda, cpu, npu)")
    parser.add_argument("--fem-backend", type=str, default=None, choices=["auto", "dolfinx", "fast_amg"])
    parser.add_argument("--num-simulations", type=int, default=160)
    parser.add_argument("--max-phase1-steps", type=int, default=60)
    parser.add_argument("--max-phase2-steps", type=int, default=96)
    parser.add_argument("--out-dir", type=Path, default=Path("data/analysis/gate_a_local"))
    parser.add_argument("--db-dir", type=Path, default=Path("data/gate_a_local"))
    parser.add_argument("--run-tag", type=str, default="", help="Optional label prefix for Studio DBs")
    parser.add_argument("--skip-existing", action="store_true", default=False, help="Skip variants whose eval JSON already exists")
    parser.add_argument("--report-only", action="store_true", default=False, help="Rebuild report from existing eval_*.json files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANT_FLAGS:
            raise ValueError(f"Variante desconhecida '{v}'. Opcoes validas: {sorted(VARIANT_FLAGS)}")

    out_dir = args.out_dir if args.out_dir.is_absolute() else (REPO_ROOT / args.out_dir)
    db_dir = args.db_dir if args.db_dir.is_absolute() else (REPO_ROOT / args.db_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_dir.mkdir(parents=True, exist_ok=True)

    variant_payloads: Dict[str, Dict[str, Any]] = {}
    if not args.report_only:
        ckpt_path = resolve_checkpoint(args.checkpoint)
        tag = args.run_tag.strip() or ckpt_path.stem[:18]
        eval_script = REPO_ROOT / "scripts" / "evaluate_inference_scenarios.py"

        for v in variants:
            json_out = out_dir / f"eval_{v}.json"
            db_path = db_dir / f"gate_a_{tag}_{v}.db"
            if args.skip_existing and json_out.exists():
                print(f"[GATE A] Reusing existing {json_out} for variant={v}", flush=True)
                variant_payloads[v] = json.loads(json_out.read_text(encoding="utf-8"))
                continue

            cmd = [
                sys.executable,
                str(eval_script),
                "--checkpoint",
                str(ckpt_path),
                "--prefix",
                f"gatea_{v}",
                "--checkpoint-version",
                f"{tag}_{v}",
                "--db-path",
                str(db_path),
                "--json-out",
                str(json_out),
                "--device",
                args.device,
                "--suite",
                args.suite,
                "--num-simulations",
                str(args.num_simulations),
                "--max-phase1-steps",
                str(args.max_phase1_steps),
                "--max-phase2-steps",
                str(args.max_phase2_steps),
                *VARIANT_FLAGS[v],
            ]
            if args.scenarios.strip():
                cmd.extend(["--scenarios", args.scenarios.strip()])
            if args.fem_backend:
                cmd.extend(["--fem-backend", args.fem_backend])

            print(f"\n[GATE A] Running variant '{v}': {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            variant_payloads[v] = json.loads(json_out.read_text(encoding="utf-8"))
    else:
        for v in variants:
            json_out = out_dir / f"eval_{v}.json"
            if json_out.exists():
                variant_payloads[v] = json.loads(json_out.read_text(encoding="utf-8"))
        if not variant_payloads:
            raise FileNotFoundError(f"Nenhum eval_<variant>.json encontrado em {out_dir}")

    summary, report_md = build_gate_a_report(variant_payloads)
    summary_path = out_dir / "gate_a_local_summary.json"
    report_path = out_dir / "gate_a_local_report.md"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(report_md, encoding="utf-8")

    print(f"\n[GATE A] Summary JSON saved to {summary_path}", flush=True)
    print(f"[GATE A] Markdown report saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()
