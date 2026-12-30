#!/usr/bin/env python3
"""
Statistical Gate (S1-S6 + OOD) & Frozen Blind Test Suite Protocol (T1-T6).

Modes:
  1) `--mode compare-dev`:
     Compares canonical S1-S6 + OOD G1-G4 evaluation JSONs against BESO 3D Pareto
     (`data/analysis/beso3d_benchmark_results.json`) using exact paired deltas,
     wins/ties/losses (`|delta| <= 0.005`), and paired bootstrap CI95% (10,000 resamples).
     Prints and saves a readiness gate verdict before touching T1-T6.

  2) `--mode run-blind`:
     Enforces the single-shot frozen blind protocol for T1-T6:
     - Computes and writes `blind_t1_t6_freeze_manifest.json` (checkpoint SHA-256,
       immutable v4.5 inference params, git SHA, seed, serialized T1-T6 suite SHA-256)
       BEFORE executing any simulation.
     - Refuses to overwrite an already-finished blind run unless `--allow-rerun-archive`.
     - Executes `scripts/evaluate_inference_scenarios.py --suite blind --v45-mcts` ONCE
       (strictly WITHOUT `--forbid-p1-remove`).
     - Executes (or reuses cached) BESO 3D Pareto baseline on T1-T6 (evaluation-only,
       identical solver params to `scripts/benchmark_beso3d.py`; NEVER used in training).
     - Computes exact paired bootstrap CI95% (10,000 resamples) and writes the official
       verdict (`VITORIA` / `EMPATE_TECNICO` / `DERROTA`) to `blind_t1_t6_verdict.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_blind_test_scenarios
from alphabuilder.src.logic.selfplay.v57_training import (
    evaluate_blind_verdict,
    paired_bootstrap_ci,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_blind_suite_fingerprint() -> Tuple[str, List[Dict[str, Any]]]:
    """Deterministic SHA-256 fingerprint of the frozen T1-T6 scenario definitions."""
    specs = build_blind_test_scenarios()
    summary: List[Dict[str, Any]] = []
    h = hashlib.sha256()
    for sc in specs:
        bc_h = hashlib.sha256(np.ascontiguousarray(sc["bc_masks"], dtype=np.float32).tobytes()).hexdigest()
        f_h = hashlib.sha256(np.ascontiguousarray(sc["forces"], dtype=np.float32).tobytes()).hexdigest()
        dm = sc.get("domain_mask")
        dm_h = (
            hashlib.sha256(np.ascontiguousarray(dm, dtype=np.float32).tobytes()).hexdigest()
            if dm is not None
            else "none"
        )
        entry = {
            "id": str(sc["id"]),
            "title": str(sc["title"]),
            "resolution": [int(v) for v in sc["resolution"]],
            "bc_type": str(sc["bc_type"]),
            "load_config": dict(sc["load_config"]),
            "bc_masks_sha256": bc_h,
            "forces_sha256": f_h,
            "domain_mask_sha256": dm_h,
        }
        summary.append(entry)
        h.update(json.dumps(entry, sort_keys=True).encode("utf-8"))
    return h.hexdigest(), summary


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
        return out
    except Exception:
        return "unknown"


def _extract_eval_episodes(path: Path) -> Dict[str, Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    eps = data.get("episodes", [])
    out: Dict[str, Dict[str, Any]] = {}
    for ep in eps:
        sid = str(ep["scenario_id"])
        geom = ep.get("geometry") or {}
        out[sid] = {
            "scenario_id": sid,
            "score": float(ep.get("final_score", -1.0)),
            "connected": bool(ep.get("connected_final", False)),
            "volume_pct": float(ep.get("final_volume", 0.0)) * 100.0,
            "compliance": float(ep["final_compliance"]) if ep.get("final_compliance") is not None else None,
            "hollow_pct": float(geom.get("hollow_ratio_xy", 0.0)) * 100.0,
            "inertia_y": float(geom.get("inertia_y_norm", 0.0)),
            "end_reason": str(ep.get("end_reason", "")),
        }
    return out


def _extract_beso_pareto(path: Path) -> Dict[str, Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for sc in data.get("scenarios", []):
        sid = str(sc["scenario_id"])
        par = sc.get("pareto_best") or {}
        geom = par.get("geometry") or {}
        out[sid] = {
            "scenario_id": sid,
            "suite": str(sc.get("suite", "")),
            "score": float(par.get("total_score", -1.0)),
            "connected": bool(par.get("is_connected", False)),
            "volume_pct": float(par.get("volume_fraction", 0.0)) * 100.0,
            "compliance": float(par["compliance"]) if par.get("compliance") is not None else None,
            "hollow_pct": float(geom.get("hollow_ratio_xy", 0.0)) * 100.0,
            "inertia_y": float(geom.get("inertia_y_norm", 0.0)),
        }
    return out


def run_compare_dev(
    ext_json: Path,
    ood_json: Path,
    beso_json: Path,
    out_json: Optional[Path] = None,
    tie_band: float = 0.005,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    ab_ext = _extract_eval_episodes(ext_json)
    ab_ood = _extract_eval_episodes(ood_json)
    beso = _extract_beso_pareto(beso_json)

    ext_ids = sorted(ab_ext.keys())
    ood_ids = sorted(ab_ood.keys())
    all_ids = ext_ids + ood_ids

    per_scenario: List[Dict[str, Any]] = []
    for sid in all_ids:
        ab = ab_ext[sid] if sid in ab_ext else ab_ood[sid]
        bs = beso[sid]
        per_scenario.append({
            "scenario_id": sid,
            "suite": "canonical" if sid in ab_ext else "ood",
            "ab_score": ab["score"],
            "beso_score": bs["score"],
            "delta": round(ab["score"] - bs["score"], 6),
            "ab_connected": ab["connected"],
            "ab_volume_pct": round(ab["volume_pct"], 2),
            "beso_volume_pct": round(bs["volume_pct"], 2),
            "ab_compliance": round(ab["compliance"], 2) if ab["compliance"] is not None else None,
            "beso_compliance": round(bs["compliance"], 2) if bs["compliance"] is not None else None,
            "ab_hollow_pct": round(ab["hollow_pct"], 2),
            "beso_hollow_pct": round(bs["hollow_pct"], 2),
            "end_reason": ab["end_reason"],
        })

    ext_boot = paired_bootstrap_ci(
        [ab_ext[i]["score"] for i in ext_ids],
        [beso[i]["score"] for i in ext_ids],
        n_resamples=n_resamples,
        seed=seed,
        tie_band=tie_band,
    )
    ood_boot = paired_bootstrap_ci(
        [ab_ood[i]["score"] for i in ood_ids],
        [beso[i]["score"] for i in ood_ids],
        n_resamples=n_resamples,
        seed=seed + 1,
        tie_band=tie_band,
    )
    all_boot = paired_bootstrap_ci(
        [(ab_ext[i] if i in ab_ext else ab_ood[i])["score"] for i in all_ids],
        [beso[i]["score"] for i in all_ids],
        n_resamples=n_resamples,
        seed=seed + 2,
        tie_band=tie_band,
    )

    ab_combo = 0.5 * ext_boot["mean_a"] + 0.5 * ood_boot["mean_a"]
    beso_combo = 0.5 * ext_boot["mean_b"] + 0.5 * ood_boot["mean_b"]
    combo_delta = ab_combo - beso_combo

    conn_ext = sum(1 for i in ext_ids if ab_ext[i]["connected"])
    conn_ood = sum(1 for i in ood_ids if ab_ood[i]["connected"])
    g2_rec = ab_ood.get("G2_bridge_mbb", {})
    g2_ok = bool(g2_rec.get("connected", False) and float(g2_rec.get("score", -1.0)) >= 0.40)
    all_conn = bool(conn_ext == len(ext_ids) and conn_ood == len(ood_ids))

    # Robustness gate before opening the frozen T1-T6 blind suite:
    # Require 10/10 connected, G2 >= +0.40, and EITHER statistically positive all-10 CI95%
    # OR clear operational margin (combo_delta >= +0.015 and >= 8/10 wins).
    robust_ready = bool(
        all_conn
        and g2_ok
        and (
            (all_boot["ci95_low"] > 0.0 and all_boot["mean_delta"] > 0.0)
            or (combo_delta >= 0.015 and all_boot["wins"] >= 8)
        )
    )

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ext_json": str(ext_json),
        "ood_json": str(ood_json),
        "beso_json": str(beso_json),
        "conn_ext": f"{conn_ext}/{len(ext_ids)}",
        "conn_ood": f"{conn_ood}/{len(ood_ids)}",
        "ab_combo": round(ab_combo, 6),
        "beso_combo": round(beso_combo, 6),
        "combo_delta": round(combo_delta, 6),
        "ext_bootstrap": ext_boot,
        "ood_bootstrap": ood_boot,
        "all10_bootstrap": all_boot,
        "gates": {
            "all_connected_10_10": all_conn,
            "g2_connected_ge_040": g2_ok,
            "combo_beats_beso": bool(combo_delta > 0.0),
            "robust_ready_for_blind_t1_t6": robust_ready,
        },
        "per_scenario": per_scenario,
    }

    print("=" * 78)
    print(f"DEV BENCHMARK COMPARISON vs BESO 3D PARETO ({ext_json.name})")
    print(
        f"  EXT (S1-S6): AB={ext_boot['mean_a']:+.4f} vs BESO={ext_boot['mean_b']:+.4f} | "
        f"Delta={ext_boot['mean_delta']:+.4f} CI95=[{ext_boot['ci95_low']:+.4f}, {ext_boot['ci95_high']:+.4f}] | "
        f"W/T/L={ext_boot['wins']}/{ext_boot['ties']}/{ext_boot['losses']} | Conn={report['conn_ext']}"
    )
    print(
        f"  OOD (G1-G4): AB={ood_boot['mean_a']:+.4f} vs BESO={ood_boot['mean_b']:+.4f} | "
        f"Delta={ood_boot['mean_delta']:+.4f} CI95=[{ood_boot['ci95_low']:+.4f}, {ood_boot['ci95_high']:+.4f}] | "
        f"W/T/L={ood_boot['wins']}/{ood_boot['ties']}/{ood_boot['losses']} | Conn={report['conn_ood']}"
    )
    print(
        f"  ALL 10     : Combo={ab_combo:+.4f} vs BESO={beso_combo:+.4f} (Delta={combo_delta:+.4f}) | "
        f"All10 Delta={all_boot['mean_delta']:+.4f} CI95=[{all_boot['ci95_low']:+.4f}, {all_boot['ci95_high']:+.4f}] | "
        f"W/T/L={all_boot['wins']}/{all_boot['ties']}/{all_boot['losses']}"
    )
    print(f"  ROBUST GATE FOR BLIND T1-T6: {'PASS' if robust_ready else 'NOT_YET'}")
    print("=" * 78)
    for row in per_scenario:
        print(
            f"  {row['scenario_id']:26s} | AB={row['ab_score']:+.4f} BESO={row['beso_score']:+.4f} "
            f"d={row['delta']:+.4f} | V={row['ab_volume_pct']:5.2f}%/{row['beso_volume_pct']:5.2f}% | "
            f"C={str(row['ab_compliance']):>6s}/{str(row['beso_compliance']):>6s} | H={row['ab_hollow_pct']:5.1f}% | {row['end_reason']}"
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved dev comparison JSON -> {out_json}")
    return report


def _run_beso_blind_one(sc: Dict[str, Any]) -> Tuple[str, Dict[str, Any], Dict[str, np.ndarray]]:
    from alphabuilder.src.logic.benchmarks.beso3d import run_beso3d
    from scripts.benchmark_beso3d import _snap_to_dict

    res = tuple(int(v) for v in sc["resolution"])
    bc_type = str(sc["bc_type"])
    lcfg = dict(sc["load_config"])
    lcfg.setdefault("bc_type", bc_type)
    beso_res = run_beso3d(
        resolution=res,  # type: ignore[arg-type]
        load_config=lcfg,
        bc_type=bc_type,
        bc_masks=np.asarray(sc["bc_masks"], dtype=np.float32),
        forces=np.asarray(sc["forces"], dtype=np.float32),
        domain_mask=np.asarray(sc["domain_mask"], dtype=np.float32) if sc.get("domain_mask") is not None else None,
        scenario_id=str(sc["id"]),
        v_target_min=0.060,
        v_iso_ref=0.135,
        iso_stabilize_iters=8,
        er_coarse=0.03,
        er_fine=0.02,
        ar_max=0.02,
        r_min=2.0,
        x_min=1e-2,
        max_iter=125,
        protect_cg1_halo=True,
        clean_floaters=True,
    )
    rec = {
        "scenario_id": str(sc["id"]),
        "suite": "blind",
        "title": str(sc["title"]),
        "resolution": list(res),
        "bc_type": bc_type,
        "iterations_run": int(beso_res.iterations_run),
        "elapsed_sec": float(beso_res.elapsed_sec),
        "iso_v_target": float(beso_res.iso_v_target),
        "iso_v": _snap_to_dict(beso_res.iso_v),
        "pareto_best": _snap_to_dict(beso_res.pareto_best),
        "history": beso_res.history,
    }
    dens: Dict[str, np.ndarray] = {}
    if beso_res.iso_v is not None:
        dens[f"{sc['id']}__iso_v"] = (beso_res.iso_v.density > 0.5).astype(np.uint8)
    if beso_res.pareto_best is not None:
        dens[f"{sc['id']}__pareto"] = (beso_res.pareto_best.density > 0.5).astype(np.uint8)
    return str(sc["id"]), rec, dens


def run_frozen_blind_suite(
    checkpoint: Path,
    out_dir: Path,
    device: str = "cuda",
    num_simulations: int = 160,
    max_phase1_steps: int = 80,
    max_phase2_steps: int = 96,
    seed: int = 2026,
    beso_workers: int = 2,
    tie_band: float = 0.005,
    n_resamples: int = 10000,
    allow_rerun_archive: bool = False,
) -> Dict[str, Any]:
    if not checkpoint.exists():
        raise FileNotFoundError(f"Champion checkpoint not found: {checkpoint}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "blind_t1_t6_freeze_manifest.json"
    verdict_path = out_dir / "blind_t1_t6_verdict.json"
    ab_json = out_dir / "eval_blind_t1_t6_alphabuild.json"
    ab_db = out_dir / "eval_blind_t1_t6_alphabuild.db"
    beso_json = out_dir / "beso3d_blind_t1_t6.json"
    beso_npz = out_dir / "beso3d_blind_t1_t6_geometries.npz"

    if verdict_path.exists() and not allow_rerun_archive:
        raise RuntimeError(
            f"Blind suite verdict already exists at {verdict_path}. "
            "Refusing to overwrite single-shot blind results without --allow-rerun-archive."
        )

    ckpt_sha = sha256_file(checkpoint)
    suite_sha, suite_entries = compute_blind_suite_fingerprint()
    manifest = {
        "protocol": "AlphaBuild Frozen Blind Suite T1-T6 (Decision D9, single-shot)",
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit_sha": _git_head_sha(),
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_filename": checkpoint.name,
        "checkpoint_size_bytes": int(checkpoint.stat().st_size),
        "checkpoint_sha256": ckpt_sha,
        "seed": int(seed),
        "inference_params": {
            "suite": "blind",
            "v45_mcts": True,
            "p2_stepped_batch": True,
            "fem_backend": "fast_amg",
            "num_simulations": int(num_simulations),
            "max_phase1_steps": int(max_phase1_steps),
            "max_phase2_steps": int(max_phase2_steps),
            "forbid_p1_remove": False,
        },
        "beso_eval_baseline_params": {
            "v_target_min": 0.060,
            "v_iso_ref": 0.135,
            "iso_stabilize_iters": 8,
            "er_coarse": 0.03,
            "er_fine": 0.02,
            "ar_max": 0.02,
            "r_min": 2.0,
            "x_min": 1e-2,
            "max_iter": 125,
            "protect_cg1_halo": True,
            "clean_floaters": True,
        },
        "blind_suite_sha256": suite_sha,
        "blind_suite_scenarios": suite_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("=" * 78)
    print(f"[FREEZE] Manifest written BEFORE opening T1-T6 -> {manifest_path}")
    print(f"  Champion SHA-256 : {ckpt_sha}")
    print(f"  Suite T1-T6 SHA  : {suite_sha}")
    print("=" * 78, flush=True)

    # 1. Run AlphaBuild v4.5 pure on T1-T6 (STRICTLY without --forbid-p1-remove)
    cmd_ab = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_inference_scenarios.py"),
        "--checkpoint", str(checkpoint),
        "--prefix", "blind_t1_t6",
        "--checkpoint-version", f"blind_t1_t6_{ckpt_sha[:10]}",
        "--db-path", str(ab_db),
        "--json-out", str(ab_json),
        "--device", str(device),
        "--num-simulations", str(num_simulations),
        "--max-phase1-steps", str(max_phase1_steps),
        "--max-phase2-steps", str(max_phase2_steps),
        "--suite", "blind",
        "--fem-backend", "fast_amg",
        "--p2-stepped-batch",
        "--v45-mcts",
    ]
    print("[BLIND ALPHABUILD]", " ".join(cmd_ab), flush=True)
    subprocess.run(cmd_ab, check=True)

    # 2. Run or reuse BESO 3D Pareto evaluation baseline on T1-T6 (evaluation-only)
    need_beso = True
    if beso_json.exists():
        try:
            prev_b = json.loads(beso_json.read_text(encoding="utf-8"))
            if prev_b.get("blind_suite_sha256") == suite_sha and len(prev_b.get("scenarios", [])) == 6:
                need_beso = False
                print(f"[BLIND BESO] Reusing verified baseline -> {beso_json}", flush=True)
        except Exception:
            need_beso = True

    if need_beso:
        specs = build_blind_test_scenarios()
        records: Dict[str, Dict[str, Any]] = {}
        all_dens: Dict[str, np.ndarray] = {}
        t0 = time.perf_counter()
        nw = max(1, min(int(beso_workers), len(specs)))
        print(f"[BLIND BESO] Running evaluation baseline on T1-T6 ({nw} workers)...", flush=True)
        if nw == 1:
            for sc in specs:
                sid, rec, dens = _run_beso_blind_one(sc)
                records[sid] = rec
                all_dens.update(dens)
        else:
            with ProcessPoolExecutor(max_workers=nw) as pool:
                futs = {pool.submit(_run_beso_blind_one, sc): sc["id"] for sc in specs}
                for fut in as_completed(futs):
                    sid, rec, dens = fut.result()
                    records[sid] = rec
                    all_dens.update(dens)
        ordered = [records[sc["id"]] for sc in specs]
        beso_payload = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "blind_suite_sha256": suite_sha,
            "total_wall_sec": round(time.perf_counter() - t0, 2),
            "scenarios": ordered,
        }
        beso_json.write_text(json.dumps(beso_payload, indent=2), encoding="utf-8")
        np.savez_compressed(beso_npz, **all_dens)
        print(f"[BLIND BESO] Saved -> {beso_json}", flush=True)

    # 3. Compute paired bootstrap statistical verdict
    ab_map = _extract_eval_episodes(ab_json)
    beso_map = _extract_beso_pareto(beso_json)
    t_ids = [sc["id"] for sc in build_blind_test_scenarios()]

    ab_scores = [ab_map[i]["score"] for i in t_ids]
    beso_scores = [beso_map[i]["score"] for i in t_ids]
    conn_cnt = sum(1 for i in t_ids if ab_map[i]["connected"])
    boot = paired_bootstrap_ci(ab_scores, beso_scores, n_resamples=n_resamples, seed=seed, tie_band=tie_band)
    verdict = evaluate_blind_verdict(conn_cnt, len(t_ids), boot)

    rows = []
    for sid in t_ids:
        a = ab_map[sid]
        b = beso_map[sid]
        rows.append({
            "scenario_id": sid,
            "ab_score": a["score"],
            "beso_score": b["score"],
            "delta": round(a["score"] - b["score"], 6),
            "ab_connected": a["connected"],
            "beso_connected": b["connected"],
            "ab_volume_pct": round(a["volume_pct"], 2),
            "beso_volume_pct": round(b["volume_pct"], 2),
            "ab_compliance": round(a["compliance"], 2) if a["compliance"] is not None else None,
            "beso_compliance": round(b["compliance"], 2) if b["compliance"] is not None else None,
            "ab_hollow_pct": round(a["hollow_pct"], 2),
            "beso_hollow_pct": round(b["hollow_pct"], 2),
            "end_reason": a["end_reason"],
        })

    result = {
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": verdict,
        "checkpoint_sha256": ckpt_sha,
        "blind_suite_sha256": suite_sha,
        "connected_count": conn_cnt,
        "total_count": len(t_ids),
        "bootstrap": boot,
        "per_scenario": rows,
        "artifacts": {
            "manifest": str(manifest_path),
            "alphabuild_json": str(ab_json),
            "alphabuild_db": str(ab_db),
            "beso_json": str(beso_json),
        },
    }
    verdict_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"BLIND SUITE T1-T6 OFFICIAL VERDICT: {verdict}")
    print(
        f"  AB={boot['mean_a']:+.4f} vs BESO={boot['mean_b']:+.4f} | "
        f"Mean Delta={boot['mean_delta']:+.4f} | Median={boot['median_delta']:+.4f} | "
        f"CI95=[{boot['ci95_low']:+.4f}, {boot['ci95_high']:+.4f}]"
    )
    print(f"  Connected: {conn_cnt}/{len(t_ids)} | W/T/L={boot['wins']}/{boot['ties']}/{boot['losses']} (band=±{tie_band})")
    print("=" * 78)
    for r in rows:
        print(
            f"  {r['scenario_id']:28s} | AB={r['ab_score']:+.4f} BESO={r['beso_score']:+.4f} "
            f"d={r['delta']:+.4f} | V={r['ab_volume_pct']:5.2f}%/{r['beso_volume_pct']:5.2f}% | "
            f"C={str(r['ab_compliance']):>6s}/{str(r['beso_compliance']):>6s} | {r['end_reason']}"
        )
    print(f"Saved official blind verdict -> {verdict_path}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap comparator & frozen T1-T6 blind suite runner.")
    parser.add_argument("--mode", type=str, required=True, choices=["compare-dev", "run-blind"])
    # compare-dev args
    parser.add_argument("--ext-json", type=Path, default=None)
    parser.add_argument("--ood-json", type=Path, default=None)
    parser.add_argument("--beso-json", type=Path, default=REPO_ROOT / "data/analysis/beso3d_benchmark_results.json")
    parser.add_argument("--out-json", type=Path, default=None)
    # run-blind args
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-simulations", type=int, default=160)
    parser.add_argument("--max-phase1-steps", type=int, default=80)
    parser.add_argument("--max-phase2-steps", type=int, default=96)
    parser.add_argument("--beso-workers", type=int, default=2)
    parser.add_argument("--allow-rerun-archive", action="store_true", default=False)
    # shared statistical args
    parser.add_argument("--tie-band", type=float, default=0.005)
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.mode == "compare-dev":
        if args.ext_json is None or args.ood_json is None:
            raise ValueError("--ext-json and --ood-json are required for --mode compare-dev")
        run_compare_dev(
            ext_json=args.ext_json,
            ood_json=args.ood_json,
            beso_json=args.beso_json,
            out_json=args.out_json,
            tie_band=args.tie_band,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
    else:
        if args.checkpoint is None or args.out_dir is None:
            raise ValueError("--checkpoint and --out-dir are required for --mode run-blind")
        run_frozen_blind_suite(
            checkpoint=args.checkpoint,
            out_dir=args.out_dir,
            device=args.device,
            num_simulations=args.num_simulations,
            max_phase1_steps=args.max_phase1_steps,
            max_phase2_steps=args.max_phase2_steps,
            seed=args.seed,
            beso_workers=args.beso_workers,
            tie_band=args.tie_band,
            n_resamples=args.n_resamples,
            allow_rerun_archive=args.allow_rerun_archive,
        )


if __name__ == "__main__":
    main()
