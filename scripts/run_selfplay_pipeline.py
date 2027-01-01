#!/usr/bin/env python3
"""
Iterative Multi-Generation Self-Play Pipeline Orchestrator for AlphaBuilder v4.0 (Stage 6).

For each generation g = start_gen .. end_gen:
  1. Adaptive 4-Tier Curriculum Sampling + Multi-GPU Episode Generation (`runner.py` + `fast_amg`)
  2. Shard DB merge (`merge_selfplay_dbs`) + telemetry summary + Phase-1 adaptive pacing update
  3. Mixed Replay DDP Fine-Tuning (`scripts/train_selfplay_step.py` over recent Self-Play + Warmup Anchor)
  4. Deterministic MCTS Evaluation (pure MCTS, zero probes/SED!) on `S1-S6` + `G1-G4` OOD suite
  5. Incremental persistence of `selfplay_evolution_history.json` + wall-clock guard for Kaggle
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.selfplay import initialize_selfplay_db, inspect_selfplay_db_counts, merge_selfplay_dbs
from alphabuilder.src.logic.selfplay.p2_control import extract_resume_incumbent
from alphabuilder.src.logic.selfplay.runner import EpisodeConfig, run_episode_with_stats
from alphabuilder.src.logic.selfplay.scenarios_stage6 import (
    adjust_tier_weights,
    get_base_tier_weights,
    sample_balanced_family_scenario,
)
from alphabuilder.src.neural.inference import AlphaBuilderInference


def _run_worker_shard(args: argparse.Namespace) -> None:
    """Worker entrypoint generating a subset of self-play episodes into `--shard-db`."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tier_weights = tuple(float(x) for x in args.tier_weights.split(",")) if args.tier_weights else None
    initialize_selfplay_db(args.shard_db)

    already_done = 0
    stats_list: List[Dict[str, Any]] = []
    if getattr(args, "resume_shard", False) and args.shard_db.exists():
        try:
            conn_chk = sqlite3.connect(f"file:{args.shard_db}?mode=ro", uri=True)
            ok = conn_chk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            conn_chk.close()
        except sqlite3.Error:
            ok = False
        if ok:
            n_g, _, _ = inspect_selfplay_db_counts(args.shard_db)
            already_done = min(int(n_g), int(args.episodes))
            if args.shard_stats.exists():
                try:
                    loaded = json.loads(args.shard_stats.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        stats_list = loaded[:already_done]
                except Exception:
                    stats_list = []
            if already_done > 0:
                print(
                    f"  [Worker seed={args.seed}] RESUMING shard from episode {already_done}/{args.episodes} "
                    f"(loaded {len(stats_list)} prior stats)",
                    flush=True,
                )
        else:
            print(f"  [Worker seed={args.seed}] Existing shard DB failed integrity check -> resetting cleanly.", flush=True)
            args.shard_db.unlink(missing_ok=True)
            initialize_selfplay_db(args.shard_db)

    if already_done >= args.episodes:
        print(f"  [Worker seed={args.seed}] Shard already complete ({already_done}/{args.episodes}) -> skipping.", flush=True)
        tmp_st = args.shard_stats.with_suffix(".json.tmp")
        tmp_st.write_text(json.dumps(stats_list, indent=2), encoding="utf-8")
        tmp_st.replace(args.shard_stats)
        return

    model = AlphaBuilderInference(args.checkpoint, device=args.device)

    for i in range(already_done, args.episodes):
        ep_seed = args.seed * 1000 + i
        ep_cfg = EpisodeConfig(
            max_steps=600,
            max_phase1_steps=args.max_phase1_steps,
            max_phase2_steps=args.max_phase2_steps,
            generation=args.generation,
            num_simulations_p1=args.num_simulations,
            num_simulations_p2=args.num_simulations,
            p2_action_batch_size=args.p2_batch_early,
            p2_action_batch_size_late=args.p2_batch_late,
            p2_min_remove_candidates=16,
            p2_remove_prior_floor=0.25,
            p2_remove_probe_prob=args.probe_prob,
            fem_backend=args.fem_backend,
            record_displacement_map=False,
            record_sed_map=True,
            use_v41_mcts=not args.legacy_mcts,
            use_v42_mcts=bool((args.v42_mcts or args.v43_mcts or args.v44_mcts or args.v45_mcts) and not args.legacy_mcts),
            use_v43_mcts=bool(args.v43_mcts and not (args.v44_mcts or args.v45_mcts) and not args.legacy_mcts),
            use_v44_mcts=bool((args.v44_mcts or args.v45_mcts or args.v50_train_only) and not args.legacy_mcts),
            use_v45_mcts=bool((args.v45_mcts or args.v50_train_only) and not args.legacy_mcts),
            v50_train_tournament=bool((args.v50_train_tournament or args.v50_train_only) and not args.legacy_mcts),
            v51_bp_p1_guide=bool(args.v51_bp_p1_guide and not args.legacy_mcts),
            v51_bp_source=str(args.v51_bp_source),
            v55_sync_p1_chords=bool(getattr(args, "v55_sync_p1_chords", False) and not args.legacy_mcts),
            v55_close_truss_tournament=bool(getattr(args, "v55_close_truss_tournament", False) and not args.legacy_mcts),
            v56_arrival_sync=bool(getattr(args, "v56_arrival_sync", False) and not args.legacy_mcts),
            forbid_p1_remove=bool(getattr(args, "forbid_p1_remove", False) and not args.legacy_mcts),
            v57_inertia_push_tournament=bool(getattr(args, "v57_inertia_push_tournament", False) and not args.legacy_mcts),
            v58_mbb_tie_tournament=bool(getattr(args, "v58_mbb_tie_tournament", False) and not args.legacy_mcts),
            use_best_of_episode_targets=not args.legacy_mcts,
            tier_weights=tier_weights,  # type: ignore[arg-type]
            seed=ep_seed,
            verbose=False,
        )
        ep_scen = (
            sample_balanced_family_scenario(
                slot_index=int(args.shard_offset) + i,
                rng=random.Random(ep_seed),
                mode=str(getattr(args, "balanced_family_mode", "v54")),
            )
            if args.balanced_family_quota
            else None
        )
        _, _, _, st = run_episode_with_stats(model, args.shard_db, ep_cfg, scenario=ep_scen)
        stats_list.append(st)
        # Flush stats atomically & checkpoint SQLite WAL after EVERY episode so no progress is ever lost
        tmp_st = args.shard_stats.with_suffix(".json.tmp")
        tmp_st.write_text(json.dumps(stats_list, indent=2), encoding="utf-8")
        tmp_st.replace(args.shard_stats)
        try:
            conn_wc = sqlite3.connect(str(args.shard_db))
            conn_wc.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn_wc.close()
        except sqlite3.Error:
            pass
        print(
            f"  [Worker seed={args.seed}] ep {i+1}/{args.episodes} | "
            f"T{st['tier']} ({st['family']}) {st['end_reason']} | "
            f"conn={st['connected_final']} P1={st['phase1_steps']} P2={st['phase2_steps']} "
            f"V={st['final_volume']*100:.2f}% C={st['final_compliance']} "
            f"Score={st['final_score']:+.3f} Best={st.get('best_score', st['final_score']):+.3f} "
            f"REM={st['p2_rem_actions']} reuse={st.get('tree_reuse_hits', 0)} dag={st.get('dag_transpositions', 0)} "
            f"probes={st['probes_adopted']}/{st['probes_run']} rej={st.get('trust_rejects', 0)} cyc={st.get('cycle_avoided', 0)} "
            f"({st['elapsed_sec']:.1f}s)",
            flush=True,
        )
        gc.collect()

    tmp_st = args.shard_stats.with_suffix(".json.tmp")
    tmp_st.write_text(json.dumps(stats_list, indent=2), encoding="utf-8")
    tmp_st.replace(args.shard_stats)


def _inspect_existing_gen_db(gen_db: Path) -> Tuple[int, int, int]:
    """Read-only inspect `(n_games, n_steps, n_probes)` in an existing generation DB."""
    return inspect_selfplay_db_counts(gen_db)


def _summarize_generation_stats(stats_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not stats_list:
        return {
            "episodes": 0,
            "conn_rate": 0.0,
            "tier_conn_rates": {},
            "p2_rem_fraction": 0.0,
            "probes_run": 0,
            "probes_adopted": 0,
        }
    by_tier: Dict[int, List[bool]] = {}
    scores: List[float] = []
    comps: List[float] = []
    vols: List[float] = []
    adds = 0
    rems = 0
    p_run = 0
    p_adopt = 0
    rej_tot = 0
    cyc_tot = 0
    elapseds: List[float] = []
    for s in stats_list:
        by_tier.setdefault(int(s["tier"]), []).append(bool(s["reached_phase2"] and s["connected_final"]))
        scores.append(float(s["final_score"]))
        if s["final_compliance"] is not None:
            comps.append(float(s["final_compliance"]))
        vols.append(float(s["final_volume"]))
        adds += int(s.get("p2_add_actions", 0))
        rems += int(s.get("p2_rem_actions", 0))
        p_run += int(s.get("probes_run", 0))
        p_adopt += int(s.get("probes_adopted", 0))
        rej_tot += int(s.get("trust_rejects", 0))
        cyc_tot += int(s.get("cycle_avoided", 0))
        elapseds.append(float(s.get("elapsed_sec", 0.0)))

    tier_rates = {str(t): float(np.mean(vals)) for t, vals in sorted(by_tier.items())}
    tot_actions = max(1, adds + rems)
    return {
        "episodes": len(stats_list),
        "conn_rate": float(np.mean([s["connected_final"] for s in stats_list])),
        "tier_conn_rates": tier_rates,
        "mean_score": float(np.mean(scores)),
        "mean_compliance": float(np.mean(comps)) if comps else None,
        "mean_volume": float(np.mean(vols)),
        "p2_add_total": adds,
        "p2_rem_total": rems,
        "p2_rem_fraction": float(rems / tot_actions),
        "probes_run": p_run,
        "probes_adopted": p_adopt,
        "total_trust_rejects": rej_tot,
        "total_cycle_avoided": cyc_tot,
        "mean_best_score": float(np.mean([s.get("best_score", s["final_score"]) for s in stats_list])),
        "stop_fraction": float(np.mean([1.0 if s.get("end_reason") == "MCTS_STOP" else 0.0 for s in stats_list])),
        "mean_tree_reuse_hits": float(np.mean([s.get("tree_reuse_hits", 0) for s in stats_list])),
        "total_dag_transpositions": int(sum(int(s.get("dag_transpositions", 0)) for s in stats_list)),
        "mean_episode_sec": float(np.mean(elapseds)),
    }


def _summarize_eval_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    eps = payload.get("episodes", [])
    if not eps:
        return {}
    scores = [float(e["final_score"]) for e in eps]
    comps = [float(e["final_compliance"]) for e in eps if e.get("final_compliance") is not None]
    vols = [float(e["final_volume"]) for e in eps]
    hollows = [float(e["geometry"]["hollow_ratio_xy"]) for e in eps]
    inertias = [float(e["geometry"]["inertia_y_norm"]) for e in eps]
    val_maes = [float(e["value_calibration_p2"]["mae"]) for e in eps if e.get("value_calibration_p2", {}).get("mae") is not None]
    val_bias = [float(e["value_calibration_p2"]["bias_net_minus_fem"]) for e in eps if e.get("value_calibration_p2", {}).get("bias_net_minus_fem") is not None]
    lc_maes = [float(e["physics_aux_diagnostics"]["log_c_mae"]) for e in eps if (e.get("physics_aux_diagnostics") or {}).get("log_c_mae") is not None]
    lc_bias = [float(e["physics_aux_diagnostics"]["log_c_bias_pred_minus_true"]) for e in eps if (e.get("physics_aux_diagnostics") or {}).get("log_c_bias_pred_minus_true") is not None]
    rems = sum(int(e["mcts_diagnostics"]["p2_rem_actions_total"]) for e in eps)
    adds = sum(int(e["mcts_diagnostics"]["p2_add_actions_total"]) for e in eps)
    return {
        "n_scenarios": len(eps),
        "n_connected": sum(1 for e in eps if e.get("connected_final")),
        "mean_score": float(np.mean(scores)),
        "mean_compliance": float(np.mean(comps)) if comps else None,
        "mean_volume": float(np.mean(vols)),
        "mean_hollow_xy": float(np.mean(hollows)),
        "mean_inertia_y": float(np.mean(inertias)),
        "p2_add_total": adds,
        "p2_rem_total": rems,
        "value_ood_mae": float(np.mean(val_maes)) if val_maes else None,
        "value_ood_bias": float(np.mean(val_bias)) if val_bias else None,
        "log_c_ood_mae": float(np.mean(lc_maes)) if lc_maes else None,
        "log_c_ood_bias": float(np.mean(lc_bias)) if lc_bias else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 Iterative Self-Play Pipeline Orchestrator.")
    parser.add_argument("--_worker-shard", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shard-db", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shard-stats", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--generation", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--episodes", type=int, default=8, help=argparse.SUPPRESS)
    parser.add_argument("--tier-weights", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--probe-prob", type=float, default=None, help="Probability of running counterfactual SED probes in Phase 2")
    parser.add_argument("--p2-batch-early", type=int, default=16, help=argparse.SUPPRESS)
    parser.add_argument("--p2-batch-late", type=int, default=8, help=argparse.SUPPRESS)

    parser.add_argument("--mode", type=str, default="full", choices=["smoke", "full"])
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--warmup-db", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("data/stage6_work"))
    parser.add_argument("--start-gen", type=int, default=None)
    parser.add_argument("--end-gen", type=int, default=None)
    parser.add_argument("--episodes-per-gen", type=int, default=None)
    parser.add_argument("--train-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--selfplay-fraction", type=float, default=0.60)
    parser.add_argument("--num-simulations", type=int, default=None)
    parser.add_argument("--max-phase1-steps", type=int, default=100)
    parser.add_argument("--max-phase2-steps", type=int, default=None)
    parser.add_argument("--fem-backend", type=str, default="fast_amg", choices=["auto", "dolfinx", "fast_amg"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--prior-selfplay-dbs", type=str, default="")
    parser.add_argument(
        "--prior-history",
        type=Path,
        default=None,
        help="Optional prior selfplay_evolution_history.json to seed cumulative GPU-h, curriculum tier rates, and rollback incumbent across Kaggle sessions",
    )
    parser.add_argument("--eval-extended", action="store_true", default=True)
    parser.add_argument("--eval-ood", action="store_true", default=True)
    parser.add_argument("--legacy-mcts", action="store_true", default=False, help="Disable v4.1 MCTS-DAG/macro/lifecycle upgrades")
    parser.add_argument("--v42-mcts", action="store_true", default=False, help="Enable Stage 6 v4.2 volume-aware expansion + trust-region upgrades")
    parser.add_argument("--v43-mcts", action="store_true", default=False, help="Enable Stage 6 v4.3 Phase-1 REM lock, symmetric STOP, SED adapter, and rollback")
    parser.add_argument("--v44-mcts", action="store_true", default=False, help="Enable Stage 6 v4.4 pure ADD/REM unlocked interior, tree reuse, anchored Trust Region, and pure SED probes")
    parser.add_argument("--v45-mcts", action="store_true", default=False, help="Enable Stage 6 v4.5 fair STOP prior cap, pure SED root candidates, symmetric inner REM, and overweight REM boost")
    parser.add_argument("--v50-train-only", action="store_true", default=False, help="Enable Stage 6 v5.0 Option A: training-only BESO-filtered tournament, clean posterior replacement, high-res Huber, and pairwise delta-value loss (inference remains 100% unchanged v4.5)")
    parser.add_argument("--v50-train-tournament", action="store_true", default=False, help=argparse.SUPPRESS)
    parser.add_argument("--v51-bp-p1-guide", action="store_true", default=False, help="Enable training-only Phase-1 Blueprint growth reference (never used in inference)")
    parser.add_argument(
        "--v51-bp-source",
        type=str,
        default="neural",
        choices=["neural", "beso_fast", "physics", "neural_or_physics"],
        help="Blueprint source for --v51-bp-p1-guide (training-only)",
    )
    parser.add_argument(
        "--balanced-family-quota",
        action="store_true",
        default=False,
        help="Use deterministic 12-slot balanced family quota across FULL_CLAMP, RAIL_XY, BRIDGE_MBB, KEEPOUT, DUAL_PAD, 3D, etc. (zero canonical leakage)",
    )
    parser.add_argument(
        "--balanced-family-mode",
        type=str,
        default="v54",
        choices=["v54", "v56", "v57", "v57b", "v58_mbb"],
        help="Slot schedule for --balanced-family-quota (`v58_mbb` allocates 8/12 top-deck BRIDGE_MBB disjoint from G2 + 4/12 anchors)",
    )
    parser.add_argument(
        "--v55-sync-p1-chords",
        action="store_true",
        default=False,
        help="Training-only Stage 6 v5.5 dual-chord / multi-support lockstep synchronization in Phase 1 (never used in eval)",
    )
    parser.add_argument(
        "--v55-close-truss-tournament",
        action="store_true",
        default=False,
        help="Training-only Stage 6 v5.5 Phase-2 dangling-chord closure candidate + anti-amputation shield + post-closure trim (never used in eval)",
    )
    parser.add_argument(
        "--v56-arrival-sync",
        action="store_true",
        default=False,
        help="Training-only Stage 6 v5.6 distance-based arrival gate in P1 + 1-step shortest-path bridge closure in P2 (never used in eval)",
    )
    parser.add_argument(
        "--forbid-p1-remove",
        action="store_true",
        default=False,
        help="Training-only Phase-1 REMOVE mask to prevent premature support detachment on BRIDGE_MBB/CORNER_L (never used in eval).",
    )
    parser.add_argument(
        "--v57-inertia-push-tournament",
        action="store_true",
        default=False,
        help="Training-only Stage 6 v5.7 2-step outer-fiber ADD + core REM counterfactual probe (100% BESO-free; never used in eval).",
    )
    parser.add_argument(
        "--v58-mbb-tie-tournament",
        action="store_true",
        default=False,
        help="Training-only Stage 6 v5.8-MBB Euler-Bernoulli tied-arch bottom tension-tie closure + P1 tie guidance (100% BESO-free; never used in eval).",
    )
    parser.add_argument("--shard-offset", type=int, default=0, help="Global episode offset for --balanced-family-quota across parallel shards")
    parser.add_argument("--resume-shard", action="store_true", default=False, help="Resume worker shard from completed episodes already committed in --shard-db")
    parser.add_argument("--huber-beta", type=float, default=None, help="Override Huber beta in train_selfplay_step.py")
    parser.add_argument("--lambda-pair", type=float, default=None, help="Override counterfactual pairwise loss weight in train_selfplay_step.py")
    parser.add_argument("--eval-p2-steps", type=int, default=None, help="Override Phase-2 step budget for extended/OOD evaluations")
    parser.add_argument("--sed-input-prob", type=float, default=None, help="Probability of feeding log1p(SED) into PhysUViT3D adapters during training")
    parser.add_argument("--lambda-op", type=float, default=0.20)
    parser.add_argument("--reuse-existing-gen-db", action="store_true", default=False, help="Reuse existing selfplay_gen{N}.db if it already contains >= episodes_per_gen games")
    parser.add_argument("--export-dir", type=Path, default=None, help="Optional directory to mirror checkpoints/DB/history after every generation")
    parser.add_argument("--export-prefix", type=str, default="", help="Filename prefix when mirroring checkpoints/history into --export-dir")
    parser.add_argument("--max-wall-hours", type=float, default=10.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args._worker_shard:
        if args.probe_prob is None:
            args.probe_prob = 1.0 if (args.v50_train_tournament or args.v50_train_only) else (0.50 if args.v45_mcts else (0.65 if args.v44_mcts else 0.50))
        _run_worker_shard(args)
        return

    if args.init_checkpoint is None or args.warmup_db is None:
        raise ValueError("--init-checkpoint and --warmup-db are required in orchestrator mode.")

    if args.mode == "smoke":
        start_gen = args.start_gen or 1
        end_gen = args.end_gen or 1
        eps_per_gen = args.episodes_per_gen or 8
        train_epochs = args.train_epochs or 2
        num_sims = args.num_simulations or 64
        max_p2 = args.max_phase2_steps or 32
    else:
        start_gen = args.start_gen or 1
        end_gen = args.end_gen or 5
        eps_per_gen = args.episodes_per_gen or 64
        train_epochs = args.train_epochs or 6
        num_sims = args.num_simulations or 160
        max_p2 = args.max_phase2_steps or 64

    args.max_phase1_steps = args.max_phase1_steps
    args.work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.work_dir / "checkpoints"
    eval_dir = args.work_dir / "eval"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    run_t0 = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_workers = max(1, n_gpus)
    eval_dev = args.device if args.device != "auto" else ("cuda" if n_gpus > 0 else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"))

    history_path = args.work_dir / "selfplay_evolution_history.json"
    if history_path.exists():
        history: List[Dict[str, Any]] = json.loads(history_path.read_text(encoding="utf-8"))
    elif args.prior_history is not None and args.prior_history.exists():
        history = json.loads(args.prior_history.read_text(encoding="utf-8"))
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    else:
        history = []
    cumulative_gpu_hours = float(history[-1]["cumulative_gpu_hours"]) if history else 0.0
    prev_tier_rates: Optional[Dict[int, float]] = None
    if history and history[-1].get("generation_stats", {}).get("tier_conn_rates"):
        prev_tier_rates = {int(k): float(v) for k, v in history[-1]["generation_stats"]["tier_conn_rates"].items()}

    sp_dbs_window: List[Path] = [Path(p.strip()) for p in args.prior_selfplay_dbs.split(",") if p.strip() and Path(p.strip()).exists()]
    current_ckpt = args.init_checkpoint
    use_v50 = bool(args.v50_train_only and not args.legacy_mcts)
    eff_sed_input_prob = (
        float(args.sed_input_prob)
        if args.sed_input_prob is not None
        else (0.50 if ((args.v43_mcts or args.v44_mcts or args.v45_mcts or use_v50) and not args.legacy_mcts) else 0.0)
    )
    eff_probe_prob = (
        float(args.probe_prob)
        if args.probe_prob is not None
        else (1.0 if use_v50 else (0.50 if (args.v45_mcts and not args.legacy_mcts) else (0.65 if (args.v44_mcts and not args.legacy_mcts) else 0.50)))
    )
    eval_p2 = (
        int(args.eval_p2_steps)
        if args.eval_p2_steps is not None
        else (max(max_p2, 96) if ((args.v44_mcts or args.v45_mcts or use_v50) and not args.legacy_mcts) else max_p2)
    )
    incumbent_ckpt = current_ckpt
    incumbent_ood_conn, incumbent_combo_score = extract_resume_incumbent(history)

    print("=" * 72)
    print(f"AlphaBuilder Stage 6 Self-Play Orchestrator ({args.mode.upper()})")
    print(f"  Generations: {start_gen} -> {end_gen} | Episodes/gen: {eps_per_gen} | GPUs: {n_gpus}")
    print(f"  Init ckpt:   {current_ckpt}")
    print(
        f"  Prior DBs:   {len(sp_dbs_window)} | History gens: {len(history)} | "
        f"Seeded incumbent: ood_conn={incumbent_ood_conn}, combo={incumbent_combo_score}"
    )
    print(f"  FEM backend: {args.fem_backend} | Sims: {num_sims} | P2 budget: {max_p2} steps")
    print("=" * 72, flush=True)

    for gen in range(start_gen, end_gen + 1):
        elapsed_h = (time.time() - run_t0) / 3600.0
        if history and elapsed_h >= args.max_wall_hours:
            print(f"\n[WALL GUARD] Reached {elapsed_h:.2f}h >= {args.max_wall_hours:.2f}h. Stopping cleanly before Gen {gen}.", flush=True)
            break

        gen_t0 = time.time()
        base_tw = get_base_tier_weights(gen)
        tw = adjust_tier_weights(base_tw, prev_tier_rates, min_conn_rate=0.65)
        tw_str = ",".join(f"{w:.4f}" for w in tw)
        print(f"\n{'#'*72}\n# GENERATION {gen}/{end_gen} | Tier weights (T0..T3): {tw_str}\n{'#'*72}", flush=True)

        # 1. Parallel Episode Generation across available GPUs (or reuse completed Gen DB on resume)
        gen_db = args.work_dir / f"selfplay_gen{gen}.db"
        shard_dir = args.work_dir / f"shards_gen{gen}"
        all_ep_stats: List[Dict[str, Any]] = []
        reused_existing = False

        if args.reuse_existing_gen_db and gen_db.exists():
            n_g, n_s, n_p = _inspect_existing_gen_db(gen_db)
            if n_g >= eps_per_gen:
                reused_existing = True
                if shard_dir.exists():
                    for sst in sorted(shard_dir.glob("stats_*.json")):
                        all_ep_stats.extend(json.loads(sst.read_text(encoding="utf-8")))

        if not reused_existing:
            shard_dir.mkdir(parents=True, exist_ok=True)
            procs = []
            shard_dbs: List[Path] = []
            shard_stats_paths: List[Path] = []

            per_worker = eps_per_gen // n_workers
            rem = eps_per_gen % n_workers
            for r in range(n_workers):
                cnt = per_worker + (1 if r < rem else 0)
                if cnt == 0:
                    continue
                sdb = shard_dir / f"shard_{r}.db"
                sst = shard_dir / f"stats_{r}.json"
                shard_dbs.append(sdb)
                shard_stats_paths.append(sst)
                env = os.environ.copy()
                if n_gpus > 0:
                    env["CUDA_VISIBLE_DEVICES"] = str(r)
                cmd = [
                    sys.executable,
                    __file__,
                    "--_worker-shard",
                    "--shard-db", str(sdb),
                    "--shard-stats", str(sst),
                    "--checkpoint", str(current_ckpt),
                    "--generation", str(gen),
                    "--episodes", str(cnt),
                    "--tier-weights", tw_str,
                    "--num-simulations", str(num_sims),
                    "--max-phase1-steps", str(args.max_phase1_steps),
                    "--max-phase2-steps", str(max_p2),
                    "--probe-prob", str(eff_probe_prob),
                    "--fem-backend", args.fem_backend,
                    "--device", "cuda" if n_gpus > 0 else eval_dev,
                    "--seed", str(args.seed + gen * 100 + r),
                ]
                if args.legacy_mcts:
                    cmd.append("--legacy-mcts")
                elif use_v50:
                    cmd.extend(["--v45-mcts", "--v50-train-tournament"])
                elif args.v45_mcts:
                    cmd.append("--v45-mcts")
                if args.v51_bp_p1_guide and not args.legacy_mcts:
                    cmd.extend(["--v51-bp-p1-guide", "--v51-bp-source", str(args.v51_bp_source)])
                if args.v55_sync_p1_chords and not args.legacy_mcts:
                    cmd.append("--v55-sync-p1-chords")
                if args.v55_close_truss_tournament and not args.legacy_mcts:
                    cmd.append("--v55-close-truss-tournament")
                if args.v56_arrival_sync and not args.legacy_mcts:
                    cmd.append("--v56-arrival-sync")
                if getattr(args, "forbid_p1_remove", False) and not args.legacy_mcts:
                    cmd.append("--forbid-p1-remove")
                if getattr(args, "v57_inertia_push_tournament", False) and not args.legacy_mcts:
                    cmd.append("--v57-inertia-push-tournament")
                if getattr(args, "v58_mbb_tie_tournament", False) and not args.legacy_mcts:
                    cmd.append("--v58-mbb-tie-tournament")
                if args.balanced_family_quota:
                    cmd.extend(["--balanced-family-quota", "--balanced-family-mode", str(args.balanced_family_mode)])
                elif args.v44_mcts:
                    cmd.append("--v44-mcts")
                elif args.v43_mcts:
                    cmd.append("--v43-mcts")
                elif args.v42_mcts:
                    cmd.append("--v42-mcts")
                procs.append(subprocess.Popen(cmd, env=env))

            for p in procs:
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError(f"Generation {gen} worker shard exited with code {rc}")

            if gen_db.exists():
                gen_db.unlink()
            n_g, n_s, n_p = merge_selfplay_dbs(shard_dbs, gen_db)
            for sst in shard_stats_paths:
                if sst.exists():
                    all_ep_stats.extend(json.loads(sst.read_text(encoding="utf-8")))

        gen_stats = _summarize_generation_stats(all_ep_stats)
        prev_tier_rates = {int(k): float(v) for k, v in gen_stats.get("tier_conn_rates", {}).items()}
        if gen_db not in sp_dbs_window:
            sp_dbs_window.append(gen_db)
        recent_dbs = sp_dbs_window[-5:]  # Sliding window of last 5 generations

        action_lbl = "Reused" if reused_existing else "Merged"
        print(
            f"[GEN {gen}] {action_lbl} {n_g} games, {n_s} steps, {n_p} fem_probes | "
            f"conn={gen_stats['conn_rate']:.1%} REM={gen_stats['p2_rem_fraction']:.1%} "
            f"probes_adopted={gen_stats['probes_adopted']}/{gen_stats['probes_run']}",
            flush=True,
        )

        # 2. Mixed Replay DDP Retraining
        train_out = args.work_dir / f"train_gen{gen}"
        if n_gpus > 1:
            train_cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", str(REPO_ROOT / "scripts" / "train_selfplay_step.py")]
        else:
            train_cmd = [sys.executable, str(REPO_ROOT / "scripts" / "train_selfplay_step.py")]
        eff_huber_beta = float(args.huber_beta) if args.huber_beta is not None else (0.02 if use_v50 else 0.20)
        eff_lambda_pair = float(args.lambda_pair) if args.lambda_pair is not None else (3.0 if use_v50 else 0.0)
        eff_lambda_op = 0.0 if args.legacy_mcts else (0.40 if use_v50 else args.lambda_op)
        train_cmd.extend([
            "--init-checkpoint", str(current_ckpt),
            "--selfplay-dbs", ",".join(str(p) for p in recent_dbs),
            "--warmup-db", str(args.warmup_db),
            "--out-dir", str(train_out),
            "--epochs", str(train_epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--selfplay-fraction", str(args.selfplay_fraction),
            "--lambda-op", str(eff_lambda_op),
            "--huber-beta", str(eff_huber_beta),
            "--lambda-pair", str(eff_lambda_pair),
            "--sed-input-prob", str(eff_sed_input_prob),
            "--seed", str(args.seed + gen),
        ])
        if use_v50:
            train_cmd.extend(["--lambda-value", "4.0", "--lambda-log-c", "0.80"])
        if args.split_json is not None:
            train_cmd.extend(["--split-json", str(args.split_json)])
        if (args.v44_mcts or args.v45_mcts or use_v50) and not args.legacy_mcts:
            train_cmd.append("--allow-p1-remove")
        if n_gpus == 0:
            train_cmd.extend(["--device", eval_dev])
        subprocess.run(train_cmd, check=True)

        gen_ckpt = ckpt_dir / f"phys_uvit_selfplay_gen{gen}.pt"
        shutil.copy2(train_out / "best_model.pt", gen_ckpt)
        train_hist = json.loads((train_out / "train_metrics.json").read_text(encoding="utf-8"))

        # 3. Deterministic Pure-MCTS Evaluation (S1-S6 canonical + extended + G1-G4 OOD)
        eval_db = eval_dir / f"eval_gen{gen}.db"
        eval_can_json = eval_dir / f"eval_gen{gen}_canonical.json"
        eval_ext_json = eval_dir / f"eval_gen{gen}_extended.json"
        eval_ood_json = eval_dir / f"eval_gen{gen}_ood.json"

        def _build_eval_cmd(
            prefix: str,
            ckpt_ver: str,
            db_path: Path,
            json_out: Path,
            p2_steps: int,
            suite: str,
            stepped: bool = False,
        ) -> List[str]:
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "evaluate_inference_scenarios.py"),
                "--checkpoint", str(gen_ckpt),
                "--prefix", prefix,
                "--checkpoint-version", ckpt_ver,
                "--db-path", str(db_path),
                "--json-out", str(json_out),
                "--device", eval_dev,
                "--num-simulations", str(num_sims),
                "--max-phase1-steps", "80",
                "--max-phase2-steps", str(p2_steps),
                "--suite", suite,
                "--fem-backend", args.fem_backend,
            ]
            if stepped:
                cmd.append("--p2-stepped-batch")
            if not args.legacy_mcts:
                if args.v45_mcts or use_v50:
                    cmd.append("--v45-mcts")
                elif args.v44_mcts:
                    cmd.extend(["--v44-mcts", "--no-swap-macro"])
                elif args.v43_mcts:
                    cmd.append("--v43-mcts")
                else:
                    cmd.append("--v42-mcts" if args.v42_mcts else "--v41-mcts")
            return cmd

        ext_summary = None
        ood_summary = None
        if n_gpus >= 2 and args.eval_extended and eval_p2 > 30:
            env0 = os.environ.copy()
            env0["CUDA_VISIBLE_DEVICES"] = "0"
            env1 = os.environ.copy()
            env1["CUDA_VISIBLE_DEVICES"] = "1"
            can_cmd = _build_eval_cmd(
                f"sp_gen{gen}", f"selfplay-gen{gen}", eval_dir / f"eval_gen{gen}_can.db", eval_can_json, 30, "canonical"
            )
            ext_cmd = _build_eval_cmd(
                f"sp_gen{gen}_ext", f"selfplay-gen{gen}-ext", eval_dir / f"eval_gen{gen}_ext.db", eval_ext_json, eval_p2, "canonical", stepped=True
            )
            can_proc = subprocess.Popen(can_cmd, env=env0)
            ext_proc = subprocess.Popen(ext_cmd, env=env1)
            can_rc = can_proc.wait()
            if can_rc != 0:
                ext_proc.terminate()
                raise RuntimeError(f"Generation {gen} canonical eval exited with code {can_rc}")
            ood_proc = None
            if args.eval_ood:
                ood_cmd = _build_eval_cmd(
                    f"sp_gen{gen}_ood", f"selfplay-gen{gen}-ood", eval_dir / f"eval_gen{gen}_ood.db", eval_ood_json, eval_p2, "ood", stepped=True
                )
                ood_proc = subprocess.Popen(ood_cmd, env=env0)
            ext_rc = ext_proc.wait()
            if ext_rc != 0:
                if ood_proc is not None:
                    ood_proc.terminate()
                raise RuntimeError(f"Generation {gen} extended eval exited with code {ext_rc}")
            if ood_proc is not None:
                ood_rc = ood_proc.wait()
                if ood_rc != 0:
                    raise RuntimeError(f"Generation {gen} OOD eval exited with code {ood_rc}")
                ood_summary = _summarize_eval_payload(json.loads(eval_ood_json.read_text(encoding="utf-8")))
            can_summary = _summarize_eval_payload(json.loads(eval_can_json.read_text(encoding="utf-8")))
            ext_summary = _summarize_eval_payload(json.loads(eval_ext_json.read_text(encoding="utf-8")))
        else:
            can_cmd = _build_eval_cmd(f"sp_gen{gen}", f"selfplay-gen{gen}", eval_db, eval_can_json, 30, "canonical")
            subprocess.run(can_cmd, check=True)
            can_summary = _summarize_eval_payload(json.loads(eval_can_json.read_text(encoding="utf-8")))

            if args.eval_extended and eval_p2 > 30:
                ext_cmd = _build_eval_cmd(f"sp_gen{gen}_ext", f"selfplay-gen{gen}-ext", eval_db, eval_ext_json, eval_p2, "canonical", stepped=True)
                subprocess.run(ext_cmd, check=True)
                ext_summary = _summarize_eval_payload(json.loads(eval_ext_json.read_text(encoding="utf-8")))

            if args.eval_ood:
                ood_cmd = _build_eval_cmd(f"sp_gen{gen}_ood", f"selfplay-gen{gen}-ood", eval_db, eval_ood_json, eval_p2, "ood", stepped=True)
                subprocess.run(ood_cmd, check=True)
                ood_summary = _summarize_eval_payload(json.loads(eval_ood_json.read_text(encoding="utf-8")))

        gen_sec = time.time() - gen_t0
        gen_gpu_h = (gen_sec / 3600.0) * max(1, n_gpus)
        cumulative_gpu_hours += gen_gpu_h

        best_train_rec = (
            min(train_hist, key=lambda r: float(r.get("combined_val_loss", float("inf"))))
            if train_hist
            else None
        )

        promoted = True
        rollback_reason: Optional[str] = None
        if (args.v43_mcts or args.v44_mcts or args.v45_mcts or use_v50) and not args.legacy_mcts:
            ext_sc = ext_summary.get("mean_score") if ext_summary else can_summary.get("mean_score")
            ext_conn = ext_summary.get("n_connected") if ext_summary else can_summary.get("n_connected")
            ood_sc = ood_summary.get("mean_score") if ood_summary else None
            ood_conn = ood_summary.get("n_connected") if ood_summary else None
            val_wu = (best_train_rec or {}).get("val_warmup") if best_train_rec else None
            bp_dice = val_wu.get("blueprint_dice") if isinstance(val_wu, dict) else None
            combo_sc = (
                0.5 * float(ext_sc) + 0.5 * float(ood_sc)
                if (ext_sc is not None and ood_sc is not None)
                else (float(ext_sc) if ext_sc is not None else None)
            )
            reasons: List[str] = []
            min_ood_c = (
                incumbent_ood_conn
                if incumbent_ood_conn is not None
                else (int(ood_summary.get("n_scenarios", 4)) if ood_summary else 0)
            )
            if ood_conn is not None and int(ood_conn) < min_ood_c:
                reasons.append(f"ood_conn={ood_conn}<{min_ood_c}")
            min_ext_c = int((ext_summary or can_summary).get("n_scenarios", 6))
            if ext_conn is not None and int(ext_conn) < min_ext_c:
                reasons.append(f"ext_conn={ext_conn}<{min_ext_c}")
            if bp_dice is not None and float(bp_dice) < 0.890:
                reasons.append(f"bp_dice={float(bp_dice):.4f}<0.890")
            if (
                combo_sc is not None
                and incumbent_combo_score is not None
                and combo_sc < incumbent_combo_score - 0.08
            ):
                reasons.append(f"combo={combo_sc:+.4f}<{incumbent_combo_score - 0.08:+.4f}")

            if reasons:
                promoted = False
                rollback_reason = "; ".join(reasons)
                current_ckpt = incumbent_ckpt
                print(
                    f"[ROLLBACK GEN {gen}] Rejected promotion ({rollback_reason}); retaining {incumbent_ckpt.name}",
                    flush=True,
                )
            else:
                promoted = True
                incumbent_ckpt = gen_ckpt
                current_ckpt = gen_ckpt
                if ood_conn is not None:
                    incumbent_ood_conn = int(ood_conn)
                if combo_sc is not None:
                    incumbent_combo_score = float(combo_sc)
        else:
            current_ckpt = gen_ckpt

        rec = {
            "generation": gen,
            "checkpoint": str(gen_ckpt),
            "promoted": promoted,
            "rollback_reason": rollback_reason,
            "active_checkpoint": str(current_ckpt),
            "tier_weights": list(tw),
            "elapsed_sec": round(gen_sec, 1),
            "gen_gpu_hours": round(gen_gpu_h, 3),
            "cumulative_gpu_hours": round(cumulative_gpu_hours, 3),
            "generation_stats": gen_stats,
            "train_final": train_hist[-1] if train_hist else None,
            "train_best": best_train_rec,
            "eval_canonical_30x8": can_summary,
            "eval_canonical_extended": ext_summary,
            "eval_ood_g1_g4": ood_summary,
        }
        history.append(rec)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if args.export_dir is not None:
            exp_dir = args.export_dir
            exp_dir.mkdir(parents=True, exist_ok=True)
            pfx = args.export_prefix
            shutil.copy2(gen_ckpt, exp_dir / f"{pfx}{gen_ckpt.name}")
            shutil.copy2(history_path, exp_dir / f"{pfx}selfplay_evolution_history.json")
            if gen_db.exists():
                shutil.copy2(gen_db, exp_dir / gen_db.name)
            exp_eval_dir = exp_dir / f"eval_reports_{pfx.rstrip('_') or 'v44'}"
            exp_eval_dir.mkdir(parents=True, exist_ok=True)
            for js in sorted(eval_dir.glob("*.json")):
                shutil.copy2(js, exp_eval_dir / js.name)
            print(f"[EXPORT GEN {gen}] Synced artifacts to {exp_dir}", flush=True)
        print(
            f"[GEN {gen} COMPLETE in {gen_sec/60:.1f}m] "
            f"S1-S6(30x8) Score={can_summary.get('mean_score', 0):+.3f} C={can_summary.get('mean_compliance')} "
            f"logC_MAE={can_summary.get('log_c_ood_mae')} | "
            f"ExtScore={ext_summary.get('mean_score') if ext_summary else '---'} | "
            f"OOD={ood_summary.get('mean_score') if ood_summary else '---'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
