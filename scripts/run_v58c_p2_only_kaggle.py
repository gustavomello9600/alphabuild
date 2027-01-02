#!/usr/bin/env python3
"""
Contingency Runner Stage 6 v5.8c — Phase-1 Bit-Exact Invariant P2-Only Adapter & Value Distillation.

DO NOT SUBMIT until v5.8b v2 screening completes!

Scientific Hypothesis (if all v5.8b Arm A / Arm B / WiSE-FT soups stay < BESO G2 0.8192):
  1. Why shared-backbone fine-tuning degraded G2 (`ep0.5: +0.683`, `ep1.0: -1.0`):
     - In PhysUViT3D, `encoder`, `blocks`, `decoder`, `policy_head`, and `factored_value_head`
       are shared between Phase 1 and Phase 2. Perturbing them destabilizes Gen 16's 27-step
       Phase-1 arch on G2.
     - Meanwhile, `v57_gen16_best` ALREADY connects G2 cleanly in 27 steps (`V=4.98%, C=7462`),
       but enters Phase 2 with an OPEN bottom tension tie (`tie_x_cov=9.1%`) and pours 497 voxels
       into the solid core (`y in [6..17]`) instead of closing the bottom tie (`y in [0..5]`) first.
  2. Mathematical Bit-Exact Phase-1 Invariance Theorem in unchanged v4.5 inference:
     - In `PHASE1_V45_CONFIG`, `sed_map=None`, `macro_action_mode=False`, `factored_policy=False`,
       and `allow_stop_action=False`.
     - Therefore, training ONLY `sed_enc_adapter.*` (1,440 params) + `sed_dec_adapter.*` (1,440)
       + `op_head.*` (1,155) = 4,035 params (0.082% of model) leaves Phase 1 **100.000000%
       BIT-FOR-BIT IDENTICAL** to `v57_gen16_best` across every scenario (S1-S6, G1-G4, T1-T6),
       while giving FULL Phase-2 root policy (`ADD`/`REM`) & `op_probs` control through the
       frozen Global Physics Transformer and frozen U-Net decoder!
  3. Two-Arm Contingency Plan (zero re-collection by default, ~45-60 min on Kaggle 2xT4;
     optional `--collect-open-tie-mbb 6` adds 6 on-distribution pure-P1 open-tie MBB games
     whose Phase 1 matches v4.5 inference with ZERO P1 heuristics + Phase-2 tied-arch tournament):
     - Arm C1 (`p2_adapters_exact`): 4,035 P2-exact params ONLY, `--phase-filter REFINEMENT`,
       `--sed-input-prob 1.0`, `lr=3e-4`, decoupled `anchor_l2=0.3` (`lr*lambda=9e-5/step`).
     - Arm C2 (`p2_adapters_and_value`): 4,035 P2-exact params (`lr=2e-4`) + scalar value tail
       `factored_value_head.{log_compliance_head,value_head}` (8,578 params @ `lr=2e-6`,
       `value_head_lr_mult=0.01`, `conn_head`/`trunk` 100% FROZEN) with counterfactual pairwise
       distillation (`lambda_pair=3.5`) from the +0.888 tied-arch `fem_probes` + WiSE-FT soups.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_v58_mbb_kaggle import (
    BESO_G2_PARETO,
    GEN16_BEST_COMBO,
    GEN16_BEST_G2,
    _is_valid_eval_json,
    _run_parallel_subprocesses,
    atomic_write_json,
    build_eval_cmd,
    find_first,
    sha256_file,
    state_dicts_equal,
)
from scripts.run_v58b_mbb_kaggle import _screen_g2_batch, make_weight_soup


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 v5.8c P2-Only Bit-Exact Phase-1-Safe Contingency Runner.")
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/v58c_p2only_work"))
    parser.add_argument("--search-roots", type=str, default="/kaggle/input,/kaggle/working,/content/work")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--v58-mbb-db", type=Path, default=None)
    parser.add_argument("--warmup-db", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument(
        "--collect-open-tie-mbb",
        type=int,
        default=0,
        help="Optional # of on-distribution pure-P1 (no P1 tie heuristics) + P2 tied-arch MBB episodes (0=skip)",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--min-epoch-samples", type=int, default=6000)
    parser.add_argument("--arm-c1-lr", type=float, default=3.0e-4)
    parser.add_argument("--arm-c1-anchor-l2", type=float, default=0.30, help="Decoupled lr*lambda (~9e-5/step)")
    parser.add_argument("--arm-c2-lr", type=float, default=2.0e-4)
    parser.add_argument("--arm-c2-value-lr-mult", type=float, default=0.01, help="Value tail LR = 2e-6")
    parser.add_argument("--arm-c2-anchor-l2", type=float, default=0.50, help="Decoupled lr*lambda (~1e-4/step)")
    parser.add_argument("--max-full-eval-cands", type=int, default=2)
    parser.add_argument("--seed", type=int, default=5837)
    args = parser.parse_args()

    t_global = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    assert n_gpus >= 1, "CUDA GPU required!"
    roots = [Path(s.strip()) for s in args.search_roots.split(",") if s.strip()]

    work = args.work_dir
    arm_c1_dir = work / "train_armC1_p2_exact"
    arm_c2_dir = work / "train_armC2_p2_val"
    soup_dir = work / "soups"
    eval_dir = work / "v58c_eval"
    input_cache = work / "input_cache"
    for d in (work, arm_c1_dir, arm_c2_dir, soup_dir, eval_dir, input_cache):
        d.mkdir(parents=True, exist_ok=True)

    def _cache_input(src: Path) -> Path:
        """Copy read-only /kaggle/input DBs to writable work dir (SQLite WAL open needs writable dir)."""
        dst = input_cache / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            print(f"[CACHE-INPUT] {src} -> {dst} ({src.stat().st_size / 1e9:.2f} GB)", flush=True)
            shutil.copy2(src, dst)
        return dst

    init_ckpt = args.init_checkpoint or find_first(["v57_gen16_best.pt"], roots)
    assert init_ckpt is not None and init_ckpt.exists(), "v57_gen16_best.pt not found!"
    warmup_db = args.warmup_db or find_first(["warmup_v3_3_kaggle.db"], roots)
    assert warmup_db is not None and warmup_db.exists(), "warmup_v3_3_kaggle.db not found!"
    split_json = args.split_json or find_first(["split_v3_3.json"], roots)
    v58_db = args.v58_mbb_db or find_first(["selfplay_v58_mbb.db"], roots)
    assert v58_db is not None and v58_db.exists(), "selfplay_v58_mbb.db not found!"

    found_dbs: List[Tuple[str, Path]] = []
    for name in ("selfplay_v56_gen14.db", "selfplay_v57_gen15.db", "selfplay_v57_gen16.db"):
        p = find_first([name], roots)
        if p is not None and p.exists():
            found_dbs.append((name, p))
    found_dbs.append(("selfplay_v58_mbb.db", v58_db))

    # Cache all inputs to writable /kaggle/working before SQLite/DDP reads (fixes
    # sqlite3.OperationalError: unable to open database file on read-only input mounts).
    found_dbs = [(nm, _cache_input(p)) for nm, p in found_dbs]
    init_ckpt = _cache_input(init_ckpt)
    warmup_db = _cache_input(warmup_db)
    if split_json is not None and split_json.exists():
        split_json = _cache_input(split_json)

    # Optional on-distribution open-tie MBB collection (PURE P1 without P1 heuristics + P2 tied-arch tournament!)
    if int(args.collect_open_tie_mbb) > 0:
        n_eps = int(args.collect_open_tie_mbb)
        open_tie_db = work / "selfplay_v58c_open_tie_mbb.db"
        if not open_tie_db.exists():
            n_w = min(n_gpus, 2)
            per_w = [n_eps // n_w + (1 if i < n_eps % n_w else 0) for i in range(n_w)]
            jobs = []
            shard_dbs = []
            for wi, ne in enumerate(per_w):
                if ne <= 0:
                    continue
                sdb = work / f"open_tie_shard_{wi}.db"
                sst = work / f"open_tie_stats_{wi}.json"
                shard_dbs.append(sdb)
                # CRITICAL: NO --v51-bp-p1-guide, NO --v55-sync-p1-chords, NO --forbid-p1-remove!
                # Phase 1 matches pure v4.5 inference; ONLY Phase 2 runs the tied-arch tournament!
                cmd_col = [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_selfplay_pipeline.py"),
                    "--_worker-shard",
                    "--checkpoint", str(init_ckpt),
                    "--generation", "17",
                    "--episodes", str(ne),
                    "--shard-db", str(sdb),
                    "--shard-stats", str(sst),
                    "--v45-mcts",
                    "--v50-train-tournament",
                    "--v57-inertia-push-tournament",
                    "--v58-mbb-tie-tournament",
                    "--balanced-family-quota",
                    "--balanced-family-mode", "v58_mbb",
                    "--num-simulations", "96",
                    "--max-phase1-steps", "80",
                    "--max-phase2-steps", "96",
                    "--seed", str(args.seed + 1000 * wi),
                    "--resume-shard",
                ]
                jobs.append((f"open_tie_w{wi}", cmd_col, wi))
            _run_parallel_subprocesses(jobs)
            from alphabuilder.src.logic.selfplay.storage import merge_selfplay_dbs

            merge_selfplay_dbs(shard_dbs, open_tie_db)
        found_dbs.append(("selfplay_v58c_open_tie_mbb.db", open_tie_db))

    sp_dbs_arg = ",".join(str(p) for _, p in found_dbs)
    rec_by_name = {
        "selfplay_v56_gen14.db": 0.6,
        "selfplay_v57_gen15.db": 0.9,
        "selfplay_v57_gen16.db": 1.2,
        "selfplay_v58_mbb.db": 2.0,
        "selfplay_v58c_open_tie_mbb.db": 2.4,
    }
    rec_weights = ",".join(f"{rec_by_name.get(nm, 1.0):.1f}" for nm, _ in found_dbs)

    launcher = (
        ["torchrun", "--standalone", f"--nproc_per_node={min(n_gpus, 2)}", str(REPO_ROOT / "scripts" / "train_selfplay_step.py")]
        if n_gpus >= 2
        else [sys.executable, str(REPO_ROOT / "scripts" / "train_selfplay_step.py")]
    )

    def _base_cmd(out_dir: Path, freeze_mode: str, lr: float, anchor_l2: float, seed: int) -> List[str]:
        cmd = launcher + [
            "--init-checkpoint", str(init_ckpt),
            "--selfplay-dbs", sp_dbs_arg,
            "--warmup-db", str(warmup_db),
            "--out-dir", str(out_dir),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(lr),
            "--selfplay-fraction", "1.0",
            "--min-epoch-samples", str(args.min_epoch_samples),
            "--lambda-policy", "1.0",
            "--lambda-op", "0.45",
            "--sed-input-prob", "1.0",
            "--freeze-mode", freeze_mode,
            "--anchor-l2-lambda", str(anchor_l2),
            "--wu-bp-strategies", "NONE",
            "--sp-hollow-exempt-bcs", "BRIDGE_MBB",
            "--sp-require-multisup",
            "--awr-beta", "0.25",
            "--awr-clip-min", "0.50",
            "--awr-clip-max", "3.0",
            "--episode-len-norm",
            "--db-recency-weights", rec_weights,
            "--bc-policy-weights", "BRIDGE_MBB:3.0",
            "--bc-policy-p2-only",
            "--strict-stop-filter",
            "--stop-max-volume", "0.140",
            "--stop-min-hollow", "0.20",
            "--res-balance-alpha", "0.20",
            "--res-max-repeat", "4",
            "--stratified-val-split",
            "--save-epoch-checkpoints",
            "--save-half-epoch",
            "--swa-last-k", "2",
            "--resume",
            "--seed", str(seed),
        ]
        if split_json is not None and split_json.exists():
            cmd.extend(["--split-json", str(split_json)])
        return cmd

    # Arm C1: 100% Bit-Exact Phase-1 Invariant (ONLY 4,035 P2-exact params: sed_enc/dec_adapter + op_head)
    cmd_c1 = _base_cmd(arm_c1_dir, "p2_adapters_exact", args.arm_c1_lr, args.arm_c1_anchor_l2, args.seed) + [
        "--phase-filter", "REFINEMENT",
    ]
    print("[ARM C1 — P2-EXACT ADAPTERS ONLY (4,035 params, BIT-EXACT P1)]", " ".join(cmd_c1), flush=True)
    subprocess.run(cmd_c1, check=True)

    # Arm C2: P2-exact adapters + frozen-trunk scalar Value/logC tail with pairwise distillation
    # Exclude ONLY heuristic-P1 `selfplay_v58_mbb.db` by name (keep pure on-policy `open_tie_mbb.db` P1 intact!)
    v58_mbb_idx = next(i for i, (nm, _) in enumerate(found_dbs) if nm == "selfplay_v58_mbb.db")
    cmd_c2 = _base_cmd(arm_c2_dir, "p2_adapters_and_value", args.arm_c2_lr, args.arm_c2_anchor_l2, args.seed + 100) + [
        "--value-head-lr-mult", str(args.arm_c2_value_lr_mult),
        "--lambda-value", "2.0",
        "--lambda-log-c", "0.55",
        "--huber-beta", "0.05",
        "--lambda-pair", "3.5",
        "--pair-batch-size", "16",
        "--p1-policy-exclude-db-indices", str(v58_mbb_idx),
    ]
    print("[ARM C2 — P2-ADAPTERS + SCALAR VALUE TAIL (12,613 params)]", " ".join(cmd_c2), flush=True)
    subprocess.run(cmd_c2, check=True)

    def _collect(prefix: str, d: Path) -> List[Tuple[str, Path]]:
        raw: List[Tuple[str, Path]] = []
        for ep_i in range(1, args.epochs + 1):
            hp = d / f"epoch_{ep_i}_half.pt"
            fp = d / f"epoch_{ep_i}.pt"
            if hp.exists():
                raw.append((f"{prefix}_ep{ep_i - 1}p5", hp))
            if fp.exists():
                raw.append((f"{prefix}_ep{ep_i}p0", fp))
        sp = d / "swa_model.pt"
        if sp.exists():
            raw.append((f"{prefix}_swa", sp))
        uniq: List[Tuple[str, Path]] = []
        for nm, p in raw:
            if not any(state_dicts_equal(p, up) for _, up in uniq):
                uniq.append((nm, p))
        return uniq

    cands = _collect("armC1", arm_c1_dir) + _collect("armC2", arm_c2_dir)
    g2_dir = eval_dir / "g2_screen"
    g2_dir.mkdir(parents=True, exist_ok=True)
    base_rows = _screen_g2_batch(cands, g2_dir, init_ckpt, n_gpus)
    base_rows.sort(key=lambda r: (r["g2_connected"], r["g2_score"]), reverse=True)

    soup_cands: List[Tuple[str, Path]] = []
    best_c1 = next((r for r in base_rows if r["name"].startswith("armC1_") and r["g2_connected"]), None)
    best_c2 = next((r for r in base_rows if r["name"].startswith("armC2_") and r["g2_connected"]), None)
    if best_c1 is not None:
        soup_cands.append(("soup_C1_50", make_weight_soup(init_ckpt, Path(best_c1["checkpoint"]), 0.50, soup_dir / "soup_C1_50.pt")))
    if best_c2 is not None:
        soup_cands.append(("soup_C2_50", make_weight_soup(init_ckpt, Path(best_c2["checkpoint"]), 0.50, soup_dir / "soup_C2_50.pt")))
    if best_c1 is not None and best_c2 is not None:
        soup_cands.append(("soup_C1C2_50", make_weight_soup(Path(best_c1["checkpoint"]), Path(best_c2["checkpoint"]), 0.50, soup_dir / "soup_C1C2_50.pt")))
    soup_rows = _screen_g2_batch(soup_cands, g2_dir, init_ckpt, n_gpus) if soup_cands else []
    all_rows = sorted(base_rows + soup_rows, key=lambda r: (r["g2_connected"], r["g2_score"]), reverse=True)
    atomic_write_json(eval_dir / "g2_screening_v58c.json", all_rows)

    winners = [r for r in all_rows if r["beats_beso_g2"]]
    to_eval = winners[: max(1, int(args.max_full_eval_cands))] if winners else [r for r in all_rows if r["g2_connected"]][:1]
    full_reports: Dict[str, Any] = {}
    for cand in to_eval:
        nm = cand["name"]
        ckpt = Path(cand["checkpoint"])
        tag = f"v58c_{nm}"
        ext_j, ext_db = eval_dir / f"eval_{tag}_canonical.json", eval_dir / f"eval_{tag}_canonical.db"
        ood_j, ood_db = eval_dir / f"eval_{tag}_ood.json", eval_dir / f"eval_{tag}_ood.db"
        cmp_j = eval_dir / f"compare_beso_{tag}.json"
        jobs = []
        if not _is_valid_eval_json(ext_j, expected_n=6):
            jobs.append((f"{tag}_canonical", build_eval_cmd(ckpt, tag, "canonical", ext_db, ext_j), 0))
        if not _is_valid_eval_json(ood_j, expected_n=4):
            jobs.append((f"{tag}_ood", build_eval_cmd(ckpt, tag, "ood", ood_db, ood_j), 1 if n_gpus >= 2 else 0))
        if jobs:
            if n_gpus >= 2 and len(jobs) == 2:
                _run_parallel_subprocesses(jobs)
            else:
                for lbl, cmd, gid in jobs:
                    _run_parallel_subprocesses([(lbl, cmd, gid)])
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "evaluate_blind_suite_t1_t6.py"),
                "--mode", "compare-dev",
                "--ext-json", str(ext_j),
                "--ood-json", str(ood_j),
                "--out-json", str(cmp_j),
            ],
            check=True,
        )
        full_reports[nm] = json.loads(cmp_j.read_text(encoding="utf-8"))

    best_full_name = None
    best_full_rep = None
    for nm, rep in full_reports.items():
        g2_row = next((r for r in rep["per_scenario"] if r["scenario_id"] == "G2_bridge_mbb"), None)
        g2_ok = bool(g2_row and g2_row["ab_connected"] and g2_row["ab_score"] > BESO_G2_PARETO)
        k_cur = (g2_ok, rep["gates"]["all_connected_10_10"], rep["ab_combo"])
        if best_full_rep is None:
            best_full_name, best_full_rep = nm, rep
        else:
            prev_g2 = next((r for r in best_full_rep["per_scenario"] if r["scenario_id"] == "G2_bridge_mbb"), None)
            prev_ok = bool(prev_g2 and prev_g2["ab_connected"] and prev_g2["ab_score"] > BESO_G2_PARETO)
            if k_cur > (prev_ok, best_full_rep["gates"]["all_connected_10_10"], best_full_rep["ab_combo"]):
                best_full_name, best_full_rep = nm, rep

    best_g2_row = (
        next((r for r in best_full_rep["per_scenario"] if r["scenario_id"] == "G2_bridge_mbb"), None)
        if best_full_rep
        else None
    )
    verdict = {
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_min": round((time.time() - t_global) / 60.0, 2),
        "init_checkpoint_sha256": sha256_file(init_ckpt),
        "beso_g2_target": BESO_G2_PARETO,
        "gen16_best_g2": GEN16_BEST_G2,
        "gen16_best_combo": GEN16_BEST_COMBO,
        "g2_screening": all_rows,
        "promoted_candidate": best_full_name,
        "g2_direct_victory": bool(best_g2_row and best_g2_row["ab_connected"] and best_g2_row["ab_score"] > BESO_G2_PARETO),
        "g2_official_row": best_g2_row,
        "full_dev_summary": (
            {
                "ab_combo": best_full_rep["ab_combo"],
                "combo_delta": best_full_rep["combo_delta"],
                "conn_ext": best_full_rep["conn_ext"],
                "conn_ood": best_full_rep["conn_ood"],
                "all10_bootstrap": best_full_rep["all10_bootstrap"],
                "gates": best_full_rep["gates"],
            }
            if best_full_rep
            else None
        ),
        "full_reports": {
            k: {
                "ab_combo": v["ab_combo"],
                "combo_delta": v["combo_delta"],
                "gates": v["gates"],
                "g2_row": next((r for r in v["per_scenario"] if r["scenario_id"] == "G2_bridge_mbb"), None),
            }
            for k, v in full_reports.items()
        },
        "t1_t6_untouched": True,
    }
    atomic_write_json(eval_dir / "v58c_p2only_final_verdict.json", verdict)
    print("[v5.8c P2-ONLY FINAL VERDICT]", json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
