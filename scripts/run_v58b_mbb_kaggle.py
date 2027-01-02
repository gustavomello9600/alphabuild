#!/usr/bin/env python3
"""
Self-Contained Kaggle (2xT4) Runner for Stage 6 v5.8b-MBB (Surgical Anchored Retry).

Diagnosis from v5.8-MBB v3 (why G2 degraded +0.7861 -> +0.6850 -> +0.6218 -> -1.0):
  1. Multiplicative Phase-1 gradient spike: recency(2.8) * multisup_p1(2.5) * bc_policy(3.0)
     = 21.0x (capped 15.0x) on ONLY 8 off-center MBB games, also leaking into blueprint_loss
     and bp0_loss at 1.8x BP LR.
  2. Phase-1 policy-inference mismatch: v5.8 collection used `bridge_core_repulsion=2.2` +
     `tie_corr=+1.25` + `--forbid-p1-remove`, which are absent in pure v4.5 eval. Overfitting
     to those split-path P1 trajectories at 15x weight caused hollow collapse (ep1-2) and
     PHASE1_STAGNATION (ep3-4, SWA).
  3. Removing `--sp-hollow-exempt-bcs BRIDGE_MBB` wiped out Gen 14-16 MBB blueprints.
  4. Meanwhile, Step 1 collection SUCCEEDED: `selfplay_v58_mbb.db` already contains 8/8
     connected top-deck tied-arch bridges averaging +0.888 (hollow=44.7%) + counterfactual
     Phase-2 probes!

v5.8b Strategy (Zero Re-Collection, ~1h25-1h35 total on Kaggle 2xT4):
  - Reuses `selfplay_v58_mbb.db` directly (attached from v3 kernel output / input dataset).
  - Decouples Phase-1 vs Phase-2 via `--bc-policy-p2-only` + `--p1-policy-exclude-db-indices 3`
    (preserves Gen 16 best's working 27-step Phase-1 connection while training Phase-2
    refinement, value_head, log_c_head, and counterfactual pairs on the +0.888 tied-arches!).
  - Adds L2-SP continual-learning anchor (`--anchor-l2-lambda`) toward `v57_gen16_best.pt`.
  - Runs TWO fast complementary 2-epoch arms with half-epoch checkpointing (`0.5, 1.0, 1.5, 2.0`):
      * Arm A (`armA_l2sp`): full model, gentle lr=2e-6 (0.4e-6 ep1 -> 2.0e-6 ep2), L2-SP=3e-3
      * Arm B (`armB_frozen_enc`): frozen encoder/Transformer, heads+decoder only, lr=4e-6, L2-SP=1e-3
  - Screens all 8 checkpoints + WiSE-FT weight soups with `v57_gen16_best` on pure unchanged
    v4.5 `G2_bridge_mbb`, then runs full official `S1-S6 || G1-G4` on the top G2 winner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    audit_db_mbb,
    build_eval_cmd,
    find_first,
    sha256_file,
    state_dicts_equal,
)


def relative_weight_drift(ckpt_a: Path, ckpt_b: Path) -> float:
    """Compute ||theta_b - theta_a||_2 / ||theta_a||_2 across floating-point tensors."""
    pa = torch.load(ckpt_a, map_location="cpu", weights_only=False)
    pb = torch.load(ckpt_b, map_location="cpu", weights_only=False)
    sa = pa["model_state_dict"] if isinstance(pa, dict) and "model_state_dict" in pa else pa
    sb = pb["model_state_dict"] if isinstance(pb, dict) and "model_state_dict" in pb else pb
    diff_sq = 0.0
    base_sq = 0.0
    for k, va in sa.items():
        if k in sb and torch.is_floating_point(va):
            a = va.float()
            b = sb[k].float()
            diff_sq += float(((b - a) ** 2).sum().item())
            base_sq += float((a ** 2).sum().item())
    return (diff_sq ** 0.5) / max(base_sq ** 0.5, 1e-12)


def make_weight_soup(ckpt_a: Path, ckpt_b: Path, alpha_b: float, out_path: Path) -> Path:
    """WiSE-FT linear weight interpolation: (1 - alpha_b) * ckpt_a + alpha_b * ckpt_b."""
    pa = torch.load(ckpt_a, map_location="cpu", weights_only=False)
    pb = torch.load(ckpt_b, map_location="cpu", weights_only=False)
    sa = pa["model_state_dict"] if isinstance(pa, dict) and "model_state_dict" in pa else pa
    sb = pb["model_state_dict"] if isinstance(pb, dict) and "model_state_dict" in pb else pb
    w_a = 1.0 - float(alpha_b)
    w_b = float(alpha_b)
    merged: Dict[str, torch.Tensor] = {}
    for k, va in sa.items():
        if k in sb and torch.is_floating_point(va):
            merged[k] = (w_a * va.float() + w_b * sb[k].float()).to(dtype=va.dtype)
        else:
            merged[k] = va.clone()
    payload = {
        "epoch": -1,
        "model_state_dict": merged,
        "config": (pa.get("config") if isinstance(pa, dict) else {}) or {},
        "soup_meta": {"ckpt_a": str(ckpt_a), "ckpt_b": str(ckpt_b), "alpha_b": float(alpha_b)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return out_path


def _screen_g2_batch(
    cands: List[Tuple[str, Path]],
    g2_screen_dir: Path,
    init_ckpt: Path,
    n_gpus: int,
) -> List[Dict[str, Any]]:
    pending: List[Tuple[str, Path, Path, Path]] = []
    for nm, ckpt in cands:
        j_out = g2_screen_dir / f"eval_v58b_{nm}_G2.json"
        db_out = g2_screen_dir / f"eval_v58b_{nm}_G2.db"
        if not _is_valid_eval_json(j_out, expected_n=1):
            pending.append((nm, ckpt, db_out, j_out))

    step_sz = min(n_gpus, 2)
    for idx in range(0, len(pending), step_sz):
        batch = pending[idx : idx + step_sz]
        jobs = [
            (f"g2_screen_{nm}", build_eval_cmd(ckpt, f"v58b_{nm}", "ood", db_out, j_out, scenarios="G2_bridge_mbb"), g_idx)
            for g_idx, (nm, ckpt, db_out, j_out) in enumerate(batch)
        ]
        _run_parallel_subprocesses(jobs)

    out_rows: List[Dict[str, Any]] = []
    for nm, ckpt in cands:
        j_out = g2_screen_dir / f"eval_v58b_{nm}_G2.json"
        ep = json.loads(j_out.read_text(encoding="utf-8"))["episodes"][0]
        sc = float(ep["final_score"])
        conn = bool(ep["connected_final"])
        geom = ep.get("geometry") or {}
        drift = relative_weight_drift(init_ckpt, ckpt)
        out_rows.append({
            "name": nm,
            "checkpoint": str(ckpt),
            "rel_weight_drift": round(drift, 6),
            "g2_connected": conn,
            "g2_score": round(sc, 6),
            "delta_vs_beso": round(sc - BESO_G2_PARETO, 6),
            "delta_vs_gen16_best": round(sc - GEN16_BEST_G2, 6),
            "beats_beso_g2": bool(conn and sc > BESO_G2_PARETO),
            "g2_volume_pct": round(float(ep["final_volume"]) * 100.0, 2),
            "g2_compliance": round(float(ep["final_compliance"]), 2) if ep.get("final_compliance") is not None else None,
            "g2_hollow_pct": round(float(geom.get("hollow_ratio_xy", 0.0)) * 100.0, 2),
            "end_reason": str(ep.get("end_reason", "")),
        })
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 v5.8b-MBB Surgical Anchored Kaggle Runner (Zero Re-Collection).")
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/v58b_mbb_work"))
    parser.add_argument("--search-roots", type=str, default="/kaggle/input,/kaggle/working,/content/work")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--v58-mbb-db", type=Path, default=None, help="Pre-collected selfplay_v58_mbb.db from v3 output (auto-discovered)")
    parser.add_argument("--warmup-db", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--min-epoch-samples", type=int, default=8000)
    parser.add_argument("--arm-a-lr", type=float, default=2.0e-6)
    parser.add_argument("--arm-a-anchor-l2", type=float, default=50.0, help="Decoupled lr*lambda (2e-6*50 = 1e-4/step)")
    parser.add_argument("--arm-b-lr", type=float, default=4.0e-6)
    parser.add_argument("--arm-b-anchor-l2", type=float, default=25.0, help="Decoupled lr*lambda (4e-6*25 = 1e-4/step)")
    parser.add_argument("--max-full-eval-cands", type=int, default=2)
    parser.add_argument("--seed", type=int, default=5827)
    args = parser.parse_args()

    t_global = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    assert n_gpus >= 1, "CUDA GPU required!"
    print("=" * 76)
    print(f"AlphaBuild Stage 6 v5.8b-MBB (Anchored Surgical Retry) | GPUs={n_gpus}")
    print("Strategy: Reuse selfplay_v58_mbb.db | P2-only MBB boost | L2-SP + Frozen-Enc + WiSE-FT")
    print("Invariants: 100% BESO-free training | Pure v4.5 inference | T1-T6 untouched")
    print("=" * 76, flush=True)

    roots = [Path(p.strip()) for p in args.search_roots.split(",") if p.strip()]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    arm_a_dir = args.work_dir / "armA_l2sp_train"
    arm_b_dir = args.work_dir / "armB_frozen_enc_train"
    soup_dir = args.work_dir / "soups"
    eval_dir = args.work_dir / "v58b_eval"
    input_cache = args.work_dir / "input_cache"
    for d in (arm_a_dir, arm_b_dir, soup_dir, eval_dir, input_cache):
        d.mkdir(parents=True, exist_ok=True)

    def _cache_input(src: Path) -> Path:
        dst = input_cache / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            print(f"[CACHE-INPUT] {src} -> {dst} ({src.stat().st_size / 1e9:.2f} GB)", flush=True)
            shutil.copy2(src, dst)
        return dst

    # -------------------------------------------------------------------------
    # STEP 0: Locate & cache all inputs (reusing selfplay_v58_mbb.db from v3!)
    # -------------------------------------------------------------------------
    init_ckpt = args.init_checkpoint or find_first(["v57_gen16_best.pt", "*gen16*best*.pt"], roots)
    if init_ckpt is None or not init_ckpt.exists():
        raise FileNotFoundError(f"Could not locate v57_gen16_best.pt across {roots}")
    assert zipfile.is_zipfile(init_ckpt), f"Corrupted checkpoint: {init_ckpt}"

    warmup_db = args.warmup_db or find_first(["warmup_v3_3_kaggle.db", "*warmup*.db"], roots)
    if warmup_db is None or not warmup_db.exists():
        raise FileNotFoundError(f"Could not locate warmup_v3_3_kaggle.db across {roots}")
    split_json = args.split_json or find_first(["split_v3_3.json"], roots)

    db_specs = [
        ("gen14", ["selfplay_v56_gen14.db"]),
        ("gen15", ["selfplay_v57_gen15.db"]),
        ("gen16", ["selfplay_v57_gen16.db"]),
        ("v58_mbb", ["selfplay_v58_mbb.db"]),
    ]
    found_dbs: List[Tuple[str, Path]] = []
    for tag, pats in db_specs:
        if tag == "v58_mbb" and args.v58_mbb_db is not None and args.v58_mbb_db.exists():
            p = args.v58_mbb_db
        else:
            p = find_first(pats, roots)
        if p is None:
            raise FileNotFoundError(
                f"Missing required replay DB '{tag}' ({pats}) across {roots}. "
                "Attach v3 kernel output (selfplay_v58_mbb.db) to this Kaggle notebook!"
            )
        found_dbs.append((tag, _cache_input(p)))

    init_ckpt = _cache_input(init_ckpt)
    warmup_db = _cache_input(warmup_db)
    if split_json is not None and split_json.exists():
        split_json = _cache_input(split_json)
    init_sha = sha256_file(init_ckpt)

    print(f"[STEP 0 AUDIT] Init={init_ckpt.name} SHA={init_sha[:12]}")
    v58_db_idx = len(found_dbs) - 1  # index 3 = selfplay_v58_mbb.db
    for i, (tag, p) in enumerate(found_dbs):
        info = audit_db_mbb(p)
        print(
            f"  [{i}] {tag:8s}: {info['total_games']:2d} games, {info['total_steps']:4d} steps, "
            f"{info['total_probes']:4d} probes | MBB={info['mbb_total']} (top={info['mbb_top_deck']}, bot={info['mbb_bottom_deck']})",
            flush=True,
        )

    sp_dbs_arg = ",".join(str(p) for _, p in found_dbs)
    launcher = (
        ["torchrun", "--standalone", f"--nproc_per_node={min(n_gpus, 2)}", str(REPO_ROOT / "scripts" / "train_selfplay_step.py")]
        if n_gpus >= 2
        else [sys.executable, str(REPO_ROOT / "scripts" / "train_selfplay_step.py")]
    )

    def _build_train_cmd(
        out_dir: Path,
        lr: float,
        anchor_l2: float,
        rec_weights: str,
        multisup_p1_w: float,
        mbb_p2_w: float,
        lambda_bp: float,
        lambda_bp_empty: float,
        lambda_pair: float,
        freeze_encoder: bool,
        seed: int,
    ) -> List[str]:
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
            "--lambda-value", "2.5",
            "--lambda-bp", str(lambda_bp),
            "--lambda-log-c", "0.55",
            "--lambda-op", "0.35",
            "--huber-beta", "0.05",
            "--lambda-pair", str(lambda_pair),
            "--pair-batch-size", "16",
            "--sed-input-prob", "0.50",
            "--allow-p1-remove",
            "--wu-bp-strategies", "NONE",
            "--enable-sp-blueprint",
            "--sp-bp-top-quantile", "0.65",
            "--sp-bp-min-reward", "0.45",
            "--sp-bp-max-volume", "0.16",
            "--sp-bp-min-hollow", "0.15",
            "--sp-hollow-exempt-bcs", "BRIDGE_MBB",
            "--sp-policy-min-hollow", "0.0",
            "--sp-p1-policy-min-hollow", "0.0",
            "--sp-require-multisup",
            "--bp-empty-aux-prob", "0.50" if lambda_bp_empty > 0.0 else "0.0",
            "--lambda-bp-empty", str(lambda_bp_empty),
            "--bp-head-lr-mult", "1.0",
            "--eval-bp-empty",
            "--awr-beta", "0.20",
            "--awr-clip-min", "0.50",
            "--awr-clip-max", "2.5",
            "--episode-len-norm",
            "--db-recency-weights", rec_weights,
            "--multisup-p1-weight", str(multisup_p1_w),
            "--bc-policy-weights", f"BRIDGE_MBB:{mbb_p2_w:.2f}",
            "--bc-policy-p2-only",
            "--p1-policy-exclude-db-indices", str(v58_db_idx),
            "--anchor-l2-lambda", str(anchor_l2),
            "--strict-stop-filter",
            "--stop-max-volume", "0.140",
            "--stop-min-hollow", "0.20",
            "--res-balance-alpha", "0.20",
            "--res-max-repeat", "4",
            "--stratified-val-split",
            "--early-stopping-patience", "0",
            "--save-epoch-checkpoints",
            "--save-half-epoch",
            "--swa-last-k", "2",
            "--resume",
            "--seed", str(seed),
        ]
        if freeze_encoder:
            cmd.append("--freeze-encoder")
        if split_json is not None and split_json.exists():
            cmd.extend(["--split-json", str(split_json)])
        return cmd

    # -------------------------------------------------------------------------
    # STEP 1A: Arm A — Ultra-Gentle L2-SP Full-Model Fine-Tune (~10 min)
    # -------------------------------------------------------------------------
    t1a = time.time()
    cmd_a = _build_train_cmd(
        out_dir=arm_a_dir,
        lr=args.arm_a_lr,
        anchor_l2=args.arm_a_anchor_l2,
        rec_weights="0.7,1.0,1.4,1.6",
        multisup_p1_w=1.3,
        mbb_p2_w=2.2,
        lambda_bp=0.35,
        lambda_bp_empty=0.40,
        lambda_pair=3.0,
        freeze_encoder=False,
        seed=args.seed,
    )
    print("[STEP 1A — ARM A L2-SP FULL]", " ".join(cmd_a), flush=True)
    subprocess.run(cmd_a, check=True)
    print(f"[STEP 1A DONE in {(time.time()-t1a)/60:.1f}m]", flush=True)

    # -------------------------------------------------------------------------
    # STEP 1B: Arm B — Frozen-Encoder Phase-2 & Heads Fine-Tune (~6 min)
    # -------------------------------------------------------------------------
    t1b = time.time()
    cmd_b = _build_train_cmd(
        out_dir=arm_b_dir,
        lr=args.arm_b_lr,
        anchor_l2=args.arm_b_anchor_l2,
        rec_weights="0.7,1.0,1.4,1.8",
        multisup_p1_w=1.2,
        mbb_p2_w=2.5,
        lambda_bp=0.30,
        lambda_bp_empty=0.0,
        lambda_pair=3.5,
        freeze_encoder=True,
        seed=args.seed + 100,
    )
    print("[STEP 1B — ARM B FROZEN-ENCODER]", " ".join(cmd_b), flush=True)
    subprocess.run(cmd_b, check=True)
    print(f"[STEP 1B DONE in {(time.time()-t1b)/60:.1f}m]", flush=True)

    # -------------------------------------------------------------------------
    # STEP 2: Parallel 2xT4 Pure v4.5 G2 Screening across Arm A & Arm B
    # -------------------------------------------------------------------------
    def _collect_arm_ckpts(prefix: str, d: Path) -> List[Tuple[str, Path]]:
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

    arm_a_cands = _collect_arm_ckpts("armA", arm_a_dir)
    arm_b_cands = _collect_arm_ckpts("armB", arm_b_dir)
    g2_screen_dir = eval_dir / "g2_screen"
    g2_screen_dir.mkdir(parents=True, exist_ok=True)

    t2 = time.time()
    base_rows = _screen_g2_batch(arm_a_cands + arm_b_cands, g2_screen_dir, init_ckpt, n_gpus)
    base_rows.sort(key=lambda r: (r["g2_connected"], r["g2_score"]), reverse=True)

    # -------------------------------------------------------------------------
    # STEP 2b: Automatic WiSE-FT Model Soups with Gen 16 best & Arm A/B
    # -------------------------------------------------------------------------
    best_a = next((r for r in base_rows if r["name"].startswith("armA_") and r["g2_connected"]), None)
    best_b = next((r for r in base_rows if r["name"].startswith("armB_") and r["g2_connected"]), None)
    soup_cands: List[Tuple[str, Path]] = []
    if best_a is not None:
        soup_cands.append(("soup_A50", make_weight_soup(init_ckpt, Path(best_a["checkpoint"]), 0.50, soup_dir / "soup_A50.pt")))
    if best_b is not None:
        soup_cands.append(("soup_B50", make_weight_soup(init_ckpt, Path(best_b["checkpoint"]), 0.50, soup_dir / "soup_B50.pt")))
    if best_a is not None and best_b is not None:
        soup_cands.append(("soup_AB50", make_weight_soup(Path(best_a["checkpoint"]), Path(best_b["checkpoint"]), 0.50, soup_dir / "soup_AB50.pt")))
    if base_rows and base_rows[0]["g2_connected"] and base_rows[0]["g2_score"] > 0.79:
        soup_cands.append(("soup_top70", make_weight_soup(init_ckpt, Path(base_rows[0]["checkpoint"]), 0.70, soup_dir / "soup_top70.pt")))

    soup_rows = _screen_g2_batch(soup_cands, g2_screen_dir, init_ckpt, n_gpus) if soup_cands else []
    all_g2_rows = base_rows + soup_rows
    all_g2_rows.sort(key=lambda r: (r["g2_connected"], r["g2_score"]), reverse=True)
    atomic_write_json(eval_dir / "g2_screening_v58b.json", all_g2_rows)

    print("=" * 76)
    print(f"[STEP 2 G2 SCREENING DONE in {(time.time()-t2)/60:.1f}m] Target BESO={BESO_G2_PARETO:.6f} | Gen16={GEN16_BEST_G2:.6f}")
    for r in all_g2_rows:
        tag = "BEATS BESO!" if r["beats_beso_g2"] else ("IMPROVED" if r["delta_vs_gen16_best"] > 0 else "BELOW")
        print(
            f"  {r['name']:12s} | G2={r['g2_score']:+.6f} (dBESO={r['delta_vs_beso']:+.6f}, dG16={r['delta_vs_gen16_best']:+.6f}) | "
            f"conn={str(r['g2_connected']):5s} V={r['g2_volume_pct']:5.2f}% C={str(r['g2_compliance']):>6s} Hol={r['g2_hollow_pct']:5.1f}% "
            f"drift={r['rel_weight_drift']:.4f} | {tag}",
            flush=True,
        )
    print("=" * 76, flush=True)

    # -------------------------------------------------------------------------
    # STEP 3: Full Official Pure v4.5 Evaluation (S1-S6 || G1-G4) on Winner(s)
    # -------------------------------------------------------------------------
    winners = [r for r in all_g2_rows if r["beats_beso_g2"]]
    if winners:
        to_full_eval = winners[: max(1, int(args.max_full_eval_cands))]
    else:
        to_full_eval = [r for r in all_g2_rows if r["g2_connected"]][:1]

    full_reports: Dict[str, Any] = {}
    for cand in to_full_eval:
        nm = cand["name"]
        ckpt = Path(cand["checkpoint"])
        tag = f"v58b_{nm}"
        ext_j = eval_dir / f"eval_{tag}_canonical.json"
        ext_db = eval_dir / f"eval_{tag}_canonical.db"
        ood_j = eval_dir / f"eval_{tag}_ood.json"
        ood_db = eval_dir / f"eval_{tag}_ood.db"
        cmp_j = eval_dir / f"compare_beso_{tag}.json"

        t3 = time.time()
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
        rep = json.loads(cmp_j.read_text(encoding="utf-8"))
        full_reports[nm] = rep
        print(f"[STEP 3 DONE {nm} in {(time.time()-t3)/60:.1f}m] Combo={rep['ab_combo']:.6f} (d={rep['combo_delta']:+.6f})", flush=True)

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
        "init_checkpoint_sha256": init_sha,
        "beso_g2_target": BESO_G2_PARETO,
        "gen16_best_g2": GEN16_BEST_G2,
        "gen16_best_combo": GEN16_BEST_COMBO,
        "g2_screening": all_g2_rows,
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
        "t1_t6_untouched": True,
    }
    atomic_write_json(eval_dir / "v58b_mbb_final_verdict.json", verdict)
    print("\n" + "=" * 76)
    print("[v5.8b-MBB FINAL VERDICT]", json.dumps(verdict, indent=2))
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
