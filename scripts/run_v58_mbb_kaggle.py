#!/usr/bin/env python3
"""
Self-Contained Kaggle (2xT4) / Colab (1xT4) Runner for Stage 6 v5.8-MBB (Gen 17-MBB).

Goal:
  Surgical fine-tuning cycle derived from Gen 16 `best` (`v57_gen16_best.pt`, Combo 0.6510,
  10/10 connected) targeting direct victory over BESO 3D Pareto on `G2_bridge_mbb`
  (> 0.819189453125) while preserving 10/10 connectivity and robust dominance across S1-S6/G1-G4.

Invariants (100% enforced):
  - 100% BESO-free collection & training (pure Euler-Bernoulli statics tie-chord closure in
    training-only Phase-2 tournament; BESO is used ONLY in evaluation comparison).
  - Official v4.5 pure inference 100% untouched (`--v45-mcts --p2-stepped-batch --fem-backend
    fast_amg --num-simulations 160 --max-phase1-steps 80 --max-phase2-steps 96`, NEVER
    `--forbid-p1-remove`, NEVER any tie helper).
  - Frozen Blind Suite T1-T6 is NEVER touched or reopened.
  - Strictly disjoint training scenarios (`bridge_mbb_top` excludes `|lx - 32| <= 1` and `lx = 20`).

Steps (total ~2.5-3.5h wall clock on Kaggle 2xT4):
  Step 0 (~1 min):  Input discovery, SHA-256 verification, SQLite audit of existing BRIDGE_MBB.
  Step 1 (~1.2 h):  Parallel 2xT4 collection of 12 surgical `v58_mbb` episodes (8 top-deck
                    tied-arch BRIDGE_MBB + 4 anti-forgetting anchors) from `v57_gen16_best.pt`.
  Step 2 (~22 min): 2xT4 DDP surgical 4-epoch fine-tune (`lr=6e-6`, `BRIDGE_MBB:3.0`,
                    `multisup-p1-weight=2.5`, hollow tied-arch blueprint filter, SWA last-2).
  Step 3 (~20 min): Parallel 2xT4 pure v4.5 `G2_bridge_mbb` screening across all unique
                    epoch/SWA checkpoints (~10 min per pair).
  Step 4 (~50 min): Parallel 2xT4 full official v4.5 `Canonical (S1-S6) || OOD (G1-G4)` +
                    `compare-dev` on top G2 candidate (and runner-up if both beat 0.819189).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.logic.selfplay.p2_control import measure_blueprint_truss_quality
from alphabuilder.src.logic.selfplay.storage import merge_selfplay_dbs
from alphabuilder.src.logic.storage import deserialize_array

BESO_G2_PARETO = 0.819189453125
GEN16_BEST_G2 = 0.7861119036400998
GEN16_BEST_COMBO = 0.650979


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def find_first(patterns: List[str], roots: List[Path]) -> Optional[Path]:
    for pat in patterns:
        for r in roots:
            if r.exists():
                hits = sorted(r.rglob(pat))
                for h in hits:
                    if h.is_file() and h.stat().st_size > 0:
                        return h
    return None


def state_dicts_equal(ckpt_a: Path, ckpt_b: Path) -> bool:
    if not (ckpt_a.exists() and ckpt_b.exists()):
        return False
    pa = torch.load(ckpt_a, map_location="cpu", weights_only=False)
    pb = torch.load(ckpt_b, map_location="cpu", weights_only=False)
    sa = pa["model_state_dict"] if isinstance(pa, dict) and "model_state_dict" in pa else pa
    sb = pb["model_state_dict"] if isinstance(pb, dict) and "model_state_dict" in pb else pb
    if set(sa.keys()) != set(sb.keys()):
        return False
    return all(torch.equal(sa[k], sb[k]) for k in sa.keys())


def audit_db_mbb(db_path: Path) -> Dict[str, Any]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        qc = con.execute("PRAGMA quick_check;").fetchone()[0]
        total_games = int(con.execute("SELECT COUNT(*) FROM games").fetchone()[0])
        total_steps = int(con.execute("SELECT COUNT(*) FROM game_steps").fetchone()[0])
        has_probes = con.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='fem_probes'"
        ).fetchone()[0]
        total_probes = int(con.execute("SELECT COUNT(*) FROM fem_probes").fetchone()[0]) if has_probes else 0

        mbb_rows = con.execute(
            "SELECT game_id, load_config, resolution, final_score, final_compliance, final_volume "
            "FROM games WHERE UPPER(bc_type)='BRIDGE_MBB'"
        ).fetchall()
        mbb_details = []
        top_cnt = bot_cnt = 0
        for gid, lcfg_s, res_s, sc, comp, vol in mbb_rows:
            lcfg = json.loads(lcfg_s) if lcfg_s else {}
            res = json.loads(res_s) if res_s else [64, 32, 8]
            ly = int(lcfg.get("y", 0))
            lx = int(lcfg.get("x", -1))
            deck = "top" if ly > (int(res[1]) // 2) else "bottom"
            if deck == "top":
                top_cnt += 1
            else:
                bot_cnt += 1
            last_row = con.execute(
                "SELECT density_blob, is_connected FROM game_steps WHERE game_id=? ORDER BY step DESC LIMIT 1",
                (gid,),
            ).fetchone()
            hol = 0.0
            conn_f = False
            if last_row and last_row[0]:
                arr = deserialize_array(last_row[0]) > 0.5
                hol, _ = measure_blueprint_truss_quality(arr)
                conn_f = bool(last_row[1])
            mbb_details.append({
                "game_id": gid,
                "deck": deck,
                "lx": lx,
                "ly": ly,
                "connected": conn_f,
                "score": round(float(sc), 4) if sc is not None else None,
                "compliance": round(float(comp), 2) if comp is not None else None,
                "volume_pct": round(float(vol) * 100.0, 2) if vol is not None else None,
                "hollow_pct": round(float(hol) * 100.0, 2),
            })
        return {
            "path": str(db_path),
            "size_mb": round(db_path.stat().st_size / (1024.0 * 1024.0), 2),
            "integrity": str(qc),
            "total_games": total_games,
            "total_steps": total_steps,
            "total_probes": total_probes,
            "mbb_total": len(mbb_details),
            "mbb_top_deck": top_cnt,
            "mbb_bottom_deck": bot_cnt,
            "mbb_games": mbb_details,
        }
    finally:
        con.close()


def _run_parallel_subprocesses(jobs: List[Tuple[str, List[str], int]]) -> None:
    """Run `(label, cmd, gpu_id)` jobs concurrently across distinct GPUs."""
    procs: List[Tuple[str, subprocess.Popen]] = []
    for label, cmd, gpu_id in jobs:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("MKL_NUM_THREADS", "2")
        env.setdefault("OPENBLAS_NUM_THREADS", "2")
        print(f"[LAUNCH GPU {gpu_id}] {label}: {' '.join(cmd)}", flush=True)
        procs.append((label, subprocess.Popen(cmd, env=env)))

    failed: List[Tuple[str, int]] = []
    for label, proc in procs:
        rc = proc.wait()
        print(f"[DONE] {label} -> rc={rc}", flush=True)
        if rc != 0:
            failed.append((label, rc))
    if failed:
        raise RuntimeError(f"Parallel jobs failed: {failed}")


def _is_valid_eval_json(path: Path, expected_n: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return len(d.get("episodes", [])) == expected_n
    except Exception:
        return False


def build_eval_cmd(
    ckpt: Path,
    tag: str,
    suite: str,
    db_out: Path,
    json_out: Path,
    scenarios: str = "",
    num_simulations: int = 160,
    max_p1: int = 80,
    max_p2: int = 96,
) -> List[str]:
    """Official unchanged v4.5 pure evaluation command (NEVER passes --forbid-p1-remove)."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_inference_scenarios.py"),
        "--checkpoint", str(ckpt),
        "--prefix", f"{tag}_{suite}",
        "--checkpoint-version", f"{tag}-{suite}",
        "--db-path", str(db_out),
        "--json-out", str(json_out),
        "--device", "cuda",
        "--num-simulations", str(num_simulations),
        "--max-phase1-steps", str(max_p1),
        "--max-phase2-steps", str(max_p2),
        "--suite", suite,
        "--fem-backend", "fast_amg",
        "--p2-stepped-batch",
        "--v45-mcts",
    ]
    if scenarios.strip():
        cmd.extend(["--scenarios", scenarios.strip()])
    return cmd


def sync_if_dir(src_dir: Path, dst_root: Optional[Path], subdir: str) -> None:
    if dst_root is None:
        return
    dst = dst_root / subdir
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--update", str(src_dir) + "/", str(dst) + "/"], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 v5.8-MBB (Gen 17-MBB) Kaggle/Colab Runner.")
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/v58_mbb_work"))
    parser.add_argument("--search-roots", type=str, default="/kaggle/input,/kaggle/working,/content/work")
    parser.add_argument("--drive-outputs-root", type=Path, default=None, help="Optional mirror dir (e.g. /content/drive/MyDrive/alphabuild_colab/outputs)")
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Explicit path to v57_gen16_best.pt (auto-discovered if omitted)")
    parser.add_argument("--warmup-db", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=12, help="Surgical v58_mbb collection episodes (default 12 = 8 top-deck MBB + 4 anchors)")
    parser.add_argument("--skip-collect", action="store_true", default=False, help="Skip Step 1 collection (fallback: pure fine-tune on existing Gen14-16 DBs)")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-6)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--min-epoch-samples", type=int, default=14000)
    parser.add_argument("--mbb-policy-weight", type=float, default=3.0)
    parser.add_argument("--multisup-p1-weight", type=float, default=2.5)
    parser.add_argument("--max-full-eval-cands", type=int, default=2, help="Max top G2 candidates to evaluate on full S1-S6 + G1-G4")
    parser.add_argument("--seed", type=int, default=5817)
    args = parser.parse_args()

    t_global = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    assert n_gpus >= 1, "CUDA GPU required!"
    print("=" * 74)
    print(f"AlphaBuild Stage 6 v5.8-MBB (Gen 17-MBB) | GPUs={n_gpus} | work={args.work_dir}")
    print("Target: Direct BESO 3D Pareto victory on G2_bridge_mbb (> 0.819189)")
    print("Invariants: 100% BESO-free training | Pure v4.5 inference | T1-T6 untouched")
    print("=" * 74, flush=True)

    roots = [Path(p.strip()) for p in args.search_roots.split(",") if p.strip()]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = args.work_dir / "v58_mbb_audit"
    shard_dir = args.work_dir / "v58_mbb_shards"
    train_dir = args.work_dir / "v58_mbb_train"
    eval_dir = args.work_dir / "v58_mbb_eval"
    for d in (audit_dir, shard_dir, train_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # STEP 0: Discover & audit exact inputs
    # -------------------------------------------------------------------------
    init_ckpt = args.init_checkpoint or find_first(
        ["v57_gen16_best.pt", "*gen16*best*.pt", "best_model.pt"], roots
    )
    if init_ckpt is None or not init_ckpt.exists():
        raise FileNotFoundError(f"Could not locate v57_gen16_best.pt across {roots}")
    assert zipfile.is_zipfile(init_ckpt), f"Corrupted checkpoint: {init_ckpt}"

    warmup_db = args.warmup_db or find_first(["warmup_v3_3_kaggle.db", "*warmup*.db"], roots)
    if warmup_db is None or not warmup_db.exists():
        raise FileNotFoundError(f"Could not locate warmup_v3_3_kaggle.db across {roots}")
    split_json = args.split_json or find_first(["split_v3_3.json"], roots)

    prior_db_specs = [
        ("gen14", ["selfplay_v56_gen14.db"], 0.5),
        ("gen15", ["selfplay_v57_gen15.db"], 0.8),
        ("gen16", ["selfplay_v57_gen16.db"], 1.2),
    ]
    found_prior_dbs: List[Tuple[str, Path, float]] = []
    for tag, pats, rec_w in prior_db_specs:
        p = find_first(pats, roots)
        if p is not None:
            found_prior_dbs.append((tag, p, rec_w))
    if not found_prior_dbs:
        raise FileNotFoundError(f"No Gen14/15/16 selfplay DBs found across {roots}")

    # Kaggle /kaggle/input is read-only; SQLite quick_check and training need writable copies.
    input_cache = args.work_dir / "input_cache"
    input_cache.mkdir(parents=True, exist_ok=True)
    def _cache_input(src: Path) -> Path:
        dst = input_cache / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            print(f"[CACHE-INPUT] copying {src} -> {dst} ({src.stat().st_size / 1e9:.2f} GB)...", flush=True)
            shutil.copy2(src, dst)
        return dst
    init_ckpt = _cache_input(init_ckpt)
    warmup_db = _cache_input(warmup_db)
    if split_json is not None and split_json.exists():
        split_json = _cache_input(split_json)
    found_prior_dbs = [(tag, _cache_input(p), w) for tag, p, w in found_prior_dbs]

    init_sha = sha256_file(init_ckpt)
    db_audits = {tag: audit_db_mbb(p) for tag, p, _ in found_prior_dbs}
    audit_payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_gpus": n_gpus,
        "init_checkpoint": str(init_ckpt),
        "init_sha256": init_sha,
        "warmup_db": str(warmup_db),
        "split_json": str(split_json) if split_json else None,
        "prior_dbs": db_audits,
    }
    atomic_write_json(audit_dir / "audit_snapshot.json", audit_payload)
    sync_if_dir(audit_dir, args.drive_outputs_root, "v58_mbb_audit")

    print(f"[STEP 0 AUDIT] Init={init_ckpt.name} SHA={init_sha[:12]} | Warmup={warmup_db.name}")
    for tag, info in db_audits.items():
        print(
            f"  {tag:6s}: {info['total_games']:2d} games, {info['total_steps']:4d} steps, "
            f"{info['total_probes']:4d} probes | MBB={info['mbb_total']} "
            f"(top={info['mbb_top_deck']}, bot={info['mbb_bottom_deck']}) | qc={info['integrity']}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # STEP 1: Surgical 2xT4 Parallel Collection (`v58_mbb` tied-arch episodes)
    # -------------------------------------------------------------------------
    new_db: Optional[Path] = None
    if not args.skip_collect and args.episodes > 0:
        merged_db = shard_dir / "selfplay_v58_mbb.db"
        need_collect = True
        if merged_db.exists():
            try:
                c = sqlite3.connect(f"file:{merged_db}?mode=ro", uri=True)
                ng = int(c.execute("SELECT COUNT(*) FROM games").fetchone()[0])
                c.close()
                if ng >= args.episodes:
                    need_collect = False
                    print(f"[STEP 1 RESUME-SKIP] {merged_db.name} already has {ng}/{args.episodes} games.", flush=True)
            except Exception:
                need_collect = True

        if need_collect:
            n_workers = min(n_gpus, 2, args.episodes)
            per_w = args.episodes // n_workers
            rem = args.episodes % n_workers
            shard_dbs: List[Path] = []
            jobs: List[Tuple[str, List[str], int]] = []
            offset = 0
            for w_idx in range(n_workers):
                cnt = per_w + (1 if w_idx < rem else 0)
                sdb = shard_dir / f"shard_{w_idx}.db"
                sst = shard_dir / f"stats_{w_idx}.json"
                shard_dbs.append(sdb)
                cmd = [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_selfplay_pipeline.py"),
                    "--_worker-shard",
                    "--checkpoint", str(init_ckpt),
                    "--generation", "17",
                    "--episodes", str(cnt),
                    "--shard-offset", str(offset),
                    "--shard-db", str(sdb),
                    "--shard-stats", str(sst),
                    "--v45-mcts",
                    "--v50-train-tournament",
                    "--v51-bp-p1-guide",
                    "--v51-bp-source", "neural_or_physics",
                    "--v55-sync-p1-chords",
                    "--v55-close-truss-tournament",
                    "--v56-arrival-sync",
                    "--forbid-p1-remove",
                    "--v57-inertia-push-tournament",
                    "--v58-mbb-tie-tournament",
                    "--balanced-family-quota",
                    "--balanced-family-mode", "v58_mbb",
                    "--num-simulations", "96",
                    "--max-phase1-steps", "100",
                    "--max-phase2-steps", "96",
                    "--probe-prob", "0.50",
                    "--resume-shard",
                    "--seed", str(args.seed + w_idx * 100),
                ]
                jobs.append((f"collect_shard_{w_idx}", cmd, w_idx))
                offset += cnt

            t1 = time.time()
            _run_parallel_subprocesses(jobs)
            if merged_db.exists():
                merged_db.unlink()
            ng, ns, np_cnt = merge_selfplay_dbs(shard_dbs, merged_db)
            mbb_new_audit = audit_db_mbb(merged_db)
            atomic_write_json(shard_dir / "v58_mbb_collect_audit.json", mbb_new_audit)
            if mbb_new_audit.get("integrity") == "ok" and mbb_new_audit.get("total_games", 0) >= args.episodes:
                for sdb in shard_dbs:
                    sdb.unlink(missing_ok=True)
            sync_if_dir(shard_dir, args.drive_outputs_root, "v58_mbb_shards")
            top_conn = sum(1 for g in mbb_new_audit["mbb_games"] if g["deck"] == "top" and g["connected"])
            top_hols = [g["hollow_pct"] for g in mbb_new_audit["mbb_games"] if g["deck"] == "top" and g["connected"]]
            top_scs = [g["score"] for g in mbb_new_audit["mbb_games"] if g["deck"] == "top" and g["connected"] and g["score"] is not None]
            print(
                f"[STEP 1 DONE in {(time.time()-t1)/60:.1f}m] {merged_db.name}: {ng} games, {ns} steps, {np_cnt} probes | "
                f"Top-deck MBB connected={top_conn}/{mbb_new_audit['mbb_top_deck']} | "
                f"mean_score={np.mean(top_scs) if top_scs else 0.0:.4f} | mean_hol={np.mean(top_hols) if top_hols else 0.0:.1f}%",
                flush=True,
            )
        new_db = merged_db

    # -------------------------------------------------------------------------
    # STEP 2: Surgical DDP Fine-Tuning (from v57_gen16_best.pt)
    # -------------------------------------------------------------------------
    train_dbs: List[Path] = [p for _, p, _ in found_prior_dbs]
    rec_weights: List[float] = [w for _, _, w in found_prior_dbs]
    if new_db is not None and new_db.exists():
        train_dbs.append(new_db)
        rec_weights.append(2.8)
    else:
        # Pure fine-tune fallback: emphasize most recent DB strongly
        rec_weights[-1] = 2.0

    launcher = (
        ["torchrun", "--standalone", f"--nproc_per_node={min(n_gpus, 2)}", str(REPO_ROOT / "scripts" / "train_selfplay_step.py")]
        if n_gpus >= 2
        else [sys.executable, str(REPO_ROOT / "scripts" / "train_selfplay_step.py")]
    )
    cmd_train = launcher + [
        "--init-checkpoint", str(init_ckpt),
        "--selfplay-dbs", ",".join(str(p) for p in train_dbs),
        "--warmup-db", str(warmup_db),
        "--out-dir", str(train_dir),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--selfplay-fraction", "1.0",
        "--min-epoch-samples", str(args.min_epoch_samples),
        "--lambda-policy", "1.0",
        "--lambda-value", "2.5",
        "--lambda-bp", "0.60",
        "--lambda-log-c", "0.55",
        "--lambda-op", "0.35",
        "--huber-beta", "0.05",
        "--lambda-pair", "2.0",
        "--pair-batch-size", "16",
        "--sed-input-prob", "0.50",
        "--allow-p1-remove",
        "--wu-bp-strategies", "NONE",
        "--enable-sp-blueprint",
        "--sp-bp-top-quantile", "0.65",
        "--sp-bp-min-reward", "0.45",
        "--sp-bp-max-volume", "0.16",
        "--sp-bp-min-hollow", "0.15",
        # NOTE: NO --sp-hollow-exempt-bcs BRIDGE_MBB -> blueprint_head trains ONLY on hollow tied-arch bridges!
        "--sp-policy-min-hollow", "0.0",
        "--sp-p1-policy-min-hollow", "0.0",
        "--sp-require-multisup",
        "--bp-empty-aux-prob", "0.50",
        "--lambda-bp-empty", "0.85",
        "--bp-head-lr-mult", "1.8",
        "--eval-bp-empty",
        "--awr-beta", "0.20",
        "--awr-clip-min", "0.50",
        "--awr-clip-max", "3.0",
        "--episode-len-norm",
        "--db-recency-weights", ",".join(f"{w:.2f}" for w in rec_weights),
        "--multisup-p1-weight", str(args.multisup_p1_weight),
        "--bc-policy-weights", f"BRIDGE_MBB:{args.mbb_policy_weight:.2f}",
        "--strict-stop-filter",
        "--stop-max-volume", "0.140",
        "--stop-min-hollow", "0.20",
        "--res-balance-alpha", "0.20",
        "--res-max-repeat", "4",
        "--stratified-val-split",
        "--early-stopping-patience", "0",
        "--save-epoch-checkpoints",
        "--swa-last-k", "2",
        "--resume",
        "--seed", str(args.seed),
    ]
    if split_json is not None and split_json.exists():
        cmd_train.extend(["--split-json", str(split_json)])

    t2 = time.time()
    print("[STEP 2 TRAIN]", " ".join(cmd_train), flush=True)
    subprocess.run(cmd_train, check=True)
    sync_if_dir(train_dir, args.drive_outputs_root, "v58_mbb_train")
    print(f"[STEP 2 DONE in {(time.time()-t2)/60:.1f}m]", flush=True)

    # -------------------------------------------------------------------------
    # STEP 3: Fast Official Pure v4.5 G2_bridge_mbb Go/No-Go Screening
    # -------------------------------------------------------------------------
    raw_cands: List[Tuple[str, Path]] = []
    for ep_i in range(1, args.epochs + 1):
        p = train_dir / f"epoch_{ep_i}.pt"
        if p.exists():
            raw_cands.append((f"ep{ep_i}", p))
    for nm, fname in [("swa", "swa_model.pt"), ("best", "best_model.pt"), ("last", "last_model.pt")]:
        p = train_dir / fname
        if p.exists():
            raw_cands.append((nm, p))

    unique_cands: List[Tuple[str, Path]] = []
    for nm, p in raw_cands:
        if any(state_dicts_equal(p, up) for _, up in unique_cands):
            print(f"[DEDUP] Skipping {nm} ({p.name}), bit-identical to an earlier candidate.", flush=True)
            continue
        unique_cands.append((nm, p))

    t3 = time.time()
    g2_screen_dir = eval_dir / "g2_screen"
    g2_screen_dir.mkdir(parents=True, exist_ok=True)

    pending_g2: List[Tuple[str, Path, Path, Path]] = []
    for nm, ckpt in unique_cands:
        j_out = g2_screen_dir / f"eval_v58_mbb_{nm}_G2.json"
        db_out = g2_screen_dir / f"eval_v58_mbb_{nm}_G2.db"
        if not _is_valid_eval_json(j_out, expected_n=1):
            pending_g2.append((nm, ckpt, db_out, j_out))

    step_sz = min(n_gpus, 2)
    for idx in range(0, len(pending_g2), step_sz):
        batch = pending_g2[idx : idx + step_sz]
        jobs = []
        for g_idx, (nm, ckpt, db_out, j_out) in enumerate(batch):
            cmd = build_eval_cmd(ckpt, f"v58_mbb_{nm}", "ood", db_out, j_out, scenarios="G2_bridge_mbb")
            jobs.append((f"g2_screen_{nm}", cmd, g_idx))
        _run_parallel_subprocesses(jobs)

    g2_results: List[Dict[str, Any]] = []
    for nm, ckpt in unique_cands:
        j_out = g2_screen_dir / f"eval_v58_mbb_{nm}_G2.json"
        ep = json.loads(j_out.read_text(encoding="utf-8"))["episodes"][0]
        sc = float(ep["final_score"])
        conn = bool(ep["connected_final"])
        geom = ep.get("geometry") or {}
        g2_results.append({
            "name": nm,
            "checkpoint": str(ckpt),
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
    g2_results.sort(key=lambda r: (r["g2_connected"], r["g2_score"]), reverse=True)
    atomic_write_json(eval_dir / "g2_screening.json", g2_results)
    sync_if_dir(eval_dir, args.drive_outputs_root, "v58_mbb_eval")

    print("=" * 74)
    print(f"[STEP 3 G2 SCREENING DONE in {(time.time()-t3)/60:.1f}m] Target BESO G2 = {BESO_G2_PARETO:.6f} | Gen16 best = {GEN16_BEST_G2:.6f}")
    for r in g2_results:
        tag_hit = "BEATS BESO!" if r["beats_beso_g2"] else ("IMPROVED" if r["delta_vs_gen16_best"] > 0 else "BELOW")
        print(
            f"  {r['name']:6s} | G2={r['g2_score']:+.6f} (dBESO={r['delta_vs_beso']:+.6f}, dG16={r['delta_vs_gen16_best']:+.6f}) | "
            f"conn={r['g2_connected']} V={r['g2_volume_pct']:5.2f}% C={r['g2_compliance']} Hol={r['g2_hollow_pct']:5.1f}% | {tag_hit}",
            flush=True,
        )
    print("=" * 74, flush=True)

    # -------------------------------------------------------------------------
    # STEP 4: Full Official v4.5 Evaluation (Canonical S1-S6 || OOD G1-G4)
    # -------------------------------------------------------------------------
    winners = [r for r in g2_results if r["beats_beso_g2"]]
    if winners:
        to_full_eval = winners[: max(1, int(args.max_full_eval_cands))]
    else:
        # Honest fallback: still run full dev eval on top connected G2 candidate to document full behavior
        to_full_eval = [r for r in g2_results if r["g2_connected"]][:1]

    full_reports: Dict[str, Any] = {}
    for cand in to_full_eval:
        nm = cand["name"]
        ckpt = Path(cand["checkpoint"])
        tag = f"v58_mbb_{nm}"
        ext_j = eval_dir / f"eval_{tag}_canonical.json"
        ext_db = eval_dir / f"eval_{tag}_canonical.db"
        ood_j = eval_dir / f"eval_{tag}_ood.json"
        ood_db = eval_dir / f"eval_{tag}_ood.db"
        cmp_j = eval_dir / f"compare_beso_{tag}.json"

        t4 = time.time()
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
        sync_if_dir(eval_dir, args.drive_outputs_root, "v58_mbb_eval")
        print(f"[STEP 4 DONE {nm} in {(time.time()-t4)/60:.1f}m] Combo={rep['ab_combo']:.6f} (d={rep['combo_delta']:+.6f})", flush=True)

    # Final consolidated verdict (preserving Gen 16 best & T1-T6 untouched!)
    best_full_name = None
    best_full_rep = None
    for nm, rep in full_reports.items():
        g2_row = next((r for r in rep["per_scenario"] if r["scenario_id"] == "G2_bridge_mbb"), None)
        g2_ok_beat = bool(g2_row and g2_row["ab_connected"] and g2_row["ab_score"] > BESO_G2_PARETO)
        key_cur = (g2_ok_beat, rep["gates"]["all_connected_10_10"], rep["ab_combo"])
        if best_full_rep is None:
            best_full_name, best_full_rep = nm, rep
        else:
            prev_g2 = next((r for r in best_full_rep["per_scenario"] if r["scenario_id"] == "G2_bridge_mbb"), None)
            prev_beat = bool(prev_g2 and prev_g2["ab_connected"] and prev_g2["ab_score"] > BESO_G2_PARETO)
            key_prev = (prev_beat, best_full_rep["gates"]["all_connected_10_10"], best_full_rep["ab_combo"])
            if key_cur > key_prev:
                best_full_name, best_full_rep = nm, rep

    best_g2_row = (
        next((r for r in best_full_rep["per_scenario"] if r["scenario_id"] == "G2_bridge_mbb"), None)
        if best_full_rep
        else None
    )
    verdict_payload = {
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_min": round((time.time() - t_global) / 60.0, 2),
        "init_checkpoint_sha256": init_sha,
        "beso_g2_target": BESO_G2_PARETO,
        "gen16_best_g2": GEN16_BEST_G2,
        "gen16_best_combo": GEN16_BEST_COMBO,
        "g2_screening": g2_results,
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
    atomic_write_json(eval_dir / "v58_mbb_final_verdict.json", verdict_payload)
    sync_if_dir(eval_dir, args.drive_outputs_root, "v58_mbb_eval")
    print("\n" + "=" * 74)
    print("[v5.8-MBB FINAL VERDICT]", json.dumps(verdict_payload, indent=2))
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
