#!/usr/bin/env python3
"""Build AlphaBuilder Stage 6 v5.5 Path A (Gen 11 -> Gen 12) full run notebook:
100% BESO-Free Balanced Self-Bootstrap with Training-Only Dual-Chord Synchronization,
Phase-2 Truss-Closure Tournament + Anti-Amputation Shield, Post-Closure Volume Trimming,
and Hollowness-Filtered Replay/Blueprint Supervision — with 100% UNCHANGED Option A Pure
Inference (`evaluate_inference_scenarios.py --v45-mcts`) and CRASH-PROOF ZERO-LOSS PERSISTENCE.

Forensic motivation from v5.4 Gen 9-10 (80 episodes audited):
- In pure inference, v5.4 Gen 10 ALREADY grew dual-chord hollow trusses in 9/10 scenarios at P2_0
  (mean S1-S6 hollow = 49.4%) and scored +0.6153 (tying BESO 3D Pareto +0.6182!) whenever both
  chords arrived together (C_0 < 10k J, e.g. S6 = +0.8290 beating BESO in BOTH reward and compliance).
- However, in 54/60 self-play episodes (90%) and 15/20 eval episodes, Chord #1 touched the load
  2-12 voxels before Chord #2 -> C_0 = 90k-265k J, dangling Chord #2 had SED == 0, and Phase-2
  v50_beso_rem AMPUTATED Chord #2 while v50_beso_add only thickened Chord #1 into a solid wedge.

Four strictly training-only v5.5 upgrades (ZERO inference rule changes):
1. `--v55-sync-p1-chords`: lockstep dual-chord / multi-support Phase-1 potential + dynamic
   lagging-branch policy nudge so both chords (or both bridge arches) arrive at the load together.
2. `--v55-close-truss-tournament`: Phase-2 pure ADD closure candidate (`v55_close_truss_add`)
   + anti-amputation shield (`protect_mask`) during early closure, teaching `policy_add`,
   `value_head`, and `CounterfactualPairwiseLoss` to close dangling chords (+0.50..+0.70 in 1 step!)
   instead of amputating them.
3. Post-closure volume trimming (`V: 13-15% -> 9-11%`): once closed, allow `prefer_thick_interior`
   from `V >= 11.5%` and tighten `v50_beso_add` to `V < 11.2%` or `C > 2500 J`.
4. Clean hollow replay & blueprint supervision (`--sp-bp-min-hollow 0.25 --sp-policy-min-hollow 0.22`):
   preserve 100% of prior FEM probes & Value/Pairwise targets (keeping Value MAE ~0.04-0.06 &
   Pair Acc ~88%) while muting Phase-2 policy & blueprint supervision on collapsed-solid trajectories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED_NB_PATH = REPO_ROOT / "notebooks" / "alphabuilder-v5-5-path-a-gen11-12.ipynb"
STAGE_DIR = REPO_ROOT / "data" / "kaggle_stage" / "kernel_stage6_v55_gen11_12"


def build() -> Tuple[Path, Path, Path]:
    TRACKED_NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    cell1 = r"""import os
import subprocess
import sys
import time
from pathlib import Path

SESSION_T0 = time.time()
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("AB_FEM_BACKEND", "fast_amg")

import torch

print("=" * 72)
print("AlphaBuilder v5.5 Path A (Gen 11 -> Gen 12): 100% BESO-Free Full Run")
print("Dual-Chord Sync + P2 Truss-Closure + Anti-Amputation + Hollow Hygiene")
print("Inference remains 100% unchanged v4.5 (1 FEM/step, ZERO inference changes)")
print("=" * 72)
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPUs: {n_gpus}")
assert n_gpus > 0, "Nenhuma GPU CUDA detectada! Selecione GPU T4 x2 + Internet."
for idx in range(n_gpus):
    props = torch.cuda.get_device_properties(idx)
    print(f"  GPU {idx}: {torch.cuda.get_device_name(idx)} ({props.total_memory / 1024**3:.1f} GB)")
"""

    cell2 = r"""BRANCH = "feat/stage6-v44-gate-a"
REPO_URL = "https://github.com/gustavomello9600/alphabuild.git"
REPO_DIR = Path("/tmp/alphabuild_v55")

if REPO_DIR.exists():
    subprocess.run(["rm", "-rf", str(REPO_DIR)], check=True)
subprocess.run(
    ["git", "clone", "--branch", BRANCH, "--single-branch", "--depth", "1", REPO_URL, str(REPO_DIR)],
    check=True,
)

os.chdir(REPO_DIR)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

for pkg in ("pyamg", "pytest"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

from alphabuilder.src.logic.selfplay.evaluator import HAS_FAST_FEM, resolve_fem_backend

commit_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"Active branch: {BRANCH} @ {commit_sha}")
print(f"HAS_FAST_FEM={HAS_FAST_FEM} | backend={resolve_fem_backend('fast_amg')}")

print("=" * 72)
print("Running Fail-Fast E2E Unit Tests (v4.1..v5.5, including PyTorch & Hollow Filters)")
print("=" * 72)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pytest",
        "tests/unit/test_stage6_v41_upgrades.py",
        "tests/unit/test_stage6_v42_upgrades.py",
        "tests/unit/test_stage6_v43_upgrades.py",
        "tests/unit/test_stage6_v44_gate_a.py",
        "tests/unit/test_stage6_v45_upgrades.py",
        "tests/unit/test_stage6_v50_trainonly.py",
        "tests/unit/test_stage6_v51_bp_growth.py",
        "tests/unit/test_stage6_v52_neural_bp_bootstrap.py",
        "tests/unit/test_stage6_v53_phys_bp_bootstrap.py",
        "tests/unit/test_stage6_v55_upgrades.py",
        "-v",
    ],
    check=True,
)
"""

    cell3 = r"""import json
import shutil
import sqlite3
import traceback
import zipfile
from collections import Counter
import numpy as np

INPUT_ROOT = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working")
WORK_DIR = OUT_DIR / "stage6_v55_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)
search_roots = [INPUT_ROOT, OUT_DIR]

def _find_all(patterns, roots=None):
    roots = roots if roots is not None else search_roots
    out, seen = [], set()
    for pat in patterns:
        for root in roots:
            if root.exists():
                for p in sorted(root.rglob(pat)):
                    rp = str(p.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        out.append(p)
    return out

def _atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def _atomic_copy(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def _copy_if_needed(src_path, dst_path):
    if not dst_path.exists() or dst_path.stat().st_size != src_path.stat().st_size:
        t0 = time.perf_counter()
        print(f"Copying {src_path} -> {dst_path} ({src_path.stat().st_size / 1e9:.2f} GB)...")
        _atomic_copy(src_path, dst_path)
        print(f"Copied in {time.perf_counter() - t0:.1f}s")

def _is_valid_json(path, required_keys=None):
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if required_keys:
            return isinstance(data, dict) and all(k in data for k in required_keys)
        return True
    except Exception:
        return False

def _is_valid_pt(path, min_bytes=5_000_000):
    p = Path(path)
    return p.exists() and p.stat().st_size >= min_bytes and zipfile.is_zipfile(p)

def _is_valid_db(path, min_games=1):
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        ok = conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        ng = int(conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]) if ok else 0
        conn.close()
        return ok and ng >= min_games
    except Exception:
        return False

def _is_valid_eval_json(path, expected_eps):
    p = Path(path)
    if not _is_valid_json(p, required_keys=["episodes"]):
        return False
    try:
        eps = json.loads(p.read_text(encoding="utf-8")).get("episodes", [])
        return isinstance(eps, list) and len(eps) >= expected_eps
    except Exception:
        return False

def _hydrate_from_input(filename, dst_path, validator):
    dst = Path(dst_path)
    if validator(dst):
        return True
    for cand in _find_all([filename], roots=[INPUT_ROOT]):
        if validator(cand):
            print(f"[RESUME-HYDRATE] Restoring verified {filename} from {cand} -> {dst}", flush=True)
            _atomic_copy(cand, dst)
            return True
    return False

def _remaining_safe_hours(ceiling_h=11.3):
    return ceiling_h - (time.time() - SESSION_T0) / 3600.0

dbs = _find_all(["warmup_v3_3_kaggle.db"])
splits = _find_all(["split_v3_3.json"])
assert dbs, "warmup_v3_3_kaggle.db nao encontrado!"
LOCAL_WU_DB = Path("/tmp/warmup_v3_3_kaggle.db")
_copy_if_needed(dbs[0], LOCAL_WU_DB)
split_path = splits[0] if splits else None

# Strictly 100% BESO-free init checkpoint (v5.4 Gen 10 best: MAE=0.0617, SibAcc=87.6%, 9/10 dual-chord P1, BP Hol=30.3%)
init_cands = _find_all(["v54_gen10_best.pt", "v54_gen9_last.pt"])
assert init_cands, "v54_gen10_best.pt nao encontrado! Anexe 'gustavomello9600/alphabuilder-v5-4-path-a-gen9-10'."
INIT_CKPT = init_cands[0]

prior_db_specs = [
    ("selfplay_v53_phys_boot.db", Path("/tmp/selfplay_v53_phys_boot.db")),
    ("selfplay_v54_gen9.db", Path("/tmp/selfplay_v54_gen9.db")),
    ("selfplay_v54_gen10.db", Path("/tmp/selfplay_v54_gen10.db")),
]
PRIOR_SP_DBS = []
for fname, dst in prior_db_specs:
    cands = _find_all([fname])
    if cands:
        _copy_if_needed(cands[0], dst)
        PRIOR_SP_DBS.append(dst)
assert PRIOR_SP_DBS, "Nenhum banco selfplay anterior (v5.3/v5.4) encontrado!"

print(f"100% BESO-Free Init Checkpoint: {INIT_CKPT}")
print(f"100% BESO-Free Prior Replay DBs ({len(PRIOR_SP_DBS)}): {[p.name for p in PRIOR_SP_DBS]}")

from alphabuilder.src.logic.mcts.engine import build_state_tensor
from alphabuilder.src.logic.selfplay import merge_selfplay_dbs
from alphabuilder.src.logic.selfplay.p2_control import (
    compute_blueprint_growth_fields,
    measure_blueprint_truss_quality,
)
from alphabuilder.src.logic.selfplay.runner import create_empty_state
from alphabuilder.src.logic.selfplay.scenarios_stage6 import build_ood_benchmark_scenarios
from alphabuilder.src.logic.storage import deserialize_array
from alphabuilder.src.neural.inference import AlphaBuilderInference
from scripts.evaluate_inference_scenarios import RESOLUTION, SCENARIOS

def _diagnose_step0_neural_bp(ckpt_path, label):
    wrapper = AlphaBuilderInference(str(ckpt_path), device="cuda")
    rows = []
    for suite_name, sc_list in (("S1-S6", list(SCENARIOS)), ("OOD", build_ood_benchmark_scenarios())):
        for sc in sc_list:
            res = tuple(sc.get("resolution", RESOLUTION))
            st = create_empty_state(
                res, sc["load_config"], bc_type=sc["bc_type"],
                bc_masks=sc.get("bc_masks"), forces=sc.get("forces"), domain_mask=sc.get("domain_mask"),
            )
            bc_t = (st.bc_masks[0], st.bc_masks[1], st.bc_masks[2])
            f_t = (st.forces[0], st.forces[1], st.forces[2])
            st0 = build_state_tensor(st.density, bc_t, f_t)
            _, _, _, bp_prob = wrapper.predict_with_blueprint(st0, domain_mask=st.domain_mask)
            valid, tgt, core, stats = compute_blueprint_growth_fields(
                bp_prob, bc_t, f_t, sc["load_config"], domain_mask=st.domain_mask,
                adaptive_lean=True, target_max_vol=0.22,
            )
            m_bin = (tgt > 0.0) if (valid and tgt is not None) else (bp_prob >= 0.40)
            hol, iy = measure_blueprint_truss_quality(m_bin)
            handoff_ready = bool(valid and hol >= 0.22 and iy >= 0.26 and int(stats.get("bp_core_voxels", 0)) >= 400)
            rows.append({
                "suite": suite_name,
                "scenario_id": sc["id"],
                "bp_valid": bool(valid),
                "handoff_ready": handoff_ready,
                "bp_vol_pct": round(100.0 * float(m_bin.mean()), 2),
                "bp_hollow_pct": round(100.0 * hol, 1),
                "bp_iy": round(iy, 3),
                "bp_core_voxels": int(stats.get("bp_core_voxels", 0)),
            })
    del wrapper
    torch.cuda.empty_cache()
    n_val = sum(1 for r in rows if r["bp_valid"])
    n_ready = sum(1 for r in rows if r["handoff_ready"])
    summary = {
        "label": label,
        "valid_total": f"{n_val}/{len(rows)}",
        "neural_handoff_ready": f"{n_ready}/{len(rows)}",
        "mean_vol_pct": round(float(np.mean([r["bp_vol_pct"] for r in rows])), 2),
        "mean_hollow_pct": round(float(np.mean([r["bp_hollow_pct"] for r in rows])), 1),
        "mean_iy": round(float(np.mean([r["bp_iy"] for r in rows])), 3),
        "mean_core_voxels": int(round(float(np.mean([r["bp_core_voxels"] for r in rows])))),
        "scenarios": rows,
    }
    print(f"--- [{label}] Step-0 Neural BP: valid={summary['valid_total']} handoff_ready={summary['neural_handoff_ready']} | V={summary['mean_vol_pct']:.2f}% Hol={summary['mean_hollow_pct']:.1f}% Iy={summary['mean_iy']:.3f} core={summary['mean_core_voxels']} ---")
    for r in rows:
        print(f"  {r['scenario_id']:26s} valid={str(r['bp_valid']):5s} ready={str(r['handoff_ready']):5s} V={r['bp_vol_pct']:5.2f}% Hol={r['bp_hollow_pct']:5.1f}% Iy={r['bp_iy']:.3f} core={r['bp_core_voxels']:4d}")
    return summary

def _diagnose_pair_cached(best_ckpt, last_ckpt, tag_prefix, cache_json_path):
    if _hydrate_from_input(cache_json_path.name, cache_json_path, lambda p: _is_valid_json(p, ["best", "last"])):
        cached = json.loads(cache_json_path.read_text(encoding="utf-8"))
        print(f"[RESUME-SKIP] Reusing cached Step-0 Neural BP diagnostic: {cache_json_path.name} (ready best={cached['best']['neural_handoff_ready']}, last={cached['last']['neural_handoff_ready']})", flush=True)
        return cached["best"], cached["last"]
    b_res = _diagnose_step0_neural_bp(best_ckpt, f"{tag_prefix}_best_neural_bp")
    l_res = _diagnose_step0_neural_bp(last_ckpt, f"{tag_prefix}_last_neural_bp")
    _atomic_write_json(cache_json_path, {"best": b_res, "last": l_res})
    return b_res, l_res

def _collect_v55_generation(gen_num, ckpt_path, total_eps, base_seed, out_db_path, audit_json_path):
    has_db = _hydrate_from_input(out_db_path.name, out_db_path, lambda p: _is_valid_db(p, total_eps))
    has_audit = _hydrate_from_input(audit_json_path.name, audit_json_path, lambda p: _is_valid_json(p, ["games", "bp_source_used_counts"]))
    if has_db and has_audit:
        summary = json.loads(audit_json_path.read_text(encoding="utf-8"))
        print(f"[RESUME-SKIP] Gen {gen_num} collection already verified ({summary.get('games')} games in {out_db_path.name})!", flush=True)
        return summary

    t0 = time.time()
    sdir = WORK_DIR / f"gen{gen_num}_shards"
    sdir.mkdir(parents=True, exist_ok=True)
    n_w = max(1, n_gpus)
    per_w = total_eps // n_w
    rem = total_eps % n_w
    shard_dbs, shard_stats, procs = [], [], []
    offset = 0
    for r in range(n_w):
        cnt = per_w + (1 if r < rem else 0)
        if cnt == 0:
            continue
        sdb = sdir / f"shard_{r}.db"
        sst = sdir / f"stats_{r}.json"
        _hydrate_from_input(f"gen{gen_num}_shard_{r}.db", sdb, lambda p: _is_valid_db(p, 1))
        shard_dbs.append(sdb); shard_stats.append(sst)
        env = os.environ.copy()
        if n_gpus > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(r)
        cmd = [
            sys.executable, "scripts/run_selfplay_pipeline.py",
            "--_worker-shard",
            "--shard-db", str(sdb),
            "--shard-stats", str(sst),
            "--checkpoint", str(ckpt_path),
            "--generation", str(gen_num),
            "--episodes", str(cnt),
            "--num-simulations", "96",
            "--max-phase1-steps", "100",
            "--max-phase2-steps", "96",
            "--probe-prob", "0.50",
            "--fem-backend", "fast_amg",
            "--device", "cuda" if n_gpus > 0 else "cpu",
            "--v45-mcts",
            "--v50-train-tournament",
            "--v51-bp-p1-guide",
            "--v51-bp-source", "neural_or_physics",
            "--v55-sync-p1-chords",
            "--v55-close-truss-tournament",
            "--balanced-family-quota",
            "--shard-offset", str(offset),
            "--resume-shard",
            "--seed", str(base_seed + r),
        ]
        offset += cnt
        procs.append(subprocess.Popen(cmd, env=env))
    for p in procs:
        rc = p.wait()
        assert rc == 0, f"Gen {gen_num} worker shard failed with rc={rc}"

    tmp_merged = out_db_path.with_suffix(".db.tmp")
    if tmp_merged.exists():
        tmp_merged.unlink()
    n_g, n_s, n_p = merge_selfplay_dbs(shard_dbs, tmp_merged)
    os.replace(tmp_merged, out_db_path)

    ep_stats = []
    for sst in shard_stats:
        if sst.exists():
            ep_stats.extend(json.loads(sst.read_text(encoding="utf-8")))
    conn = sqlite3.connect(f"file:{out_db_path}?mode=ro", uri=True)
    p1_hols, p1_iys, p1_vols, p2_0_cs = [], [], [], []
    for (d_b, v_f, c_f) in conn.execute('''
        SELECT s.density_blob, s.volume_fraction, s.compliance_fem
        FROM game_steps s
        JOIN (SELECT game_id, MIN(step) AS fs FROM game_steps WHERE phase='REFINEMENT' GROUP BY game_id) m
          ON s.game_id = m.game_id AND s.step = m.fs
        WHERE s.is_connected = 1
    ''').fetchall():
        hol, iy = measure_blueprint_truss_quality(deserialize_array(d_b) > 0.5)
        p1_hols.append(hol); p1_iys.append(iy); p1_vols.append(float(v_f))
        if c_f is not None:
            p2_0_cs.append(float(c_f))
    fin_hols, fin_iys = [], []
    for (d_b,) in conn.execute('''
        SELECT s.density_blob
        FROM game_steps s
        JOIN (SELECT game_id, MAX(step) AS ms FROM game_steps GROUP BY game_id) m
          ON s.game_id = m.game_id AND s.step = m.ms
        WHERE s.is_connected = 1
    ''').fetchall():
        hol, iy = measure_blueprint_truss_quality(deserialize_array(d_b) > 0.5)
        fin_hols.append(hol); fin_iys.append(iy)
    conn.close()
    conn_eps = [s for s in ep_stats if s.get("connected_final")]
    src_counts = dict(Counter(s.get("bp_p1_source_used", "none") for s in ep_stats))
    fam_counts = dict(Counter(s.get("family", "unknown") for s in ep_stats))
    closure_tried_tot = sum(int(s.get("v55_closure_tried", 0)) for s in ep_stats)
    closure_wins_tot = sum(int(s.get("v55_closure_wins", 0)) for s in ep_stats)
    summary = {
        "generation": gen_num,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "games": int(n_g), "steps": int(n_s), "fem_probes": int(n_p),
        "bp_source_used_counts": src_counts,
        "family_counts": fam_counts,
        "connected_rate": round(len(conn_eps) / max(1, len(ep_stats)), 4),
        "p1_connect_mean_volume_pct": round(100.0 * float(np.mean(p1_vols)), 2) if p1_vols else None,
        "p1_connect_mean_hollow_pct": round(100.0 * float(np.mean(p1_hols)), 2) if p1_hols else None,
        "p1_connect_mean_iy": round(float(np.mean(p1_iys)), 4) if p1_iys else None,
        "p2_start_low_c_lt10k_rate": round(sum(1 for c in p2_0_cs if c < 10000.0) / max(1, len(p2_0_cs)), 4) if p2_0_cs else None,
        "v55_closure_tried_total": int(closure_tried_tot),
        "v55_closure_wins_total": int(closure_wins_tot),
        "final_mean_score_connected": round(float(np.mean([s["final_score"] for s in conn_eps])), 4) if conn_eps else None,
        "final_mean_volume_connected_pct": round(100.0 * float(np.mean([s["final_volume"] for s in conn_eps])), 2) if conn_eps else None,
        "final_mean_hollow_connected_pct": round(100.0 * float(np.mean(fin_hols)), 2) if fin_hols else None,
        "final_hollow_ge25_rate": round(sum(1 for h in fin_hols if h >= 0.25) / max(1, len(fin_hols)), 4) if fin_hols else None,
        "final_mean_iy_connected": round(float(np.mean(fin_iys)), 4) if fin_iys else None,
    }
    _atomic_write_json(audit_json_path, {**summary, "episodes": ep_stats})
    print(f"Gen {gen_num} Collection Audit (v5.5):")
    print(json.dumps(summary, indent=2))
    return summary

def _train_generation(gen_num, init_ckpt, sp_dbs, out_dir, best_dst, last_dst, metrics_dst, lr, sp_frac, min_samples, bp_q, bp_min_r, bp_max_v, bp_lr_mult, bp_min_hol, pol_min_hol, seed, target_epochs=6):
    has_best = _hydrate_from_input(best_dst.name, best_dst, _is_valid_pt)
    has_last = _hydrate_from_input(last_dst.name, last_dst, _is_valid_pt)
    has_met = _hydrate_from_input(metrics_dst.name, metrics_dst, lambda p: _is_valid_json(p) and len(json.loads(p.read_text(encoding="utf-8"))) >= target_epochs)
    if has_best and has_last and has_met:
        hist = json.loads(metrics_dst.read_text(encoding="utf-8"))
        best_ep = min(hist, key=lambda r: r["combined_val_loss"])["epoch"] if hist else 1
        print(f"[RESUME-SKIP] Gen {gen_num} training already verified ({len(hist)}/{target_epochs} epochs, best_ep={best_ep})!", flush=True)
        return best_ep, hist

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", "scripts/train_selfplay_step.py"] if n_gpus > 1 else [sys.executable, "scripts/train_selfplay_step.py"]
    cmd.extend([
        "--init-checkpoint", str(init_ckpt),
        "--selfplay-dbs", ",".join(str(p) for p in sp_dbs),
        "--warmup-db", str(LOCAL_WU_DB),
        "--out-dir", str(out_dir),
        "--epochs", str(target_epochs),
        "--batch-size", "24",
        "--lr", str(lr),
        "--selfplay-fraction", str(sp_frac),
        "--min-epoch-samples", str(min_samples),
        "--lambda-policy", "1.0",
        "--lambda-value", "2.5",
        "--lambda-bp", "0.55",
        "--lambda-log-c", "0.50",
        "--lambda-op", "0.35",
        "--huber-beta", "0.05",
        "--lambda-pair", "2.0",
        "--pair-batch-size", "16",
        "--sed-input-prob", "0.50",
        "--allow-p1-remove",
        "--wu-bp-strategies", "NONE",
        "--enable-sp-blueprint",
        "--sp-bp-top-quantile", str(bp_q),
        "--sp-bp-min-reward", str(bp_min_r),
        "--sp-bp-max-volume", str(bp_max_v),
        "--sp-bp-min-hollow", str(bp_min_hol),
        "--sp-policy-min-hollow", str(pol_min_hol),
        "--bp-empty-aux-prob", "0.50",
        "--lambda-bp-empty", "0.80",
        "--bp-head-lr-mult", str(bp_lr_mult),
        "--eval-bp-empty",
        "--resume",
        "--seed", str(seed),
    ])
    if split_path is not None:
        cmd.extend(["--split-json", str(split_path)])
    print(f"Gen {gen_num} Training:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    _atomic_copy(out_dir / "best_model.pt", best_dst)
    _atomic_copy(out_dir / "last_model.pt", last_dst)
    _atomic_copy(out_dir / "train_metrics.json", metrics_dst)
    hist = json.loads(metrics_dst.read_text(encoding="utf-8"))
    best_ep = min(hist, key=lambda r: r["combined_val_loss"])["epoch"] if hist else 1
    print(f"Gen {gen_num} Training DONE in {(time.time() - t0)/60:.1f} min | best_ep={best_ep}")
    for rec in hist:
        vp = rec.get("val_pair") or {}
        vsp = rec.get("val_selfplay") or {}
        print(
            f"  Ep {rec['epoch']}: Comb={rec['combined_val_loss']:.4f} | "
            f"ValSP_pol={(vsp.get('policy_loss') or 0):.4f} MAE={(vsp.get('value_mae') or 0):.4f} "
            f"SP_BP={(vsp.get('blueprint_dice') or 0):.3f} SP_BP0={(vsp.get('bp0_dice') or 0):.3f} | "
            f"ValPair_Acc={(vp.get('pair_rank_acc') or 0)*100:.1f}% (Sib={(vp.get('pair_sibling_rank_acc') or 0)*100:.1f}%)"
        )
    return best_ep, hist

def _run_eval_pair(ckpt_path, tag):
    ext_j = OUT_DIR / f"eval_{tag}_extended.json"
    ood_j = OUT_DIR / f"eval_{tag}_ood.json"
    ext_db = OUT_DIR / f"eval_{tag}_ext.db"
    ood_db = OUT_DIR / f"eval_{tag}_ood.db"
    need_ext = not _hydrate_from_input(ext_j.name, ext_j, lambda p: _is_valid_eval_json(p, 6))
    need_ood = not _hydrate_from_input(ood_j.name, ood_j, lambda p: _is_valid_eval_json(p, 4))
    if not need_ext and not need_ood:
        print(f"[RESUME-SKIP] Eval {tag} (S1-S6 + OOD) already verified -> skipping!", flush=True)
        return ext_j, ood_j

    cmd_ext = [
        sys.executable, "scripts/evaluate_inference_scenarios.py",
        "--checkpoint", str(ckpt_path),
        "--prefix", f"{tag}_ext", "--checkpoint-version", f"{tag}-ext",
        "--db-path", str(ext_db), "--json-out", str(ext_j),
        "--device", "cuda", "--num-simulations", "160",
        "--max-phase1-steps", "80", "--max-phase2-steps", "96",
        "--suite", "canonical", "--fem-backend", "fast_amg",
        "--p2-stepped-batch", "--v45-mcts",
    ]
    cmd_ood = [
        sys.executable, "scripts/evaluate_inference_scenarios.py",
        "--checkpoint", str(ckpt_path),
        "--prefix", f"{tag}_ood", "--checkpoint-version", f"{tag}-ood",
        "--db-path", str(ood_db), "--json-out", str(ood_j),
        "--device", "cuda", "--num-simulations", "160",
        "--max-phase1-steps", "80", "--max-phase2-steps", "96",
        "--suite", "ood", "--fem-backend", "fast_amg",
        "--p2-stepped-batch", "--v45-mcts",
    ]
    if need_ext and need_ood and n_gpus >= 2:
        env0 = os.environ.copy(); env0["CUDA_VISIBLE_DEVICES"] = "0"
        env1 = os.environ.copy(); env1["CUDA_VISIBLE_DEVICES"] = "1"
        p0 = subprocess.Popen(cmd_ext, env=env0)
        p1 = subprocess.Popen(cmd_ood, env=env1)
        rc0, rc1 = p0.wait(), p1.wait()
        assert rc0 == 0 and rc1 == 0, f"Eval {tag} failed: rc_ext={rc0}, rc_ood={rc1}"
    else:
        if need_ext:
            subprocess.run(cmd_ext, check=True)
        if need_ood:
            subprocess.run(cmd_ood, check=True)
    return ext_j, ood_j

def _summ(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    eps = d["episodes"]
    n = len(eps)
    adds = sum(int(e["mcts_diagnostics"]["p2_add_actions_total"]) for e in eps)
    rems = sum(int(e["mcts_diagnostics"]["p2_rem_actions_total"]) for e in eps)
    maes = [float(e["value_calibration_p2"]["mae"]) for e in eps if e.get("value_calibration_p2", {}).get("mae") is not None]
    return {
        "n": n,
        "conn": sum(1 for e in eps if e.get("connected_final")),
        "stop": sum(1 for e in eps if e.get("end_reason") == "MCTS_STOP"),
        "score": round(sum(float(e["final_score"]) for e in eps) / n, 4),
        "compliance": round(sum(float(e["final_compliance"]) for e in eps if e.get("final_compliance") is not None) / max(1, sum(1 for e in eps if e.get("final_compliance") is not None)), 1),
        "volume_pct": round(100.0 * sum(float(e["final_volume"]) for e in eps) / n, 2),
        "hollow_pct": round(100.0 * sum(float(e["geometry"]["hollow_ratio_xy"]) for e in eps) / n, 2),
        "inertia_y": round(sum(float(e["geometry"]["inertia_y_norm"]) for e in eps) / n, 4),
        "rem_pct": round(100.0 * rems / max(1, adds + rems), 2),
        "value_mae": round(sum(maes) / max(1, len(maes)), 4) if maes else None,
        "per_scenario": {
            e["scenario_id"]: {
                "score": round(float(e["final_score"]), 4),
                "C": round(float(e["final_compliance"]), 1) if e.get("final_compliance") is not None else None,
                "V_pct": round(100.0 * float(e["final_volume"]), 2),
                "hollow_pct": round(100.0 * float(e["geometry"]["hollow_ratio_xy"]), 1),
                "Iy": round(float(e["geometry"]["inertia_y_norm"]), 3),
                "end": e.get("end_reason"),
            }
            for e in eps
        },
    }
"""

    cell4 = r"""print("=" * 72)
print("GENERATION 11 (v5.5): 36 Balanced Episodes (Dual-Chord Sync + P2 Closure + Shield)")
print("  + DDP Retrain with --sp-bp-min-hollow 0.25 & --sp-policy-min-hollow 0.22")
print("=" * 72)

GEN11_DB = OUT_DIR / "selfplay_v55_gen11.db"
g11_collect = _collect_v55_generation(
    gen_num=11,
    ckpt_path=INIT_CKPT,
    total_eps=36,
    base_seed=5511,
    out_db_path=GEN11_DB,
    audit_json_path=OUT_DIR / "gen11_collection_audit.json",
)

GEN11_BEST = OUT_DIR / "v55_gen11_best.pt"
GEN11_LAST = OUT_DIR / "v55_gen11_last.pt"
g11_best_ep, _ = _train_generation(
    gen_num=11,
    init_ckpt=INIT_CKPT,
    sp_dbs=PRIOR_SP_DBS + [GEN11_DB],
    out_dir=WORK_DIR / "gen11_train",
    best_dst=GEN11_BEST,
    last_dst=GEN11_LAST,
    metrics_dst=OUT_DIR / "v55_gen11_train_metrics.json",
    lr="2.2e-5",
    sp_frac=0.76,
    min_samples=16000,
    bp_q=0.75,
    bp_min_r=0.35,
    bp_max_v=0.16,
    bp_lr_mult=4.0,
    bp_min_hol=0.25,
    pol_min_hol=0.22,
    seed=5511,
)

g11_bp_best, g11_bp_last = _diagnose_pair_cached(
    GEN11_BEST, GEN11_LAST, "POST_GEN11", OUT_DIR / "gen11_post_neural_bp_diagnostic.json"
)

GEN11_ACTIVE = GEN11_BEST if g11_best_ep >= 2 else GEN11_LAST
print(f"Evaluating Gen 11 champion ({GEN11_ACTIVE.name}, best_ep={g11_best_ep}) under 100% unchanged v4.5 inference...")
g11_ext_j, g11_ood_j = _run_eval_pair(GEN11_ACTIVE, "v55_gen11")
g11_ext_s = _summ(g11_ext_j)
g11_ood_s = _summ(g11_ood_j)
g11_combo = round(0.5 * g11_ext_s["score"] + 0.5 * g11_ood_s["score"], 4)
print(
    f"[GEN 11 PURE INFERENCE] S1-S6: {g11_ext_s['score']:+.4f} ({g11_ext_s['compliance']:.1f}J, V={g11_ext_s['volume_pct']:.2f}%, "
    f"Hol={g11_ext_s['hollow_pct']:.1f}%, Iy={g11_ext_s['inertia_y']:.3f}, MAE={g11_ext_s['value_mae']}, Conn={g11_ext_s['conn']}/6) | "
    f"OOD: {g11_ood_s['score']:+.4f} ({g11_ood_s['compliance']:.1f}J, Hol={g11_ood_s['hollow_pct']:.1f}%, Conn={g11_ood_s['conn']}/4) | Combo: {g11_combo:+.4f}"
)

_atomic_write_json(OUT_DIR / "v55_gen11_summary.json", {
    "method": "v5.5 Path A Gen 11 (100% BESO-Free Dual-Chord Sync + P2 Closure)",
    "elapsed_min": round((time.time() - SESSION_T0) / 60.0, 2),
    "best_epoch": int(g11_best_ep),
    "eval_ckpt": GEN11_ACTIVE.name,
    "collection": g11_collect,
    "post_bp_handoff_ready_best": g11_bp_best["neural_handoff_ready"],
    "post_bp_handoff_ready_last": g11_bp_last["neural_handoff_ready"],
    "ext": g11_ext_s, "ood": g11_ood_s, "combo": g11_combo,
})
"""

    cell5 = r"""remaining_h = _remaining_safe_hours(11.3)
print("=" * 72)
print(f"GENERATION 12 WALL-CLOCK CHECK: elapsed={(time.time()-SESSION_T0)/3600:.2f}h | safe_remaining={remaining_h:.2f}h")
print("=" * 72)

g12_block = None
g12_error = None
try:
    GEN12_DB = OUT_DIR / "selfplay_v55_gen12.db"
    GEN12_AUDIT = OUT_DIR / "gen12_collection_audit.json"
    GEN12_BEST = OUT_DIR / "v55_gen12_best.pt"
    GEN12_LAST = OUT_DIR / "v55_gen12_last.pt"
    GEN12_MET = OUT_DIR / "v55_gen12_train_metrics.json"

    g12_pre_done = _hydrate_from_input(GEN12_DB.name, GEN12_DB, lambda p: _is_valid_db(p, 12)) and _hydrate_from_input(GEN12_AUDIT.name, GEN12_AUDIT, lambda p: _is_valid_json(p, ["games"]))
    if g12_pre_done or remaining_h >= 2.6:
        g12_eps = 36 if (g12_pre_done or remaining_h >= 6.0) else (24 if remaining_h >= 4.2 else 12)
        print(f"Launching GENERATION 12 ({g12_eps} balanced episodes, neural_or_physics -> majority neural Option 2!)")
        g12_collect = _collect_v55_generation(
            gen_num=12,
            ckpt_path=GEN11_ACTIVE,
            total_eps=g12_eps,
            base_seed=5512,
            out_db_path=GEN12_DB,
            audit_json_path=GEN12_AUDIT,
        )

        rem_before_train = _remaining_safe_hours(11.3)
        g12_train_done = _is_valid_pt(GEN12_BEST) and _is_valid_pt(GEN12_LAST) and _is_valid_json(GEN12_MET)
        if g12_train_done or rem_before_train >= 1.35:
            g12_best_ep, _ = _train_generation(
                gen_num=12,
                init_ckpt=GEN11_ACTIVE,
                sp_dbs=PRIOR_SP_DBS + [GEN11_DB, GEN12_DB],
                out_dir=WORK_DIR / "gen12_train",
                best_dst=GEN12_BEST,
                last_dst=GEN12_LAST,
                metrics_dst=GEN12_MET,
                lr="1.8e-5",
                sp_frac=0.78,
                min_samples=18000,
                bp_q=0.70,
                bp_min_r=0.40,
                bp_max_v=0.155,
                bp_lr_mult=3.0,
                bp_min_hol=0.25,
                pol_min_hol=0.22,
                seed=5512,
            )

            g12_bp_best, g12_bp_last = _diagnose_pair_cached(
                GEN12_BEST, GEN12_LAST, "POST_GEN12", OUT_DIR / "gen12_post_neural_bp_diagnostic.json"
            )

            rem_before_eval = _remaining_safe_hours(11.3)
            g12_primary = GEN12_BEST if g12_best_ep >= 2 else GEN12_LAST
            g12_p_ext = g12_p_ood = g12_p_combo = None
            g12_alt_block = None
            if rem_before_eval >= 0.70 or (_is_valid_eval_json(OUT_DIR / "eval_v55_gen12_primary_extended.json", 6) and _is_valid_eval_json(OUT_DIR / "eval_v55_gen12_primary_ood.json", 4)):
                g12_ext_j, g12_ood_j = _run_eval_pair(g12_primary, "v55_gen12_primary")
                g12_p_ext = _summ(g12_ext_j)
                g12_p_ood = _summ(g12_ood_j)
                g12_p_combo = round(0.5 * g12_p_ext["score"] + 0.5 * g12_p_ood["score"], 4)

                rem_after_p = _remaining_safe_hours(11.3)
                if g12_best_ep < 6 and rem_after_p >= 1.10:
                    alt_ckpt = GEN12_LAST if g12_primary == GEN12_BEST else GEN12_BEST
                    print(f"Remaining {rem_after_p:.2f}h >= 1.10h -> also evaluating {alt_ckpt.name}...")
                    a_ext_j, a_ood_j = _run_eval_pair(alt_ckpt, "v55_gen12_alt")
                    a_ext = _summ(a_ext_j); a_ood = _summ(a_ood_j)
                    g12_alt_block = {
                        "ckpt": alt_ckpt.name, "ext": a_ext, "ood": a_ood,
                        "combo": round(0.5 * a_ext["score"] + 0.5 * a_ood["score"], 4),
                    }
            else:
                print(f"[WALL-GUARD] Stopping cleanly before Gen 12 eval (remaining {rem_before_eval:.2f}h < 0.70h) -> Gen 12 weights preserved safely!")

            g12_block = {
                "episodes": int(g12_collect.get("games", g12_eps)),
                "best_epoch": int(g12_best_ep),
                "collection": g12_collect,
                "post_bp_handoff_ready_best": g12_bp_best["neural_handoff_ready"],
                "post_bp_handoff_ready_last": g12_bp_last["neural_handoff_ready"],
                "primary_ckpt": g12_primary.name,
                "primary": ({"ext": g12_p_ext, "ood": g12_p_ood, "combo": g12_p_combo} if g12_p_ext else None),
                "alt": g12_alt_block,
            }
        else:
            print(f"[WALL-GUARD] Stopping cleanly after Gen 12 collection (remaining {rem_before_train:.2f}h < 1.35h) -> selfplay_v55_gen12.db preserved safely!")
            g12_block = {
                "episodes": int(g12_collect.get("games", g12_eps)),
                "collection": g12_collect,
                "status": "collected_only_wall_guard",
            }
    else:
        print(f"[WALL-GUARD] Skipping Gen 12 safely (remaining {remaining_h:.2f}h < 2.6h) -> all Gen 11 artifacts preserved!")
except Exception as exc:
    g12_error = f"{type(exc).__name__}: {exc}"
    print(f"[SAFE-EXIT] Gen 12 interrupted cleanly ({g12_error}) -> preserving ALL completed Gen 11 & partial Gen 12 files!")
    traceback.print_exc()

final_summary = {
    "method": "v5.5 Path A Gen 11-12 (100% BESO-Free Dual-Chord Sync + P2 Closure + Hollow Hygiene)",
    "total_wall_min": round((time.time() - SESSION_T0) / 60.0, 2),
    "target_beso3d_pareto": {"ext_score": 0.6235, "ext_C": 299.0, "ext_V_pct": 11.03, "ext_hollow_pct": 60.8, "ood_score": 0.6128, "combo": 0.6182},
    "baseline_v54_gen9": {"ext_score": 0.5288, "ext_C": 424.4, "ext_V_pct": 13.23, "ext_hollow_pct": 18.88, "ood_score": 0.4672, "combo": 0.4980},
    "baseline_v54_gen10": {"ext_score": 0.4906, "ext_C": 443.3, "ext_V_pct": 14.36, "ext_hollow_pct": 9.15, "ood_score": 0.4813, "combo": 0.4859},
    "gen11": {
        "best_epoch": int(g11_best_ep),
        "eval_ckpt": GEN11_ACTIVE.name,
        "collection": g11_collect,
        "post_bp_handoff_ready_best": g11_bp_best["neural_handoff_ready"],
        "post_bp_handoff_ready_last": g11_bp_last["neural_handoff_ready"],
        "ext": g11_ext_s, "ood": g11_ood_s, "combo": g11_combo,
    },
    "gen12": g12_block,
    "gen12_error": g12_error,
}
_atomic_write_json(OUT_DIR / "v55_gen11_12_summary.json", final_summary)

print("=" * 72)
print(f"FINAL v5.5 PATH A (100% BESO-FREE) VERDICT ({final_summary['total_wall_min']:.1f} min total)")
print("=" * 72)
print("BESO 3D Pareto (target)  | S1-S6: +0.6235 (299.0J, V=11.03%, Hol=60.8%) | OOD: +0.6128 | Combo: +0.6182")
print(f"v5.5 Gen11 ({GEN11_ACTIVE.name:14s}) | S1-S6: {g11_ext_s['score']:+.4f} ({g11_ext_s['compliance']:.1f}J, V={g11_ext_s['volume_pct']:.2f}%, Hol={g11_ext_s['hollow_pct']:.1f}%, MAE={g11_ext_s['value_mae']}) | OOD: {g11_ood_s['score']:+.4f} (Hol={g11_ood_s['hollow_pct']:.1f}%) | Combo: {g11_combo:+.4f}")
if g12_block and g12_block.get("primary"):
    pe, po = g12_block["primary"]["ext"], g12_block["primary"]["ood"]
    print(f"v5.5 Gen12 ({g12_block['primary_ckpt']:14s}) | S1-S6: {pe['score']:+.4f} ({pe['compliance']:.1f}J, V={pe['volume_pct']:.2f}%, Hol={pe['hollow_pct']:.1f}%, MAE={pe['value_mae']}) | OOD: {po['score']:+.4f} (Hol={po['hollow_pct']:.1f}%) | Combo: {g12_block['primary']['combo']:+.4f}")
    if g12_block.get("alt"):
        ae, ao = g12_block["alt"]["ext"], g12_block["alt"]["ood"]
        print(f"v5.5 Gen12 ({g12_block['alt']['ckpt']:14s}) | S1-S6: {ae['score']:+.4f} ({ae['compliance']:.1f}J, V={ae['volume_pct']:.2f}%, Hol={ae['hollow_pct']:.1f}%, MAE={ae['value_mae']}) | OOD: {ao['score']:+.4f} (Hol={ao['hollow_pct']:.1f}%) | Combo: {g12_block['alt']['combo']:+.4f}")
"""

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AlphaBuilder v5.5 Caminho A (`Gen 11 → Gen 12`) — Fechamento Dual-Banzo & Higiene de Vacuidade (100% Livre de BESO 3D)\n",
                "\n",
                "**Regras absolutas:** **0% BESO 3D** em toda a linhagem e **0% alterações na inferência** (`evaluate_inference_scenarios.py --v45-mcts`).\n",
                "\n",
                "- **Cura da Síndrome do Banzo Pendurado (4 pilares estritamente de treino):**\n",
                "  1. `--v55-sync-p1-chords`: sincronização de avanço entre os dois banzos (ou dois apoios em `BRIDGE_MBB`) na Fase 1.\n",
                "  2. `--v55-close-truss-tournament`: candidato `v55_close_truss_add` + escudo anti-amputação na Fase 2, ensinando a fechar banzos pendurados (`+0.50..+0.70` em 1 passo) em vez de amputá-los.\n",
                "  3. Emagrecimento pós-fechamento (`V: 13–15% → 9–11%`).\n",
                "  4. `--sp-bp-min-hollow 0.25 --sp-policy-min-hollow 0.22`: preserva 100% das sondas FEM e calibração de Valor/Pairwise, bloqueando contaminação da `blueprint_head` e política P2 por cunhas amputadas.\n",
            ],
        },
        *[{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in src.splitlines()]} for src in (cell1, cell2, cell3, cell4, cell5)],
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "dataSources": [],
                "dockerImageVersionId": 31193,
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    TRACKED_NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    staged_nb = STAGE_DIR / "alphabuilder-v5-5-path-a-gen11-12.ipynb"
    staged_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": "gustavomello9600/alphabuilder-v5-5-path-a-gen11-12",
        "title": "alphabuilder-v5-5-path-a-gen11-12",
        "code_file": "alphabuilder-v5-5-path-a-gen11-12.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["gustavomello9600/alphabuilder-v3-3-warmup-4k"],
        "competition_sources": [],
        "kernel_sources": [
            "gustavomello9600/alphabuilder-v5-4-path-a-gen9-10",
            "gustavomello9600/alphabuilder-v5-3-path-a-phys-bootstrap",
        ],
        "model_sources": [],
    }
    meta_path = STAGE_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return TRACKED_NB_PATH, staged_nb, meta_path


if __name__ == "__main__":
    p1, p2, p3 = build()
    print(f"Built v5.5 Gen 11-12 crash-proof notebook:\n  tracked : {p1}\n  staged  : {p2}\n  metadata: {p3}")
